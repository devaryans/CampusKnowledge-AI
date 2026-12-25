from collections import defaultdict
import re

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import COLLECTION_NAME, DATA_DIR, EMBEDDING_MODEL


class HybridRetriever:
    """Persistent Chroma search + BM25 keyword search + RRF + optional reranking."""

    def __init__(self):
        # Do not download ML models at app startup. Load them only when the user
        # indexes a document or asks a question, otherwise the page can appear
        # to hang before Streamlit renders its UI.
        self._embedder = None
        self._reranker = None
        self.last_reranker_error = None

        self.client = chromadb.PersistentClient(
            path=str(DATA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._refresh_bm25()

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        return self._embedder

    @staticmethod
    def _tokens(text: str) -> list[str]:
        # Unicode-aware tokenization also handles non-English document text.
        return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)

    def _refresh_bm25(self):
        records = self.collection.get(include=["documents", "metadatas"])
        all_ids = records.get("ids") or []
        documents = records.get("documents") or []

        tokenized = []
        self._bm25_ids = []
        for doc_id, document in zip(all_ids, documents):
            tokens = self._tokens(document or "")
            if tokens:
                self._bm25_ids.append(doc_id)
                tokenized.append(tokens)

        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def add_chunks(self, chunks) -> int:
        if not chunks:
            return 0

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {"source": chunk.source, "page": int(chunk.page)}
            for chunk in chunks
        ]
        embeddings = self.embedder.encode(
            documents,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        self._refresh_bm25()
        return len(ids)

    def list_documents(self) -> list[str]:
        records = self.collection.get(include=["metadatas"])
        metadatas = records.get("metadatas") or []
        return sorted(
            {
                metadata.get("source", "Unknown")
                for metadata in metadatas
                if metadata
            }
        )

    def delete_document(self, filename: str) -> int:
        records = self.collection.get(
            where={"source": filename},
            include=["metadatas"],
        )
        ids = records.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        self._refresh_bm25()
        return len(ids)

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_reranker: bool = False,
    ) -> list[dict]:
        query = (query or "").strip()
        if not query:
            return []
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        count = self.collection.count()
        if count == 0:
            return []

        candidate_count = min(max(20, top_k * 4), count)
        query_embedding = self.embedder.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        dense = self.collection.query(
            query_embeddings=query_embedding,
            n_results=candidate_count,
            include=["documents", "metadatas", "distances"],
        )
        dense_ids = (dense.get("ids") or [[]])[0]
        dense_docs = (dense.get("documents") or [[]])[0]
        dense_metas = (dense.get("metadatas") or [[]])[0]

        dense_ranks = {
            doc_id: rank for rank, doc_id in enumerate(dense_ids, start=1)
        }

        lexical_ranks = {}
        query_tokens = self._tokens(query)
        if self._bm25 is not None and query_tokens:
            scores = self._bm25.get_scores(query_tokens)
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda index: scores[index],
                reverse=True,
            )[:candidate_count]

            rank = 0
            for index in ranked_indices:
                if scores[index] != 0:
                    rank += 1
                    lexical_ranks[self._bm25_ids[index]] = rank

        # Reciprocal Rank Fusion combines dense and lexical rankings.
        fused_scores = defaultdict(float)
        rrf_constant = 60
        for doc_id, rank in dense_ranks.items():
            fused_scores[doc_id] += 1.0 / (rrf_constant + rank)
        for doc_id, rank in lexical_ranks.items():
            fused_scores[doc_id] += 1.0 / (rrf_constant + rank)

        selected_ids = [
            doc_id
            for doc_id, _ in sorted(
                fused_scores.items(),
                key=lambda pair: pair[1],
                reverse=True,
            )[: max(top_k * 3, top_k)]
        ]

        lookup = {
            doc_id: (document, metadata)
            for doc_id, document, metadata in zip(
                dense_ids, dense_docs, dense_metas
            )
        }
        missing_ids = [doc_id for doc_id in selected_ids if doc_id not in lookup]
        if missing_ids:
            extra = self.collection.get(
                ids=missing_ids,
                include=["documents", "metadatas"],
            )
            lookup.update(
                {
                    doc_id: (document, metadata)
                    for doc_id, document, metadata in zip(
                        extra.get("ids") or [],
                        extra.get("documents") or [],
                        extra.get("metadatas") or [],
                    )
                }
            )

        results = [
            {
                "id": doc_id,
                "text": lookup[doc_id][0],
                "metadata": lookup[doc_id][1] or {},
                "score": fused_scores[doc_id],
            }
            for doc_id in selected_ids
            if doc_id in lookup
        ]

        self.last_reranker_error = None
        if use_reranker and results:
            try:
                if self._reranker is None:
                    self._reranker = CrossEncoder(
                        "cross-encoder/ms-marco-MiniLM-L-6-v2",
                        device="cpu",
                    )
                rerank_scores = self._reranker.predict(
                    [(query, item["text"]) for item in results]
                )
                for item, score in zip(results, rerank_scores):
                    item["rerank_score"] = float(score)
                results.sort(
                    key=lambda item: item["rerank_score"],
                    reverse=True,
                )
            except Exception as exc:
                self.last_reranker_error = str(exc)
                results.sort(key=lambda item: item["score"], reverse=True)
        else:
            results.sort(key=lambda item: item["score"], reverse=True)

        return results[:top_k]
