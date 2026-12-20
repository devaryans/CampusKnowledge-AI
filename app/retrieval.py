from collections import defaultdict
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from chromadb.config import Settings
from app.config import DATA_DIR, COLLECTION_NAME, EMBEDDING_MODEL

class HybridRetriever:
    """Chroma dense retrieval + BM25 lexical retrieval + RRF + optional reranking."""
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=str(DATA_DIR), settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
        self.reranker = None
        self._refresh_bm25()

    @staticmethod
    def _tokens(text):
        return re.findall(r"[a-zA-Z0-9_]+", text.lower())

    def _refresh_bm25(self):
        records = self.collection.get(include=["documents", "metadatas"])
        self._bm25_ids = records.get("ids", [])
        docs = records.get("documents", [])
        self._bm25 = BM25Okapi([self._tokens(d) for d in docs]) if docs else None

    def add_chunks(self, chunks):
        if not chunks:
            return 0
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{"source": c.source, "page": c.page} for c in chunks]
        vectors = self.embedder.encode(docs, normalize_embeddings=True).tolist()
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
        self._refresh_bm25()
        return len(ids)

    def list_documents(self):
        records = self.collection.get(include=["metadatas"])
        return sorted({m.get("source", "Unknown") for m in records.get("metadatas", [])})

    def delete_document(self, filename):
        records = self.collection.get(where={"source": filename}, include=[])
        if records.get("ids"):
            self.collection.delete(ids=records["ids"])
        self._refresh_bm25()

    def search(self, query, top_k=5, use_reranker=True):
        count = self.collection.count()
        if count == 0:
            return []
        vector = self.collection.query(
            query_embeddings=self.embedder.encode([query], normalize_embeddings=True).tolist(),
            n_results=min(20, count))
        ids, docs, metas = vector["ids"][0], vector["documents"][0], vector["metadatas"][0]
        ranks = {doc_id: rank for rank, doc_id in enumerate(ids, 1)}
        lexical = {}
        if self._bm25 is not None:
            scores = self._bm25.get_scores(self._tokens(query))
            lexical = {self._bm25_ids[i]: rank for rank, i in enumerate(
                sorted(range(len(scores)), key=lambda j: scores[j], reverse=True)[:20], 1) if scores[i] > 0}
        fused = defaultdict(float)
        for doc_id, rank in ranks.items():
            fused[doc_id] += 1 / (60 + rank)
        for doc_id, rank in lexical.items():
            fused[doc_id] += 1 / (60 + rank)
        selected = [i for i, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:max(top_k * 3, top_k)]]
        lookup = {i: (d, m) for i, d, m in zip(ids, docs, metas)}
        missing = [i for i in selected if i not in lookup]
        if missing:
            extra = self.collection.get(ids=missing, include=["documents", "metadatas"])
            lookup.update({i: (d, m) for i, d, m in zip(extra["ids"], extra["documents"], extra["metadatas"])})
        results = [{"id": i, "text": lookup[i][0], "metadata": lookup[i][1], "score": fused[i]} for i in selected if i in lookup]
        if use_reranker and results:
            try:
                if self.reranker is None:
                    self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                scores = self.reranker.predict([(query, x["text"]) for x in results])
                for item, score in zip(results, scores):
                    item["rerank_score"] = float(score)
                results.sort(key=lambda x: x["rerank_score"], reverse=True)
            except Exception:
                results.sort(key=lambda x: x["score"], reverse=True)
        else:
            results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
