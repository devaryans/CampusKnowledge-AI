# CampusKnowledge AI

A medium-level Retrieval-Augmented Generation (RAG) research assistant for querying multiple PDFs with hybrid lexical and semantic retrieval, Reciprocal Rank Fusion (RRF), optional cross-encoder reranking, and Gemini-generated grounded answers with page citations.

## Features
- PDF extraction with page-level provenance
- Configurable overlapping text chunking
- Sentence Transformer embeddings
- Persistent ChromaDB vector store
- BM25 keyword retrieval + dense semantic retrieval
- Reciprocal Rank Fusion
- Optional cross-encoder reranking
- Gemini answer generation with grounded responses and abstention when context is insufficient
- Document listing/deletion and retrieval hit-rate evaluation helper

## Architecture
PDFs -> PyPDF -> chunks -> embeddings -> ChromaDB
Question -> dense search + BM25 -> RRF -> reranker -> Gemini -> cited answer

## Stack
Python, Streamlit, Google Gen AI SDK, Sentence Transformers, ChromaDB, rank-bm25, PyPDF, pytest.

## Run locally
Python 3.10 or 3.11 recommended.

```bash
git clone https://github.com/devaryans/CampusKnowledge-AI.git
cd CampusKnowledge-AI
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.venv\\Scripts\\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`), then:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` using a key from https://aistudio.google.com/app/apikey.

```bash
streamlit run streamlit_app.py
```

The first run downloads the embedding model. Chroma data is stored locally in `chroma_db/` and excluded from Git.

## Tests
```bash
pytest -q
```

## Deploy on Streamlit Community Cloud
1. Visit https://share.streamlit.io/ and connect GitHub.
2. Create an app from `devaryans/CampusKnowledge-AI`, branch `main`, entry point `streamlit_app.py`.
3. Add `GEMINI_API_KEY` in app Settings -> Secrets (optionally `GEMINI_MODEL`).
4. Deploy.

Note: Community Cloud storage can be ephemeral; users may need to re-index PDFs after restarts. This is a portfolio demo, not a production multi-user data store.

## Resume bullets (after testing)
- Built a multi-document RAG assistant with PDF ingestion, overlapping chunking, vector storage, and page-level source attribution.
- Implemented hybrid retrieval using dense semantic search and BM25, fused rankings with Reciprocal Rank Fusion, and added optional cross-encoder reranking.
- Integrated Gemini for context-grounded responses with citation-aware prompting and an abstention path when retrieved context is insufficient.

## License
MIT
