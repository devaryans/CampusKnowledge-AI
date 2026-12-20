from pathlib import Path
import os

# dotenv is optional in the hosted environment; environment variables and
# Streamlit secrets are sufficient there. Locally, load .env when available.
try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv(*args, **kwargs):
        return False

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")
DATA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "campus_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
if not GEMINI_API_KEY:
    try:
        import streamlit as st
        GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
        GEMINI_MODEL = st.secrets.get("GEMINI_MODEL", GEMINI_MODEL)
    except Exception:
        pass
CHUNK_SIZE = 900
CHUNK_OVERLAP = 160
