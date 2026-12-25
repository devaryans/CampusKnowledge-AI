from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "campus_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def _streamlit_secret(name: str, default: str = "") -> str:
    """Read a Streamlit secret when running in Streamlit Cloud."""
    try:
        import streamlit as st
        return str(st.secrets.get(name, default))
    except Exception:
        return default

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
except ImportError:
    # .env loading is optional on hosted platforms.
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or _streamlit_secret("GEMINI_API_KEY")
GEMINI_MODEL = (
    os.getenv("GEMINI_MODEL")
    or _streamlit_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 160
