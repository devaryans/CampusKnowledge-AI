from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY, GEMINI_MODEL

SYSTEM_PROMPT = """You are CampusKnowledge AI, a careful research assistant.
Answer using ONLY the supplied context. If context is insufficient, say so clearly.
Do not invent facts, quotations, page numbers, or sources. Cite claims inline as
[source: filename, page: N]. Keep answers structured and concise."""

def generate_answer(question: str, retrieved: list[dict], history: list[dict] | None = None) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env or Streamlit secrets.")
    if not retrieved:
        return "I couldn't find relevant information in the indexed documents."
    client = genai.Client(api_key=GEMINI_API_KEY)
    context = "\\n\\n".join(
        f"[source: {x['metadata'].get('source')}, page: {x['metadata'].get('page')}]\\n{x['text']}"
        for x in retrieved
    )
    recent = "\\n".join(f"{m['role']}: {m['content']}" for m in (history or [])[-6:])
    prompt = f"{SYSTEM_PROMPT}\\n\\nConversation:\\n{recent}\\n\\nContext:\\n{context}\\n\\nQuestion: {question}\\nAnswer with citations:"
    response = client.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=900))
    return response.text or "The model returned an empty response."
