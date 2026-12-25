from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL


SYSTEM_PROMPT = """You are CampusKnowledge AI, a careful research assistant.
Answer using ONLY the supplied document context.
If the context does not contain the answer, say that the indexed documents do not
provide enough information. Do not invent facts, quotations, page numbers, or sources.
Cite relevant claims inline using [source: filename, page: N].
Keep answers clear, structured, and concise."""


def generate_answer(
    question: str,
    retrieved: list[dict],
    history: list[dict] | None = None,
) -> str:
    if not retrieved:
        return "I couldn't find relevant information in the indexed documents."

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to your local .env file or "
            "to Streamlit app Settings → Secrets."
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    context = "\n\n".join(
        (
            f"[source: {item['metadata'].get('source', 'unknown')}, "
            f"page: {item['metadata'].get('page', '?')}]\n"
            f"{item['text']}"
        )
        for item in retrieved
    )
    recent_history = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in (history or [])[-6:]
        if message.get("role") in {"user", "assistant"}
    )

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Conversation history:\n{recent_history or '(none)'}\n\n"
        f"Retrieved document context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer with citations to the supplied document context:"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=900,
        ),
    )

    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError(
            "Gemini returned an empty response. Check the API key, model name, "
            "and Google AI Studio quota."
        )
    return answer.strip()
