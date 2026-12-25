import streamlit as st

from app.answering import generate_answer
from app.config import CHUNK_OVERLAP, CHUNK_SIZE, GEMINI_API_KEY
from app.ingestion import chunk_pages, extract_pdf_pages
from app.retrieval import HybridRetriever


st.set_page_config(
    page_title="CampusKnowledge AI",
    page_icon="📚",
    layout="wide",
)

st.title("📚 CampusKnowledge AI")
st.caption(
    "Ask questions about your study material using PDF-based hybrid search "
    "and source-grounded AI answers."
)


@st.cache_resource(show_spinner=False)
def get_retriever():
    # HybridRetriever does not load embedding models until indexing/searching.
    return HybridRetriever()


try:
    retriever = get_retriever()
except Exception as exc:
    st.error("CampusKnowledge AI could not initialize its local vector database.")
    st.exception(exc)
    st.stop()


with st.sidebar:
    st.header("Knowledge base")
    st.caption(
        "Upload searchable PDFs. Scanned/image-only PDFs need OCR before they "
        "can be indexed."
    )
    uploads = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button(
        "Index uploaded PDFs",
        type="primary",
        use_container_width=True,
        disabled=not uploads,
    ):
        total_chunks = 0
        failures = []

        with st.spinner(
            "Loading the embedding model (first run may take a few minutes) "
            "and indexing your PDFs..."
        ):
            progress = st.progress(0)
            for index, uploaded_file in enumerate(uploads):
                try:
                    pages = extract_pdf_pages(
                        uploaded_file.getvalue(),
                        uploaded_file.name,
                    )
                    if not pages:
                        failures.append(
                            f"{uploaded_file.name}: no selectable text found."
                        )
                    else:
                        chunks = chunk_pages(
                            pages,
                            chunk_size=CHUNK_SIZE,
                            overlap=CHUNK_OVERLAP,
                        )
                        total_chunks += retriever.add_chunks(chunks)
                except Exception as exc:
                    failures.append(f"{uploaded_file.name}: {exc}")

                progress.progress((index + 1) / len(uploads))

        if total_chunks:
            st.success(f"Indexed {total_chunks} text chunks.")
        if failures:
            for failure in failures:
                st.warning(failure)
        if not total_chunks and not failures:
            st.info("No new text chunks were indexed.")
        st.rerun()

    st.divider()
    st.subheader("Indexed documents")
    documents = retriever.list_documents()
    if not documents:
        st.caption("No documents indexed yet.")
    else:
        for document in documents:
            left, right = st.columns([5, 1])
            left.caption(document)
            if right.button(
                "Delete",
                key=f"delete-{document}",
                help=f"Delete all indexed chunks from {document}",
            ):
                retriever.delete_document(document)
                st.rerun()

    st.divider()
    top_k = st.slider("Retrieved passages", min_value=2, max_value=10, value=5)
    use_reranker = st.toggle(
        "Use cross-encoder reranking",
        value=False,
        help=(
            "Optional second-stage ranking. It downloads another ML model on "
            "first use, so leave this off for faster startup."
        ),
    )

    if GEMINI_API_KEY:
        st.success("Gemini API key detected.", icon="🔑")
    else:
        st.warning(
            "Add GEMINI_API_KEY in Streamlit Secrets to generate AI answers. "
            "You can still upload and index PDFs.",
            icon="🔐",
        )


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    metadata = source.get("metadata") or {}
                    st.markdown(
                        f"**{metadata.get('source', 'Unknown')} · "
                        f"page {metadata.get('page', '?')}**"
                    )
                    st.caption(source.get("text", "")[:650])


question = st.chat_input("Ask a question about your indexed documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    answer = ""
    answer_sources = []

    with st.chat_message("assistant"):
        if not retriever.list_documents():
            answer = "Upload and index at least one PDF before asking a question."
            st.info(answer)
        else:
            with st.spinner("Searching your documents and preparing an answer..."):
                try:
                    answer_sources = retriever.search(
                        question,
                        top_k=top_k,
                        use_reranker=use_reranker,
                    )
                    answer = generate_answer(
                        question,
                        answer_sources,
                        st.session_state.messages[:-1],
                    )
                    st.markdown(answer)

                    if answer_sources:
                        with st.expander("Retrieved sources and relevance"):
                            for item in answer_sources:
                                metadata = item.get("metadata") or {}
                                st.markdown(
                                    f"**{metadata.get('source', 'Unknown')} · "
                                    f"page {metadata.get('page', '?')}**"
                                )
                                score_text = f"RRF: {item['score']:.4f}"
                                if "rerank_score" in item:
                                    score_text += (
                                        f" · rerank: {item['rerank_score']:.3f}"
                                    )
                                st.caption(score_text)
                                st.write(item["text"][:650])

                    if retriever.last_reranker_error:
                        st.warning(
                            "Reranking could not be loaded; results were shown "
                            "using hybrid search instead. "
                            f"Details: {retriever.last_reranker_error}"
                        )
                except Exception as exc:
                    answer = f"Sorry, the request failed: {exc}"
                    st.error(answer)
                    st.caption(
                        "Check the Gemini API key/quota and your internet "
                        "connection. The embedding model is downloaded on the "
                        "first indexing or search operation."
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": answer_sources,
        }
    )


st.divider()
st.caption(
    "Answers are grounded in retrieved PDF passages. Check the cited document "
    "pages before relying on important information."
)
