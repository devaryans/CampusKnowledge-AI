import streamlit as st
from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.ingestion import extract_pdf_pages, chunk_pages
from app.retrieval import HybridRetriever
from app.answering import generate_answer

st.set_page_config(page_title="CampusKnowledge AI", page_icon="📚", layout="wide")
st.title("📚 CampusKnowledge AI")
st.caption("A hybrid-search RAG research assistant for your PDFs and study material.")

@st.cache_resource
def get_retriever():
    return HybridRetriever()

retriever = get_retriever()
with st.sidebar:
    st.header("Knowledge base")
    uploads = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
    if st.button("Index uploaded PDFs", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one PDF first.")
        else:
            total = 0
            progress = st.progress(0)
            for i, file in enumerate(uploads):
                try:
                    pages = extract_pdf_pages(file.getvalue(), file.name)
                    chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
                    total += retriever.add_chunks(chunks)
                except Exception as exc:
                    st.error(f"Could not index {file.name}: {exc}")
                progress.progress((i + 1) / len(uploads))
            st.success(f"Indexed {total} chunks.")
    st.divider()
    st.subheader("Indexed documents")
    for doc in retriever.list_documents():
        col1, col2 = st.columns([4, 1])
        col1.caption(doc)
        if col2.button("✕", key=f"delete-{doc}", help=f"Delete {doc}"):
            retriever.delete_document(doc)
            st.rerun()
    st.divider()
    top_k = st.slider("Retrieved passages", 2, 10, 5)
    use_reranker = st.toggle("Use cross-encoder reranking", value=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved sources"):
                for source in msg["sources"]:
                    st.markdown(f"**{source['metadata'].get('source')} · page {source['metadata'].get('page')}**")
                    st.caption(source["text"][:650])

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and preparing an answer..."):
            try:
                results = retriever.search(question, top_k=top_k, use_reranker=use_reranker)
                answer = generate_answer(question, results, st.session_state.messages[:-1])
                st.markdown(answer)
                if results:
                    with st.expander("Retrieved sources and relevance"):
                        for item in results:
                            st.markdown(f"**{item['metadata'].get('source')} · page {item['metadata'].get('page')}**")
                            st.caption(f"RRF: {item['score']:.4f}" + (f" · rerank: {item['rerank_score']:.3f}" if "rerank_score" in item else ""))
                            st.write(item["text"][:650])
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": results})
            except Exception as exc:
                st.error(str(exc))
                st.info("Check your API key and internet connection. The first run downloads the embedding model.")

st.divider()
st.caption("Answers are grounded in retrieved passages. Verify important information against the cited PDF pages.")
