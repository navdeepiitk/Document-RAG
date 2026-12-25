from pathlib import Path
import streamlit as st
import rag

st.set_page_config(page_title="Document Q&A", page_icon="??")
st.title("Document Q&A")
st.caption("Local search and answers with Ollama � PDF and UTF-8 text")
sample = st.checkbox("Try the example handbook", value=True)
files = [] if sample else st.file_uploader("Choose documents", ["pdf", "txt"], accept_multiple_files=True)
docs = [("handbook.txt", Path(__file__).with_name("handbook.txt").read_bytes())] if sample else [
    (f.name, f.getvalue()) for f in files]
if docs != st.session_state.get("docs"):
    st.session_state.docs = docs
    st.session_state.pop("index", None)
if st.button("Index documents", disabled=not docs):
    try:
        with st.spinner("Extracting and embedding passages."):
            st.session_state.index = rag.build(docs)
    except Exception as exc:
        st.error(f"Indexing failed. Check your documents and Ollama models. {exc}")
if "index" in st.session_state:
    index, count = st.session_state.index
    st.success(f"{len(docs)} document(s) � {count} passage(s)")
    with st.form("ask"):
        question = st.text_input("Question", "How long can I borrow a laptop?" if sample else "", max_chars=500)
        submit = st.form_submit_button("Ask")
    if submit:
        try:
            hits = rag.search(index, question)
            with st.spinner("Reading the best matches."):
                result = rag.answer(question, hits)
            st.subheader("Answer")
            st.text(result)
            st.subheader("Check the sources")
            for i, (name, page, body, score) in enumerate(hits, 1):
                with st.expander(f"[{i}] {name} � page {page} � cosine {score:.3f}", expanded=i == 1):
                    st.text(body)
        except Exception as exc:
            st.error(f"Could not answer. {exc}")
