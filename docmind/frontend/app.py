import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8011")

st.set_page_config(page_title="DocMind", layout="wide")
st.title("DocMind")

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload PDF, txt, or md", type=["pdf", "txt", "md"])
    if uploaded and st.button("Index document"):
        response = requests.post(f"{API_BASE_URL}/upload", files={"file": (uploaded.name, uploaded.getvalue())}, timeout=120)
        st.write(response.json())
    try:
        for doc in requests.get(f"{API_BASE_URL}/documents", timeout=10).json():
            st.caption(f"{doc['filename']} · {doc['chunks']} chunks")
    except Exception as exc:
        st.warning(f"API unavailable: {exc}")

question = st.chat_input("Ask a question about your documents")
if question:
    with st.chat_message("user"):
        st.write(question)
    response = requests.post(f"{API_BASE_URL}/query", json={"question": question, "top_k": 5}, timeout=120)
    result = response.json()
    with st.chat_message("assistant"):
        st.write(result["answer"])
    st.subheader("Retrieved Chunks")
    for chunk in result["citations"]:
        meta = chunk["metadata"]
        with st.expander(f"{meta.get('filename')} · page {meta.get('page')} · score {chunk['score']:.3f}"):
            st.write(chunk["text"])

