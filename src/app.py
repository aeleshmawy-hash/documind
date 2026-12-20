"""
Step 7: a simple web interface for the RAG assistant.

Run from the project folder:
    streamlit run src/app.py
"""

import streamlit as st

from rag import answer  # loads the embedding model, the index and Gemini once

st.set_page_config(page_title="DocuMind", page_icon="📚")
st.title("DocuMind")
st.caption("Ask questions about the EU AI Act and the GDPR, in Italian or English. "
           "Every answer cites the pages it comes from.")

# keep the conversation while the page is open
if "history" not in st.session_state:
    st.session_state.history = []

for role, text, sources in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.write(f"{s['source']}, page {s['page']}")

question = st.chat_input("E.g. Quali pratiche di IA sono vietate?")
if question:
    st.session_state.history.append(("user", question, []))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            try:
                text, sources = answer(question)
            except Exception as e:  # e.g. wrong API key, rate limit
                text, sources = f"Error: {e}", []
        st.markdown(text)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.write(f"{s['source']}, page {s['page']}")

    st.session_state.history.append(("assistant", text, sources))
