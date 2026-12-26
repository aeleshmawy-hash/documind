"""
A web interface (local and public demo).

"""

import os

import streamlit as st

# ---------- demo settings ----------
GITHUB_URL = "https://github.com/aeleshmawy-hash/documind"   # <-- put your repo link here
MAX_QUESTIONS = 10   # questions per visitor per session, to protect the API quota
EXAMPLES = [
    "Quali pratiche di IA sono vietate dall'AI Act?",
    "What are the principles of processing personal data under Article 5 GDPR?",
    "What must a controller do after a personal data breach?",
    "What is the capital of Australia?",   # not in the documents: shows "I don't know"
]

# On Streamlit Cloud the API key is stored in "Secrets": copy them into the environment
# BEFORE importing rag.py, which reads LLM_API_KEY / LLM_BASE_URL / LLM_MODEL from there.
try:
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass  # no secrets file (running locally): rag.py uses .env instead

st.set_page_config(page_title="DocuMind", page_icon="📚")


@st.cache_resource(show_spinner="Loading the models and the index (first visit only)...")
def load_pipeline():
    import rag  # loads the embedding model, the index and the LLM client once per server
    return rag


def friendly_error(e: Exception) -> str:
    text = str(e)
    if "429" in text or "rate limit" in text.lower() or "quota" in text.lower():
        return ("⏳ The demo has reached its usage limit for the moment. "
                "Please try again in a minute.")
    return "⚠️ Something went wrong while answering. Please try again."


def show_sources(sources: list[dict]):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.write(f"{s['source']}, page {s['page']}")


# ---------- sidebar: what this is, examples, limits ----------
with st.sidebar:
    st.header("📚 DocuMind")
    st.write("Ask questions about the **EU AI Act** and the **GDPR**, in **English or Italian**. "
             "Answers come only from the official texts and cite their pages.")
    st.subheader("Try an example")
    clicked = None
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            clicked = ex
    st.divider()
    st.caption("How it works: hybrid search (vectors + BM25 + article lookup) over the regulations, "
               "then an LLM writes the answer from the retrieved articles only.")
    st.markdown(f"[Code and evaluation on GitHub]({GITHUB_URL})")
    st.caption("Portfolio demo, not legal advice. Always check the official texts on EUR-Lex.")

st.title("DocuMind")
st.caption("Bilingual assistant for the EU AI Act and GDPR, with page citations.")

if "history" not in st.session_state:
    st.session_state.history = []
if "asked" not in st.session_state:
    st.session_state.asked = 0

for role, text, sources in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)
        show_sources(sources)

remaining = MAX_QUESTIONS - st.session_state.asked
typed = st.chat_input("E.g. Quali pratiche di IA sono vietate?", disabled=remaining <= 0)
question = typed or clicked

if remaining <= 0:
    st.info(f"You've reached the limit of {MAX_QUESTIONS} questions for this demo session. "
            "Thanks for trying DocuMind!")
elif question:
    st.session_state.asked += 1
    st.session_state.history.append(("user", question, []))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the regulations..."):
            try:
                text, sources = load_pipeline().answer(question)
            except Exception as e:
                text, sources = friendly_error(e), []
        st.markdown(text)
        show_sources(sources)
    st.session_state.history.append(("assistant", text, sources))

    left = MAX_QUESTIONS - st.session_state.asked
    st.caption(f"{left} question{'s' if left != 1 else ''} left in this session.")
