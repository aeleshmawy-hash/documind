"""
The web interface (local and public demo).

"""

import os
import time

import streamlit as st

# ---------- demo settings ----------
GITHUB_URL = "https://github.com/aeleshmawy-hash/documind"   
MAX_QUESTIONS = 6   # questions per visitor per session, to protect the API quota

# ---------- all interface text, in both languages ----------
TEXT = {
    "en": {
        "subtitle": "Your bilingual assistant for the **EU AI Act** and the **GDPR**",
        "welcome": "Ask a question in **English or Italian**. Every answer comes only from the official "
                   "texts and shows the article and page it is based on.",
        "try": "Not sure what to ask? Try one of these:",
        "examples": [
            ("🚫", "Prohibited AI", "Which AI practices are prohibited by the AI Act?"),
            ("🔐", "GDPR principles", "What are the principles of processing personal data under Article 5 GDPR?"),
            ("🚨", "Data breaches", "What must a controller do after a personal data breach?"),
            ("❓", "Outside the documents", "What is the capital of Australia?"),
        ],
        "placeholder": "Ask about the AI Act or GDPR...",
        "thinking": "Searching the regulations...",
        "sources": "Sources",
        "article": "Article",
        "page": "page",
        "left": "{n} of {max} questions left",
        "limit": "You've used all {max} questions of this demo session. Thanks for trying DocuMind! 🙏",
        "new_chat": "🗑️ New conversation",
        "how": "**How it works:** hybrid search (meaning + keywords + article lookup) finds the right "
               "articles, then an LLM writes the answer from those articles only.",
        "code": "Code and evaluation on GitHub",
        "disclaimer": "Portfolio demo, not legal advice. Always check the official texts on EUR-Lex.",
        "busy": "⏳ The demo is very busy right now. Please try again in a minute.",
        "error": "⚠️ Something went wrong while answering. Please try again.",
    },
    "it": {
        "subtitle": "Il tuo assistente bilingue per l'**AI Act** e il **GDPR**",
        "welcome": "Fai una domanda in **italiano o in inglese**. Ogni risposta si basa solo sui testi "
                   "ufficiali e indica l'articolo e la pagina da cui proviene.",
        "try": "Non sai cosa chiedere? Prova una di queste:",
        "examples": [
            ("🚫", "IA vietata", "Quali pratiche di IA sono vietate dall'AI Act?"),
            ("🔐", "Principi GDPR", "Quali sono i principi del trattamento dei dati personali secondo l'articolo 5 del GDPR?"),
            ("🚨", "Violazione dei dati", "Cosa deve fare il titolare dopo una violazione dei dati personali?"),
            ("❓", "Fuori dai documenti", "Qual è la capitale dell'Australia?"),
        ],
        "placeholder": "Chiedi qualcosa sull'AI Act o sul GDPR...",
        "thinking": "Sto cercando nei regolamenti...",
        "sources": "Fonti",
        "article": "Articolo",
        "page": "pagina",
        "left": "{n} domande rimaste su {max}",
        "limit": "Hai usato tutte le {max} domande di questa sessione demo. Grazie per aver provato DocuMind! 🙏",
        "new_chat": "🗑️ Nuova conversazione",
        "how": "**Come funziona:** una ricerca ibrida (significato + parole chiave + ricerca per articolo) "
               "trova gli articoli giusti, poi un LLM scrive la risposta usando solo quegli articoli.",
        "code": "Codice e valutazione su GitHub",
        "disclaimer": "Demo per portfolio, non è una consulenza legale. Verifica sempre i testi ufficiali su EUR-Lex.",
        "busy": "⏳ La demo è molto occupata in questo momento. Riprova tra un minuto.",
        "error": "⚠️ Qualcosa è andato storto. Riprova.",
    },
}

try:
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass  # no secrets file (running locally): rag.py uses .env instead

st.set_page_config(page_title="DocuMind – AI Act & GDPR assistant", page_icon="📚", layout="centered")

AVATARS = {"user": "🧑", "assistant": "📚"}


@st.cache_resource(show_spinner="Loading the models and the index (first visit only)...")
def load_pipeline():
    import rag  # loads the embedding model, the index and the LLM client once per server
    return rag


# ---------- session state ----------
for key, default in (("history", []), ("asked", 0), ("lang", "en")):
    if key not in st.session_state:
        st.session_state[key] = default


def law_label(filename: str) -> str:
    return "GDPR" if "gdpr" in filename.lower() else "AI Act" if "ai act" in filename.lower() else filename


def show_sources(sources: list[dict], t: dict):
    """Unique sources as readable lines: 📄 GDPR · Article 5 · page 6"""
    seen, lines = set(), []
    for s in sources:
        art = s.get("article", "")
        key = (s["source"], art, s["page"])
        if key in seen:
            continue
        seen.add(key)
        parts = [law_label(s["source"])]
        if art and art != "preamble":
            parts.append(art if art.startswith("Annex") else f"{t['article']} {art}")
        parts.append(f"{t['page']} {s['page']}")
        lines.append("📄 " + " · ".join(parts))
    if lines:
        with st.expander(f"{t['sources']} ({len(lines)})"):
            st.markdown("  \n".join(lines))


def type_out(text: str):
    """Yield the answer a few words at a time, for a typing effect."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


def friendly_error(e: Exception, t: dict) -> str:
    msg = str(e).lower()
    return t["busy"] if ("429" in msg or "rate limit" in msg or "quota" in msg) else t["error"]


# ---------- sidebar ----------
with st.sidebar:
    choice = st.radio("🌐 Language / Lingua", ["English", "Italiano"],
                      index=0 if st.session_state.lang == "en" else 1, horizontal=True)
    st.session_state.lang = "en" if choice == "English" else "it"
    t = TEXT[st.session_state.lang]

    remaining = MAX_QUESTIONS - st.session_state.asked
    st.progress(max(remaining, 0) / MAX_QUESTIONS, text=t["left"].format(n=max(remaining, 0), max=MAX_QUESTIONS))
    if st.button(t["new_chat"], use_container_width=True, disabled=not st.session_state.history):
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.markdown(t["how"])
    st.markdown(f"🔗 [{t['code']}]({GITHUB_URL})")
    st.caption(t["disclaimer"])

# ---------- header ----------
st.title("📚 DocuMind")
st.markdown(t["subtitle"])

# ---------- welcome screen with example cards (only before the first question) ----------
clicked = None
if not st.session_state.history:
    st.info(t["welcome"], icon="👋")
    st.markdown(f"**{t['try']}**")
    cols = st.columns(2)
    for i, (icon, title, question_text) in enumerate(t["examples"]):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"{icon} **{title}**")
                st.caption(question_text)
                if st.button("Ask" if st.session_state.lang == "en" else "Chiedi",
                             key=f"ex{i}", use_container_width=True, disabled=remaining <= 0):
                    clicked = question_text

# ---------- conversation so far ----------
for role, text, sources in st.session_state.history:
    with st.chat_message(role, avatar=AVATARS[role]):
        st.markdown(text)
        show_sources(sources, t)

# ---------- new question ----------
typed = st.chat_input(t["placeholder"], disabled=remaining <= 0)
question = typed or clicked

if remaining <= 0:
    st.success(t["limit"].format(max=MAX_QUESTIONS))
elif question:
    st.session_state.asked += 1
    st.session_state.history.append(("user", question, []))
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner(t["thinking"]):
            try:
                text, sources = load_pipeline().answer(question)
            except Exception as e:
                text, sources = friendly_error(e, t), []
        st.write_stream(type_out(text))
        show_sources(sources, t)
    st.session_state.history.append(("assistant", text, sources))
    st.rerun()  # redraw: hides the welcome cards and updates the counter
