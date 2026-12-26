"""
This is to find the chunks most relevant to a question (retrieval),
then ask the LLM to answer using only those chunks (generation).

"""

import os
import re
from functools import lru_cache

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from ingest import COLLECTION, EMBED_MODEL, INDEX_DIR

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL")
TOP_K = 5
RETRIEVAL = "hybrid+article"
# "dense"          = vector search only
# "hybrid"         = vector + keyword (BM25) search, merged
# "hybrid+article" = hybrid, plus: if the question names "Article N", that article goes first
CANDIDATES = 20        # how many results each search method proposes before merging
QUERY_REWRITE = True   # also search with an English rewrite of the question (helps Italian questions)
RETRIEVAL_LABEL = RETRIEVAL + ("+rewrite" if QUERY_REWRITE and RETRIEVAL != "dense" else "")

embedder = SentenceTransformer(EMBED_MODEL)
collection = chromadb.PersistentClient(path=str(INDEX_DIR)).get_collection(COLLECTION)

# keyword search (BM25) needs all chunks in memory; built once at start-up
_all = collection.get(include=["documents", "metadatas"])
BY_ID = {i: (doc, meta) for i, doc, meta in zip(_all["ids"], _all["documents"], _all["metadatas"])}
ALL_IDS = _all["ids"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


bm25 = BM25Okapi([tokenize(BY_ID[i][0]) for i in ALL_IDS])
llm = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or None,  # None = OpenAI's own address
    timeout=60,                                   # give up after 60 s instead of hanging
)


# ---------- the only place that talks to the LLM ----------
def generate(prompt: str) -> str:
    r = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.choices[0].message.content


# ---------- step 5: retrieval ----------
def dense_search(question: str, n: int) -> list[str]:
    """Vector search: chunks with the most similar meaning. Returns chunk ids, best first."""
    q = embedder.encode(["query: " + question], normalize_embeddings=True).tolist()
    return collection.query(query_embeddings=q, n_results=n)["ids"][0]


def keyword_search(question: str, n: int) -> list[str]:
    """BM25 keyword search: chunks sharing the most (rare) words. Returns chunk ids, best first."""
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [ALL_IDS[i] for i in best]


ARTICLE_IN_QUESTION = re.compile(r"\bart(?:icle|icolo|\.)?\s*(\d+)", re.IGNORECASE)

# In EU regulations the articles start after "HAVE ADOPTED THIS REGULATION";
# everything before is recitals. Find that page in each file (0 if not found).
ARTICLES_START = {}
for _i in ALL_IDS:
    _doc, _meta = BY_ID[_i]
    if re.search(r"ADOPTED\s+THIS\s+REGULATION", _doc, re.IGNORECASE):
        src = _meta["source"]
        ARTICLES_START[src] = min(ARTICLES_START.get(src, 10**6), _meta["page"])


def article_search(question: str, max_hits: int = 2) -> list[str]:
    """If the question names an article ("Article 5", "articolo 5", "Art. 5"),
    return the chunks where that article's heading appears, from the law the question names."""
    m = ARTICLE_IN_QUESTION.search(question)
    if not m:
        return []
    q = question.lower()
    law = "gdpr" if "gdpr" in q else "ai act" if ("ai act" in q or "ia" in q.split()) else None

    # with "article" chunking every chunk knows its article: use that label directly
    labelled = [
        i for i in ALL_IDS
        if BY_ID[i][1].get("article") == m.group(1)
        and (law is None or law in BY_ID[i][1]["source"].lower())
    ]
    if labelled:
        labelled.sort(key=lambda i: (BY_ID[i][1]["source"], BY_ID[i][1]["page"],
                                     int(re.search(r"-c(\d+)$", i).group(1))))
        if law is None:  # article number without a law: the start of that article in each law
            firsts, sources = [], set()
            for i in labelled:
                if BY_ID[i][1]["source"] not in sources:
                    sources.add(BY_ID[i][1]["source"])
                    firsts.append(i)
            return firsts[:max_hits]
        return labelled[:max_hits]

    # with "page" chunking: look for the article heading in the text
    # a heading looks like "Article 5 Principles relating..." (number followed by a capitalised title),
    # not a reference like "referred to in Article 5(1)"
    heading = re.compile(
        rf"(?<!\bin\s)(?<!\bof\s)(?<!\bto\s)(?<!\band\s)(?<!\bunder\s)(?<!\bwith\s)\bArticle\s+{m.group(1)}\s+[A-Z]"
    )
    best = {}  # (file, page) -> (position of the heading in the chunk, chunk id)
    for i in ALL_IDS:
        doc, meta = BY_ID[i]
        src, page = meta["source"], meta["page"]
        if law is not None and law not in src.lower():
            continue
        if page < ARTICLES_START.get(src, 0):      # skip the recitals
            continue
        match = heading.search(doc)
        if match:
            # overlapping chunks of the same page may both contain the heading:
            # keep the one where it appears earliest, so the article's text follows it
            if (src, page) not in best or match.start() < best[(src, page)][0]:
                best[(src, page)] = (match.start(), i)
    hits = [chunk_id for _, chunk_id in sorted(best.values(), key=lambda v: (BY_ID[v[1]][1]["source"], BY_ID[v[1]][1]["page"]))]
    return hits[:max_hits]


REWRITE_PROMPT = """Rewrite the question below as a short English search query for the EU AI Act and the GDPR.
Use the legal terms these regulations use (for example "controller", "personal data breach", "deployer").
Keep any article number and the name of the law. Output only the query, nothing else.

Question: {question}"""


@lru_cache(maxsize=512)
def search_queries(question: str) -> tuple[str, ...]:
    """The question itself, plus an English search query written by the LLM.
    Keyword search only matches exact words, so an Italian question cannot match the English text
    without this step. If the rewrite fails, search with the original question only."""
    if not QUERY_REWRITE:
        return (question,)
    try:
        lines = [l.strip().strip('"') for l in generate(REWRITE_PROMPT.format(question=question)).splitlines()]
        english = next((l for l in lines if l), "")
    except Exception:
        return (question,)
    if not english or english.lower() == question.lower():
        return (question,)
    return (question, english)


def retrieve(question: str, k: int = TOP_K) -> list[tuple[str, dict]]:
    if RETRIEVAL == "dense":
        ids = dense_search(question, k)
    else:
        queries = search_queries(question)
        # Reciprocal Rank Fusion: a chunk ranked high by any search (and any query version) scores high
        scores = {}
        for q in queries:
            for ranking in (dense_search(q, CANDIDATES), keyword_search(q, CANDIDATES)):
                for rank, chunk_id in enumerate(ranking, start=1):
                    scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)
        ids = sorted(scores, key=scores.get, reverse=True)
        if RETRIEVAL == "hybrid+article":
            first = []
            for q in queries:
                first += [i for i in article_search(q) if i not in first]
            ids = first + [i for i in ids if i not in first]
        ids = ids[:k]
    return [BY_ID[i] for i in ids]


# ---------- step 6: generation ----------
PROMPT = """You are an assistant that answers questions about EU regulations.
Answer ONLY using the context below.
After each fact, cite its source using the label shown above the text, for example [AI Act p.26].
If the answer is not in the context, say you don't know.
Answer in the same language as the question.

Context:
{context}

Question: {question}"""


def answer(question: str) -> tuple[str, list[dict]]:
    chunks = retrieve(question)
    context = "\n\n".join(f"[{m['source']} p.{m['page']}]\n{t}" for t, m in chunks)
    text = generate(PROMPT.format(context=context, question=question))
    return text, [m for _, m in chunks]


if __name__ == "__main__":
    print("Ask a question (empty line to quit).")
    while True:
        q = input("\n> ").strip()
        if not q:
            break
        text, sources = answer(q)
        print("\n" + text)
        print("\nRetrieved:", ", ".join(f"{s['source']} p.{s['page']}" for s in sources))
