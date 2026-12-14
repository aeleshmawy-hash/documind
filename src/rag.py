"""
Steps 5-6: find the chunks most relevant to a question (retrieval),
then ask Gemini to answer using only those chunks (generation).

Run after ingest.py:
    python src/rag.py
"""

import os

import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

from ingest import COLLECTION, EMBED_MODEL, INDEX_DIR

load_dotenv()                      # reads GEMINI_API_KEY and LLM_MODEL from .env
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
TOP_K = 5

embedder = SentenceTransformer(EMBED_MODEL)
collection = chromadb.PersistentClient(path=str(INDEX_DIR)).get_collection(COLLECTION)
llm = genai.Client()


# ---------- step 5: retrieval ----------
def retrieve(question: str, k: int = TOP_K) -> list[tuple[str, dict]]:
    q = embedder.encode(["query: " + question], normalize_embeddings=True).tolist()
    r = collection.query(query_embeddings=q, n_results=k)
    return list(zip(r["documents"][0], r["metadatas"][0]))


# ---------- step 6: generation ----------
PROMPT = """You are an assistant that answers questions about EU regulations.
Answer ONLY using the context below.
After each fact, cite its source as [file p.N].
If the answer is not in the context, say you don't know.
Answer in the same language as the question.

Context:
{context}

Question: {question}"""


def answer(question: str) -> tuple[str, list[dict]]:
    chunks = retrieve(question)
    context = "\n\n".join(f"[{m['source']} p.{m['page']}]\n{t}" for t, m in chunks)
    response = llm.interactions.create(
        model=LLM_MODEL,
        input=PROMPT.format(context=context, question=question),
    )
    return response.output_text, [m for _, m in chunks]


if __name__ == "__main__":
    print("Ask a question (empty line to quit).")
    while True:
        q = input("\n> ").strip()
        if not q:
            break
        text, sources = answer(q)
        print("\n" + text)
        print("\nRetrieved:", ", ".join(f"{s['source']} p.{s['page']}" for s in sources))
