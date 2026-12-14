"""
Steps 3-4: read the PDFs, clean the text, split it into chunks,
turn each chunk into a vector and save everything in a Chroma index.

Run once (and again whenever you add or change PDFs):
    python src/ingest.py
"""

import re
from pathlib import Path

import chromadb
import pymupdf

from sentence_transformers import SentenceTransformer

# ---------- settings (rag.py imports these too) ----------
ROOT = Path(__file__).resolve().parent.parent      # project folder
RAW_DIR = ROOT / "data" / "raw"                     # your PDFs
INDEX_DIR = ROOT / "index"                          # where Chroma saves the index
COLLECTION = "docs"
EMBED_MODEL = "intfloat/multilingual-e5-base"

CHUNK_WORDS = 350      # about 500 tokens
OVERLAP_WORDS = 60     # words repeated between neighbouring chunks
MIN_CHARS = 50         # skip pages with almost no text (e.g. scans)


# ---------- step 3a: read the PDFs page by page ----------
def load_pages(folder: Path) -> list[dict]:
    pages = []
    for path in sorted(folder.glob("*.pdf")):
        doc = pymupdf.open(path)
        for i, page in enumerate(doc):
            pages.append({"text": page.get_text(), "source": path.name, "page": i + 1})
        print(f"Read {path.name}: {len(doc)} pages")
    return pages


# ---------- step 3b: clean the text ----------
def clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)   # join words split by a hyphen at line end
    text = re.sub(r"\s*\n\s*", " ", text)    # line breaks -> spaces
    text = re.sub(r"\s{2,}", " ", text)      # collapse repeated spaces
    return text.strip()


# ---------- step 3c: split into overlapping chunks ----------
def chunk(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def main():
    pages = load_pages(RAW_DIR)
    if not pages:
        raise SystemExit(f"No PDFs found in {RAW_DIR}")

    texts, metas, ids = [], [], []
    skipped = 0
    for p in pages:
        text = clean(p["text"])
        if len(text) < MIN_CHARS:
            skipped += 1
            continue
        for j, c in enumerate(chunk(text)):
            texts.append(c)
            metas.append({"source": p["source"], "page": p["page"]})
            ids.append(f'{p["source"]}-p{p["page"]}-c{j}')
    print(f"{len(texts)} chunks created ({skipped} empty pages skipped)")

    # ---------- step 4a: embeddings ----------
    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode(
        ["passage: " + t for t in texts],   # e5 models expect this prefix
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).tolist()

    # ---------- step 4b: save in Chroma (rebuilt from scratch each run) ----------
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass  # first run: nothing to delete
    col = client.create_collection(COLLECTION)

    batch = 500
    for i in range(0, len(texts), batch):
        col.add(
            ids=ids[i:i + batch],
            documents=texts[i:i + batch],
            metadatas=metas[i:i + batch],
            embeddings=vectors[i:i + batch],
        )
    print(f"Saved {col.count()} chunks to {INDEX_DIR}")


if __name__ == "__main__":
    main()
