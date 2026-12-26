"""
This is to read the PDFs, clean the text, split it into chunks,
turn each chunk into a vector and save everything in a Chroma index.

Two ways to cut the text into chunks (CHUNKING below):
  "page"    - each page is cut into pieces of CHUNK_WORDS words (the first version)
  "article" - the text is first split at each article heading ("Article 5 ..."),
              then long articles are cut into pieces of CHUNK_WORDS words.
              Every chunk starts with a label such as
              "GDPR Article 5 - Principles relating to processing of personal data:"
              so a chunk never mixes two articles and always says where it comes from.
"""

import re
from pathlib import Path

import chromadb
import pymupdf
from sentence_transformers import SentenceTransformer

# ---------- settings (rag.py and evaluate.py import these too) ----------
ROOT = Path(__file__).resolve().parent.parent      # project folder
RAW_DIR = ROOT / "data" / "raw"                     # your PDFs
INDEX_DIR = ROOT / "index"                          # where Chroma saves the index
COLLECTION = "docs"
EMBED_MODEL = "intfloat/multilingual-e5-base"

CHUNKING = "article"   # "page" or "article"
CHUNK_WORDS = 350      # about 500 tokens
OVERLAP_WORDS = 60     # words repeated between neighbouring chunks

# lines to drop: the page header "02016R0679 — EN — 04.05.2016 — 000.002 — 6"
HEADER_LINE = re.compile(r"^0\d{4}[A-Z]\d{4}\s*[—–-]")
# EUR-Lex amendment markers such as "▼B", "▼M1", "►C1", "◄"
MARKERS = re.compile(r"[▼►]\s*[A-Z]\d*|◄")
ARTICLE_HEADING = re.compile(r"^Article\s+(\d+[a-z]?)$")
ANNEX_HEADING = re.compile(r"^ANNEX\s+([IVXLC]+)$")


def law_name(filename: str) -> str:
    """A short name for the label at the start of each chunk."""
    lower = filename.lower()
    if "gdpr" in lower:
        return "GDPR"
    if "ai act" in lower or "ai_act" in lower:
        return "AI Act"
    return Path(filename).stem


def clean(text: str) -> str:
    text = MARKERS.sub(" ", text)
    text = re.sub(r"-\n(\w)", r"\1", text)   # join words split by a hyphen at line end
    text = re.sub(r"\s+", " ", text)         # line breaks and repeated spaces -> one space
    return text.strip()


def split_words(words: list, size: int, overlap: int) -> list[list]:
    """Cut a list into overlapping pieces of `size` items."""
    if not words:
        return []
    step = size - overlap
    return [words[i:i + size] for i in range(0, max(len(words) - overlap, 1), step)]


# ---------- "page" chunking: the first version ----------
def page_chunks(path: Path) -> list[tuple[str, str, dict]]:
    out = []
    for pno, page in enumerate(pymupdf.open(path), start=1):
        lines = [l for l in page.get_text().splitlines() if not HEADER_LINE.match(l.strip())]
        words = clean("\n".join(lines)).split()
        for j, piece in enumerate(split_words(words, CHUNK_WORDS, OVERLAP_WORDS)):
            out.append((f"{path.name}-p{pno}-c{j}", " ".join(piece),
                        {"source": path.name, "page": pno, "article": ""}))
    return out


# ---------- "article" chunking ----------
def article_sections(path: Path) -> list[dict]:
    """Split a regulation into sections: the text before Article 1, each article, each annex.
    Every word remembers the page it is on, so each chunk knows its page."""
    sections = [{"article": "preamble", "title": "", "words": []}]
    seen = set()
    for pno, page in enumerate(pymupdf.open(path), start=1):
        lines = [l.strip() for l in page.get_text().splitlines()]
        lines = [l for l in lines if l and not HEADER_LINE.match(l)]
        i = 0
        while i < len(lines):
            line, nxt = lines[i], (lines[i + 1] if i + 1 < len(lines) else "")
            m = ARTICLE_HEADING.match(line) or ANNEX_HEADING.match(line)
            # a heading is "Article 5" alone on a line, followed by a capitalised title,
            # and each article starts only once (later "Article 5" lines are references)
            if m and nxt[:1].isupper() and line not in seen:
                seen.add(line)
                label = m.group(1) if line.startswith("Article") else f"Annex {m.group(1)}"
                sections.append({"article": label, "title": clean(nxt), "words": []})
                i += 2
                continue
            sections[-1]["words"] += [(w, pno) for w in clean(line).split()]
            i += 1
    return [s for s in sections if s["words"]]


def article_chunks(path: Path) -> list[tuple[str, str, dict]]:
    law = law_name(path.name)
    out = []
    for s in article_sections(path):
        if s["article"] == "preamble":
            label = f"{law} (introduction)"
        elif s["article"].startswith("Annex"):
            label = f"{law} {s['article']} - {s['title']}"
        else:
            label = f"{law} Article {s['article']} - {s['title']}"
        for j, piece in enumerate(split_words(s["words"], CHUNK_WORDS, OVERLAP_WORDS)):
            text = label + ": " + " ".join(w for w, _ in piece)
            meta = {"source": path.name, "page": piece[0][1], "article": s["article"]}
            out.append((f"{path.name}-a{s['article']}-c{j}", text, meta))
    return out


def build_chunks() -> list[tuple[str, str, dict]]:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {RAW_DIR}")
    chunks = []
    for path in pdfs:
        new = article_chunks(path) if CHUNKING == "article" else page_chunks(path)
        print(f"{path.name}: {len(new)} chunks")
        chunks += new
    return chunks


def main():
    chunks = build_chunks()
    ids = [c[0] for c in chunks]
    texts = [c[1] for c in chunks]
    metas = [c[2] for c in chunks]
    print(f"{len(chunks)} chunks in total ({CHUNKING} chunking)")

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
