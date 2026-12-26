# DocuMind – Bilingual RAG Assistant for EU AI & Data Regulations

**Live demo:** https://documind-eu-ai.streamlit.app/

DocuMind answers questions about the **EU AI Act** and the **GDPR** in **English or Italian**, using only the text of the regulations, and cites the page of every fact. It says "I don't know" instead of guessing when the documents don't contain the answer.

The project goes beyond a basic RAG demo. It includes an **evaluation pipeline** that measures retrieval and answer quality, and the system was improved step by step based on those measurements: **from 57% to 93% retrieval accuracy and from 50% to 93% correct answers.**

**Asking in Italian about an English regulation, with page citations:**

![Quali pratiche di IA sono vietate?](docs/Demo_1.png)
![Sources](docs/Demo_2.png)

**The system says "I don't know" when the answer isn't in the documents:**

![Unanswerable question](docs/Demo_3.png)
---

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (ingest.py, run once)"]
        A[PDFs: AI Act, GDPR] --> B[Clean text<br/>remove headers & markers]
        B --> C[Split by article<br/>label each chunk]
        C --> D[Embed chunks<br/>multilingual-e5-base]
        D --> E[(Chroma<br/>vector index)]
    end
    subgraph Answering["Answering (rag.py, per question)"]
        Q[Question<br/>IT or EN] --> R1[Vector search]
        Q --> R2[Keyword search<br/>BM25]
        Q --> R3[Article lookup<br/>'Article 5 GDPR']
        R1 & R2 --> F[Rank fusion]
        F --> G[Top 5 chunks]
        R3 --> G
        G --> P[Prompt: rules + chunks + question]
        P --> L[LLM]
        L --> ANS[Answer with page citations]
    end
    E -.-> R1
    E -.-> R2
```

1. **Ingestion.** The PDFs are cleaned (page headers and EUR-Lex amendment markers are removed) and split at **article boundaries**. Every chunk starts with a label such as *"GDPR Article 5 – Principles relating to processing of personal data"*, so it never mixes two articles and always says where it comes from. Chunks are embedded with a multilingual model and stored in Chroma.
2. **Hybrid retrieval.** Each question is answered with three search methods combined:
   - **Vector search** finds chunks with a similar *meaning*, even across languages (an Italian question finds English text).
   - **Keyword search (BM25)** finds chunks with the same *words*: exact terms, names and numbers.
   - **Article lookup:** if the question names an article ("Article 6 GDPR", "articolo 5 dell'AI Act"), the start of that article is placed first.

   Vector and keyword results are merged with **Reciprocal Rank Fusion**.
3. **Generation.** The 5 best chunks go into a prompt that tells the LLM to answer only from the context, cite pages, answer in the question's language, and say it doesn't know when the answer isn't there.

## Tech stack

| Part | Tool |
|---|---|
| PDF parsing | PyMuPDF |
| Embeddings | `intfloat/multilingual-e5-base` (sentence-transformers, runs locally) |
| Vector database | Chroma |
| Keyword search | BM25 (`rank_bm25`) |
| LLM | Any OpenAI-compatible API (tested with `openai/gpt-oss-20b` on Groq) |
| Interface | Streamlit |
| Evaluation | Custom scripts: retrieval metrics + LLM-as-a-judge |

The LLM provider is configured in `.env` only (base URL, model and key), so switching between OpenAI, Groq or another compatible provider needs no code changes.

## Project structure

```
documind/
├── data/
│   ├── raw/                  # the PDFs (not in the repo, see "Setup")
│   └── eval/
│       └── golden_set.jsonl  # test questions with reference answers and pages
├── src/
│   ├── ingest.py             # PDFs → cleaned article chunks → vectors → index/
│   ├── rag.py                # retrieval (vector + BM25 + article lookup) and generation
│   ├── app.py                # Streamlit web interface
│   └── evaluate.py           # runs the test set, computes scores, updates this README
├── eval_results/             # per-run details and summary.csv
├── requirements.txt
└── .env.example
```

The interface (`app.py`) and the evaluation (`evaluate.py`) both call the same `answer()` function in `rag.py`, so any improvement to the pipeline is measured exactly as users experience it.

## Setup

**1. Install**
```bash
git clone https://github.com/aeleshmawy-hash/documind.git
cd documind
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Download the documents** from EUR-Lex (consolidated versions, PDF, English) into `data/raw/`:
- AI Act, Regulation (EU) 2024/1689: https://eur-lex.europa.eu/eli/reg/2024/1689/oj
- GDPR, Regulation (EU) 2016/679: https://eur-lex.europa.eu/eli/reg/2016/679/oj

**3. Configure the LLM.** Copy `.env.example` to `.env` and fill it in:
```
LLM_API_KEY=your-key
LLM_BASE_URL=https://api.groq.com/openai/v1   # leave empty for OpenAI
LLM_MODEL=openai/gpt-oss-20b
```

**4. Build the index and run**
```bash
python src/ingest.py            # once, no API calls (embeddings run locally)
streamlit run src/app.py        # web interface
python src/rag.py               # or ask questions in the terminal
python src/evaluate.py          # run the evaluation
```

## Evaluation

The test set (`data/eval/golden_set.jsonl`) contains questions on both regulations, **in English and Italian**, each with a reference answer and the pages where the answer is found.

| Metric | What it measures |
|---|---|
| **hit@5** | Share of questions where a correct page is among the 5 retrieved chunks (retrieval) |
| **MRR** | How high the first correct chunk is ranked (1 = always first) |
| **Correct** | Does the answer contain the main points of the reference? Judged by an LLM: 0 / 0.5 / 1 |
| **Grounded** | Is every claim supported by the retrieved text, meaning nothing invented? Judged by an LLM |

Splitting retrieval and answer metrics shows **where** a problem is: a wrong answer with a good hit@5 points to the prompt or the model; a low hit@5 points to the search.

## Results: how the system was improved


<!-- RESULTS_START -->
| Date | Retrieval | Chunking | Chunk size (words) | Overlap | Top-k | Model | Questions | hit@k | MRR | Correct | Grounded |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-25 18:57 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.57 | 0.42 | 0.50 | 0.86 |
| 2026-12-25 21:48 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.57 | 0.46 | 0.54 | 0.92 |
| 2026-12-26 16:03 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.64 | 0.49 | 0.57 | 0.86 |
| 2026-12-26 17:28 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.93 | 0.85 | 0.36 | 0.86 |
| 2026-12-26 18:15 | hybrid+article | article | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.93 | 0.93 | 0.93 | 1.00 |
<!-- RESULTS_END -->


**What the evaluation revealed, step by step:**

1. **Check the test data before changing the system.** Many of the first "retrieval failures" were mistakes in the test set: page numbers taken from a different version of the GDPR (the official journal version with 173 recitals, about 30 pages longer). Fixing the labels raised hit@5 from 0.57 to 0.93 without changing any code.
2. **Good retrieval did not mean good answers.** After the fix, retrieval was strong, but only about a third of the answers were judged correct. Reading the judge's reasons showed why: chunks were cut by *page*, so an article crossing a page break was split, and the model often received only its beginning. For GDPR Article 5 it saw one of the six principles and correctly answered "I don't know".
3. **Structure-aware chunking fixed it.** Splitting at article boundaries, and labelling every chunk with its law, article number and title, gives the model complete articles. Combined with hybrid search and the article lookup, the correct article is now ranked **first** whenever it is found (MRR = hit@5 = 0.93).
4. **The judge needed calibrating too.** The first judge marked answers wrong for including correct details beyond the reference. Graded scoring (0 / 0.5 / 1) made "correct" reflect real answer quality.

The final system answers **93% of questions correctly** and invents nothing (grounded = 1.00).

### Full run log

Generated automatically by `evaluate.py` after every run:


<!-- RESULTS_START -->
| Date | Retrieval | Chunking | Chunk size (words) | Overlap | Top-k | Model | Questions | hit@k | MRR | Correct | Grounded |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-25 18:57 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.57 | 0.42 | 0.50 | 0.86 |
| 2026-12-25 21:48 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.57 | 0.46 | 0.54 | 0.92 |
| 2026-12-26 16:03 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.64 | 0.49 | 0.57 | 0.86 |
| 2026-12-26 17:28 | dense | page | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.93 | 0.85 | 0.36 | 0.86 |
| 2026-12-26 18:15 | hybrid+article | article | 350 | 60 | 5 | openai/gpt-oss-20b | 14 | 0.93 | 0.93 | 0.93 | 1.00 |
<!-- RESULTS_END -->

## Limitations and next steps

- **Small test set** (about 15 questions): a difference of one question changes scores by about 0.07. A larger test set would give more reliable comparisons.
- **LLM-as-a-judge** can be inconsistent; spot-checking the judgments by hand is still needed.
- **Reranker:** a cross-encoder that re-scores the top 20 chunks would likely help questions that don't name an article.
- **Deployment:** host the Streamlit app (e.g. Streamlit Community Cloud) for a public demo.
- **Tests and Docker** for reproducibility.

## Disclaimer

DocuMind is a portfolio project, not legal advice. Always check the official texts on EUR-Lex.
