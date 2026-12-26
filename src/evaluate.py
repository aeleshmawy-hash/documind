"""
This is to measure how good the RAG system is, using your test set.

Two kinds of measures:
  Retrieval  - hit@5: is a correct page among the 5 retrieved chunks?
               MRR: how high is the first correct page ranked? (1 = first, 0.5 = second, ...)
  Answer     - correct: does the answer agree with your reference answer?
               grounded: is everything in the answer supported by the retrieved text?
               (both judged by Gorq, "LLM-as-a-judge")
"""

import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

from ingest import CHUNK_WORDS, CHUNKING, OVERLAP_WORDS, ROOT
from rag import LLM_MODEL, TOP_K, answer, generate, retrieve
from rag import RETRIEVAL_LABEL as RETRIEVAL  # e.g. "hybrid+article+rewrite"

GOLDEN = ROOT / "data" / "eval" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "eval_results"
PAUSE_SECONDS = 5    # pause between API calls, to stay inside free-tier rate limits
RETRY_WAIT = 60      # seconds to wait after a "too many requests" error
MAX_RETRIES = 5
PROGRESS = RESULTS_DIR / "progress.jsonl"  # finished questions of an unfinished run


def with_retry(fn, *args):
    """Call fn(*args); if Gemini says 'too many requests', wait and try again."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args)
        except Exception as e:
            msg = str(e)
            limit_error = any(s in msg for s in
                              ["429", "Too Many", "rate limit", "Rate limit", "RESOURCE_EXHAUSTED", "quota", "503", "UNAVAILABLE"])
            if not limit_error or attempt == MAX_RETRIES:
                raise
            print(f"   Rate limit reached, waiting {RETRY_WAIT}s (attempt {attempt}/{MAX_RETRIES})...")
            time.sleep(RETRY_WAIT)

JUDGE_PROMPT = """You are grading an AI assistant's answer.

Question: {question}
Reference answer: {reference}
Retrieved context: {context}
Assistant's answer: {answer}

Reply with JSON only, in this exact form:
{{"correct": 0 or 0.5 or 1, "grounded": 0 or 1, "reason": "one short sentence"}}

correct:
  1   = the answer contains the main points of the reference answer (wording may differ)
  0.5 = the answer is partly right: it has some of the main points but misses others
  0   = the answer is wrong, contradicts the reference, or says it does not know when the reference has an answer
  Extra details that are not in the reference are NOT a mistake, as long as they do not contradict it.
  If the reference says the documents do not cover the question, correct = 1 only when the assistant says it does not know.
grounded = 1 if every claim in the assistant's answer is supported by the retrieved context.
  An answer that only says it does not know makes no claims, so grounded = 1."""


def load_golden() -> list[dict]:
    with open(GOLDEN, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieval_scores(item: dict, retrieved: list[dict]) -> tuple[int, float]:
    """hit@k and reciprocal rank for one question."""
    if item.get("unanswerable"):
        return None, None  # no correct page exists
    wanted = {(item["source"], p) for p in item["pages"]}
    for rank, m in enumerate(retrieved, start=1):
        if (m["source"], m["page"]) in wanted:
            return 1, 1 / rank
    return 0, 0.0


def judge(item: dict, context: str, generated: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=item["question"],
        reference=item["answer"],
        context=context,
        answer=generated,
    )
    text = generate(prompt)
    match = re.search(r"\{.*\}", text, re.DOTALL)  # take the JSON even if wrapped in text
    try:
        return json.loads(match.group(0))
    except Exception:
        return {"correct": None, "grounded": None, "reason": f"could not parse: {text[:100]}"}


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def load_progress(config: str) -> dict:
    """Questions already finished in an interrupted run with the same settings."""
    done = {}
    if PROGRESS.exists():
        with open(PROGRESS, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.pop("config") == config:
                    done[row["question"]] = row
    return done


def main():
    items = load_golden()
    config = f"{RETRIEVAL}_{CHUNKING}_chunk{CHUNK_WORDS}_overlap{OVERLAP_WORDS}_top{TOP_K}"
    RESULTS_DIR.mkdir(exist_ok=True)

    done = load_progress(config)
    if done:
        print(f"Resuming: {len(done)} questions already done, skipping them.")

    rows = []
    for n, item in enumerate(items, start=1):
        if item["question"] in done:
            rows.append(done[item["question"]])
            continue
        print(f"[{n}/{len(items)}] {item['question']}")
        chunks = retrieve(item["question"])
        retrieved = [m for _, m in chunks]
        context = "\n\n".join(f"[{m['source']} p.{m['page']}] {t}" for t, m in chunks)

        hit, rr = retrieval_scores(item, retrieved)
        generated, _ = with_retry(answer, item["question"])
        time.sleep(PAUSE_SECONDS)
        verdict = with_retry(judge, item, context, generated)
        time.sleep(PAUSE_SECONDS)

        row = {
            "question": item["question"],
            "hit": hit,
            "rr": rr,
            "correct": verdict.get("correct"),
            "grounded": verdict.get("grounded"),
            "reason": verdict.get("reason", ""),
            "retrieved": "; ".join(f"{m['source']} p.{m['page']}" for m in retrieved),
            "answer": generated,
        }
        rows.append(row)
        with open(PROGRESS, "a", encoding="utf-8") as f:  # save progress after every question
            f.write(json.dumps({**row, "config": config}, ensure_ascii=False) + "\n")

    summary = {
        f"hit@{TOP_K}": mean(r["hit"] for r in rows),
        "MRR": mean(r["rr"] for r in rows),
        "correct": mean(r["correct"] for r in rows),
        "grounded": mean(r["grounded"] for r in rows),
    }
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M}_{config}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nConfig: {config}")
    for k, v in summary.items():
        print(f"{k:>10}: {v:.2f}")
    print(f"Details saved to {out}")

    save_summary(summary, n_questions=len(rows))
    update_readme()
    PROGRESS.unlink(missing_ok=True)  # run finished: the next run starts fresh


# ---------- keep a log of every run and show it in the README ----------
SUMMARY_FILE = RESULTS_DIR / "summary.csv"
README = ROOT / "README.md"
START = "<!-- RESULTS_START -->"
END = "<!-- RESULTS_END -->"
FIELDS = ["date", "retrieval", "chunking", "chunk_words", "overlap", "top_k", "model", "questions",
          "hit@k", "MRR", "correct", "grounded"]


def upgrade_summary_file():
    """Older summary.csv files lack newer columns: add them with the values those runs used."""
    if not SUMMARY_FILE.exists():
        return
    with open(SUMMARY_FILE, encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    defaults = {"retrieval": "dense", "chunking": "page"}
    if not runs or all(k in runs[0] for k in FIELDS):
        return
    with open(SUMMARY_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in runs:
            writer.writerow({**defaults, **r})


def save_summary(summary: dict, n_questions: int):
    """Add one line per run to eval_results/summary.csv."""
    row = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "retrieval": RETRIEVAL,
        "chunking": CHUNKING,
        "chunk_words": CHUNK_WORDS,
        "overlap": OVERLAP_WORDS,
        "top_k": TOP_K,
        "model": LLM_MODEL,
        "questions": n_questions,
        "hit@k": f"{summary[f'hit@{TOP_K}']:.2f}",
        "MRR": f"{summary['MRR']:.2f}",
        "correct": f"{summary['correct']:.2f}",
        "grounded": f"{summary['grounded']:.2f}",
    }
    upgrade_summary_file()
    is_new = not SUMMARY_FILE.exists()
    with open(SUMMARY_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    print(f"Run added to {SUMMARY_FILE}")


def update_readme():
    """Rewrite the results table in README.md from summary.csv."""
    with open(SUMMARY_FILE, encoding="utf-8") as f:
        runs = list(csv.DictReader(f))

    header = ("| Date | Retrieval | Chunking | Chunk size (words) | Overlap | Top-k | Model | Questions "
              "| hit@k | MRR | Correct | Grounded |")
    lines = [header, "|" + "---|" * len(FIELDS)]
    for r in runs:
        lines.append("| " + " | ".join(r[k] for k in FIELDS) + " |")
    table = "\n".join(lines)
    block = f"{START}\n{table}\n{END}"

    text = README.read_text(encoding="utf-8") if README.exists() else "# DocuMind\n"
    if START in text and END in text:
        before = text.split(START)[0]
        after = text.split(END, 1)[1]
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n## Evaluation results\n\n" + block + "\n"
    README.write_text(text, encoding="utf-8")
    print(f"Results table updated in {README}")


if __name__ == "__main__":
    main()
