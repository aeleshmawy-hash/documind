import time
t = time.time()
from rag import retrieve, answer
print(f"Loading models and index: {time.time() - t:.1f}s")

t = time.time()
chunks = retrieve("Quali pratiche di IA sono vietate?")
print(f"Retrieval: {time.time() - t:.1f}s, found {len(chunks)} chunks")
for text, meta in chunks:
    print("  ", meta, text[:80])

t = time.time()
text, _ = answer("Quali pratiche di IA sono vietate?")
print(f"Retrieval + Gemini: {time.time() - t:.1f}s")
print(text)