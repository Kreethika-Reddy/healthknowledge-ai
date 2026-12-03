import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.rag.pipeline import CITATION, STOPWORDS, RAGPipeline

p = RAGPipeline()
questions = sys.argv[1:] or ["What is anemia", "What foods help with constipation",
                             "What are the signs of a stroke"]
for q in questions:
    r = p.answer(q)
    print("\n=== " + q)
    if not r["sources"]:
        print("  (no sourced answer)", r["flag"])
        continue
    hits = p.retriever.search(q, k=config.TOP_K, min_score=config.MIN_SCORE,
                              max_per_topic=config.MAX_PER_TOPIC,
                              n_candidates=config.N_CANDIDATES)
    page_text = {}
    for h in hits:
        page_text[h.url] = page_text.get(h.url, "") + " " + h.text
    url_of = {s["n"]: s["url"] for s in r["sources"]}
    for sent in re.split(r"(?<=[.!?\]])\s+", r["answer"]):
        nums = [int(n) for n in CITATION.findall(sent)]
        words = [w for w in re.findall(r"[a-z]+", CITATION.sub("", sent).lower())
                 if len(w) >= 4 and w not in STOPWORDS]
        if not nums or not words:
            continue
        passage = set(re.findall(r"[a-z]+", " ".join(page_text.get(url_of.get(n, ""), "") for n in nums).lower()))
        found = sum(any(pw.startswith(w[:5]) for pw in passage) for w in words)
        ratio = found / len(words)
        print(f"  {'CHECK' if ratio < 0.7 else 'ok   '} {ratio:.2f}  {sent[:90]}")