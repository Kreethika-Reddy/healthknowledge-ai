import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.pipeline import RAGPipeline

RUNS = 3
QUESTIONS = [
    "What are the symptoms of the flu", "What is anemia",
    "What are the complications of diabetes", "How is asthma treated",
    "What are the signs of a stroke", "What causes high blood pressure",
    "tell me about migraines", "What foods help with constipation",
]

p = RAGPipeline()
print("model:", p.model)
for q in QUESTIONS:
    rows = []
    for _ in range(RUNS):
        r = p.answer(q)
        rows.append((len(r["answer"].split()),
                     len(set(re.findall(r"\[(\d+)\]", r["answer"]))),
                     bool(r["flag"] or r["insufficient"]),
                     r["timings"].get("generation_s", 0)))
    words = [x[0] for x in rows]
    print(f"{q[:38]:38} words={words} cites={[x[1] for x in rows]} "
          f"refused={sum(x[2] for x in rows)}/{RUNS} avg_gen={sum(x[3] for x in rows)/RUNS:.0f}s")