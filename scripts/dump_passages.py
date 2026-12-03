import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.vectorstore.retriever import Retriever

QUESTIONS = [
    "What causes high blood pressure", "What foods help with constipation",
    "tell me about migraines", "What is dwarfism", "What is radiation therapy",
    "What are the treatments for uterine cancer", "What is a CT scan used for",
    "How can I prevent heart disease",
]
r = Retriever()
with open("data/eval/passages.txt", "w", encoding="utf-8") as f:
    for q in QUESTIONS:
        f.write(f"##### {q}\n")
        hits = r.search(q, k=config.TOP_K, min_score=config.MIN_SCORE,
                        max_per_topic=config.MAX_PER_TOPIC, n_candidates=config.N_CANDIDATES)
        for i, h in enumerate(hits, start=1):
            f.write(f"[{i}] {h.title}\n{h.text}\n\n")
print("written to data/eval/passages.txt")