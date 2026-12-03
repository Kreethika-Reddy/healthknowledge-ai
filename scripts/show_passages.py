import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.vectorstore.retriever import Retriever

r = Retriever()
q = " ".join(sys.argv[1:]) or "What foods help with constipation"
for i, h in enumerate(r.search(q, k=config.TOP_K, min_score=config.MIN_SCORE,
                               max_per_topic=config.MAX_PER_TOPIC,
                               n_candidates=config.N_CANDIDATES), start=1):
    print(f"\n[{i}] {h.title} ({h.score:.3f})\n{h.text}")