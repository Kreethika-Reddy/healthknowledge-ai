import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config
from src.vectorstore.retriever import Retriever

r = Retriever()
for q in ["What causes high blood pressure", "How is asthma treated",
          "What are the signs of a stroke", "How can I prevent heart disease",
          "Is a cough a symptom of COVID-19", "What is anemia",
          "tell me about migraines", "What foods help with constipation"]:
    hits = r.search(q, k=4, min_score=0.0, max_per_topic=config.MAX_PER_TOPIC,
                    n_candidates=config.N_CANDIDATES)
    print("\n" + q)
    for h in hits:
        print(f"  {h.score:.3f}  {h.title}")