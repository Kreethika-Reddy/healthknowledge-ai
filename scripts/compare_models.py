import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.pipeline import RAGPipeline

MODELS = sys.argv[1:] or ["qwen2.5:1.5b", "qwen2.5:3b", "llama3.2:3b"]
QUESTIONS = [
    "What are the symptoms of the flu", "What is anemia",
    "What are the complications of diabetes", "How is asthma treated",
    "What are the signs of a stroke", "What causes high blood pressure",
    "How can I prevent heart disease", "tell me about migraines",
    "What foods help with constipation", "What is acetaminophen used for",
]

p = RAGPipeline()  # loads the embedding model once
for m in MODELS:
    p.model = m
    print(f"\n##### {m}")
    ok = 0
    for q in QUESTIONS:
        try:
            r = p.answer(q)
        except Exception as e:
            print(f"  ERROR {q}: {e}")
            continue
        words = len(r["answer"].split())
        cites = len(set(re.findall(r"\[(\d+)\]", r["answer"])))
        good = bool(cites) and not r["flag"] and not r["insufficient"]
        ok += good
        print(f"  {'OK ' if good else '-- '} {q[:38]:38} words={words:3} cites={cites} "
              f"flag={r['flag']} retried={r.get('retried', False)} "
              f"gen={r['timings'].get('generation_s', '-')}s")
    print(f"  cited answers: {ok}/{len(QUESTIONS)} (acetaminophen is expected to refuse)")