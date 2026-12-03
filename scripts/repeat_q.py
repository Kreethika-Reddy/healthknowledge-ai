import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.pipeline import RAGPipeline

q = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
p = RAGPipeline()
for i in range(n):
    r = p.answer(q)
    extra = {k: r[k] for k in ("retried", "recited", "dropped", "deduped", "urgent_added", "repaired_tokens", "dropped_numbers", "ungrounded_tokens") if r.get(k)}
    print(f"--- run {i + 1} ---\n{r['answer']}\n[{extra}]\n")