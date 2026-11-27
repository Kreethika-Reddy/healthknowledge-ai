"""Phase 5: command-line semantic search.  Usage: python scripts/search.py "your question" [--full]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `src` is importable

from src.vectorstore.retriever import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--min-score", type=float, default=0.0)
ap.add_argument("--max-per-topic", type=int, default=2)
ap.add_argument("--full", action="store_true", help="print the full chunk text")
args = ap.parse_args()

hits = Retriever().search(args.query, k=args.k, min_score=args.min_score,
                          max_per_topic=args.max_per_topic)
print(f"\nQUERY: {args.query}")
if not hits:
    print("  (no results above the score threshold)")
for i, h in enumerate(hits, 1):
    print(f"\n{i}. [{h.score:.3f}] {h.title}  (chunk {h.chunk_index + 1}/{h.num_chunks})")
    print(f"   {h.url}")
    body = h.text if args.full else h.text[:200].replace("\n", " ") + "..."
    print(f"   {body}")