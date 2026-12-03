import json
import statistics
from collections import Counter

path = "data/processed/chunks.jsonl"
rows = [json.loads(line) for line in open(path, encoding="utf-8")]

print("records:", len(rows))
print("fields:", list(rows[0].keys()))

first = {k: (v[:300] + "..." if isinstance(v, str) and len(v) > 300 else v)
         for k, v in rows[0].items()}
print("\nfirst record:")
print(json.dumps(first, indent=2, ensure_ascii=False))

text_key = next((k for k in ("text", "chunk", "content") if k in rows[0]), None)
if text_key:
    words = [len(r[text_key].split()) for r in rows]
    print(f"\nwords per chunk: min={min(words)} median={statistics.median(words):.0f} "
          f"max={max(words)}")

title_key = next((k for k in ("title", "topic") if k in rows[0]), None)
if title_key:
    per_topic = Counter(r[title_key] for r in rows)
    print("topics:", len(per_topic))
    print("most chunks per topic:", per_topic.most_common(3))