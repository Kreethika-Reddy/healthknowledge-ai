import json
import random
import sys

chunks = {}
for line in open("data/processed/chunks.jsonl", encoding="utf-8"):
    r = json.loads(line)
    chunks[r["chunk_id"]] = r

rows = [json.loads(l) for l in open("data/finetune/accepted.jsonl", encoding="utf-8")]
answers = [r for r in rows if r["meta"]["kind"] == "answer"]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
for ex in random.sample(answers, min(n, len(answers))):
    q = ex["messages"][1]["content"].split("Question:")[-1].split("\n")[0].strip()
    print("=" * 70)
    print("Q:", q)
    print("ANSWER:", ex["messages"][2]["content"])
    print("\nSOURCE (" + ex["meta"]["gold_title"] + "):")
    print(chunks[ex["meta"]["chunk_id"]]["text"])