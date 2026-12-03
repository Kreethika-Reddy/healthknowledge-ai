import json

for line in open("data/finetune/rejected.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if "answer" not in r:
        continue
    print(f"[{r['reason'][:50]}] gold={r['meta']['gold_title']}")
    print("Q:", r["question"])
    print("A:", r["answer"], "\n" + "-" * 60)