import json

chunks = {}
for line in open("data/processed/chunks.jsonl", encoding="utf-8"):
    r = json.loads(line)
    chunks[r["chunk_id"]] = r

out = []
for i, line in enumerate(open("data/finetune/accepted.jsonl", encoding="utf-8"), start=1):
    ex = json.loads(line)
    if ex["meta"]["kind"] != "answer":
        continue
    q = ex["messages"][1]["content"].split("Question:")[-1].split("\n")[0].strip()
    out.append(f"##### #{i}  topic: {ex['meta']['gold_title']}\nQ: {q}\n\n"
               f"ANSWER:\n{ex['messages'][2]['content']}\n\n"
               f"SOURCE:\n{chunks[ex['meta']['chunk_id']]['text']}\n")

open("data/finetune/review_pack.txt", "w", encoding="utf-8").write("\n".join(out))
print(len(out), "answers written to data/finetune/review_pack.txt")