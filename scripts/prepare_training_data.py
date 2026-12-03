"""Phase 8: turn reviewed examples into train/val files, split by topic."""
import json
import random
from pathlib import Path

SRC = Path("data/finetune/accepted.jsonl")
OUT = Path("data/finetune")
SEED = 42
VAL_TOPIC_FRACTION = 0.10
REFUSAL_SHARE = 0.20

rows = [json.loads(line) for line in open(SRC, encoding="utf-8")]
answers = [r for r in rows if r["meta"]["kind"] == "answer"]
refusals = [r for r in rows if r["meta"]["kind"] == "refusal"]

rng = random.Random(SEED)
rng.shuffle(refusals)
refusals = refusals[: int(len(answers) * REFUSAL_SHARE / (1 - REFUSAL_SHARE))]
data = answers + refusals

topics = sorted({r["meta"]["gold_title"] for r in data})
rng.shuffle(topics)
val_topics = set(topics[: max(1, round(len(topics) * VAL_TOPIC_FRACTION))])

train = [r for r in data if r["meta"]["gold_title"] not in val_topics]
val = [r for r in data if r["meta"]["gold_title"] in val_topics]
rng.shuffle(train)
rng.shuffle(val)

for name, part in (("train.jsonl", train), ("val.jsonl", val)):
    with open(OUT / name, "w", encoding="utf-8") as f:
        for r in part:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")


def stats(part):
    n_ref = sum(r["meta"]["kind"] == "refusal" for r in part)
    return f"{len(part)} examples ({len(part) - n_ref} answers, {n_ref} refusals)"


print("train:", stats(train))
print("val:  ", stats(val))
print("val topics:", len(val_topics), "of", len(topics))
print("topics in both train and val:",
      len({r["meta"]["gold_title"] for r in train} & val_topics))