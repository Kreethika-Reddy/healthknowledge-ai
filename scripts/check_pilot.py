import json
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = sys.argv[2] if len(sys.argv) > 2 else "models/pilot-0.5b/final"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
REFUSAL = "I don't have enough information in my sources to answer that."

tok = AutoTokenizer.from_pretrained(BASE)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32), ADAPTER)
model.eval()
rows = [json.loads(line) for line in open("data/finetune/val.jsonl", encoding="utf-8")][:N]


def gen(prompt):
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=200, do_sample=False)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def refused(t):
    return "don't have enough information" in t.lower().replace("\u2019", "'")


tally = {"answer": [0, 0, 0, 0], "refusal": [0, 0, 0, 0]}  # n, tuned refused, base refused, tuned cited
for i, r in enumerate(rows, start=1):
    msgs = r["messages"]
    kind = "refusal" if msgs[-1]["content"].strip() == REFUSAL else "answer"
    prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
    tuned = gen(prompt)
    with model.disable_adapter():
        base = gen(prompt)
    q = msgs[1]["content"].split("Question:")[-1].split("\n")[0].strip()
    t = tally[kind]
    t[0] += 1
    t[1] += refused(tuned)
    t[2] += refused(base)
    t[3] += bool(re.search(r"\[\d+\]", tuned))
    print(f"[{i}] correct reply: {kind.upper()}  tuned_refused={refused(tuned)}  base_refused={refused(base)}")
    print("  Q:", q)
    print("  TUNED:", tuned[:300].replace("\n", " | "), "\n")

print("\n=== summary (n, tuned refused, base refused, tuned cited) ===")
for kind, t in tally.items():
    print(f"{kind:8} n={t[0]}  tuned_refused={t[1]}  base_refused={t[2]}  tuned_cited={t[3]}")