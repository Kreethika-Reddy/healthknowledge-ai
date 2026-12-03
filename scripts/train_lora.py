"""Phase 8: LoRA fine-tuning on CPU, resumable. Trains only on the assistant reply."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

SEED = 42
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--out", default="models/pilot-0.5b")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="use only the first N training examples")
ap.add_argument("--val_limit", type=int, default=0, help="use only the first N validation examples")
ap.add_argument("--accum", type=int, default=8, help="examples per optimizer step")
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--max_len", type=int, default=1500, help="skip examples longer than this many tokens")
ap.add_argument("--save_every", type=int, default=5, help="save a checkpoint every N optimizer steps")
ap.add_argument("--eval_every", type=int, default=0, help="validate every N steps (0 = end of each epoch only)")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--no_sample", action="store_true", help="skip the sample generations at the end")
args = ap.parse_args()

out_dir = Path(args.out)
ckpt_dir = out_dir / "ckpt"
out_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(SEED)

tok = AutoTokenizer.from_pretrained(args.model)


def encode(messages):
    prompt = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    full = prompt + messages[-1]["content"] + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    return {"ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):], "prompt": prompt}


def load(path, limit):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    data, skipped = [], 0
    for r in rows:
        ex = encode(r["messages"])
        if len(ex["ids"]) > args.max_len:
            skipped += 1
        else:
            data.append(ex)
    return data, skipped


train, sk1 = load("data/finetune/train.jsonl", args.limit)
val, sk2 = load("data/finetune/val.jsonl", args.val_limit)
lens = [len(e["ids"]) for e in train]
print(f"train={len(train)} (skipped {sk1} too long)  val={len(val)} (skipped {sk2})")
print(f"tokens per example: avg={sum(lens) / len(lens):.0f} max={max(lens)}")

model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
resuming = args.resume and (ckpt_dir / "state.pt").exists()
if resuming:
    model = PeftModel.from_pretrained(model, str(ckpt_dir), is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
model.print_trainable_parameters()


def evaluate(data):
    model.eval()
    losses = []
    with torch.no_grad():
        for ex in data:
            ids = torch.tensor([ex["ids"]])
            labels = torch.tensor([ex["labels"]])
            losses.append(model(input_ids=ids, labels=labels).loss.item())
    model.train()
    return sum(losses) / len(losses)


n = len(train)
steps_per_epoch = math.ceil(n / args.accum)
total_steps = steps_per_epoch * args.epochs
total_examples = n * args.epochs
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, max(1, total_steps // 10), total_steps)
orders = []
for e in range(args.epochs):
    order = list(range(n))
    random.Random(SEED + e).shuffle(order)
    orders.append(order)

g, step = 0, 0
if resuming:
    st = torch.load(ckpt_dir / "state.pt", weights_only=False)
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    g, step = st["done"], st["step"]
    print(f"resumed: {g} examples done, step {step}/{total_steps}")
else:
    print(f"validation loss BEFORE training: {evaluate(val):.4f}")


def save_ckpt():
    model.save_pretrained(str(ckpt_dir))
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "done": g, "step": step},
               ckpt_dir / "state.pt")


model.train()
start_g = g
t0 = time.perf_counter()
group_loss = 0.0
while g < total_examples:
    epoch, i = divmod(g, n)
    ex = train[orders[epoch][i]]
    group_size = min(args.accum, n - (i // args.accum) * args.accum)
    loss = model(input_ids=torch.tensor([ex["ids"]]), labels=torch.tensor([ex["labels"]])).loss
    (loss / group_size).backward()
    group_loss += loss.item()
    g += 1
    if (i + 1) % args.accum == 0 or i == n - 1:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        per_ex = (time.perf_counter() - t0) / (g - start_g)
        eta_min = (total_examples - g) * per_ex / 60
        print(f"step {step}/{total_steps} epoch {epoch + 1} train_loss={group_loss / group_size:.4f} "
              f"lr={sched.get_last_lr()[0]:.2e} {per_ex:.1f}s/example eta={eta_min:.0f}min", flush=True)
        group_loss = 0.0
        if step % args.save_every == 0 or g == total_examples:
            save_ckpt()
        if (args.eval_every and step % args.eval_every == 0) or i == n - 1:
            print(f"  validation loss: {evaluate(val):.4f}", flush=True)

model.save_pretrained(str(out_dir / "final"))
print("saved final adapter to", out_dir / "final")

if val and not args.no_sample:
    model.eval()
    for ex in val[:2]:
        q = ex["prompt"].split("Question:")[-1].split("\n")[0].strip()
        enc = tok(ex["prompt"], return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=200, do_sample=False)
        print("\nQ:", q)
        print("A:", tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))