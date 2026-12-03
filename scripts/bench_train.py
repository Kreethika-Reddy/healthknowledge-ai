import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
SEQ_LEN = int(sys.argv[2]) if len(sys.argv) > 2 else 600
STEPS = 5

print(f"model={NAME} seq_len={SEQ_LEN} threads={torch.get_num_threads()}")
model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32)
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
))
model.print_trainable_parameters()

ids = torch.randint(100, 50000, (1, SEQ_LEN))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
model.train()

times = []
for step in range(1, STEPS + 1):
    t0 = time.perf_counter()
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    opt.step()
    opt.zero_grad()
    times.append(time.perf_counter() - t0)
    print(f"step {step}: {times[-1]:.1f}s  loss={loss.item():.2f}")

avg = sum(times[1:]) / (len(times) - 1)   # skip the first, slower step
print(f"\naverage step (steps 2-{STEPS}): {avg:.1f}s")
for n in (50, 300):
    print(f"{n} examples, 1 epoch ~ {n * avg / 60:.0f} min ({n * avg / 3600:.1f} h)")