"""Re-clean and re-validate accepted examples with the current filters."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd

backup = bd.ACCEPTED.with_name("accepted_backup.jsonl")
if not backup.exists():
    shutil.copy(bd.ACCEPTED, backup)

chunks = {}
for line in open(bd.CHUNKS, encoding="utf-8"):
    r = json.loads(line)
    chunks[r["chunk_id"]] = r

kept, moved, changed = [], 0, 0
for line in open(bd.ACCEPTED, encoding="utf-8"):
    ex = json.loads(line)
    if ex["meta"]["kind"] == "answer":
        old = ex["messages"][2]["content"]
        new = bd.clean_answer(old)
        q = ex["messages"][1]["content"].split("Question:")[-1].split("\n")[0].strip()
        reason = bd.validate_answer(new, ex["meta"]["gold"],
                                    chunks[ex["meta"]["chunk_id"]]["text"], q)
        if reason:
            bd.append(bd.REJECTED, {"meta": ex["meta"], "reason": "revalidate: " + reason,
                                    "question": q, "answer": old})
            moved += 1
            continue
        if new != old:
            ex["messages"][2]["content"] = new
            changed += 1
    kept.append(ex)

with open(bd.ACCEPTED, "w", encoding="utf-8") as f:
    for ex in kept:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
bd.write_review()
n_ref = sum(e["meta"]["kind"] == "refusal" for e in kept)
print(f"kept {len(kept)} ({len(kept) - n_ref} answers, {n_ref} refusals); "
      f"cleaned {changed}; removed {moved}")