"""Drop manually reviewed bad examples, by the #number shown in review_pack.txt."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd

backup = bd.OUT / "accepted_before_review.jsonl"
if not backup.exists():
    shutil.copy(bd.ACCEPTED, backup)

drop_file = bd.OUT / "dropped_lines.txt"
old = {int(x) for x in drop_file.read_text().split()} if drop_file.exists() else set()
new = {int(a) for a in sys.argv[1:]} - old
drop = old | new
drop_file.write_text(" ".join(str(n) for n in sorted(drop)))

kept = []
for i, line in enumerate(open(backup, encoding="utf-8"), start=1):
    ex = json.loads(line)
    if i in drop:
        if i in new:
            bd.append(bd.REJECTED, {"meta": ex["meta"], "reason": "manual_review"})
        continue
    kept.append(ex)

with open(bd.ACCEPTED, "w", encoding="utf-8") as f:
    for ex in kept:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
n_ref = sum(e["meta"]["kind"] == "refusal" for e in kept)
print(f"dropped {len(drop)} total; kept {len(kept)} ({len(kept) - n_ref} answers, {n_ref} refusals)")