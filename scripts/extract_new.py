import re

text = open("data/finetune/review_pack.txt", encoding="utf-8").read()
parts = re.split(r"(?=##### #\d+ )", text)
new = [p for p in parts
       if p.startswith("##### #") and int(re.match(r"##### #(\d+)", p).group(1)) >= 270]
open("data/finetune/review_new.txt", "w", encoding="utf-8").write("\n".join(new))
print(len(new), "new answers written to data/finetune/review_new.txt")