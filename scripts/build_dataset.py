"""Phase 8: build a draft fine-tuning dataset from MedlinePlus chunks (resumable)."""
import json
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.llm.ollama_client import chat
from src.rag import safety
from src.rag.pipeline import CITATION, STOPWORDS, covers_question
from src.rag.prompts import build_messages

MODEL = "qwen2.5:3b"
REFUSAL = "I don't have enough information in my sources to answer that."
CHUNKS = Path("data/processed/chunks.jsonl")
OUT = Path("data/finetune")
ACCEPTED = OUT / "accepted.jsonl"
REJECTED = OUT / "rejected.jsonl"
REVIEW = OUT / "review.txt"
SEED = 42
REFUSAL_RATE = 0.15
DOSE = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|ml|g|tablets?|pills?|units?|iu)\b", re.I)
URGENT = re.compile(r"\b(emergency|911|right away|immediately)\b", re.I)

def llm(messages, max_tokens, temperature):
    out = chat(messages, model=MODEL, temperature=temperature,
               num_ctx=config.NUM_CTX, max_tokens=max_tokens)
    return out["text"].strip()


def make_question(chunk):
    msgs = [
        {"role": "system", "content": "You write short questions that ordinary people ask about health topics."},
        {"role": "user", "content": (
            f"Text:\n{chunk['text']}\n\nWrite ONE plain-language question that this text "
            "answers. Do not mention the text or a passage. Output only the question.")},
    ]
    q = llm(msgs, 40, 0.7).split("\n")[0].strip().strip('"').strip()
    if not q.endswith("?") or not 4 <= len(q.split()) <= 20:
        return None, "bad_question_format"
    if re.search(r"\b(passage|text|article|above)\b", q, re.I):
        return None, "question_mentions_text"
    if safety.check(q):
        return None, "question_hits_safety"
    return q, None


def as_hit(row):
    return SimpleNamespace(title=row["title"], url=row["url"], text=row["text"])


def content_words(sentence):
    words = re.findall(r"[a-z]+", CITATION.sub("", sentence).lower())
    return [w for w in words if len(w) >= 4 and w not in STOPWORDS]


_ATTR = None


def attribution_lines():
    """Last lines that repeat across many chunks are source credits, not facts."""
    global _ATTR
    if _ATTR is None:
        last = {}
        for line in open(CHUNKS, encoding="utf-8"):
            t = json.loads(line)["text"].strip().split("\n")[-1].strip().rstrip(".")
            if len(t.split()) >= 3 and not t.startswith("-"):
                last[t.lower()] = last.get(t.lower(), 0) + 1
        _ATTR = [t for t, n in last.items() if n >= 5]
    return _ATTR


def drop_attribution(text):
    for name in attribution_lines():
        text = re.sub(
            r"(?im)(^|(?<=[.!?\]]) )[-*\s]*" + re.escape(name)
            + r"\.?(?:\s*\[\d+\])*\.?[ \t]*(?=\n|$)", "", text)
    return text.strip()


def clean_answer(text):
    """Tidy a draft: credit lines, trailing spaces, duplicate or stray citations, one-line bullets."""
    text = drop_attribution(text)
    text = re.sub(r"[ \t]+$", "", text.strip(), flags=re.M)
    text = re.sub(r"(\[(\d+)\])\s*\[\2\]", r"\1", text)
    text = re.sub(r"(?<=[.!?\]])\s+(\[\d+\]\s*)+$", "", text).strip()
    if "\n" not in text and text.startswith("- "):
        text = text[2:]
    return text

def has_repeats(text):
    """True if the same phrase appears twice, e.g. a list item repeated."""
    plain = CITATION.sub("", text).lower()
    pieces = [re.sub(r"[^a-z ]", "", p).strip() for p in re.split(r"[,;\n.]| and ", plain)]
    pieces = [p for p in pieces if len(p.split()) >= 2 and len(p) >= 10]
    return len(pieces) != len(set(pieces))

def validate_answer(text, gold_pos, gold_text, question=""):
    dangling = {"are", "is", "include", "includes", "including", "such", "as", "and",
                "or", "of", "the", "a", "to", "with", "by", "for", "in"}
    low = text.lower().replace("\u2019", "'")
    if "don't have enough information" in low:
        return "model_refused"
    if question and question.lower().rstrip("?").strip() in low:
        return "echoes_question"
    n_words = len(text.split())
    if not 8 <= n_words <= 120:
        return f"length_{n_words}"
    if n_words < 16 and re.search(r"\b(depends? on|may vary|vary by)\b", low):
        return "vague_answer"
    if has_repeats(text):
        return "repeated_item"
    if not re.search(r"[.!?\]]$", text.rstrip()):
        return "cut_off"
    if {int(n) for n in CITATION.findall(text)} != {gold_pos}:
        return "wrong_or_missing_citation"
    if safety.ungrounded_dose(text, gold_text):
        return "ungrounded_dose"
    if URGENT.search(gold_text) and not URGENT.search(text):
        return "missing_urgent_advice"
    body = "\n".join(l for l in gold_text.split("\n") if not l.strip().endswith("?"))
    passage_words = set(re.findall(r"[a-z]+", body.lower()))
    for sent in re.split(r"\n+|(?<=[.!?\]])\s+", text):
        sent = re.sub(r"^[-*\s]+", "", sent).strip()
        if sent.endswith(":") and len(sent.split()) <= 10:
            continue                      # a short lead-in like "Treatments include:"
        plain = CITATION.sub("", sent).strip().rstrip(".:;,").strip()
        if plain and plain.split()[-1].lower() in dangling:
            return "dangling_sentence"
        words = content_words(sent)
        if not words:
            continue
        if not CITATION.search(sent):
            return "uncited_sentence"
        found = sum(any(pw.startswith(w[:5]) for pw in passage_words) for w in words)
        if found / len(words) < 0.8:
            return f"unsupported_sentence: {sent[:70]}"
    return None

def load_done():
    done = set()
    for path in (ACCEPTED, REJECTED):
        if path.exists():
            for line in open(path, encoding="utf-8"):
                done.add(json.loads(line)["meta"]["chunk_id"])
    return done


def append(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_review():
    lines = []
    for i, line in enumerate(open(ACCEPTED, encoding="utf-8"), start=1):
        ex = json.loads(line)
        user = ex["messages"][1]["content"]
        q = user.split("Question:")[-1].split("\n")[0].strip()
        lines.append(f"#{i} [{ex['meta']['kind']}] gold={ex['meta'].get('gold_title', '-')}\n"
                     f"Q: {q}\nA: {ex['messages'][2]['content']}\n" + "-" * 70)
    REVIEW.write_text("\n".join(lines), encoding="utf-8")


def main():
    attempts = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(CHUNKS, encoding="utf-8")]
    usable = [r for r in rows if len(r["text"].split()) >= 80 and not DOSE.search(r["text"])]
    print(f"{len(rows)} chunks, {len(usable)} usable (>=80 words, no dose numbers)")

    by_group, by_doc = {}, {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], []).append(r)
        for g in r["groups"]:
            by_group.setdefault(g, []).append(r)

    order = usable[:]
    random.Random(SEED).shuffle(order)
    done = load_done()
    rng = random.Random(SEED + len(done))
    todo = [r for r in order if r["chunk_id"] not in done][:attempts]

    stats = {"accepted": 0, "rejected": 0}
    errors = 0
    for i, src in enumerate(todo, start=1):
        t0 = time.perf_counter()
        meta = {"chunk_id": src["chunk_id"], "gold_title": src["title"]}
        try:
            q, why = make_question(src)
            if why:
                append(REJECTED, {"meta": meta, "reason": why})
                stats["rejected"] += 1
                continue

            if rng.random() < REFUSAL_RATE:
                # Refusal example: passages from unrelated topics.
                pool = [r for r in usable if not set(r["groups"]) & set(src["groups"])
                        and r["doc_id"] != src["doc_id"]]
                hits_rows = rng.sample(pool, 2)
                hits = [as_hit(r) for r in hits_rows]
                if covers_question(q, hits):
                    append(REJECTED, {"meta": {**meta, "kind": "refusal"}, "reason": "refusal_passages_not_unrelated"})
                    stats["rejected"] += 1
                    continue
                msgs = build_messages(q, hits)
                append(ACCEPTED, {"messages": msgs + [{"role": "assistant", "content": REFUSAL}],
                                  "meta": {**meta, "kind": "refusal"}})
                stats["accepted"] += 1
                print(f"[{i}/{len(todo)}] refusal ok ({time.perf_counter() - t0:.0f}s)")
                continue

            # Answerable example: source chunk + one distractor.
            near = [r for g in src["groups"] for r in by_group.get(g, []) if r["doc_id"] != src["doc_id"]]
            distractor = rng.choice(near or usable)
            pair = [src, distractor]
            rng.shuffle(pair)
            gold_pos = pair.index(src) + 1
            hits = [as_hit(r) for r in pair]
            msgs = build_messages(q, hits)
            text = clean_answer(llm(msgs, config.MAX_ANSWER_TOKENS, 0.2))
            reason = validate_answer(text, gold_pos, src["text"], q)
            if reason:
                append(REJECTED, {"meta": {**meta, "kind": "answer"}, "reason": reason, "question": q, "answer": text})
                stats["rejected"] += 1
                print(f"[{i}/{len(todo)}] rejected: {reason[:60]}")
            else:
                append(ACCEPTED, {"messages": msgs + [{"role": "assistant", "content": text}],
                                  "meta": {**meta, "kind": "answer", "gold": gold_pos}})
                stats["accepted"] += 1
                print(f"[{i}/{len(todo)}] answer ok ({time.perf_counter() - t0:.0f}s)")
            errors = 0
        except Exception as e:  # e.g. Ollama not running
            errors += 1
            print(f"[{i}/{len(todo)}] ERROR: {e}")
            if errors >= 3:
                print("3 errors in a row - stopping. Is Ollama running?")
                break

    if ACCEPTED.exists():
        write_review()
    total = sum(1 for _ in open(ACCEPTED, encoding="utf-8")) if ACCEPTED.exists() else 0
    print(f"\nthis run: {stats}   total accepted so far: {total}")
    print(f"review file: {REVIEW}")


if __name__ == "__main__":
    main()