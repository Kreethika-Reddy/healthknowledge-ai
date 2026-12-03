"""Phase 3: split documents into overlapping, sentence-aware chunks with metadata."""
import argparse
import json
import re
import statistics
from pathlib import Path

DOCS_PATH = Path("data/processed/documents.jsonl")
OUT_DIR = Path("data/processed")

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def wc(text: str) -> int:
    return len(text.split())


def to_units(text: str) -> list[str]:
    """Break text into small pieces: one per line/bullet, long lines split by sentence.
    Any piece still longer than max is handled later by split_long()."""
    units = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        units.extend(s.strip() for s in SENTENCE_SPLIT.split(line) if s.strip())
    return units


def split_long(unit: str, max_words: int) -> list[str]:
    """Rare case: a single sentence longer than max_words -> split by words."""
    words = unit.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

def chunk_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    units = []
    for u in to_units(text):
        units.extend(split_long(u, max_words) if wc(u) > max_words else [u])

    # Track the latest heading ("...?") active before each unit.
    active_heading = []
    latest = None
    for u in units:
        active_heading.append(latest)
        if u.endswith("?"):
            latest = u

    chunks, current, current_words = [], [], 0
    new_in_current = 0  # units in `current` that were not carried over as overlap
    for idx, u in enumerate(units):
        n = wc(u)
        if current and current_words + n > max_words:
            chunks.append(current)
            # carry over the last few units as overlap
            carry, carry_words = [], 0
            for prev_idx, prev_u in reversed(current):
                if carry_words + wc(prev_u) > overlap_words:
                    break
                carry.insert(0, (prev_idx, prev_u))
                carry_words += wc(prev_u)
            current, current_words, new_in_current = carry, carry_words, 0
        current.append((idx, u))
        current_words += n
        new_in_current += 1
    if current and new_in_current > 0:  # skip a chunk made only of overlap
        chunks.append(current)

    out = []
    for c in chunks:
        first_idx, first_u = c[0]
        lines = [u for _, u in c]
        if not first_u.endswith("?") and active_heading[first_idx]:
            lines.insert(0, active_heading[first_idx])
        out.append("\n".join(lines))
    return out

def build(max_words: int, overlap_words: int) -> list[dict]:
    out = []
    with DOCS_PATH.open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            pieces = chunk_text(doc["text"], max_words, overlap_words)
            for i, piece in enumerate(pieces):
                out.append({
                    "chunk_id": f"{doc['id']}_{i}",
                    "doc_id": doc["id"],
                    "chunk_index": i,
                    "num_chunks": len(pieces),
                    "title": doc["title"],
                    "url": doc["url"],
                    "source": doc["source"],
                    "groups": doc["groups"],
                    "text": piece,
                })
    return out


def stats(chunks: list[dict]) -> dict:
    sizes = [wc(c["text"]) for c in chunks]
    return {
        "chunks": len(chunks),
        "min_words": min(sizes),
        "median_words": statistics.median(sizes),
        "max_words": max(sizes),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=200, help="max words per chunk")
    ap.add_argument("--overlap", type=int, default=40, help="overlap in words")
    ap.add_argument("--compare", action="store_true", help="compare several settings, save nothing")
    args = ap.parse_args()

    if args.compare:
        print(f"{'size':>5} {'overlap':>8} {'chunks':>7} {'min':>5} {'median':>7} {'max':>5}")
        for size, ov in [(100, 20), (150, 30), (200, 40), (300, 60), (400, 80)]:
            s = stats(build(size, ov))
            print(f"{size:>5} {ov:>8} {s['chunks']:>7} {s['min_words']:>5} {s['median_words']:>7} {s['max_words']:>5}")
    else:
        chunks = build(args.size, args.overlap)
        out = OUT_DIR / "chunks.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        s = stats(chunks)
        print(f"size={args.size} overlap={args.overlap}")
        print(f"Saved {s['chunks']} chunks to {out}")
        print(f"Words per chunk: min={s['min_words']} median={s['median_words']} max={s['max_words']}")