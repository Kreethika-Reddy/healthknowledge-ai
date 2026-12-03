"""Phase 6B/6C: the RAG pipeline. safety check -> retrieve -> prompt -> LLM -> validate -> format."""
import re
import time

from src import config
from src.llm.ollama_client import DEFAULT_MODEL, chat
from src.rag import safety
from src.rag.prompts import build_messages

NO_INFO_MESSAGE = (
    "I don't have enough information in my sources (MedlinePlus health topics) to answer "
    "that. For questions about your own health, please ask a doctor, nurse, or pharmacist."
)
UNCITED_MESSAGE = (
    "I found related MedlinePlus pages but couldn't produce a properly sourced answer. "
    "Please try rephrasing your question, or open the pages listed below."
)
CITATION = re.compile(r"\[(\d+)\]")
CITATION_FIRST = re.compile(r"(^|[.!?]\s+)\[\d+\]\s+[a-z]", re.M)
# Words that do not identify the topic of a question. Anything else is a "key term".
STOPWORDS = {
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how", "does", "do", "did",
    "is", "are", "was", "were", "be", "been", "can", "could", "should", "would", "will", "may",
    "might", "the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "at", "by", "with",
    "about", "from", "into", "it", "its", "this", "that", "these", "those", "i", "me", "my",
    "you", "your", "tell", "explain", "describe", "give", "know", "need", "want", "please",
    "used", "use", "uses", "using", "taken", "take", "taking", "work", "works", "help", "helps",
    "common", "usual", "usually", "typical", "mean", "means", "cause", "causes", "caused",
    "get", "gets", "have", "has", "there", "any", "some", "much", "many", "more", "most",
    "according", "sources", "source", "information", "info",
}


def key_terms(question: str) -> list[str]:
    words = re.findall(r"[a-z][a-z\-]+", question.lower())
    return [w for w in words if w not in STOPWORDS and len(w) >= 3]


def covers_question(question: str, hits: list) -> bool:
    """True if at least one key term of the question appears in the retrieved passages.

    Catches off-target retrievals (e.g. 'paracetamol' -> an 'Inhalants' page) that
    still score above MIN_SCORE. If the question has no key terms, don't block it.
    """
    terms = key_terms(question)
    if not terms:
        return True
    haystack = " ".join(f"{h.title} {h.text}" for h in hits).lower()
    return any(re.search(r"\b" + re.escape(t), haystack) for t in terms)

def trim_incomplete(text: str) -> str:
    """If generation was cut off mid-sentence, keep text up to the last sentence end."""
    t = text.rstrip()
    ends = list(re.finditer(r"[.!?\]]", t))
    if not ends or re.search(r"[.!?\]]$", t):
        return t
    return t[: ends[-1].end()]

URGENT = re.compile(r"\b(emergency|911|right away|immediately|get help)\b", re.I)

URGENT_ACTION = re.compile(r"\b(call|get|seek|go to|contact)\b", re.I)
URGENT_WORD = re.compile(r"\b(911|emergency|right away|immediately|hospital)\b", re.I)
URGENT_STATEMENT = re.compile(r"\bmedical emergenc(y|ies)\b", re.I)


def is_urgent_line(line):
    """A call-for-help line, or a plain 'this is a medical emergency' statement."""
    return bool(URGENT_STATEMENT.search(line)
                or (URGENT_ACTION.search(line) and URGENT_WORD.search(line)))


def urgent_line(hits, sources):
    """First emergency line from a cited page's retrieved text, as (sentence, n), or None."""
    for s in sources:
        if not s.get("cited"):
            continue
        for h in hits:
            if h.url != s["url"]:
                continue
            lines = [l.strip() for l in h.text.split("\n")]
            for i, line in enumerate(lines):
                bullet = line.startswith("-")
                body = line.lstrip("-* ").strip()
                if body.endswith("?") or len(body.split()) < 3 or not is_urgent_line(body):
                    continue
                if bullet:                       # keep the lead-in, e.g. "If you think ...:"
                    start = i
                    while start > 0 and lines[start - 1].startswith("-"):
                        start -= 1
                    lead = lines[start - 1] if start > 0 and lines[start - 1].endswith(":") else ""
                    if lead:
                        end = i + 1
                        while end < len(lines) and lines[end].startswith("-"):
                            end += 1
                        items = [l.lstrip("-* ").strip().rstrip(".") for l in lines[start:end]]
                        items = [it for it in items if it]
                        if 1 < len(items) <= 6 and sum(len(it.split()) for it in items) <= 30:
                            joined = "; ".join(items)
                            if not joined.endswith((".", "!", "?")):
                                joined += "."
                            body = f"{lead} {joined}"
                        else:
                            body = f"{lead} {body}"
                elif len(body.split()) <= 5 and i > 0:      # short line: keep the sentence before it
                    prev = lines[i - 1]
                    if prev and not prev.startswith("-") and not prev.endswith("?"):
                        body = f"{prev} {body}"
                return body, s["n"]
    return None

def _words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def _content_words(sentence):
    return [w for w in re.findall(r"[a-z]+", CITATION.sub("", sentence).lower())
            if len(w) >= 4 and w not in STOPWORDS]


def _share(words, pool):
    return sum(any(pw.startswith(w[:5]) for pw in pool) for w in words) / len(words)


def drop_misattributed(text, hits, sources):
    """Re-cite sentences supported better by another already-cited page, or drop them."""
    page_words = {}
    for h in hits:
        page_words.setdefault(h.url, set()).update(_words(h.text))
    url_of = {s["n"]: s["url"] for s in sources}
    lines, dropped, recited = [], [], []
    for line in text.split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        keep = []
        for piece in re.split(r"(?<=[.!?\]])\s+", line):
            nums = [int(n) for n in CITATION.findall(piece)]
            ws = _content_words(piece)
            cited = {url_of[n] for n in nums if n in url_of}
            others = [w for u, w in page_words.items() if u not in cited]
            if cited and others and len(ws) >= 3:
                cp = set().union(*(page_words[u] for u in cited))
                op = set().union(*others)
                gap = _share(ws, op) - _share(ws, cp)
                if gap >= 0.25 or (gap >= 0.15 and _share(ws, cp) < 0.7):
                    best_s = max(
                        (s for s in sources if s["url"] not in cited and s["url"] in page_words),
                        key=lambda s: _share(ws, page_words[s["url"]]),
                        default=None,
                    )
                    if best_s and _share(ws, page_words[best_s["url"]]) >= 0.8:
                        best_n = best_s["n"]
                        new_piece = CITATION.sub(f"[{best_n}]", piece)
                        new_piece = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", new_piece)
                        recited.append(f"{piece.strip()} -> [{best_n}]")
                        keep.append(new_piece)
                        continue
                    dropped.append(piece.strip())
                    continue
            keep.append(piece)
        if keep:
            lines.append(" ".join(keep))
    new_text = "\n".join(lines).strip()
    if (not dropped and not recited) or not CITATION.search(new_text):
        return text, [], []
    return new_text, dropped, recited
RUNAWAY = re.compile(r"(?:\s*\[\d+\]){5,}")
TOKEN = re.compile(r"\b(?:[A-Z]\.){2,}|\b[A-Z]{2,}\b|\b\d[\d,.]*\d\b|\b\d\b")


def collapse_runs(text):
    """Turn a runaway run of citation markers like '[1] [3] [2] [1] ...' into '[1][3][2]'."""
    def fix(m):
        seen = []
        for n in re.findall(r"\[(\d+)\]", m.group(0)):
            if n not in seen:
                seen.append(n)
        return " " + "".join(f"[{n}]" for n in seen)
    return RUNAWAY.sub(fix, text)


def ungrounded_tokens(text, hits):
    """Numbers and acronyms in the answer that appear nowhere in the retrieved passages."""
    hay = " ".join(h.text for h in hits).lower()
    body = CITATION.sub("", text)
    out = set()
    for t in TOKEN.findall(body):
        pat = r"(?<![a-z0-9])" + re.escape(t.lower()) + r"(?![a-z0-9])"
        if not re.search(pat, hay):
            out.add(t)
    return sorted(out)

CITE_AFTER_PERIOD = re.compile(r"([.!?])\s+((?:\[\d+\])(?:\s*\[\d+\])*)(?!\s*[a-z])")
TRAIL_CLUSTER = re.compile(r"(\])([.!?])\s+(?:\[\d+\]\s*)+$")


def normalize_citations(text):
    """'sentence. [1] Next' -> 'sentence [1]. Next', and drop a repeated trailing '[1][2]'."""
    text = TRAIL_CLUSTER.sub(r"\1\2", text.strip())
    return CITE_AFTER_PERIOD.sub(r" \2\1", text)


def dedupe_sentences(text):
    """Drop a sentence whose key words mostly repeat an earlier sentence."""
    seen, out, dropped = [], [], []
    for line in text.split("\n"):
        keep = []
        for piece in re.split(r"(?<=[.!?\]])\s+", line):
            ws = set(_content_words(piece))
            if len(ws) >= 4 and any(len(ws & s) / len(ws | s) >= 0.6 for s in seen):
                dropped.append(piece.strip())
                continue
            if len(ws) >= 4:
                seen.append(ws)
            keep.append(piece)
        if keep or not line.strip():
            out.append(" ".join(keep))
    return "\n".join(out).strip(), dropped

def cap_words(text, limit=170):
    """Cut a long answer at a sentence boundary."""
    if len(text.split()) <= limit:
        return text
    kept, count = [], 0
    for line in text.split("\n"):
        pieces = re.split(r"(?<=[.!?\]])\s+", line) if line.strip() else [line]
        keep = []
        for p in pieces:
            n = len(p.split())
            if count + n > limit and count > 0:
                return "\n".join(kept + ([" ".join(keep)] if keep else [])).strip()
            count += n
            keep.append(p)
        kept.append(" ".join(keep))
    return "\n".join(kept).strip()


def fix_tokens(text, hits):
    """Repair scrambled acronyms (F.A.T.S. -> F.A.S.T.); drop sentences with numbers not in the passages."""
    hay = " ".join(h.text for h in hits)
    known = {t for t in TOKEN.findall(hay) if not t[0].isdigit()}
    key = lambda t: "".join(sorted(re.sub(r"[^A-Za-z]", "", t).upper()))
    by_key = {}
    for t in sorted(known):
        by_key.setdefault(key(t), t)
    repaired = {}
    for t in ungrounded_tokens(text, hits):
        if not t[0].isdigit() and key(t) in by_key and by_key[key(t)] != t:
            text = text.replace(t, by_key[key(t)])
            repaired[t] = by_key[key(t)]
    nums = [t for t in ungrounded_tokens(text, hits) if t[0].isdigit()]
    dropped = []
    if nums:
        lines = []
        for line in text.split("\n"):
            keep = []
            for piece in re.split(r"(?<=[.!?\]])\s+", line):
                plain = CITATION.sub("", piece)
                if any(re.search(r"(?<![0-9A-Za-z])" + re.escape(n) + r"(?![0-9A-Za-z])", plain) for n in nums):
                    dropped.append(piece.strip())
                else:
                    keep.append(piece)
            if keep or not line.strip():
                lines.append(" ".join(keep))
        new = "\n".join(lines).strip()
        if CITATION.search(new):
            text = new
        else:
            dropped = []
    return text, repaired, dropped

class RAGPipeline:
    def __init__(self, retriever=None, llm_chat=chat, model: str = DEFAULT_MODEL):
        if retriever is None:
            from src.vectorstore.retriever import Retriever  # loads the embedding model
            retriever = Retriever()
        self.retriever = retriever
        self.llm_chat = llm_chat
        self.model = model

    def answer(self, question: str) -> dict:
        result = {
            "question": question, "answer": "", "sources": [], "emergency": False,
            "insufficient": False, "flag": None, "disclaimer": "", "model": self.model,
            "retrieved": [], "timings": {},
        }

        # 1. Safety check, before anything else.
        flag = safety.check(question)
        if flag:
            result.update(
                answer=flag["message"], flag=flag["type"],
                emergency=flag["type"] in ("emergency", "self_harm"),
            )
            return result

        # 2. Retrieve.
        t0 = time.perf_counter()
        hits = self.retriever.search(
            question, k=config.TOP_K, min_score=config.MIN_SCORE,
            max_per_topic=config.MAX_PER_TOPIC, n_candidates=config.N_CANDIDATES,
        )
        result["timings"]["retrieval_s"] = round(time.perf_counter() - t0, 2)
        result["retrieved"] = [{"title": h.title, "url": h.url, "score": round(h.score, 3)} for h in hits]

        # 3. Nothing relevant enough, or passages never mention what was asked: skip the LLM.
        if not hits or not covers_question(question, hits):
            result.update(answer=NO_INFO_MESSAGE, insufficient=True)
            return result

        t0 = time.perf_counter()
        messages = build_messages(question, hits)
        gen = dict(model=self.model, temperature=config.TEMPERATURE,
                   num_ctx=config.NUM_CTX, max_tokens=config.MAX_ANSWER_TOKENS)
        out = self.llm_chat(messages, **gen)
        text = out["text"]

        # Retry once if the model forgot the [n] citations.
        refused = "don't have enough information" in text.lower().replace("\u2019", "'")
        if not refused and (not CITATION.search(text) or CITATION_FIRST.search(text)):
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": (
                    "Rewrite your answer so every sentence or bullet ends with its passage "
                    "number in square brackets, like [1]. Use only facts from the passages "
                    "and add nothing else. Never start a sentence with a bracketed number.")},
            ]
            out = self.llm_chat(messages, **gen)
            text = out["text"]
            result["retried"] = True
        result["timings"]["generation_s"] = round(time.perf_counter() - t0, 2)
        text = trim_incomplete(text)
        text = collapse_runs(text).strip()
        text = normalize_citations(text)
        text, deduped = dedupe_sentences(text)
        if deduped:
            result["deduped"] = deduped
        text = cap_words(text)
        text, repaired, dropped_nums = fix_tokens(text, hits)
        if repaired:
            result["repaired_tokens"] = repaired
        if dropped_nums:
            result["dropped_numbers"] = dropped_nums
        bad_tokens = ungrounded_tokens(text, hits)
        if bad_tokens:
            result["ungrounded_tokens"] = bad_tokens

        # 5. Model said the context is not enough.
        if "don't have enough information" in text.lower().replace("\u2019", "'"):
            result.update(answer=NO_INFO_MESSAGE, insufficient=True)
            return result

        # 5b. Guard: a dose or schedule that is not in the passages came from the model's memory.
        passages_text = " ".join(h.text for h in hits)
        if safety.ungrounded_dose(text, passages_text):
            result.update(answer=safety.DOSE_MESSAGE, flag="ungrounded_dose")
            return result

        # 6. Validate citations: remove numbers that don't match a passage.
        valid = set(range(1, len(hits) + 1))
        text = CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
        text = re.sub(r" {2,}", " ", text)           # tidy gaps left by removed citations
        text = re.sub(r" +([.,;:])", r"\1", text)
        cited = sorted({int(n) for n in CITATION.findall(text)})

        if not cited and config.REQUIRE_CITATIONS:
            seen, srcs = set(), []
            for n, h in enumerate(hits, start=1):
                if h.url not in seen:
                    seen.add(h.url)
                    srcs.append({"n": n, "title": h.title, "url": h.url,
                                 "score": round(h.score, 3), "cited": False})
            result.update(answer=UNCITED_MESSAGE, insufficient=True, flag="uncited", sources=srcs)
            return result

        if cited:
            # Renumber citations by topic page, in order of first appearance, so the
            url_number = {}
            for m in CITATION.finditer(text):
                url = hits[int(m.group(1)) - 1].url
                url_number.setdefault(url, len(url_number) + 1)
            text = CITATION.sub(lambda m: f"[{url_number[hits[int(m.group(1)) - 1].url]}]", text)
            for _ in range(2):                       # collapse "[1] [1]" -> "[1]"
                text = re.sub(r"(\[(\d+)\])([.,;:]?)\s*\[\2\]", r"\1\3", text)

            sources = []
            for url, n in url_number.items():
                best = max((h for h in hits if h.url == url), key=lambda h: h.score)
                sources.append({"n": n, "title": best.title, "url": url,
                                "score": round(best.score, 3), "cited": True})
        else:
            # No citations at all: show what was retrieved, flagged as not cited.
            seen, sources = set(), []
            for n, h in enumerate(hits, start=1):
                if h.url in seen:
                    continue
                seen.add(h.url)
                sources.append({"n": n, "title": h.title, "url": h.url,
                                "score": round(h.score, 3), "cited": False})
        if config.DROP_MISATTRIBUTED and cited:
            text, dropped, recited = drop_misattributed(text, hits, sources)
            if dropped:
                result["dropped"] = dropped
            if recited:
                result["recited"] = recited
        if config.APPEND_URGENT and cited and not URGENT.search(text):
            found = urgent_line(hits, sources)
            if found:
                line, n = found
                text = f"{text}\n\nImportant: {line} [{n}]"
                result["urgent_added"] = True
        result["sources"] = sources
        result.update(answer=text, disclaimer=config.DISCLAIMER)
        return result