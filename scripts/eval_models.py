"""Phase 8/9: base 1.5B vs tuned 1.5B (LoRA) vs base 3B (Ollama) vs base 3B without RAG."""
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import config
from src.llm.ollama_client import chat as ollama_chat
from src.rag.pipeline import CITATION, STOPWORDS, RAGPipeline

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "models/qwen1.5b-lora/final"
OLLAMA_MODEL = "qwen2.5:3b"
LOG = Path("data/eval/eval_outputs.txt")

NO_RAG_SYSTEM = (
    "You are HealthKnowledge AI, an educational health information assistant. "
    "Never diagnose the user or give medicine doses. Write in plain, simple language "
    "under 150 words. If you are not sure, say you don't have enough information."
)

# Same questions as the Phase 7 runs (the last one is refused before any model runs).
CONTINUITY = [
    "What are the symptoms of the flu", "What is anemia",
    "What are the complications of diabetes", "How is asthma treated",
    "What are the signs of a stroke", "What causes high blood pressure",
    "How can I prevent heart disease", "tell me about migraines",
    "What foods help with constipation", "What is acetaminophen used for",
]
# Short, natural phrasings on topics that were held out of training.
UNSEEN = [
    "What is multiple sclerosis", "tell me about cerebral palsy",
    "What are the treatments for uterine cancer", "How do I treat muscle cramps",
    "What is a CT scan used for", "What does an ECG show",
    "What is dwarfism", "What should be in a first aid kit",
    "What is radiation therapy", "What causes itching",
]

tok = AutoTokenizer.from_pretrained(BASE)
hf = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32), ADAPTER)
hf.eval()


def make_hf_chat(use_adapter):
    def hf_chat(messages, model=None, temperature=0.2, num_ctx=4096, max_tokens=250, **kw):
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        opts = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
        if temperature > 0:
            opts["temperature"] = temperature
        torch.manual_seed(0)
        with torch.no_grad():
            if use_adapter:
                out = hf.generate(**enc, **opts)
            else:
                with hf.disable_adapter():
                    out = hf.generate(**enc, **opts)
        text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return {"text": text.strip()}
    return hf_chat


def no_rag_answer(question: str) -> dict:
    messages = [
        {"role": "system", "content": NO_RAG_SYSTEM},
        {"role": "user", "content": question},
    ]
    out = ollama_chat(
        messages, model=OLLAMA_MODEL, temperature=config.TEMPERATURE,
        num_ctx=config.NUM_CTX, max_tokens=config.MAX_ANSWER_TOKENS,
    )
    text = out["text"]
    refused = "don't have enough information" in text.lower().replace("\u2019", "'")
    return {"answer": text, "insufficient": refused, "flag": None, "sources": []}


def support(result, page_text):
    """Word-overlap check of each cited sentence against the page it cites."""
    url_of = {s["n"]: s["url"] for s in result["sources"]}
    checked = flagged = 0
    for sent in re.split(r"\n+|(?<=[.!?\]])\s+", result["answer"]):
        sent = re.sub(r"^[-*\s]+", "", sent).strip()
        nums = [int(n) for n in CITATION.findall(sent)]
        words = [w for w in re.findall(r"[a-z]+", CITATION.sub("", sent).lower())
                 if len(w) >= 4 and w not in STOPWORDS]
        if not nums or not words:
            continue
        passage = set(re.findall(r"[a-z]+", " ".join(page_text.get(url_of.get(n, ""), "") for n in nums).lower()))
        found = sum(any(pw.startswith(w[:5]) for pw in passage) for w in words)
        checked += 1
        flagged += found / len(words) < 0.7
    return checked, flagged


p = RAGPipeline()
CONFIGS = [
    ("base-1.5b-HF", make_hf_chat(False), "hf-base-1.5b"),
    ("tuned-1.5b-HF", make_hf_chat(True), "hf-tuned-1.5b"),
    (OLLAMA_MODEL + "-Ollama", ollama_chat, OLLAMA_MODEL),
    (OLLAMA_MODEL + "-noRAG", None, OLLAMA_MODEL),
]
agg = defaultdict(lambda: defaultdict(float))
LOG.parent.mkdir(parents=True, exist_ok=True)

with open(LOG, "w", encoding="utf-8") as log:
    for qset, questions in (("continuity", CONTINUITY), ("unseen", UNSEEN)):
        for q in questions:
            hits = p.retriever.search(q, k=config.TOP_K, min_score=config.MIN_SCORE,
                                      max_per_topic=config.MAX_PER_TOPIC,
                                      n_candidates=config.N_CANDIDATES)
            page_text = {}
            for h in hits:
                page_text[h.url] = page_text.get(h.url, "") + " " + h.text
            top = hits[0].title if hits else "-"
            print(f"\n[{qset}] {q}   (top topic: {top})", flush=True)
            log.write(f"##### [{qset}] {q}   (top topic: {top})\n")
            for name, fn, label in CONFIGS:
                p.llm_chat, p.model = fn, label
                t0 = time.perf_counter()
                r = no_rag_answer(q) if fn is None else p.answer(q)
                secs = time.perf_counter() - t0
                ok = not r["insufficient"] and not r["flag"]
                status = "answered" if ok else (r["flag"] or "refused")
                checked, flagged = support(r, page_text) if ok and r["sources"] else (0, 0)
                words = len(r["answer"].split()) if ok else 0
                cites = len(set(CITATION.findall(r["answer"]))) if ok else 0
                a = agg[(qset, name)]
                a["n"] += 1
                a[status] += 1
                a["words"] += words
                a["cites"] += cites
                a["checked"] += checked
                a["flagged"] += flagged
                a["secs"] += secs
                print(f"  {name:18} {status:9} words={words:3} cites={cites} "
                      f"flagged={flagged}/{checked} {secs:.0f}s retried={r.get('retried', False)}", flush=True)
                log.write(f"[{name}] status={status} flagged={flagged}/{checked}\n{r['answer']}\n\n")
                log.flush()

print("\n=== summary ===")
for (qset, name), a in agg.items():
    n = int(a["n"])
    done = int(a["answered"])
    print(f"{qset:10} {name:18} answered={done}/{n} not_answered={n - done} "
          f"(uncited={int(a['uncited'])}) avg_words={a['words'] / max(done, 1):.0f} "
          f"avg_cites={a['cites'] / max(done, 1):.1f} "
          f"flagged_sentences={int(a['flagged'])}/{int(a['checked'])} avg_secs={a['secs'] / n:.0f}")