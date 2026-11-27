"""Phase 6B: the RAG pipeline. safety check -> retrieve -> prompt -> LLM -> validate -> format."""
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
CITATION = re.compile(r"\[(\d+)\]")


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

        # 3. Nothing relevant enough: don't call the LLM at all.
        if not hits:
            result.update(answer=NO_INFO_MESSAGE, insufficient=True)
            return result

        # 4. Generate.
        t0 = time.perf_counter()
        out = self.llm_chat(
            build_messages(question, hits), model=self.model,
            temperature=config.TEMPERATURE, num_ctx=config.NUM_CTX,
            max_tokens=config.MAX_ANSWER_TOKENS,
        )
        result["timings"]["generation_s"] = round(time.perf_counter() - t0, 2)
        text = out["text"]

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

        shown = cited if cited else sorted(valid)
        seen_urls, sources = set(), []
        for n in shown:                      # one entry per topic page
            h = hits[n - 1]
            if h.url in seen_urls:
                continue
            seen_urls.add(h.url)
            sources.append({"n": n, "title": h.title, "url": h.url,
                            "score": round(h.score, 3), "cited": n in cited})
        result["sources"] = sources
        result.update(answer=text, disclaimer=config.DISCLAIMER)
        return result