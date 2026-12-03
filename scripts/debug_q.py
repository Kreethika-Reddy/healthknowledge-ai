import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm.ollama_client import chat
from src.rag.pipeline import RAGPipeline


def logging_chat(messages, **kw):
    out = chat(messages, **kw)
    print("\n--- RAW MODEL OUTPUT ---\n" + out["text"] + "\n--- END RAW ---")
    return out


p = RAGPipeline(llm_chat=logging_chat)
for q in ["What is anemia", "What are the symptoms of the flu"]:
    print("\n=== " + q)
    r = p.answer(q)
    print("flag:", r["flag"], "| insufficient:", r["insufficient"],
          "| retried:", r.get("retried", False), "| model:", r["model"])