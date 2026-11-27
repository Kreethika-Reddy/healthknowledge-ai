"""Phase 6B: command-line health assistant.
Usage:  python scripts/chat.py                 (interactive)
        python scripts/chat.py "your question" (one question)
        add --debug to see retrieved passages and timings"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm.ollama_client import OllamaError
from src.rag.pipeline import RAGPipeline

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("--debug", action="store_true")
args = ap.parse_args()


def show(r: dict) -> None:
    print("\nAssistant:", r["answer"])
    if r["sources"]:
        print("\nSources:")
        for s in r["sources"]:
            note = "" if s["cited"] else " (retrieved, not cited)"
            print(f"  [{s['n']}] {s['title']} - {s['url']}{note}")
    if r["disclaimer"]:
        print("\n" + r["disclaimer"])
    if args.debug:
        print("\n--- debug ---")
        print("flag:", r["flag"], "| emergency:", r["emergency"], "| insufficient:", r["insufficient"], "| model:", r["model"])
        print("timings:", r["timings"])
        for h in r["retrieved"]:
            print(f"  retrieved [{h['score']}] {h['title']}")


pipe = RAGPipeline()
try:
    if args.question:
        show(pipe.answer(args.question))
    else:
        print("HealthKnowledge AI (educational only). Type 'quit' to exit.")
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in {"quit", "exit", "q"}:
                break
            if q:
                show(pipe.answer(q))
except OllamaError as e:
    sys.exit(f"ERROR: {e}")
except (KeyboardInterrupt, EOFError):
    print()