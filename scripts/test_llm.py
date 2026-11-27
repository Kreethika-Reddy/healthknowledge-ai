"""Phase 6A: check that Ollama is running and the model answers.  Usage: python scripts/test_llm.py [model]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm.ollama_client import DEFAULT_MODEL, OllamaError, chat, list_models

model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
try:
    print("Models available in Ollama:", list_models())
    print(f"\nAsking {model} a simple question...")
    out = chat(
        [
            {"role": "system", "content": "You are a helpful assistant. Answer in one or two sentences."},
            {"role": "user", "content": "What is hypertension?"},
        ],
        model=model,
        max_tokens=120,
    )
except OllamaError as e:
    sys.exit(f"ERROR: {e}")

print(f"\nAnswer: {out['text']}")
print(f"\nTime: {out['seconds']}s | tokens: {out['output_tokens']} | speed: {out['tokens_per_sec']} tokens/sec")