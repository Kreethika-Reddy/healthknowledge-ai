"""Phase 6A: minimal client for a local Ollama server."""
import os
import time

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")


class OllamaError(RuntimeError):
    pass


def list_models() -> list[str]:
    """Names of models already downloaded into Ollama."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise OllamaError(
            "Cannot reach Ollama at " + OLLAMA_URL + ". Start the Ollama app "
            "(Start menu -> Ollama) and try again."
        )
    return [m["name"] for m in r.json().get("models", [])]


def chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    num_ctx: int = 4096,
    max_tokens: int = 500,
    timeout: int = 300,
) -> dict:
    """Send chat messages; return {'text', 'seconds', 'output_tokens', 'tokens_per_sec'}."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,   # low = more consistent, factual answers
            "num_ctx": num_ctx,           # context window: prompt + answer must fit
            "num_predict": max_tokens,    # cap on generated tokens
        },
    }
    start = time.time()
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError:
        raise OllamaError("Cannot reach Ollama at " + OLLAMA_URL + ". Is the Ollama app running?")
    if r.status_code == 404:
        raise OllamaError(f"Model '{model}' is not downloaded. Run: ollama pull {model}")
    r.raise_for_status()

    data = r.json()
    elapsed = time.time() - start
    tokens = data.get("eval_count", 0)
    eval_ns = data.get("eval_duration", 0)
    return {
        "text": data["message"]["content"].strip(),
        "seconds": round(elapsed, 1),
        "output_tokens": tokens,
        "tokens_per_sec": round(tokens / (eval_ns / 1e9), 1) if eval_ns else None,
    }