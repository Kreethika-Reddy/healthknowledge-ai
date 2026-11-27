"""Phase 4: generate and save embeddings for all chunks."""
import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
OUT_DIR = Path("data/embeddings")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 32


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def passage_text(chunk: dict) -> str:
    """Text we embed: title + chunk text (gives each chunk its topic context)."""
    return f"{chunk['title']}\n{chunk['text']}"


if __name__ == "__main__":
    chunks = load_chunks()
    texts = [passage_text(c) for c in chunks]
    print(f"Loaded {len(chunks)} chunks")

    print(f"Loading model {MODEL_NAME} (first run downloads about 130 MB)...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    print(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")
    print(f"Model max tokens:    {model.max_seq_length}")

    # Check that no chunk is longer than the model can read.
    lengths = [len(ids) for ids in model.tokenizer(texts, truncation=False)["input_ids"]]
    print(f"Chunk token length:  median={int(np.median(lengths))} max={max(lengths)}")
    if max(lengths) > model.max_seq_length:
        print("WARNING: some chunks exceed the model limit and will be truncated.")

    print("Embedding... (a few minutes on CPU)")
    start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,  # unit-length vectors: dot product = cosine similarity
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    elapsed = time.time() - start

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "chunk_embeddings.npy", embeddings)
    ids = [c["chunk_id"] for c in chunks]
    (OUT_DIR / "chunk_ids.json").write_text(json.dumps(ids), encoding="utf-8")

    norms = np.linalg.norm(embeddings, axis=1)
    print(f"\nDone in {elapsed:.0f}s")
    print(f"Embeddings shape: {embeddings.shape}  (chunks x dimensions)")
    print(f"Vector length (should be about 1.0): min={norms.min():.4f} max={norms.max():.4f}")
    print(f"Saved to {OUT_DIR}")