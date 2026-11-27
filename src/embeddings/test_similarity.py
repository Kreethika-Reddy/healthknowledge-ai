"""Phase 4 sanity check: semantic search using raw NumPy (no database yet)."""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

QUERIES = [
    "What are the symptoms of diabetes?",
    "chest tightness and shortness of breath when I walk",
    "how can I lower my blood pressure",
    "my child has a high fever, what should I know",
]

chunks = [json.loads(l) for l in Path("data/processed/chunks.jsonl").open(encoding="utf-8")]
ids = json.loads(Path("data/embeddings/chunk_ids.json").read_text(encoding="utf-8"))
emb = np.load("data/embeddings/chunk_embeddings.npy")

# Safety check: the saved order must match the chunk file.
assert ids == [c["chunk_id"] for c in chunks], "chunk order mismatch"

model = SentenceTransformer(MODEL_NAME, device="cpu")
q = model.encode([QUERY_PREFIX + x for x in QUERIES], normalize_embeddings=True)

scores = q @ emb.T  # cosine similarity (vectors are normalized)

for i, query in enumerate(QUERIES):
    print(f"\nQUERY: {query}")
    for rank, idx in enumerate(np.argsort(-scores[i])[:3], start=1):
        c = chunks[idx]
        preview = c["text"][:100].replace("\n", " ")
        print(f"  {rank}. [{scores[i][idx]:.3f}] {c['title']} (chunk {c['chunk_index']}) - {preview}...")