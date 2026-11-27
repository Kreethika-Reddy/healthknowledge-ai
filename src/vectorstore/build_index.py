"""Phase 5, step 1: load chunks + saved embeddings into a persistent ChromaDB collection."""
import json
from pathlib import Path

import chromadb
import numpy as np

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
EMB_PATH = Path("data/embeddings/chunk_embeddings.npy")
IDS_PATH = Path("data/embeddings/chunk_ids.json")
DB_DIR = "chroma_db"
COLLECTION = "healthknowledge"
BATCH = 500


def main() -> None:
    chunks = [json.loads(l) for l in CHUNKS_PATH.open(encoding="utf-8")]
    embeddings = np.load(EMB_PATH)
    ids = json.loads(IDS_PATH.read_text(encoding="utf-8"))

    assert ids == [c["chunk_id"] for c in chunks], "chunk order does not match embeddings"
    assert embeddings.shape[0] == len(chunks), "row count mismatch"
    print(f"Loaded {len(chunks)} chunks, embeddings {embeddings.shape}")

    client = chromadb.PersistentClient(path=DB_DIR)

    # Rebuild from scratch so re-running never creates duplicates.
    try:
        client.delete_collection(COLLECTION)
        print("Deleted the old collection")
    except Exception:
        pass

    # cosine distance matches the normalized BGE embeddings
    col = client.create_collection(name=COLLECTION, configuration={"hnsw": {"space": "cosine"}})

    for start in range(0, len(chunks), BATCH):
        part = chunks[start:start + BATCH]
        col.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=embeddings[start:start + BATCH].tolist(),
            documents=[c["text"] for c in part],
            metadatas=[{
                "doc_id": c["doc_id"],
                "chunk_index": c["chunk_index"],
                "num_chunks": c["num_chunks"],
                "title": c["title"],
                "url": c["url"],
                "source": c["source"],
                "groups": " | ".join(c["groups"]),  # Chroma metadata must be simple values
            } for c in part],
        )
        print(f"  added {min(start + BATCH, len(chunks))}/{len(chunks)}")

    print(f"Collection '{COLLECTION}' now holds {col.count()} items in {DB_DIR}/")


if __name__ == "__main__":
    main()