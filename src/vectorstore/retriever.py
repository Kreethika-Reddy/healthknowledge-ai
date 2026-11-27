"""Phase 5, step 2: semantic retrieval with relevance filtering and diversification."""
from dataclasses import dataclass

import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
COLLECTION = "healthknowledge"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class Hit:
    chunk_id: str
    title: str
    url: str
    score: float  # cosine similarity, higher = more similar
    text: str
    chunk_index: int
    num_chunks: int


class Retriever:
    def __init__(self) -> None:
        self.model = SentenceTransformer(MODEL_NAME, device="cpu")
        self.collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)

    def embed_query(self, query: str) -> list[float]:
        vec = self.model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
        return vec.tolist()

    def search(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.0,
        max_per_topic: int = 2,
        n_candidates: int = 20,
    ) -> list[Hit]:
        """Fetch n_candidates nearest chunks, drop weak ones, cap chunks per topic, return top k."""
        res = self.collection.query(
            query_embeddings=[self.embed_query(query)],
            n_results=n_candidates,
            include=["documents", "metadatas", "distances"],
        )
        hits, per_topic = [], {}
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                        res["metadatas"][0], res["distances"][0]):
            score = 1.0 - dist  # cosine distance -> cosine similarity
            if score < min_score:
                continue  # relevance filter
            topic = meta["doc_id"]
            if per_topic.get(topic, 0) >= max_per_topic:
                continue  # diversification: avoid one topic filling every slot
            per_topic[topic] = per_topic.get(topic, 0) + 1
            hits.append(Hit(cid, meta["title"], meta["url"], score, doc,
                            meta["chunk_index"], meta["num_chunks"]))
            if len(hits) == k:
                break
        return hits