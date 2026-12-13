"""Retrieval: question -> top chunks.

Two stages:
  1. Chroma vector search returns the top 20 candidates (fast, a bit fuzzy).
  2. The cross-encoder reranker reads question + chunk together and keeps the best 5 (slower, much sharper).

Try it from the terminal:
    python -m ask_habilelabs.retriever "How should an app store config?"
"""

import sys
from dataclasses import dataclass

from ask_habilelabs import config
from ask_habilelabs.models import embed_query, rerank_scores
from ask_habilelabs.vector_store import get_collection


@dataclass
class Chunk:
    text: str
    source: str
    page: str
    chunk_id: str
    score: float  # cosine similarity after stage 1, reranker score after stage 2

    @property
    def citation(self) -> str:
        return f"[{self.source}:{self.page}]"


def query_topk(query: str, k: int = 5) -> list[Chunk]:
    """Stage 1 only: plain vector search in Chroma."""
    result = get_collection().query(query_embeddings=[embed_query(query)], n_results=k)
    return [
        Chunk(
            text=text,
            source=meta["source"],
            page=meta["page"],
            chunk_id=meta["chunk_id"],
            score=1 - distance,  # Chroma returns cosine distance; flip it to similarity
        )
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ]


def retrieve(query: str) -> list[Chunk]:
    """Stage 1 + stage 2: top 20 from Chroma, reranked down to the best 5."""
    candidates = query_topk(query, k=config.RETRIEVE_TOP_K)
    if not candidates:
        return []
    for chunk, score in zip(candidates, rerank_scores(query, [c.text for c in candidates])):
        chunk.score = float(score)
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[: config.RERANK_TOP_K]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How should an app store config?"
    for chunk in retrieve(question):
        print(f"{chunk.score:6.2f}  {chunk.citation}  {chunk.text[:120]!r}")
