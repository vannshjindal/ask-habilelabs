"""The three local ML models: tokenizer, embedder and reranker.

Each one is loaded once (lru_cache) and reused, because loading takes seconds
and the first run downloads the weights into .cache/models.

I use fastembed (ONNX runtime) instead of sentence-transformers. Same BAAI
models, but no PyTorch, so it installs and runs the same on Intel Macs,
M-series Macs, Windows and Linux.
"""

from functools import lru_cache

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from tokenizers import Tokenizer

from ask_habilelabs import config

# bge models were trained with this instruction in front of search queries
# (not in front of documents). It noticeably improves retrieval.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_tokenizer() -> Tokenizer:
    return Tokenizer.from_pretrained(config.EMBED_MODEL)


@lru_cache
def get_embedder() -> TextEmbedding:
    return TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.MODEL_CACHE_DIR))


@lru_cache
def get_reranker() -> TextCrossEncoder:
    return TextCrossEncoder(config.RERANK_MODEL, cache_dir=str(config.MODEL_CACHE_DIR))


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text, add_special_tokens=False).ids)


def embed_passages(texts: list[str]) -> list[list[float]]:
    return [vector.tolist() for vector in get_embedder().embed(texts)]


def embed_query(query: str) -> list[float]:
    return next(get_embedder().embed([BGE_QUERY_INSTRUCTION + query])).tolist()


def rerank_scores(query: str, texts: list[str]) -> list[float]:
    """Cross-encoder relevance score for each text. Higher means more relevant."""
    return list(get_reranker().rerank(query, texts))
