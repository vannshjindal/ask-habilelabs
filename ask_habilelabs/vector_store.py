"""Chroma: the local vector database. Data lives on disk in .chroma/."""

import chromadb
from chromadb.config import Settings

from ask_habilelabs import config


def get_collection(reset: bool = False) -> chromadb.Collection:
    """Open the collection. reset=True wipes it first, so re-ingesting never duplicates chunks."""
    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    if reset and config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION_NAME)
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,  # we always pass our own bge vectors
    )
