"""Ingest pipeline: load files -> split into chunks -> embed -> store in Chroma.

Run:
    python -m ask_habilelabs.ingest             # build the index
    python -m ask_habilelabs.ingest --show 20   # build it and print the first 20 chunks
"""

import argparse
from pathlib import Path
from typing import Callable

from docx import Document
from pptx import Presentation
from pypdf import PdfReader

from ask_habilelabs import config
from ask_habilelabs.models import count_tokens, embed_passages
from ask_habilelabs.vector_store import get_collection

SUPPORTED_FILES = {".pdf", ".pptx", ".docx", ".md", ".txt"}

# Try to split on the biggest boundary first (paragraph), and only fall back
# to smaller ones (line, sentence, word) when a piece is still too long.
SEPARATORS = ["\n\n", "\n", ". ", " "]


# ---------------------------------------------------------------- 1. Load ---

def load_pages(path: Path) -> list[tuple[str, str]]:
    """Return [(page_label, text), ...] for one file.

    PDFs give one entry per page and decks one per slide, so every chunk can
    be cited back to an exact page. Files without pages count as page 1.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [(str(i), page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages, 1)]
    if suffix == ".pptx":
        slides = []
        for i, slide in enumerate(Presentation(path).slides, 1):
            texts = [shape.text_frame.text for shape in slide.shapes if shape.has_text_frame]
            slides.append((str(i), "\n".join(texts)))
        return slides
    if suffix == ".docx":
        return [("1", "\n\n".join(p.text for p in Document(path).paragraphs))]
    return [("1", path.read_text(encoding="utf-8", errors="ignore"))]


# --------------------------------------------------------------- 2. Chunk ---

def split_text(
    text: str,
    count_tokens: Callable[[str], int],
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Recursive chunker: ~chunk_size tokens per chunk, ~overlap tokens shared with the previous one."""
    pieces = _split_into_pieces(text, count_tokens, chunk_size, SEPARATORS)

    chunks: list[str] = []
    current: list[tuple[str, int]] = []  # (piece, token_count)
    current_tokens = 0
    for piece in pieces:
        n = count_tokens(piece)
        if current and current_tokens + n > chunk_size:
            chunks.append("".join(p for p, _ in current).strip())
            # Keep the tail of this chunk as the start of the next one (the overlap).
            while current and current_tokens > overlap:
                current_tokens -= current.pop(0)[1]
        current.append((piece, n))
        current_tokens += n
    if current:
        chunks.append("".join(p for p, _ in current).strip())
    return [c for c in chunks if c]


def _split_into_pieces(text, count_tokens, chunk_size, separators) -> list[str]:
    """Cut text into pieces that each fit in one chunk, using the largest separator possible."""
    if count_tokens(text) <= chunk_size or not separators:
        return [text]
    separator, smaller = separators[0], separators[1:]
    if separator not in text:
        return _split_into_pieces(text, count_tokens, chunk_size, smaller)
    parts = text.split(separator)
    parts = [p + separator for p in parts[:-1]] + [parts[-1]]  # keep the separator with its text
    pieces = []
    for part in parts:
        pieces.extend(_split_into_pieces(part, count_tokens, chunk_size, smaller))
    return pieces


def build_chunks(corpus_dir: Path) -> list[dict]:
    """Every chunk of every supported file, with the metadata we need for citations."""
    chunks = []
    files = sorted(p for p in corpus_dir.rglob("*") if p.suffix.lower() in SUPPORTED_FILES)
    for path in files:
        for page, text in load_pages(path):
            pieces = split_text(text, count_tokens, config.CHUNK_SIZE_TOKENS, config.CHUNK_OVERLAP_TOKENS)
            for n, piece in enumerate(pieces):
                chunks.append({
                    "id": f"{path.name}:{page}:{n}",
                    "text": piece,
                    "source": path.name,
                    "page": page,
                })
    return chunks


# ------------------------------------------------------- 3. Embed + store ---

def ingest(show: int = 0) -> int:
    chunks = build_chunks(config.CORPUS_DIR)
    if not chunks:
        raise SystemExit(f"No supported files found in {config.CORPUS_DIR}")

    for chunk in chunks[:show]:
        print(f"--- {chunk['id']}  ({count_tokens(chunk['text'])} tokens)")
        print(chunk["text"][:600], "\n")

    collection = get_collection(reset=True)
    batch = 256
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        collection.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            embeddings=embed_passages([c["text"] for c in part]),
            metadatas=[{"source": c["source"], "page": c["page"], "chunk_id": c["id"]} for c in part],
        )
    print(f"Indexed {len(chunks)} chunks from {config.CORPUS_DIR} into Chroma ({config.CHROMA_DIR}).")
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Chroma index from data/corpus")
    parser.add_argument("--show", type=int, default=0, help="print the first N chunks")
    ingest(show=parser.parse_args().show)
