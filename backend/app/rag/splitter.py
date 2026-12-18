"""STEP 2 — SPLIT (chunking)

Why chunk? Embedding models and LLM prompts have limited size, and a small,
focused chunk matches a question much better than a whole 50-page document.

- chunk_size    : max characters per chunk
- chunk_overlap : characters shared between neighbouring chunks, so a sentence
                  cut at a boundary still appears whole in at least one chunk

RecursiveCharacterTextSplitter tries to split on paragraphs first, then lines,
then sentences/words — keeping related text together as long as possible.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings


def split_documents(docs: list[Document]) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    # Give every chunk a stable index per source file (used to build unique IDs).
    counters: dict[str, int] = {}
    for chunk in chunks:
        name = chunk.metadata["source_name"]
        chunk.metadata["chunk_index"] = counters.get(name, 0)
        counters[name] = counters.get(name, 0) + 1

    return chunks
