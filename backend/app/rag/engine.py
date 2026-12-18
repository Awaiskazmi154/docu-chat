"""RAGEngine — ties all the steps together behind a small, clean API.

    ingest_file()      : load -> split -> (database embeds) -> store
    search()           : retrieval only (no LLM) — great for debugging
    ask()              : retrieve -> prompt -> LLM -> answer + sources
    list_documents()   / delete_document() / reset()

The engine talks to a `WeaviateBackend` (see vectorstore.py): the vector database
creates the embeddings, so the engine needs no embedding library and no local disk.
"""

from functools import lru_cache
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings
from app.rag.chain import build_rag_chain
from app.rag.loader import load_file
from app.rag.models import get_llm
from app.rag.splitter import split_documents
from app.rag.vectorstore import WeaviateBackend, get_backend

SNIPPET_CHARS = 300


class RAGEngine:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.backend: WeaviateBackend = get_backend()
        self._llm: BaseChatModel | None = None

    @property
    def llm(self) -> BaseChatModel:
        # Created lazily so the app (and ingestion) works even before an API key is set.
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    # ---------- Indexing ----------

    def ingest_file(self, path: Path) -> int:
        """Load, chunk and store a file (the database embeds it). Returns the chunk count."""
        docs = load_file(path)
        chunks = split_documents(docs)
        if not chunks:
            raise ValueError(
                "No text could be extracted (scanned PDFs need OCR, which isn't supported yet)."
            )

        # Re-uploading a file replaces its old chunks instead of duplicating them.
        self.delete_document(path.name)

        ids = [f"{c.metadata['source_name']}::{c.metadata['chunk_index']}" for c in chunks]
        self.backend.add(chunks, ids)
        return len(chunks)

    def list_documents(self) -> list[dict]:
        counts = self.backend.list_documents()
        return [{"name": name, "chunks": n} for name, n in sorted(counts.items())]

    def delete_document(self, name: str) -> int:
        return self.backend.delete_document(name)

    def is_empty(self) -> bool:
        return self.backend.is_empty()

    def reset(self) -> None:
        """Delete everything in the vector store."""
        self.backend.reset()

    # ---------- Querying ----------

    def search(self, question: str, k: int | None = None) -> list[dict]:
        """Retrieval only. Shows what the vector DB considers most relevant.

        Scores are similarity (higher = closer).
        """
        k = k or self.settings.top_k
        return [
            {
                "score": round(score, 4),
                "source": doc.metadata.get("source_name"),
                "page": doc.metadata.get("page"),
                "text": doc.page_content,
            }
            for doc, score in self.backend.search(question, k)
        ]

    def ask(self, question: str, k: int | None = None) -> dict:
        if self.is_empty():
            return {
                "answer": "There are no documents yet. Upload a PDF, .txt or .md file first.",
                "sources": [],
            }

        retriever = self.backend.retriever(k or self.settings.top_k)
        chain = build_rag_chain(retriever, self.llm)
        result = chain.invoke(question)

        sources = [
            {
                "source": doc.metadata.get("source_name", "unknown"),
                "page": doc.metadata.get("page"),
                "snippet": doc.page_content[:SNIPPET_CHARS],
            }
            for doc in result["docs"]
        ]
        return {"answer": result["answer"], "sources": sources}


@lru_cache
def get_engine() -> RAGEngine:
    return RAGEngine()
