"""STEP 1 — LOAD

Turn a file on disk into LangChain `Document` objects.
A Document is just: page_content (str) + metadata (dict).

PDFs produce one Document per page; text/markdown files produce one Document.
"""

from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_file(path: Path) -> list[Document]:
    ext = path.suffix.lower()

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        # "page" is 0-indexed here; it is made human-friendly below.
        docs = [
            Document(page_content=page.extract_text() or "", metadata={"page": i})
            for i, page in enumerate(reader.pages)
        ]
    elif ext in {".txt", ".md"}:
        docs = [Document(page_content=path.read_text(encoding="utf-8"))]
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    # Normalise metadata so we always know where a piece of text came from.
    for doc in docs:
        page = doc.metadata.get("page")
        doc.metadata = {"source_name": path.name}
        if page is not None:
            doc.metadata["page"] = int(page) + 1  # 1-indexed

    return docs
