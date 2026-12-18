"""FastAPI layer — a thin HTTP wrapper around the RAGEngine."""

import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.rag import get_engine
from app.rag.loader import SUPPORTED_EXTENSIONS
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentInfo,
)

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Warm up: connects to the vector store once at startup, not on the first request.
    get_engine()
    yield
    get_engine().backend.close()  # release the cloud DB connection on shutdown


app = FastAPI(title="DocuChat RAG API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "vector_store": "weaviate",
    }


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return get_engine().list_documents()


@app.post("/documents", response_model=DocumentInfo)
def upload_document(file: UploadFile = File(...)):
    name = Path(file.filename or "").name  # strips any directory parts
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    # Vercel's filesystem is read-only except for temp space, and we don't need to keep
    # the file: only its chunks (stored in Weaviate) matter. So index it from a temp dir.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / name
        with dest.open("wb") as out:
            shutil.copyfileobj(file.file, out)

        try:
            chunks = get_engine().ingest_file(dest)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    return DocumentInfo(name=name, chunks=chunks)


@app.delete("/documents/{name}", response_model=DeleteResponse)
def delete_document(name: str):
    removed = get_engine().delete_document(name)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document '{name}' not found")
    return DeleteResponse(deleted=name, chunks_removed=removed)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        return get_engine().ask(req.question, k=req.top_k)
    except RuntimeError as e:  # e.g. missing API key / unknown provider
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:  # provider errors (bad key, rate limit, Ollama down...)
        msg = str(e)
        low = msg.lower()
        if "not available in your region" in low:
            raise HTTPException(
                status_code=503,
                detail=(
                    "This model's host blocks your region. Add that host's slug to "
                    "OPENROUTER_IGNORE_PROVIDERS in backend/.env, or set "
                    "LLM_MODEL=openrouter/free, then restart the server. Details: " + msg
                ),
            )
        if "provider returned error" in low:
            raise HTTPException(
                status_code=503,
                detail=(
                    "The upstream host of this free model failed (not your code or key). "
                    "Try again in a minute, or set LLM_MODEL=openrouter/free in backend/.env "
                    "and restart the server. Details: " + msg
                ),
            )
        if "429" in msg or "rate limit" in low:
            raise HTTPException(
                status_code=429,
                detail=(
                    "The free model is rate-limited right now (OpenRouter free models allow "
                    "20 requests/min and a daily cap). Wait a bit, or switch LLM_MODEL / "
                    "LLM_PROVIDER in backend/.env."
                ),
            )
        raise HTTPException(status_code=502, detail=f"LLM request failed: {msg}")
