# DocuChat — a basic RAG app with LangChain

Chat with your own documents (PDF, TXT, Markdown). Answers are grounded in the uploaded files and every reply shows the source chunks it was based on.

**Stack:** LangChain (LCEL) · Weaviate Cloud (it creates the embeddings, so no PyTorch) · OpenRouter (free LLMs) · FastAPI · Next.js (App Router) + Tailwind · deployed on Vercel

> The focus of this project is the **RAG engine** in `backend/app/rag/`. The API and UI are thin layers on top of it.

---

## How RAG works (the 5 steps)

```
 INDEXING (once per file)                         QUERYING (every question)
 ───────────────────────                          ─────────────────────────
 1. LOAD   file -> Documents                      question
 2. SPLIT  Documents -> chunks                       │ (DB embeds it)
 3+4. EMBED + STORE                                  ▼
      text -> Weaviate  ◄─────────────────────  4. RETRIEVE top-k similar chunks
      (Weaviate makes the vectors)                   │
                                                     ▼
                                              5. GENERATE  prompt(context + question) -> LLM -> answer + sources
```

Each step has its own small file so you can read them in order:

| Step | File | What to learn there |
|------|------|---------------------|
| 1. Load | `backend/app/rag/loader.py` | Document objects and metadata |
| 2. Split | `backend/app/rag/splitter.py` | chunk size / overlap trade-offs |
| 3+4. Embed + Store | `backend/app/rag/vectorstore.py` | vector DB, server-side embeddings, cosine similarity |
| LLM | `backend/app/rag/models.py` | OpenRouter / OpenAI setup |
| 4+5. Retrieve + Generate | `backend/app/rag/chain.py` | LCEL chain, prompt grounding, citations |
| Glue | `backend/app/rag/engine.py` | the `RAGEngine` class used by API and CLI |

## Project structure

```
RAG/
├── backend/
│   ├── app/
│   │   ├── rag/            # <-- the RAG engine
│   │   ├── main.py         # FastAPI routes (Vercel's entrypoint)
│   │   ├── schemas.py      # request/response models
│   │   ├── config.py       # settings from environment variables
│   │   └── cli.py          # terminal playground
│   ├── sample_docs/what_is_rag.md
│   ├── requirements.txt
│   └── .env.example
└── frontend/               # Next.js app
    └── src/{app,components,lib}
```

## Getting started locally (Windows / PowerShell)

You need two free accounts: **Weaviate Cloud** (the vector database) and **OpenRouter** (the LLM).

### 1. Backend

Requires Python 3.10+.

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env`:

- **Weaviate:** create a free cluster at https://console.weaviate.cloud and set `WEAVIATE_URL` (the REST endpoint) and `WEAVIATE_API_KEY`. The collection is created automatically on first start.
- **OpenRouter (default, free):** create a key at https://openrouter.ai/keys and set `OPENROUTER_API_KEY`. `LLM_MODEL` defaults to `meta/muse-ember-1.1:free`. Free model IDs end in `:free`; browse https://openrouter.ai/models (filter by Free) and swap the ID if one disappears. Free models allow about 20 requests/minute and 50/day. If your country is blocked by a model's host, set `OPENROUTER_IGNORE_PROVIDERS=meta`.
- **OpenAI (optional):** `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`, `LLM_MODEL=gpt-4o-mini`

**Try the engine in the terminal first (recommended):**

```powershell
python -m app.cli info
python -m app.cli ingest sample_docs/what_is_rag.md
python -m app.cli search "why do we chunk documents?"   # retrieval only, shows scores
python -m app.cli ask "why do we chunk documents?"      # full RAG
```

`search` vs `ask` is the key learning trick: if `search` returns the right chunks but `ask` answers badly, the problem is the prompt/LLM. If `search` returns the wrong chunks, the problem is chunking or embeddings.

**Start the API:**

```powershell
uvicorn app.main:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

### 2. Frontend

```powershell
cd frontend
copy .env.local.example .env.local
npm install
npm run dev
```

Open http://localhost:3000, upload a file, and ask questions.

## Deploying on Vercel (free Hobby plan)

The repo holds two apps, so create **two Vercel projects** from the same GitHub repo.

**1. Backend project**
- Import the repo, set **Root Directory** to `backend`. Vercel detects FastAPI from `app/main.py` and uses `.python-version` (3.12).
- Add environment variables: `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `OPENROUTER_API_KEY`, and `CORS_ORIGINS` (use a placeholder for now). Optionally `LLM_MODEL` and the others from `.env.example`.
- Deploy, then open `https://<backend>.vercel.app/health`. It should return `"status": "ok"`.

**2. Frontend project**
- Import the same repo, set **Root Directory** to `frontend`.
- Add `NEXT_PUBLIC_API_URL` = your backend URL (no trailing slash), then deploy. Next.js bakes `NEXT_PUBLIC_*` values in at build time, so redeploy after changing it.

**3. Connect them:** set `CORS_ORIGINS` on the backend project to the frontend's URL (no trailing slash) and redeploy the backend.

Things to know about Vercel:
- The backend runs as a serverless function with a read-only filesystem. That's why nothing is saved to disk: uploads are indexed from a temp folder and only the chunks live in Weaviate.
- Vercel limits request bodies to about 4.5 MB, so larger uploads will be rejected.
- The first request after a quiet period is slower (cold start).
- Free Weaviate Cloud clusters can expire if unused. Open the app now and then.

## API

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/health` | status + configured LLM |
| GET | `/documents` | list indexed documents |
| POST | `/documents` | upload + index a file (multipart `file`) |
| DELETE | `/documents/{name}` | remove a document |
| POST | `/chat` | `{ "question": "...", "top_k": 4 }` -> `{ answer, sources[] }` |

## Experiments to deepen understanding

1. Set `CHUNK_SIZE=300` then `CHUNK_SIZE=2000`, re-upload, ask the same question. What changes in `search` results?
2. Set `CHUNK_OVERLAP=0` and find a question whose answer straddles a chunk boundary.
3. Change `TOP_K` from 1 to 10. When does extra context start hurting?
4. Edit the prompt in `chain.py` to remove the "don't guess" rule and ask something not in your docs.
5. Set `WEAVIATE_EMBEDDING_MODEL=Snowflake/snowflake-arctic-embed-m-v1.5`, run `python -m app.cli reset --yes`, re-index, and compare retrieval scores against the default model.

## Roadmap (next learning steps)

- [ ] Streaming responses (SSE) to the frontend
- [ ] Conversation memory with a history-aware retriever (query rewriting)
- [ ] Hybrid search (BM25 + vectors) and re-ranking
- [ ] Metadata filters (chat with one document only)
- [ ] Evaluation (e.g. RAGAS) to measure retrieval and answer quality
- [ ] OCR for scanned PDFs, more file types

## Notes

- All indexed data lives in Weaviate; nothing is stored locally. `python -m app.cli reset --yes` wipes it.
- Re-uploading a file with the same name replaces its previous chunks.
