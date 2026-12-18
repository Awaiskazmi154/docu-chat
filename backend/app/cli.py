"""Terminal playground for the RAG engine (no server or frontend needed).

Run from the `backend/` folder:

    python -m app.cli ingest sample_docs/what_is_rag.md
    python -m app.cli list
    python -m app.cli search "why do we chunk documents?"   # retrieval only, shows scores
    python -m app.cli ask "why do we chunk documents?"      # full RAG (needs an LLM)
    python -m app.cli delete what_is_rag.md
    python -m app.cli reset --yes                            # wipe the active vector store
"""

import argparse
import atexit
from pathlib import Path

from app.rag import get_engine


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuChat RAG playground")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="Index a .pdf/.txt/.md file")
    p.add_argument("path")

    sub.add_parser("list", help="List indexed documents")

    sub.add_parser("info", help="Show which vector store is active")

    p = sub.add_parser("search", help="Retrieval only (no LLM), shows similarity scores")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=None)

    p = sub.add_parser("ask", help="Full RAG answer with sources")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=None)

    p = sub.add_parser("delete", help="Remove a document from the index")
    p.add_argument("name")

    p = sub.add_parser("reset", help="Delete ALL indexed data in the active vector store")
    p.add_argument("--yes", action="store_true", help="confirm the deletion")

    args = parser.parse_args()
    engine = get_engine()
    atexit.register(engine.backend.close)  # close the DB connection cleanly on exit

    if args.cmd == "ingest":
        n = engine.ingest_file(Path(args.path))
        print(f"Indexed {Path(args.path).name}: {n} chunks")

    elif args.cmd == "info":
        print(f"vector store : {engine.backend.name}")
        print(f"documents    : {len(engine.list_documents())}")
        print(f"empty        : {engine.is_empty()}")

    elif args.cmd == "list":
        docs = engine.list_documents()
        if not docs:
            print("No documents indexed.")
        for d in docs:
            print(f"- {d['name']}  ({d['chunks']} chunks)")

    elif args.cmd == "search":
        for i, r in enumerate(engine.search(args.question, args.k), start=1):
            page = f", p.{r['page']}" if r["page"] else ""
            print(f"\n[{i}] score={r['score']}  {r['source']}{page}")
            print(r["text"][:400].strip())

    elif args.cmd == "ask":
        result = engine.ask(args.question, args.k)
        print("\n" + result["answer"])
        print("\nSources:")
        for i, s in enumerate(result["sources"], start=1):
            page = f", p.{s['page']}" if s["page"] else ""
            print(f"  [{i}] {s['source']}{page}")

    elif args.cmd == "delete":
        print(f"Removed {engine.delete_document(args.name)} chunks")

    elif args.cmd == "reset":
        if not args.yes:
            print(f"This deletes ALL data in the '{engine.backend.name}' store. Re-run with --yes.")
        else:
            engine.reset()
            print(f"Reset the '{engine.backend.name}' store.")


if __name__ == "__main__":
    main()
