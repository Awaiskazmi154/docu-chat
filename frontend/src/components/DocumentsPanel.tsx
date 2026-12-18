"use client";

import { useRef, useState } from "react";
import { deleteDocument, uploadDocument, type DocInfo } from "@/lib/api";

type Props = {
  docs: DocInfo[];
  onChanged: () => Promise<void> | void;
};

export default function DocumentsPanel({ docs, onChanged }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleFiles(files: FileList | null) {
    if (!files?.length) return;
    setBusy(true);
    setError(null);
    try {
      for (const file of Array.from(files)) {
        await uploadDocument(file);
      }
      await onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  async function handleDelete(name: string) {
    setError(null);
    try {
      await deleteDocument(name);
      await onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete failed");
    }
  }

  return (
    <aside className="flex h-full flex-col gap-4 border-r border-zinc-800 bg-zinc-950 p-4">
      <div>
        <h1 className="text-lg font-semibold text-zinc-100">DocuChat</h1>
        <p className="text-xs text-zinc-500">RAG with LangChain · FastAPI · Next.js</p>
      </div>

      <button
        onClick={() => inputRef.current?.click()}
        disabled={busy}
        className="rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
      >
        {busy ? "Indexing…" : "Upload documents"}
      </button>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".pdf,.txt,.md"
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />
      <p className="-mt-2 text-xs text-zinc-500">PDF, TXT or Markdown</p>

      {error && (
        <p className="rounded-md border border-red-900 bg-red-950/50 p-2 text-xs text-red-300">
          {error}
        </p>
      )}

      <div className="flex-1 overflow-y-auto">
        <h2 className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500">
          Indexed documents ({docs.length})
        </h2>
        {docs.length === 0 ? (
          <p className="text-sm text-zinc-600">Nothing indexed yet.</p>
        ) : (
          <ul className="space-y-2">
            {docs.map((d) => (
              <li
                key={d.name}
                className="flex items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="truncate text-sm text-zinc-200" title={d.name}>
                    {d.name}
                  </p>
                  <p className="text-xs text-zinc-500">{d.chunks} chunks</p>
                </div>
                <button
                  onClick={() => handleDelete(d.name)}
                  className="text-xs text-zinc-500 transition hover:text-red-400"
                  aria-label={`Delete ${d.name}`}
                >
                  ✕
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </aside>
  );
}
