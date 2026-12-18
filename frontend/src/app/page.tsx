"use client";

import { useCallback, useEffect, useState } from "react";
import ChatPanel from "@/components/ChatPanel";
import DocumentsPanel from "@/components/DocumentsPanel";
import { listDocuments, type DocInfo } from "@/lib/api";

export default function Home() {
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setDocs(await listDocuments());
      setApiError(null);
    } catch {
      setApiError("Can't reach the backend. Is it running on http://localhost:8000 ?");
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return (
    <main className="grid h-screen grid-cols-[280px_1fr]">
      <DocumentsPanel docs={docs} onChanged={refresh} />
      <div className="flex min-h-0 flex-col">
        {apiError && (
          <div className="border-b border-red-900 bg-red-950/50 px-4 py-2 text-xs text-red-300">
            {apiError}
          </div>
        )}
        <div className="min-h-0 flex-1">
          <ChatPanel hasDocs={docs.length > 0} />
        </div>
      </div>
    </main>
  );
}
