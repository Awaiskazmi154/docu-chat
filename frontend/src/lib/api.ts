const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Source = { source: string; page: number | null; snippet: string };
export type ChatResult = { answer: string; sources: Source[] };
export type DocInfo = { name: string; chunks: number };

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed (${res.status})`);
  }
  return res.json();
}

export function listDocuments(): Promise<DocInfo[]> {
  return fetch(`${API_URL}/documents`, { cache: "no-store" }).then((r) => handle<DocInfo[]>(r));
}

export function uploadDocument(file: File): Promise<DocInfo> {
  const form = new FormData();
  form.append("file", file);
  return fetch(`${API_URL}/documents`, { method: "POST", body: form }).then((r) =>
    handle<DocInfo>(r)
  );
}

export function deleteDocument(name: string): Promise<{ deleted: string; chunks_removed: number }> {
  return fetch(`${API_URL}/documents/${encodeURIComponent(name)}`, { method: "DELETE" }).then(
    (r) => handle(r)
  );
}

export function askQuestion(question: string): Promise<ChatResult> {
  return fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  }).then((r) => handle<ChatResult>(r));
}
