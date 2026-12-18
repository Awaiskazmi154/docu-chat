"use client";

import { useEffect, useRef, useState } from "react";
import { askQuestion, type Source } from "@/lib/api";

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  isError?: boolean;
};

export default function ChatPanel({ hasDocs }: { hasDocs: boolean }) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function send() {
    const question = input.trim();
    if (!question || loading) return;

    setMessages((m) => [...m, { role: "user", content: question }]);
    setInput("");
    setLoading(true);

    try {
      const res = await askQuestion(question);
      setMessages((m) => [
        ...m,
        { role: "assistant", content: res.answer, sources: res.sources },
      ]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          content: e instanceof Error ? e.message : "Something went wrong",
          isError: true,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="flex h-full flex-col">
      <div className="flex-1 space-y-6 overflow-y-auto p-6">
        {messages.length === 0 && (
          <div className="mx-auto mt-24 max-w-md text-center">
            <h2 className="text-xl font-semibold text-zinc-100">Ask your documents anything</h2>
            <p className="mt-2 text-sm text-zinc-500">
              {hasDocs
                ? "Answers are generated from the most relevant chunks of your files, with sources shown below each reply."
                : "Upload a PDF, TXT or Markdown file on the left to get started."}
            </p>
          </div>
        )}

        {messages.map((m, i) => (
          <div key={i} className={m.role === "user" ? "flex justify-end" : "flex justify-start"}>
            <div
              className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                m.role === "user"
                  ? "bg-indigo-600 text-white"
                  : m.isError
                  ? "border border-red-900 bg-red-950/50 text-red-300"
                  : "border border-zinc-800 bg-zinc-900 text-zinc-200"
              }`}
            >
              <p className="whitespace-pre-wrap">{m.content}</p>

              {m.sources && m.sources.length > 0 && (
                <details className="mt-3 border-t border-zinc-800 pt-2">
                  <summary className="cursor-pointer text-xs text-zinc-400 hover:text-zinc-200">
                    {m.sources.length} sources
                  </summary>
                  <ol className="mt-2 space-y-2">
                    {m.sources.map((s, j) => (
                      <li key={j} className="rounded-lg bg-zinc-950 p-2 text-xs text-zinc-400">
                        <p className="mb-1 font-medium text-zinc-300">
                          [{j + 1}] {s.source}
                          {s.page ? ` · page ${s.page}` : ""}
                        </p>
                        <p className="whitespace-pre-wrap">{s.snippet}…</p>
                      </li>
                    ))}
                  </ol>
                </details>
              )}
            </div>
          </div>
        ))}

        {loading && (
          <div className="flex justify-start">
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900 px-4 py-3 text-sm text-zinc-500">
              Searching documents and thinking…
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <div className="border-t border-zinc-800 p-4">
        <div className="mx-auto flex max-w-3xl gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && send()}
            placeholder="Ask a question about your documents…"
            className="flex-1 rounded-lg border border-zinc-800 bg-zinc-900 px-4 py-2 text-sm text-zinc-100 placeholder-zinc-600 outline-none focus:border-indigo-500"
          />
          <button
            onClick={send}
            disabled={loading || !input.trim()}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
          >
            Send
          </button>
        </div>
      </div>
    </section>
  );
}
