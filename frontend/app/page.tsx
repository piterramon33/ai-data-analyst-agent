"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Conversation } from "@/components/Conversation";
import { ResultPanel } from "@/components/ResultPanel";
import { SourcePanel } from "@/components/SourcePanel";
import { api, API_URL, ApiError, streamChat, type AppConfig, type Source } from "@/lib/api";
import { applyEvent, newTurn, type Turn } from "@/lib/turns";

export default function Home() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    Promise.all([api.config(), api.sources()])
      .then(([cfg, list]) => {
        setConfig(cfg);
        setSources(list);
        setActiveId(list.find((s) => s.id === "sample")?.id ?? list[0]?.id ?? null);
      })
      .catch((err: Error) => setLoadError(err.message));
  }, []);

  const active = sources.find((s) => s.id === activeId) ?? null;
  const selected = turns.find((t) => t.id === selectedId) ?? turns[turns.length - 1] ?? null;

  const switchSource = useCallback((id: string | null) => {
    setActiveId(id);
    setTurns([]);
    setSelectedId(null);
    setConversationId(null);
  }, []);

  const updateTurn = (id: string, change: (turn: Turn) => Turn) =>
    setTurns((all) => all.map((t) => (t.id === id ? change(t) : t)));

  async function ask(question: string) {
    if (!activeId || running) return;
    const turn = newTurn(question);
    setTurns((all) => [...all, turn]);
    setSelectedId(turn.id);
    setRunning(true);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await streamChat(
        { question, source_id: activeId, conversation_id: conversationId },
        (event) => {
          if (event.type === "conversation") setConversationId(event.conversation_id);
          else updateTurn(turn.id, (t) => applyEvent(t, event));
        },
        controller.signal,
      );
    } catch (err) {
      if (!controller.signal.aborted) {
        const message =
          err instanceof ApiError ? err.message : `Something went wrong: ${String(err)}`;
        updateTurn(turn.id, (t) => ({ ...t, status: "error", error: message }));
      }
    } finally {
      // A stream that ends without a "done" event (stopped, or cut off) is not left spinning.
      const reason = controller.signal.aborted
        ? "Stopped before an answer."
        : "The answer stream ended early.";
      updateTurn(turn.id, (t) =>
        t.status === "running" ? { ...t, status: "error", error: t.error ?? reason } : t,
      );
      setRunning(false);
      abortRef.current = null;
    }
  }

  return (
    <div className="flex h-full flex-col">
      <header className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-rule bg-sheet px-5 py-3">
        <p className="font-serif text-lg font-semibold tracking-tight">AI Data Analyst</p>
        {config && (
          <p className="text-xs text-graphite">
            {config.demo_mode ? "Offline demo model" : `${config.provider}, ${config.model}`}
          </p>
        )}
        <a
          href={`${API_URL}/docs`}
          target="_blank"
          rel="noreferrer"
          className="ml-auto text-xs text-prussian hover:underline"
        >
          API docs
        </a>
      </header>

      {config?.demo_mode && (
        <div
          role="note"
          className="border-b border-marker bg-marker-soft px-5 py-2 text-[0.8rem] leading-snug"
        >
          <strong className="font-semibold">Demo mode.</strong>{" "}
          {config.notice ??
            "Answers come from a scripted offline model that only knows the example questions."}
        </div>
      )}

      {loadError ? (
        <main className="flex flex-1 items-start justify-center p-10">
          <div role="alert" className="max-w-lg rounded-lg border border-alarm/40 bg-sheet p-6">
            <h1 className="font-serif text-xl font-semibold">The analyst can&apos;t reach its API</h1>
            <p className="mt-2 text-sm text-graphite">{loadError}</p>
            <p className="mt-3 text-sm text-graphite">
              From the <code className="font-mono text-xs">backend</code> folder run{" "}
              <code className="font-mono text-xs">uv run uvicorn app.main:app --port 8000</code>,
              or start everything with <code className="font-mono text-xs">docker compose up</code>.
            </p>
          </div>
        </main>
      ) : (
        <main className="grid min-h-0 flex-1 grid-cols-1 overflow-y-auto lg:grid-cols-[minmax(22rem,1fr)_minmax(0,1.15fr)_17rem] lg:overflow-hidden">
          <SourcePanel
            sources={sources}
            activeId={activeId}
            limits={config?.limits ?? null}
            disabled={running}
            onSelect={switchSource}
            onAdded={(source) => {
              setSources((all) => [...all.filter((s) => s.id !== source.id), source]);
              switchSource(source.id);
            }}
            onRemoved={(id) => {
              const rest = sources.filter((s) => s.id !== id);
              setSources(rest);
              if (id === activeId) switchSource(rest[0]?.id ?? null);
            }}
          />
          <Conversation
            turns={turns}
            selectedId={selected?.id ?? null}
            sourceLabel={active?.label ?? null}
            examples={active?.id === "sample" ? (config?.example_questions ?? []) : []}
            running={running}
            onAsk={ask}
            onStop={() => abortRef.current?.abort()}
            onSelect={setSelectedId}
          />
          <ResultPanel turn={selected} />
        </main>
      )}
    </div>
  );
}
