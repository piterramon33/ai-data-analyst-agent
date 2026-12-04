"use client";

import { useEffect, useRef, useState } from "react";
import { Markdown } from "./Markdown";
import { toolLabel, type TraceItem, type Turn } from "@/lib/turns";

type Props = {
  turns: Turn[];
  selectedId: string | null;
  sourceLabel: string | null;
  examples: string[];
  running: boolean;
  onAsk: (question: string) => void;
  onStop: () => void;
  onSelect: (id: string) => void;
};

export function Conversation({
  turns,
  selectedId,
  sourceLabel,
  examples,
  running,
  onAsk,
  onStop,
  onSelect,
}: Props) {
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const lastTurn = turns[turns.length - 1];

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [turns.length, lastTurn?.trace.length, lastTurn?.status]);

  function submit(event?: React.FormEvent) {
    event?.preventDefault();
    const question = draft.trim();
    if (!question || running || !sourceLabel) return;
    onAsk(question);
    setDraft("");
  }

  return (
    <section className="flex h-[85vh] flex-col border-t border-rule lg:order-1 lg:h-auto lg:min-h-0 lg:border-t-0" aria-label="Conversation">
      <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto px-6 py-6">
        {turns.length === 0 ? (
          <EmptyState
            sourceLabel={sourceLabel}
            examples={examples}
            onPick={(q) => !running && sourceLabel && onAsk(q)}
          />
        ) : (
          <ol className="space-y-7">
            {turns.map((turn) => (
              <TurnView
                key={turn.id}
                turn={turn}
                selected={turn.id === selectedId}
                onSelect={() => onSelect(turn.id)}
              />
            ))}
          </ol>
        )}
        <div ref={endRef} />
      </div>

      <form onSubmit={submit} className="border-t border-rule bg-sheet px-4 py-3">
        <label htmlFor="question" className="sr-only">
          Your question
        </label>
        <div className="flex items-end gap-2 rounded-lg border border-rule bg-white px-3 py-2 focus-within:border-prussian">
          <textarea
            id="question"
            rows={2}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder={
              sourceLabel ? `Ask a question about ${sourceLabel}` : "Add a data source to start"
            }
            disabled={!sourceLabel}
            className="max-h-40 min-h-[2.75rem] flex-1 resize-none bg-transparent text-[0.95rem] leading-6 outline-none placeholder:text-graphite/70"
          />
          {running ? (
            <button
              type="button"
              onClick={onStop}
              className="rounded-md border border-rule px-3 py-1.5 text-sm font-medium hover:border-alarm hover:text-alarm"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!draft.trim() || !sourceLabel}
              className="rounded-md bg-prussian px-4 py-1.5 text-sm font-medium text-white hover:bg-prussian-deep disabled:opacity-40"
            >
              Ask
            </button>
          )}
        </div>
        <p className="mt-1.5 px-1 text-[0.7rem] text-graphite">
          Enter to ask, Shift+Enter for a new line. Queries are read-only.
        </p>
      </form>
    </section>
  );
}

function EmptyState({
  sourceLabel,
  examples,
  onPick,
}: {
  sourceLabel: string | null;
  examples: string[];
  onPick: (question: string) => void;
}) {
  return (
    <div className="mx-auto max-w-xl pt-6">
      <h1 className="font-serif text-[2rem] leading-tight font-semibold tracking-tight">
        What do you want to know?
      </h1>
      <p className="mt-2 max-w-md text-[0.95rem] text-graphite">
        Ask in plain English. The analyst writes the SQL and Python, runs them read-only, and
        shows you the numbers, the code and a chart.
      </p>
      {sourceLabel && examples.length > 0 && (
        <div className="mt-7">
          <h2 className="text-xs font-semibold text-graphite">Try one about {sourceLabel}</h2>
          <ul className="mt-2 space-y-1.5">
            {examples.map((question) => (
              <li key={question}>
                <button
                  type="button"
                  onClick={() => onPick(question)}
                  className="w-full rounded-md border border-rule bg-sheet px-3.5 py-2.5 text-left text-sm hover:border-prussian hover:text-prussian"
                >
                  {question}
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function TurnView({
  turn,
  selected,
  onSelect,
}: {
  turn: Turn;
  selected: boolean;
  onSelect: () => void;
}) {
  const running = turn.status === "running";
  const lastTool = [...turn.trace].reverse().find((t) => t.kind === "tool");
  return (
    <li>
      <p className="text-[1.05rem] font-semibold leading-snug">{turn.question}</p>
      <ol className="mt-2.5 space-y-1 border-l-2 border-rule pl-3.5" aria-label="Analysis steps">
        {turn.trace.map((item, index) => (
          <TraceLine key={index} item={item} live={running && item === lastTool} />
        ))}
        {running && turn.trace.length === 0 && (
          <li className="text-sm text-graphite">
            <span className="marker-live px-0.5">Reading the question</span>
          </li>
        )}
      </ol>
      {turn.answer && (
        <button
          type="button"
          onClick={onSelect}
          aria-pressed={selected}
          className={`mt-3 block w-full rounded-lg border bg-sheet px-4 pt-3 pb-1 text-left transition-colors ${
            selected ? "border-prussian" : "border-rule hover:border-graphite"
          }`}
        >
          <Markdown text={turn.answer} className="text-[0.98rem]" />
          <span className="mb-2 block text-xs text-prussian">
            {selected ? "Shown in the results panel" : "Show the SQL, table and chart"}
          </span>
        </button>
      )}
      {turn.status === "error" && turn.error && !turn.answer && (
        <p role="alert" className="mt-3 rounded-md bg-alarm-soft px-3 py-2 text-sm text-alarm">
          {turn.error}
        </p>
      )}
    </li>
  );
}

function TraceLine({ item, live }: { item: TraceItem; live: boolean }) {
  if (item.kind === "thinking" || item.kind === "message") {
    return (
      <li className="line-clamp-3 text-[0.82rem] leading-snug text-graphite italic" title={item.text}>
        {item.text}
      </li>
    );
  }
  if (item.kind === "error") {
    return <li className="text-sm text-alarm">{item.text}</li>;
  }
  const running = item.status === "running";
  return (
    <li className="relative flex items-baseline gap-2 text-sm">
      <span
        aria-hidden
        className={`w-3 shrink-0 text-center text-xs ${
          item.status === "failed" ? "text-alarm" : running ? "text-ink" : "text-sage"
        }`}
      >
        {item.status === "failed" ? "✕" : running ? "•" : "✓"}
      </span>
      <span className={`shrink-0 px-0.5 whitespace-nowrap ${live && running ? "marker-live" : ""}`}>
        {toolLabel(item.name, running, item.args)}
      </span>
      {item.summary && (
        <span
          className={`min-w-0 truncate text-xs ${item.status === "failed" ? "text-alarm" : "text-graphite"}`}
          title={item.summary}
        >
          {item.summary}
        </span>
      )}
      <span className="sr-only">{running ? "running" : item.status}</span>
    </li>
  );
}
