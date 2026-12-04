"use client";

import { useRef, useState } from "react";
import { api, type Limits, type Source } from "@/lib/api";

type Props = {
  sources: Source[];
  activeId: string | null;
  limits: Limits | null;
  disabled: boolean;
  onSelect: (id: string) => void;
  onAdded: (source: Source) => void;
  onRemoved: (id: string) => void;
};

const KIND_LABEL: Record<string, string> = {
  duckdb: "Files",
  sqlite: "SQLite",
  postgres: "Postgres",
};

const formatCount = (n: number | null) => (n === null ? "" : n.toLocaleString("en-US"));

export function SourcePanel({
  sources,
  activeId,
  limits,
  disabled,
  onSelect,
  onAdded,
  onRemoved,
}: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showConnect, setShowConnect] = useState(false);
  const [url, setUrl] = useState("");
  const [open, setOpen] = useState<Record<string, boolean>>({});

  const active = sources.find((s) => s.id === activeId) ?? null;
  const hasSample = sources.some((s) => s.id === "sample");

  async function run(label: string, action: () => Promise<Source>) {
    setBusy(label);
    setError(null);
    try {
      onAdded(await action());
      return true;
    } catch (err) {
      setError((err as Error).message);
      return false;
    } finally {
      setBusy(null);
    }
  }

  async function onFiles(files: FileList | null) {
    if (!files?.length) return;
    await run("Uploading…", () => api.upload(Array.from(files)));
    if (fileInput.current) fileInput.current.value = "";
  }

  async function onConnect(event: React.FormEvent) {
    event.preventDefault();
    if (!url.trim()) return;
    if (await run("Connecting…", () => api.connect(url.trim()))) {
      setUrl("");
      setShowConnect(false);
    }
  }

  async function onRemove(id: string) {
    setError(null);
    try {
      await api.remove(id);
      onRemoved(id);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  const locked = disabled || busy !== null;

  return (
    <aside className="flex flex-col border-rule bg-paper pb-4 lg:order-3 lg:min-h-0 lg:border-l lg:pb-0" aria-label="Data sources">
      <div className="px-5 pt-5 pb-3">
        <h2 className="text-[0.95rem] font-semibold">Your data</h2>
        <p className="mt-0.5 text-xs text-graphite">
          Pick what to ask about, or add a file or database.
        </p>
      </div>

      <ul className="space-y-1 px-3">
        {sources.map((source) => {
          const selected = source.id === activeId;
          return (
            <li key={source.id} className="group relative">
              <button
                type="button"
                onClick={() => onSelect(source.id)}
                disabled={disabled}
                aria-pressed={selected}
                className={`w-full rounded-md px-3 py-2 text-left transition-colors disabled:cursor-not-allowed ${
                  selected
                    ? "bg-sheet shadow-[inset_3px_0_0_var(--color-prussian)]"
                    : "hover:bg-sheet/60"
                }`}
              >
                <span className="block truncate pr-6 text-sm font-medium">{source.label}</span>
                <span className="block text-xs text-graphite">
                  {KIND_LABEL[source.kind] ?? source.kind}, {source.tables.length}{" "}
                  {source.tables.length === 1 ? "table" : "tables"}
                </span>
              </button>
              {source.id !== "sample" && (
                <button
                  type="button"
                  onClick={() => onRemove(source.id)}
                  disabled={disabled}
                  className="absolute top-2 right-2 rounded px-1.5 text-xs text-graphite opacity-0 group-hover:opacity-100 hover:bg-alarm-soft hover:text-alarm focus-visible:opacity-100"
                  aria-label={`Remove ${source.label}`}
                  title="Remove"
                >
                  ✕
                </button>
              )}
            </li>
          );
        })}
      </ul>

      <div className="mt-3 flex flex-wrap gap-2 px-5">
        <input
          ref={fileInput}
          type="file"
          multiple
          accept=".csv,.tsv,.txt,.xlsx,.xlsm,.xls"
          className="sr-only"
          id="upload-input"
          onChange={(e) => onFiles(e.target.files)}
          disabled={locked}
        />
        <label
          htmlFor="upload-input"
          className={`cursor-pointer rounded-md bg-prussian px-3 py-1.5 text-xs font-medium text-white hover:bg-prussian-deep ${
            locked ? "pointer-events-none opacity-50" : ""
          }`}
        >
          Upload CSV or Excel
        </label>
        {limits?.allow_database_urls !== false && (
          <button
            type="button"
            onClick={() => setShowConnect((v) => !v)}
            disabled={locked}
            aria-expanded={showConnect}
            className="rounded-md border border-rule bg-sheet px-3 py-1.5 text-xs font-medium hover:border-graphite disabled:opacity-50"
          >
            Connect a database
          </button>
        )}
        {!hasSample && (
          <button
            type="button"
            onClick={() => run("Loading…", api.loadSample)}
            disabled={locked}
            className="rounded-md border border-rule bg-sheet px-3 py-1.5 text-xs font-medium hover:border-graphite disabled:opacity-50"
          >
            Load sample data
          </button>
        )}
      </div>

      {showConnect && (
        <form onSubmit={onConnect} className="mx-5 mt-3 space-y-2 rounded-md border border-rule bg-sheet p-3">
          <label htmlFor="db-url" className="block text-xs font-medium">
            Database URL
          </label>
          <input
            id="db-url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="postgresql://user:password@host:5432/db"
            autoComplete="off"
            spellCheck={false}
            className="w-full rounded border border-rule bg-white px-2 py-1.5 font-mono text-xs"
          />
          <p className="text-[0.7rem] leading-snug text-graphite">
            SQLite (<code>sqlite:///path/to/file.db</code>) or Postgres. Queries run in a
            read-only session.
          </p>
          <button
            type="submit"
            disabled={locked || !url.trim()}
            className="rounded-md bg-prussian px-3 py-1.5 text-xs font-medium text-white hover:bg-prussian-deep disabled:opacity-50"
          >
            Connect
          </button>
        </form>
      )}

      {(busy || error) && (
        <p
          role={error ? "alert" : "status"}
          className={`mx-5 mt-3 rounded-md px-3 py-2 text-xs ${
            error ? "bg-alarm-soft text-alarm" : "bg-sheet text-graphite"
          }`}
        >
          {error ?? busy}
        </p>
      )}

      {active && (
        <div className="mt-5 flex min-h-0 flex-1 flex-col border-t border-rule">
          <h3 className="px-5 pt-4 pb-2 text-xs font-semibold text-graphite">
            Tables in {active.label}
          </h3>
          <ul className="scrollbar-thin min-h-0 flex-1 overflow-y-auto px-3 pb-5">
            {active.tables.map((table) => {
              const key = `${active.id}:${table.name}`;
              const expanded = open[key] ?? false;
              return (
                <li key={key}>
                  <button
                    type="button"
                    onClick={() => setOpen((o) => ({ ...o, [key]: !expanded }))}
                    aria-expanded={expanded}
                    className="flex w-full items-baseline gap-2 rounded px-2 py-1.5 text-left text-sm hover:bg-sheet"
                  >
                    <span
                      aria-hidden
                      className={`inline-block w-2.5 text-[0.6rem] text-graphite transition-transform ${
                        expanded ? "rotate-90" : ""
                      }`}
                    >
                      ▶
                    </span>
                    <span className="truncate font-medium">{table.name}</span>
                    <span className="ml-auto shrink-0 text-xs tabular-nums text-graphite">
                      {formatCount(table.row_count)}
                    </span>
                  </button>
                  {expanded && (
                    <ul className="mb-1 ml-[1.1rem] border-l border-rule pl-3">
                      {table.columns.map((column) => (
                        <li
                          key={column.name}
                          className="flex items-baseline justify-between gap-3 py-0.5 text-xs"
                        >
                          <span className="truncate">{column.name}</span>
                          <span className="shrink-0 font-mono text-[0.68rem] text-graphite lowercase">
                            {column.type}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </aside>
  );
}
