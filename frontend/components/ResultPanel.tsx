"use client";

import { useState } from "react";
import { Markdown } from "./Markdown";
import { PlotlyChart } from "./PlotlyChart";
import type { TableData } from "@/lib/api";
import { STOP_REASONS, type Turn } from "@/lib/turns";

type Tab = "answer" | "sql" | "python" | "table" | "chart";

export function ResultPanel({ turn }: { turn: Turn | null }) {
  const [tab, setTab] = useState<Tab>("answer");

  if (!turn) {
    return (
      <section
        className="flex min-h-[30vh] flex-col items-start justify-center border-t border-rule bg-sheet px-10 lg:order-2 lg:min-h-0 lg:border-t-0 lg:border-l"
        aria-label="Results"
      >
        <p className="max-w-sm text-sm text-graphite">
          Results appear here: the answer, the SQL and Python the analyst ran, the result table
          and a chart you can hover and zoom.
        </p>
      </section>
    );
  }

  const a = turn.artifacts;
  const tabs: { id: Tab; label: string; available: boolean }[] = [
    { id: "answer", label: "Answer", available: true },
    { id: "sql", label: a.sql.length > 1 ? `SQL (${a.sql.length})` : "SQL", available: a.sql.length > 0 },
    { id: "python", label: "Python", available: a.python.length > 0 },
    { id: "table", label: "Table", available: a.table !== null },
    { id: "chart", label: "Chart", available: a.chart !== null },
  ];
  const current = tabs.find((t) => t.id === tab && t.available) ? tab : "answer";

  return (
    <section className="flex min-h-[70vh] flex-col border-t border-rule bg-sheet lg:order-2 lg:min-h-0 lg:border-t-0 lg:border-l" aria-label="Results">
      <div role="tablist" aria-label="Result views" className="flex gap-1 border-b border-rule px-4 pt-3">
        {tabs.map((t) => (
          <button
            key={t.id}
            role="tab"
            type="button"
            id={`tab-${t.id}`}
            aria-selected={current === t.id}
            aria-controls="result-view"
            disabled={!t.available}
            onClick={() => setTab(t.id)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm font-medium transition-colors disabled:cursor-default disabled:text-graphite/40 ${
              current === t.id
                ? "border-prussian text-prussian"
                : "border-transparent text-graphite hover:text-ink"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div
        id="result-view"
        role="tabpanel"
        aria-labelledby={`tab-${current}`}
        className="scrollbar-thin min-h-0 flex-1 overflow-auto px-6 py-5"
      >
        {current === "answer" && <AnswerView turn={turn} />}
        {current === "sql" && a.sql.map((sql, i) => <CodeBlock key={i} code={sql} label={a.sql.length > 1 ? `Query ${i + 1}` : undefined} />)}
        {current === "python" && (
          <>
            {a.python.map((code, i) => (
              <CodeBlock key={i} code={code} />
            ))}
            {a.stdout && (
              <>
                <h3 className="mt-5 mb-2 text-xs font-semibold text-graphite">Printed output</h3>
                <pre className="scrollbar-thin overflow-x-auto rounded-md bg-paper px-4 py-3 font-mono text-[0.8rem] leading-relaxed whitespace-pre">
                  {a.stdout}
                </pre>
              </>
            )}
          </>
        )}
        {current === "table" && a.table && <DataTable table={a.table} />}
        {current === "chart" && a.chart && <PlotlyChart figure={a.chart} />}
      </div>
    </section>
  );
}

function AnswerView({ turn }: { turn: Turn }) {
  if (turn.status === "running" && !turn.answer) {
    return <p className="text-sm text-graphite">The analyst is still working on this question.</p>;
  }
  const note = turn.stopReason ? STOP_REASONS[turn.stopReason] : undefined;
  return (
    <div>
      <p className="mb-3 text-sm font-semibold">{turn.question}</p>
      {turn.answer ? (
        <Markdown text={turn.answer} />
      ) : (
        <p className="text-sm text-alarm">{turn.error ?? "No answer was produced."}</p>
      )}
      {(note || turn.durationMs !== undefined) && (
        <p className="mt-4 text-xs text-graphite">
          {note ? `${note} ` : ""}
          {turn.durationMs !== undefined &&
            `Answered in ${(turn.durationMs / 1000).toFixed(1)} s over ${turn.step} steps.`}
        </p>
      )}
    </div>
  );
}

function CodeBlock({ code, label }: { code: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  }
  return (
    <div className="mb-4">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-xs font-semibold text-graphite">{label ?? ""}</span>
        <button
          type="button"
          onClick={copy}
          className="rounded px-2 py-0.5 text-xs text-prussian hover:bg-paper"
        >
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="scrollbar-thin overflow-x-auto rounded-md bg-ink px-4 py-3 font-mono text-[0.82rem] leading-relaxed whitespace-pre text-[#e6efe9]">
        {code}
      </pre>
    </div>
  );
}

function formatCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") {
    return Number.isInteger(value)
      ? value.toLocaleString("en-US")
      : value.toLocaleString("en-US", { maximumFractionDigits: 4 });
  }
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function toCsv(table: TableData): string {
  const escape = (v: unknown) => {
    const s = v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [table.columns, ...table.rows].map((row) => row.map(escape).join(",")).join("\n");
}

function DataTable({ table }: { table: TableData }) {
  function download() {
    const blob = new Blob([toCsv(table)], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "result.csv";
    link.click();
    URL.revokeObjectURL(link.href);
  }
  return (
    <div>
      <div className="mb-2 flex items-center justify-between">
        <p className="text-xs text-graphite">
          {table.row_count.toLocaleString("en-US")} {table.row_count === 1 ? "row" : "rows"}
          {table.truncated ? ", cut at the row limit" : ""}
        </p>
        <button type="button" onClick={download} className="rounded px-2 py-0.5 text-xs text-prussian hover:bg-paper">
          Download CSV
        </button>
      </div>
      <div className="scrollbar-thin max-h-[65vh] overflow-auto rounded-md border border-rule">
        <table className="w-full border-collapse text-sm">
          <thead className="sticky top-0 bg-paper">
            <tr>
              {table.columns.map((column) => (
                <th key={column} scope="col" className="border-b border-rule px-3 py-2 text-left font-semibold whitespace-nowrap">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, i) => (
              <tr key={i} className="odd:bg-white even:bg-sheet hover:bg-marker-soft/60">
                {row.map((cell, j) => (
                  <td
                    key={j}
                    className={`border-b border-rule/60 px-3 py-1.5 whitespace-nowrap ${
                      typeof cell === "number" ? "text-right tabular-nums" : ""
                    }`}
                  >
                    {formatCell(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
