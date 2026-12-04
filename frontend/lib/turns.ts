// Client-side model of a question and the agent's work on it, built from SSE events.

import type { AgentEvent, Artifacts } from "./api";

export type TraceItem =
  | { kind: "thinking"; step: number; text: string }
  | { kind: "message"; step: number; text: string }
  | {
      kind: "tool";
      step: number;
      id: string;
      name: string;
      args: Record<string, unknown>;
      status: "running" | "ok" | "failed";
      summary?: string;
    }
  | { kind: "error"; text: string };

export type Turn = {
  id: string;
  question: string;
  status: "running" | "done" | "error";
  step: number;
  trace: TraceItem[];
  answer: string;
  artifacts: Artifacts;
  stopReason?: string;
  durationMs?: number;
  error?: string;
};

export const emptyArtifacts = (): Artifacts => ({
  sql: [],
  python: [],
  stdout: "",
  table: null,
  chart: null,
});

export function newTurn(question: string): Turn {
  return {
    id: Math.random().toString(36).slice(2),
    question,
    status: "running",
    step: 0,
    trace: [],
    answer: "",
    artifacts: emptyArtifacts(),
  };
}

/** Apply one agent event to a turn (pure: returns a new turn). */
export function applyEvent(turn: Turn, event: AgentEvent): Turn {
  switch (event.type) {
    case "step":
      return { ...turn, step: event.step };
    case "thinking":
    case "message":
      return {
        ...turn,
        trace: [...turn.trace, { kind: event.type, step: event.step, text: event.text }],
      };
    case "tool_call":
      return {
        ...turn,
        trace: [
          ...turn.trace,
          {
            kind: "tool",
            step: event.step,
            id: event.id,
            name: event.name,
            args: event.arguments,
            status: "running",
          },
        ],
      };
    case "tool_result": {
      const trace = turn.trace.map((item) =>
        item.kind === "tool" && item.id === event.id
          ? { ...item, status: event.ok ? ("ok" as const) : ("failed" as const), summary: event.summary }
          : item,
      );
      return { ...turn, trace, artifacts: mergeArtifacts(turn.artifacts, event.artifacts) };
    }
    case "answer":
      return { ...turn, answer: event.text };
    case "error":
      return {
        ...turn,
        error: event.message,
        trace: [...turn.trace, { kind: "error", text: event.message }],
      };
    case "done":
      return {
        ...turn,
        status: event.stop_reason === "error" ? "error" : "done",
        answer: event.answer || turn.answer,
        artifacts: event.artifacts,
        stopReason: event.stop_reason,
        durationMs: event.duration_ms,
        trace: turn.trace.map((item) =>
          item.kind === "tool" && item.status === "running"
            ? { ...item, status: "failed" as const, summary: "Not run" }
            : item,
        ),
      };
    default:
      return turn;
  }
}

function mergeArtifacts(
  current: Artifacts,
  incoming: Extract<AgentEvent, { type: "tool_result" }>["artifacts"],
): Artifacts {
  const next = { ...current };
  if (incoming.sql && !next.sql.includes(incoming.sql)) next.sql = [...next.sql, incoming.sql];
  if (incoming.python) next.python = [...next.python, incoming.python];
  if (incoming.stdout) next.stdout = incoming.stdout;
  if (incoming.table) next.table = incoming.table;
  else if (incoming.chart_table && !next.table) next.table = incoming.chart_table;
  if (incoming.chart) next.chart = incoming.chart;
  return next;
}

const TOOL_LABELS: Record<string, string> = {
  list_tables: "Listed the tables",
  describe_table: "Read a table's columns",
  run_sql: "Ran a SQL query",
  run_python: "Ran Python",
  make_chart: "Drew a chart",
};

const RUNNING_LABELS: Record<string, string> = {
  list_tables: "Listing the tables",
  describe_table: "Reading the columns",
  run_sql: "Running a SQL query",
  run_python: "Running Python",
  make_chart: "Drawing a chart",
};

export function toolLabel(name: string, running: boolean, args: Record<string, unknown>) {
  const base = (running ? RUNNING_LABELS : TOOL_LABELS)[name] ?? name;
  if (name === "describe_table" && typeof args.table === "string") {
    return running ? `Reading the columns of ${args.table}` : `Read the columns of ${args.table}`;
  }
  return base;
}

export const STOP_REASONS: Record<string, string> = {
  step_limit: "Stopped at the step limit; the answer may be incomplete.",
  max_tokens: "The answer hit the output length limit.",
  refusal: "The model declined this request.",
  error: "The model call failed.",
};
