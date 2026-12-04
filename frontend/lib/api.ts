// Typed client for the FastAPI backend (REST + Server-Sent Events over fetch).

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(
  /\/$/,
  "",
);

export type Column = { name: string; type: string };
export type TableInfo = { name: string; row_count: number | null; columns: Column[] };
export type Source = {
  id: string;
  kind: string;
  label: string;
  dialect: string;
  url?: string | null;
  tables: TableInfo[];
};

export type Limits = {
  max_steps: number;
  sql_row_limit: number;
  sql_timeout_seconds: number;
  python_timeout_seconds: number;
  python_memory_mb: number;
  max_upload_mb: number;
  allow_database_urls: boolean;
};

export type AppConfig = {
  provider: string;
  model: string;
  demo_mode: boolean;
  notice: string | null;
  providers: string[];
  example_questions: string[];
  limits: Limits;
};

export type TableData = {
  columns: string[];
  rows: unknown[][];
  row_count: number;
  truncated?: boolean;
};

// A Plotly figure as produced by plotly.py's fig.to_json().
export type Figure = { data: Record<string, unknown>[]; layout: Record<string, unknown> };

export type Artifacts = {
  sql: string[];
  python: string[];
  stdout: string;
  table: TableData | null;
  chart: Figure | null;
};

export type AgentEvent =
  | { type: "conversation"; conversation_id: string }
  | { type: "start"; provider: string; model: string; max_steps: number }
  | { type: "step"; step: number; final: boolean }
  | { type: "thinking"; step: number; text: string }
  | { type: "message"; step: number; text: string }
  | {
      type: "tool_call";
      step: number;
      id: string;
      name: string;
      arguments: Record<string, unknown>;
    }
  | {
      type: "tool_result";
      step: number;
      id: string;
      name: string;
      ok: boolean;
      summary: string;
      artifacts: Partial<Omit<Artifacts, "sql" | "python">> & {
        sql?: string;
        python?: string;
        chart_table?: TableData; // the chart's data; fills the Table tab only if it is empty
      };
    }
  | { type: "answer"; text: string }
  | { type: "error"; message: string }
  | {
      type: "done";
      answer: string;
      artifacts: Artifacts;
      steps: number;
      stop_reason: string;
      usage: { input_tokens: number; output_tokens: number };
      duration_ms: number;
    };

export class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(
      `Can't reach the API at ${API_URL}. Start the backend and reload this page.`,
    );
  }
  if (!response.ok) throw new ApiError(await errorMessage(response));
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg ?? "Invalid request").join("; ");
    }
  } catch {
    /* not JSON */
  }
  return `The server answered ${response.status} ${response.statusText}.`;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  config: () => request<AppConfig>("/api/config"),
  sources: () => request<Source[]>("/api/sources"),
  loadSample: () => request<Source>("/api/sources/sample", { method: "POST" }),
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    return request<Source>("/api/sources/upload", { method: "POST", body: form });
  },
  connect: (url: string, label?: string) =>
    request<Source>("/api/sources/connect", json({ url, label: label || null })),
  remove: (id: string) => request<void>(`/api/sources/${id}`, { method: "DELETE" }),
};

/** POST a question and call `onEvent` for every SSE frame until the stream ends. */
export async function streamChat(
  body: { question: string; source_id: string; conversation_id?: string | null },
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/chat/stream`, {
      ...json(body),
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      signal,
    });
  } catch (error) {
    if ((error as Error).name === "AbortError") return;
    throw new ApiError(`Can't reach the API at ${API_URL}. Is the backend running?`);
  }
  if (!response.ok || !response.body) throw new ApiError(await errorMessage(response));

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value.replace(/\r\n/g, "\n");
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const data = frame
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (data) onEvent(JSON.parse(data) as AgentEvent);
      boundary = buffer.indexOf("\n\n");
    }
  }
}
