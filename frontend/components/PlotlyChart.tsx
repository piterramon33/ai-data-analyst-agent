"use client";

import { useEffect, useRef, useState } from "react";
import type { Figure } from "@/lib/api";

// Series colours tuned to the workbench palette (distinct in hue and lightness).
const COLORWAY = ["#1d4e89", "#d08c1f", "#2f6b55", "#a2463a", "#6a5a9e", "#3f8fa3", "#7d8b3a"];

const THEME = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  colorway: COLORWAY,
  font: { family: "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif", color: "#17262b", size: 13 },
  title: { font: { size: 16, color: "#17262b" }, x: 0, xanchor: "left" },
  xaxis: { gridcolor: "#dde4e1", linecolor: "#cbd5d1", zerolinecolor: "#cbd5d1", automargin: true },
  yaxis: { gridcolor: "#dde4e1", linecolor: "#cbd5d1", zerolinecolor: "#cbd5d1", automargin: true },
  legend: { bgcolor: "rgba(0,0,0,0)" },
  hoverlabel: { bgcolor: "#17262b", font: { color: "#fbfcfb" } },
};

type PlotlyModule = {
  react: (el: HTMLElement, data: unknown[], layout: unknown, config: unknown) => Promise<unknown>;
  purge: (el: HTMLElement) => void;
};

function merge(base: Record<string, unknown>, extra: Record<string, unknown>) {
  const out: Record<string, unknown> = { ...base };
  for (const [key, value] of Object.entries(extra)) {
    const current = out[key];
    out[key] =
      value && typeof value === "object" && !Array.isArray(value) && current && typeof current === "object"
        ? merge(current as Record<string, unknown>, value as Record<string, unknown>)
        : value;
  }
  return out;
}

/** Plotly is loaded only in the browser, on first use (it is large and touches window). */
export function PlotlyChart({ figure }: { figure: Figure }) {
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let cancelled = false;
    let plotly: PlotlyModule | null = null;
    import("plotly.js-dist-min")
      .then((mod) => {
        if (cancelled) return;
        plotly = ((mod as { default?: PlotlyModule }).default ?? mod) as PlotlyModule;
        const layout = merge(merge(THEME, figure.layout ?? {}), {
          autosize: true,
          colorway: COLORWAY,
          margin: { l: 56, r: 24, t: 56, b: 48 },
        });
        return plotly.react(el, figure.data ?? [], layout, {
          responsive: true,
          displaylogo: false,
          modeBarButtonsToRemove: ["lasso2d", "select2d"],
        });
      })
      .then(() => !cancelled && setReady(true))
      .catch((err: unknown) => setError(`The chart could not be drawn: ${String(err)}`));
    return () => {
      cancelled = true;
      if (plotly) plotly.purge(el);
    };
  }, [figure]);

  if (error) return <p className="text-sm text-alarm">{error}</p>;
  return (
    <div className="relative">
      {!ready && (
        <p className="absolute top-2 left-0 text-sm text-graphite" role="status">
          Drawing the chart…
        </p>
      )}
      <div ref={ref} className="h-[420px] w-full" role="img" aria-label="Chart of the result" />
    </div>
  );
}
