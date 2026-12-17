import { useEffect, useRef, useState } from "react";
import type uPlot from "uplot";
import type { AlignedData, Options } from "uplot";
import { subscribe } from "./stream";

// uPlot is loaded on first chart mount: it probes matchMedia at import time
// (absent in jsdom) and stays out of the initial bundle. CSS is in main.tsx.
let uplotLib: Promise<typeof uPlot> | null = null;
const loadUplot = () => (uplotLib ??= import("uplot").then((m) => m.default));

/** Resolve a design token to a concrete colour string for canvas drawing. */
export function token(name: string): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || "currentColor";
}
/** Same token colour at an alpha, supporting both OKLCH and hex tokens for canvas. */
export function alpha(name: string, a: number): string {
  const v = token(name);
  if (v.startsWith("oklch(") && v.endsWith(")")) {
    const base = v.slice(0, -1).split("/")[0].trim();
    return `${base} / ${a})`;
  }
  const hex = v.replace("#", "");
  if (/^[0-9a-f]{6}$/i.test(hex)) {
    const n = parseInt(hex, 16);
    return `rgb(${(n >> 16) & 255} ${(n >> 8) & 255} ${n & 255} / ${a})`;
  }
  return v;
}

export type SeriesSpec = { label: string; color: string; dash?: number[]; unit?: string };
/** Shaded x-ranges behind the lines, e.g. pump running or warm-up. */
export type Band = { from: number; to: number; color: string };

export const SENSOR_SERIES: SeriesSpec[] = [
  { label: "MQ-2", color: "--mq2" },
  { label: "MQ-5", color: "--mq5", dash: [9, 4] },
  { label: "MQ-7", color: "--mq7", dash: [2, 3] },
  { label: "MQ-8", color: "--mq8", dash: [12, 3, 2, 3] },
];

/** uPlot wrapper. `live` re-reads `getData` on every stream frame without a
 * React render; otherwise `data` is drawn once per change. Null values are
 * gaps (spanGaps off): an outage is drawn as missing, never interpolated. */
export function LineChart({ series, data, getData, bands, getBands, hidden, height = 280, yLabel, xTime = true, ariaLabel }: {
  series: SeriesSpec[]; data?: AlignedData; getData?: () => AlignedData;
  bands?: Band[]; getBands?: () => Band[]; hidden?: Set<number>; height?: number; yLabel: string;
  xTime?: boolean; ariaLabel: string;
}) {
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const bandsRef = useRef<Band[]>(bands ?? []);
  const getRef = useRef({ getData, getBands, data, hidden });
  getRef.current = { getData, getBands, data, hidden };
  const [ready, setReady] = useState(0);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let cancelled = false;
    let ro: ResizeObserver | null = null;
    void loadUplot().then((UPlot) => {
    if (cancelled) return;
    const ink2 = token("--color-ink-2");
    const grid = token("--color-grid");
    const fig = `12px ${token("--font-figure")}`;
    const body = `12px ${token("--font-body")}`;
    const opts: Options = {
      width: el.clientWidth || 600, height,
      legend: { show: false },
      cursor: { drag: { x: false, y: false }, points: { size: 6 } },
      scales: { x: { time: xTime } },
      axes: [
        { stroke: ink2, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid }, font: fig },
        { stroke: ink2, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid }, label: yLabel,
          labelFont: body, font: fig, size: 64 },
      ],
      series: [{}, ...series.map((s) => ({
        label: s.label, stroke: token(s.color), width: 2, dash: s.dash, spanGaps: false,
        points: { show: false },
      }))],
      hooks: {
        drawClear: [(u) => {
          const ctx = u.ctx;
          for (const b of bandsRef.current) {
            const x0 = u.valToPos(b.from, "x", true);
            const x1 = u.valToPos(b.to, "x", true);
            if (x1 <= u.bbox.left || x0 >= u.bbox.left + u.bbox.width) continue;
            ctx.fillStyle = b.color;
            const l = Math.max(x0, u.bbox.left);
            ctx.fillRect(l, u.bbox.top, Math.min(x1, u.bbox.left + u.bbox.width) - l, u.bbox.height);
          }
        }],
      },
    };
    const cur = getRef.current;
    if (!cur.getData) bandsRef.current = bands ?? [];
    const first = cur.getData?.() ?? cur.data ?? [[], ...series.map(() => [])];
    plot.current = new UPlot(opts, first as AlignedData, el);
    series.forEach((_, i) => plot.current?.setSeries(i + 1, { show: !cur.hidden?.has(i) }));
    ro = new ResizeObserver(() => plot.current?.setSize({ width: el.clientWidth, height }));
    ro.observe(el);
    setReady((n) => n + 1);
    });
    return () => { cancelled = true; ro?.disconnect(); plot.current?.destroy(); plot.current = null; };
    // series identity and axis label define the plot; data flows through setData
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [series, height, yLabel, xTime]);

  useEffect(() => {
    if (!getData || !ready) return;
    let raf = 0;
    const draw = () => {
      raf = 0;
      const { getData: g, getBands: gb } = getRef.current;
      if (gb) bandsRef.current = gb();
      if (g) plot.current?.setData(g());
    };
    draw();
    const off = subscribe(() => { if (!raf) raf = requestAnimationFrame(draw); });
    return () => { off(); if (raf) cancelAnimationFrame(raf); };
  }, [getData == null, ready]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (getData || !data || !ready) return;
    bandsRef.current = bands ?? [];
    plot.current?.setData(data);
  }, [data, bands, getData, ready]);

  useEffect(() => {
    const u = plot.current;
    if (!u) return;
    series.forEach((_, i) => u.setSeries(i + 1, { show: !hidden?.has(i) }));
  }, [hidden, series, ready]);

  return <div className="uplot-host" ref={host} role="img" aria-label={ariaLabel} />;
}

/** 60-second canvas sparkline; nulls break the line. */
export function Spark({ values, color, dash, label }: { values: (number | null)[]; color: string; dash?: number[]; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    const f = values.filter((v): v is number => v != null);
    if (f.length < 2) return;
    let lo = Math.min(...f), hi = Math.max(...f);
    if (hi - lo < 20) { const m = (hi + lo) / 2; lo = m - 10; hi = m + 10; }   // 20 mV floor: noise stays flat
    const n = values.length;
    const x = (i: number) => (n <= 1 ? 0 : (i / (n - 1)) * (w - 2) + 1);
    const y = (v: number) => h - 3 - ((v - lo) / (hi - lo)) * (h - 6);
    ctx.strokeStyle = token(color); ctx.lineWidth = 1.5; ctx.setLineDash(dash ?? []);
    ctx.beginPath();
    let pen = false;
    values.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      if (pen) ctx.lineTo(x(i), y(v)); else { ctx.moveTo(x(i), y(v)); pen = true; }
    });
    ctx.stroke();
  });
  return <canvas ref={ref} className="spark-canvas" role="img" aria-label={label} />;
}

const AXES = ["MQ-2", "MQ-5", "MQ-7", "MQ-8"];
/** Normalised odor fingerprint: four axes, fixed 0 to 1 scale. */
export function Radar({ live, reference, refColor, liveColor, refLabel, size = 340 }: {
  live: number[] | null; reference: number[] | null; refColor: string; liveColor: string;
  refLabel: string; size?: number;
}) {
  const c = size / 2, r = size / 2 - 44;
  const pt = (i: number, v: number) => {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / AXES.length;
    return [c + Math.cos(a) * r * v, c + Math.sin(a) * r * v] as const;
  };
  const poly = (vals: number[]) => vals.map((v, i) => pt(i, Math.min(Math.max(v, 0), 1)).join(",")).join(" ");
  const desc = live
    ? `Live fingerprint ${AXES.map((a, i) => `${a} ${live[i].toFixed(2)}`).join(", ")}`
    : "No live fingerprint";
  return (
    <svg className="radar" viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`${desc}. Reference: ${refLabel}`}>
      {[0.25, 0.5, 0.75, 1].map((ring) => (
        <polygon key={ring} points={poly(AXES.map(() => ring))} className="radar-ring" />
      ))}
      {AXES.map((a, i) => {
        const [x, y] = pt(i, 1);
        const [lx, ly] = pt(i, 1.17);
        return (
          <g key={a}>
            <line x1={c} y1={c} x2={x} y2={y} className="radar-spoke" />
            <text x={lx} y={ly} className="radar-axis" textAnchor="middle" dominantBaseline="middle"
                  style={{ fill: `var(--mq${a.slice(3)})` }}>{a}</text>
          </g>
        );
      })}
      {[0.5, 1].map((ring) => {
        const [x, y] = pt(0, ring);
        return <text key={ring} x={x + 6} y={y} className="radar-tick" dominantBaseline="middle">{ring.toFixed(1)}</text>;
      })}
      {reference && (
        <polygon points={poly(reference)} className="radar-ref" style={{ stroke: refColor }} />
      )}
      {live && (
        <>
          <polygon points={poly(live)} className="radar-live" style={{ stroke: liveColor, fill: liveColor }} />
          {live.map((v, i) => {
            const [x, y] = pt(i, Math.min(Math.max(v, 0), 1));
            return <circle key={i} cx={x} cy={y} r={3.5} className="radar-dot" style={{ fill: liveColor }} />;
          })}
        </>
      )}
    </svg>
  );
}

/** Contiguous runs where flags[i] === 1, as x-ranges (half-sample padded). */
export function runs(t: number[], flags: (0 | 1 | null)[], color: string): Band[] {
  const out: Band[] = [];
  let start: number | null = null;
  for (let i = 0; i < t.length; i++) {
    if (flags[i] === 1 && start == null) start = i;
    if ((flags[i] !== 1 || i === t.length - 1) && start != null) {
      const end = flags[i] === 1 ? i : i - 1;
      out.push({ from: t[start] - 0.5, to: t[end] + 0.5, color });
      start = null;
    }
  }
  return out;
}
