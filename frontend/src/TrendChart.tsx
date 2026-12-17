import { useMemo, useRef, useState, useSyncExternalStore } from "react";
import { historyFor, subscribeHistory, type Point } from "./history";

export type SensorKey = "mq2_mv" | "mq5_mv" | "mq7_mv" | "mq8_mv" | "mq135_mv";

// Identity colours only. None of them encode health or danger; the quality of a
// reading is stated in text, never by the colour of its line.
export const SENSORS: { key: SensorKey; label: string; color: string; dash?: string }[] = [
  { key: "mq2_mv", label: "MQ-2", color: "var(--mq2)" },
  { key: "mq5_mv", label: "MQ-5", color: "var(--mq5)" },
  { key: "mq7_mv", label: "MQ-7", color: "var(--mq7)", dash: "7 5" },
  { key: "mq8_mv", label: "MQ-8", color: "var(--mq8)", dash: "2 4" },
  { key: "mq135_mv", label: "MQ-135", color: "var(--mq135)" },
];

export function useHistory(deviceId: string): Point[] {
  return useSyncExternalStore(subscribeHistory, () => historyFor(deviceId),
    () => historyFor(deviceId));
}

/** Split one series into contiguous runs so a missing sample leaves a gap
 * instead of a line drawn through data that was never measured. */
export function segments(points: Point[], key: SensorKey) {
  const runs: { t: number; v: number }[][] = [];
  let run: { t: number; v: number }[] = [];
  for (const p of points) {
    const v = p.values[key];
    if (v == null) {
      if (run.length) { runs.push(run); run = []; }
      continue;
    }
    run.push({ t: p.t, v });
  }
  if (run.length) runs.push(run);
  return runs;
}

/** A baseline is only real when a complete sample exists. The first sample of
 * the browser buffer carrying every visible sensor is used, and the caller
 * prints its timestamp so the reference is never implied. */
export function baselineOf(points: Point[], keys: SensorKey[]) {
  // A socket that never reports (for example a monitoring-only channel the
  // firmware does not send) must not block the baseline for the rest.
  const present = keys.filter((k) => points.some((p) => p.values[k] != null));
  if (!present.length) return null;
  const hit = points.find((p) => present.every((k) => p.values[k] != null));
  if (!hit) return null;
  return { t: hit.t, values: hit.values };
}

export function SensorChart({ points, hidden, mode, windowS, height = 300 }: {
  points: Point[];
  hidden: Set<SensorKey>;
  mode: "abs" | "delta";
  windowS: number | null;
  height?: number;
}) {
  const W = 880, padL = 54, padR = 16, padT = 14, padB = 26;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hover, setHover] = useState<number | null>(null);

  const shown = SENSORS.filter((s) => !hidden.has(s.key));
  const keys = shown.map((s) => s.key);
  const hiddenKey = [...hidden].join(",");
  const shownKey = keys.join(",");

  const view = useMemo(() => {
    if (!points.length) return null;
    const last = points[points.length - 1].t;
    const from = windowS ? last - windowS * 1000 : points[0].t;
    const inWindow = points.filter((p) => p.t >= from);
    return { inWindow, from, to: last };
  }, [points, windowS]);

  const baseline = useMemo(() => baselineOf(points, keys), [points, shownKey]);

  const series = useMemo(() => {
    if (!view) return [];
    return shown.map((s) => {
      const shift = mode === "delta" && baseline ? baseline.values[s.key] ?? 0 : 0;
      return {
        ...s,
        runs: segments(view.inWindow, s.key).map((r) => r.map((p) => ({ t: p.t, v: p.v - shift }))),
      };
    });
  }, [view, shownKey, mode, baseline?.t, hiddenKey]);

  const all = series.flatMap((s) => s.runs.flat().map((p) => p.v));
  const usable = view?.inWindow.length ?? 0;

  if (!view || usable < 2 || all.length < 2) {
    return (
      <div className="empty" style={{ margin: "8px 0" }}>
        <b>No samples yet</b>
        The chart starts when this browser receives telemetry for the device. It is not
        backfilled from the database, and nothing is interpolated.
      </div>
    );
  }

  const lo0 = Math.min(...all), hi0 = Math.max(...all);
  const span = Math.max(hi0 - lo0, 1);
  const lo = lo0 - span * 0.12;
  const hi = hi0 + span * 0.12;

  const x = (t: number) => padL + ((t - view.from) / Math.max(view.to - view.from, 1)) * (W - padL - padR);
  const y = (v: number) => padT + (1 - (v - lo) / (hi - lo)) * (height - padT - padB);

  const yTicks = 4;
  const ticks = Array.from({ length: yTicks + 1 }, (_, i) => lo + ((hi - lo) * i) / yTicks);
  const xTicks = 4;
  const clock = (t: number) =>
    new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

  const hoverPoint = hover != null ? view.inWindow[hover] : null;
  const hoverX = hoverPoint ? x(hoverPoint.t) : 0;

  const pick = (clientX: number) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return;
    const px = ((clientX - rect.left) / rect.width) * W;
    let best = 0, bestD = Infinity;
    view.inWindow.forEach((p, i) => {
      const d = Math.abs(x(p.t) - px);
      if (d < bestD) { bestD = d; best = i; }
    });
    setHover(best);
  };

  return (
    <div className="chart-body">
      <svg ref={svgRef} viewBox={`0 0 ${W} ${height}`} role="img"
           aria-label={`Sensor trend, ${shown.length} series, ${usable} samples, ${mode === "delta" ? "change from baseline" : "millivolts"}`}
           onMouseMove={(e) => pick(e.clientX)}
           onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid-line" x1={padL} y1={y(t)} x2={W - padR} y2={y(t)} />
            <text className="axis" x={padL - 8} y={y(t) + 3} textAnchor="end">{t.toFixed(0)}</text>
          </g>
        ))}
        <text className="axis" x={padL + 4} y={padT - 3} textAnchor="start">
          {mode === "delta" ? "mV shift" : "mV"}
        </text>
        {Array.from({ length: xTicks + 1 }, (_, i) => {
          const t = view.from + ((view.to - view.from) * i) / xTicks;
          return (
            <text key={i} className="axis" x={x(t)} y={height - 6}
                  textAnchor={i === 0 ? "start" : i === xTicks ? "end" : "middle"}>
              {clock(t)}
            </text>
          );
        })}
        <line className="axis-line" x1={padL} y1={height - padB} x2={W - padR} y2={height - padB} />
        {mode === "delta" && (
          <line className="axis-line" x1={padL} y1={y(0)} x2={W - padR} y2={y(0)} strokeDasharray="2 4" />
        )}

        {series.map((s) =>
          s.runs.map((run, i) => (
            <polyline key={`${s.key}-${i}`} points={run.map((p) => `${x(p.t)},${y(p.v)}`).join(" ")}
                      fill="none" stroke={s.color} strokeWidth="1.7"
                      strokeDasharray={s.dash} strokeLinejoin="round" />
          )),
        )}

        {series.map((s) => {
          const run = s.runs[s.runs.length - 1];
          const last = run?.[run.length - 1];
          if (!last) return null;
          return <circle key={`now-${s.key}`} className="now-dot" cx={x(last.t)} cy={y(last.v)} r="3.2" fill={s.color} />;
        })}

        {hoverPoint && <line className="crosshair" x1={hoverX} y1={padT} x2={hoverX} y2={height - padB} />}
      </svg>

      {hoverPoint && (
        <div className="chart-tip" style={{ left: `${(hoverX / W) * 100}%` }}>
          <span className="t-time">{clock(hoverPoint.t)}</span>
          {shown.map((s) => {
            const raw = hoverPoint.values[s.key];
            if (raw == null) {
              return <span className="v" key={s.key}><i style={{ background: s.color }} />{s.label} no sample</span>;
            }
            const base = baseline ? baseline.values[s.key] ?? 0 : 0;
            const v = mode === "delta" ? raw - base : raw;
            return <span className="v" key={s.key}><i style={{ background: s.color }} />{s.label} {v.toFixed(0)} mV</span>;
          })}
        </div>
      )}
    </div>
  );
}

/** Compact per-sensor trace for a detail card. It draws only the last
 * contiguous run, and says so instead of drawing a flat line when there is
 * nothing recent to show. */
export function MiniSpark({ points, sensor, height = 34 }: {
  points: Point[]; sensor: SensorKey; height?: number;
}) {
  const runs = segments(points, sensor);
  const run = runs[runs.length - 1] ?? [];
  if (run.length < 2) return <div className="spark-empty">collecting</div>;
  const values = run.map((p) => p.v);
  const lo = Math.min(...values), hi = Math.max(...values);
  const span = Math.max(hi - lo, 1);
  const w = 120;
  const line = values
    .map((v, i) => `${(i / (values.length - 1)) * w},${height - ((v - lo) / span) * (height - 4) - 2}`)
    .join(" ");
  return (
    <svg className="spark" viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none"
         role="img" aria-label={`${run.length} recent samples, ${Math.round(lo)} to ${Math.round(hi)} millivolts`}>
      <polyline className="spark-line" points={line} />
    </svg>
  );
}
