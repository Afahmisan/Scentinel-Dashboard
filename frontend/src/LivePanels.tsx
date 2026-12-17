import { useMemo, useState } from "react";
import { LineChart, SENSOR_SERIES, Spark, alpha, runs } from "./charts";
import { CORE, baselineOf, lastFrame, ringOf, slope, useStream, type CoreKey } from "./stream";

export const LABEL: Record<CoreKey, string> = { mq2_mv: "MQ-2", mq5_mv: "MQ-5", mq7_mv: "MQ-7", mq8_mv: "MQ-8" };
const HUE: Record<CoreKey, string> = { mq2_mv: "--mq2", mq5_mv: "--mq5", mq7_mv: "--mq7", mq8_mv: "--mq8" };

/* Core 4 sensor cards and auxiliary MQ-135 strip */
const SLOPE_MV_S = 4;
export function SensorCards({ deviceId, sockets }: { deviceId: string; sockets: Record<string, string> }) {
  useStream();
  const f = lastFrame(deviceId);
  const r = ringOf(deviceId);
  const v0 = baselineOf(deviceId);
  const spark = r.series(CORE, 60);
  const aux = f?.values.mq135_mv ?? null;
  return (
    <>
      <div className="cards4">
        {CORE.map((k, i) => {
          const v = f?.values[k] ?? null;
          const st = f?.status[k] ?? "missing";
          const d = v != null && v0 ? v - v0.mv[i] : null;
          const pct = d != null && v0 && v0.mv[i] > 0 ? (d / v0.mv[i]) * 100 : null;
          const s = slope(r, k, 10);
          const dir = s == null ? null : s > SLOPE_MV_S ? "Rising" : s < -SLOPE_MV_S ? "Purging" : "Steady";
          return (
            <article key={k} className="card sensor">
              <header>
                <span className="sensor-k" style={{ color: `var(${HUE[k]})` }}>
                  <span className={`line-key lk-${i}`} aria-hidden="true" />{LABEL[k]}
                  {sockets[k] && <small>{sockets[k]}</small>}
                </span>
                <span className={`chip ${st === "ok" ? "chip-ok" : st === "warming_up" ? "chip-warn" : "chip-bad"}`}>
                  {st === "warming_up" ? "warming up" : st}
                </span>
              </header>
              <p className="sensor-mv"><span className="num">{v == null ? "--" : Math.round(v)}</span><small>mV</small></p>
              <p className="sensor-d">
                {d == null ? <span className="dim">Calibrate V₀ for ΔV</span> : (
                  <>
                    <span className="num">{d >= 0 ? "+" : "−"}{Math.abs(d).toFixed(0)} mV</span>
                    <span className="num">{pct! >= 0 ? "+" : "−"}{Math.abs(pct!).toFixed(1)}%</span>
                  </>
                )}
                {dir && (
                  <span className={`slope slope-${dir.toLowerCase()}`}
                        title={`${s!.toFixed(1)} mV/s over the last 10 s${dir === "Purging" ? ": falling, the chamber is clearing" : ""}`}>
                    {dir === "Rising" ? "↑" : dir === "Purging" ? "↓" : "→"} {dir}
                  </span>
                )}
              </p>
              <Spark values={spark.v[i]} color={HUE[k]} dash={SENSOR_SERIES[i].dash} label={`${LABEL[k]}, last 60 s`} />
            </article>
          );
        })}
      </div>
      <p className="aux">
        <b>MQ-135</b>
        <span className="num">{aux == null ? "-" : `${Math.round(aux)} mV`}</span>
        <span className="dim">Kanal pemantauan saja, tidak masuk input klasifikasi.</span>
      </p>
    </>
  );
}

/* Synchronized 5-minute time-series chart */
export function TimeSeries({ deviceId }: { deviceId: string }) {
  useStream();
  const [mode, setMode] = useState<"mv" | "pct">("mv");
  const [hidden, setHidden] = useState<Set<number>>(new Set());
  const v0 = baselineOf(deviceId);
  const pct = mode === "pct" && v0 != null;
  const n = ringOf(deviceId).size;

  const getData = () => {
    const r = ringOf(deviceId);
    const { t, v } = r.series(CORE);
    const ys = pct && v0 ? v.map((col, i) => col.map((x) => (x == null ? null : ((x - v0.mv[i]) / v0.mv[i]) * 100))) : v;
    return [t, ...ys] as [number[], ...(number | null)[][]];
  };
  const getBands = () => {
    const r = ringOf(deviceId);
    const { t } = r.series(CORE);
    return [...runs(t, r.flags("pump"), alpha("--color-ok", 0.07)), ...runs(t, r.flags("warm"), alpha("--color-warn", 0.14))];
  };
  const toggle = (i: number) => setHidden((h) => { const s = new Set(h); s.has(i) ? s.delete(i) : s.add(i); return s; });
  const series = useMemo(() => SENSOR_SERIES, []);

  return (
    <section className="card ts" aria-labelledby="ts-h">
      <div className="card-head">
        <h3 id="ts-h">Last 5 minutes, 4 core sensors</h3>
        <div className="seg" role="group" aria-label="Units">
          <button type="button" aria-pressed={!pct} onClick={() => setMode("mv")}>Raw mV</button>
          <button type="button" aria-pressed={pct} disabled={!v0} onClick={() => setMode("pct")}
                  title={v0 ? "Fractional change from V₀" : "Calibrate V₀ first"}>ΔV/V₀ %</button>
        </div>
      </div>
      <div className="ts-legend">
        {SENSOR_SERIES.map((s, i) => (
          <button key={s.label} type="button" className="legend-btn" aria-pressed={!hidden.has(i)}
                  onClick={() => toggle(i)} style={{ color: `var(${s.color})` }}>
            <span className={`line-key lk-${i}`} aria-hidden="true" />{s.label}
          </button>
        ))}
        <span className="band-key band-pump">Pump running</span>
        <span className="band-key band-warm">Warm-up</span>
      </div>
      {n === 0 ? (
        <p className="empty-chart">No frames yet. The chart fills as telemetry arrives at about 1 Hz.</p>
      ) : (
        <LineChart series={series} getData={getData} getBands={getBands} hidden={hidden} height={300}
                   yLabel={pct ? "ΔV / V₀ (%)" : "mV"} ariaLabel="Core sensor readings over the last five minutes" />
      )}
      <p className="note">{n}/300 sampel. Jeda di atas 3 detik digambar putus.</p>
    </section>
  );
}
