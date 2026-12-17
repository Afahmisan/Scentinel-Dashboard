import { useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import { Sparkline } from "./Sparkline";
import { PageHeader, Panel, Pill } from "./ui";
import { Icon } from "./Icon";
import { SkeletonChart } from "./loading";

const SENSORS = [
  { key: "mq2", label: "MQ-2" },
  { key: "mq5", label: "MQ-5" },
  { key: "mq7", label: "MQ-7" },
  { key: "mq8", label: "MQ-8" },
];

const DETAIL: Record<string, { text: string; tone: "ok" | "warn" | "bad" }> = {
  ok: { text: "Response detected", tone: "ok" },
  no_response_detected: { text: "No response detected in this run", tone: "warn" },
  not_enough_data: { text: "Not enough samples to analyse", tone: "warn" },
};

const fmt = (v: number | null | undefined, unit = "") =>
  v == null ? "-" : `${v.toFixed(1)}${unit}`;

export function ResponseTest({ deviceId }: { deviceId: string }) {
  const [sensor, setSensor] = useState("mq2");
  const [duration, setDuration] = useState(30);
  const [baseline, setBaseline] = useState(5);
  const [testId, setTestId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const { data, error: pollError } = usePoll(
    () => (testId === null ? Promise.resolve(null) : api.responseTest(testId)),
    1000, [testId]);

  const downloadCsv = async () => {
    if (!data) return;
    try { setError(null); await api.downloadResponseCsv(data.id); }
    catch (e) { setError(e instanceof Error ? e.message : "download failed"); }
  };

  const start = async () => {
    setStarting(true);
    try {
      setError(null);
      const r = await api.startResponseTest(deviceId, sensor, duration, baseline);
      setTestId(r.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "could not start test");
    } finally { setStarting(false); }
  };

  const setup = (
    <div className="row" style={{ margin: 0 }}>
      <label>Sensor
        <select value={sensor} onChange={(e) => setSensor(e.target.value)}>
          {SENSORS.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
        </select>
      </label>
      <label>Baseline (s)
        <input type="number" min={0} max={60} value={baseline}
               onChange={(e) => setBaseline(Number(e.target.value))} />
      </label>
      <label>Test duration (s)
        <input type="number" min={5} max={600} value={duration}
               onChange={(e) => setDuration(Number(e.target.value))} />
      </label>
      <button className="primary" onClick={start} disabled={starting}>
        <Icon name="testing" size={15} /> {starting ? "starting" : "Start test"}
      </button>
      {testId !== null && <button className="link" onClick={() => setTestId(null)}>Close test</button>}
    </div>
  );

  if (testId !== null && !data) {
    return (
      <section className="page page--room" aria-busy="true">
        <PageHeader title="Sensor Testing" right={<span className="sk-status" role="status"><span className="sk-pulse" aria-hidden="true" />Starting test</span>} />
        <Panel title="Experiment setup">{setup}</Panel>
        <SkeletonChart height={260} />
      </section>
    );
  }

  const running = data?.status === "recording";
  const phase = !data ? "setup"
    : data.elapsed_ms < data.baseline_ms ? "baseline"
      : data.elapsed_ms < data.duration_ms ? "exposure" : "recovery";
  const verdict = data ? DETAIL[data.analysis.detail] ?? { text: data.analysis.detail, tone: "warn" as const } : null;

  return (
    <section className="page page--room">
      <PageHeader
        title="Sensor Testing"
        right={data
          ? <Pill tone={running ? "cyan" : "neut"}>{running ? "recording" : "completed"}</Pill>
          : <Pill tone="neut">idle</Pill>}
      />

      {error && <p className="banner bad" role="alert">{error}</p>}
      {pollError && <p className="banner bad" role="alert">{pollError}</p>}

      <Panel title={data ? `Test #${data.id}` : "Experiment setup"}
             right={data && (
               <div className="inline">
                 <span className="mono small">{data.sensor.toUpperCase()}</span>
                 <button onClick={downloadCsv}><Icon name="datasets" size={14} /> CSV</button>
               </div>
             )}>
        {running ? (
          <div className="phase-track">
            {["baseline", "exposure", "recovery"].map((p, i) => {
              const order = ["baseline", "exposure", "recovery"];
              const current = order.indexOf(phase);
              const cls = i < current ? "done" : i === current ? "now" : "";
              return (
                <span key={p} className={`phase ${cls}`}>
                  <span className="pip" aria-hidden="true" />
                  {p} {p === "baseline" ? `(${(data.baseline_ms / 1000).toFixed(0)} s)` : p === "exposure" ? `(${((data.duration_ms - data.baseline_ms) / 1000).toFixed(0)} s)` : ""}
                </span>
              );
            })}
          </div>
        ) : setup}
      </Panel>

      {data && (
        <>
          <div className="spec" style={{ marginBottom: 14 }}>
            <div><span className="k">Elapsed</span><span className="v" style={{ fontSize: "var(--t-metric)", fontWeight: 600 }}>
              {(data.elapsed_ms / 1000).toFixed(1)} s</span></div>
            <div><span className="k">Samples</span><span className="v" style={{ fontSize: "var(--t-metric)", fontWeight: 600 }}>
              {data.points.length}</span></div>
            <div><span className="k">Usable</span><span className="v" style={{ fontSize: "var(--t-metric)", fontWeight: 600 }}>
              {data.analysis.n_usable ?? "-"}</span></div>
            <div><span className="k">Baseline mean</span><span className="v">{fmt(data.analysis.baseline.mean, " mV")}</span></div>
            <div><span className="k">Peak</span><span className="v">{data.analysis.peak ? fmt(data.analysis.peak.mv, " mV") : "-"}</span></div>
          </div>

          <div className="chart-panel">
            <div className="chart-toolbar">
              <span className="label">response trace</span>
              <span className="spacer" />
              <span className="dim small">mV / millisecond timebase</span>
            </div>
            <Sparkline points={data.points} width={880} height={280}
              band={data.analysis.band_low_mv != null && data.analysis.band_high_mv != null
                ? { low: data.analysis.band_low_mv, high: data.analysis.band_high_mv } : undefined} />
            <div className="chart-foot">
              <span>Band marks the baseline reference window.</span>
              <span>{data.analysis.band_low_mv != null ? `${fmt(data.analysis.band_low_mv)} to ${fmt(data.analysis.band_high_mv)} mV` : "baseline band unavailable"}</span>
            </div>
          </div>

          <div className="grid-2">
            <Panel title="Statistics">
              <div className="table-wrap">
                <table className="eng">
                  <thead><tr><th>Stat</th><th className="num">Baseline</th><th className="num">Exposure</th></tr></thead>
                  <tbody>
                    <tr><td>n</td><td className="mono num">{data.analysis.baseline.n}</td><td className="mono num">{data.analysis.exposure?.n ?? "-"}</td></tr>
                    <tr><td>min</td><td className="mono num">{fmt(data.analysis.baseline.min)}</td><td className="mono num">{fmt(data.analysis.exposure?.min)}</td></tr>
                    <tr><td>max</td><td className="mono num">{fmt(data.analysis.baseline.max)}</td><td className="mono num">{fmt(data.analysis.exposure?.max)}</td></tr>
                    <tr><td>mean</td><td className="mono num">{fmt(data.analysis.baseline.mean)}</td><td className="mono num">{fmt(data.analysis.exposure?.mean)}</td></tr>
                    <tr><td>std</td><td className="mono num">{fmt(data.analysis.baseline.std)}</td><td className="mono num">{fmt(data.analysis.exposure?.std)}</td></tr>
                  </tbody>
                </table>
              </div>
            </Panel>

            <Panel title="Result" right={verdict && <Pill tone={verdict.tone}>{verdict.text}</Pill>}>
              <dl className="kv">
                <dt>Response</dt>
                <dd>{data.analysis.response
                  ? `${data.analysis.response.latency_ms} ms after onset, ${fmt(data.analysis.response.delta_mv, " mV")}`
                  : "not detected"}</dd>
                <dt>Recovery</dt>
                <dd>{data.analysis.recovery ? `${data.analysis.recovery.recovery_ms} ms` : "not recovered"}</dd>
                <dt>Recovered</dt>
                <dd>{data.analysis.recovered == null ? "-" : data.analysis.recovered ? "yes" : "no"}</dd>
              </dl>
              {data.analysis.detail === "not_enough_data" && (
                <p className="banner warn" role="alert" style={{ marginTop: 12 }}>
                  Sampel valid belum cukup.
                </p>
              )}
            </Panel>
          </div>
        </>
      )}
    </section>
  );
}
