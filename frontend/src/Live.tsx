import { useMemo, useState } from "react";
import { api } from "./api";
import { AlarmPanel } from "./AlarmPanel";
import { usePoll } from "./hooks";
import { baselineOf, MiniSpark, SensorChart, SENSORS, useHistory, type SensorKey } from "./TrendChart";
import { INSTALLED, INSTALLED_KEYS, QUALITY_TEXT, qualityTone, socketLabels } from "./sensors";
import { Info, PageHeader, Panel, Pill } from "./ui";
import { Icon } from "./Icon";
import { LoadingHead, SkeletonChart, SkeletonTiles, SlowNote, useSlow } from "./loading";
import { ago } from "./time";

const PREDICTION_TEXT: Record<string, string> = {
  ready: "",
  no_model: "No active model",
  invalid_input: "Sensor input unusable",
  stale: "Telemetry stale",
};

const WINDOWS: { label: string; value: number | null }[] = [
  { label: "60 s", value: 60 },
  { label: "5 min", value: 300 },
  { label: "15 min", value: 900 },
  { label: "session", value: null },
];

export function Live({ deviceId }: { deviceId: string }) {
  const { data, error } = usePoll(() => api.live(deviceId), 3000, [deviceId]);
  const cfg = usePoll(() => api.config(), 20000);
  const history = useHistory(deviceId);
  const slow = useSlow(2500, deviceId);
  const [windowS, setWindowS] = useState<number | null>(300);
  const [mode, setMode] = useState<"abs" | "delta">("abs");
  const [hidden, setHidden] = useState<Set<SensorKey>>(new Set());

  const baseline = useMemo(() => baselineOf(history, INSTALLED_KEYS), [history]);
  const sockets = socketLabels(cfg.data ?? undefined);

  if (error) {
    return (
      <section className="page page--wide">
        <PageHeader title="Live Monitoring" right={<Pill tone="bad">unavailable</Pill>} />
        <div className="empty">
          <b>Nothing to show for {deviceId}</b>
          This device has no stored telemetry, or the request was rejected.
          <p className="error" role="alert" style={{ marginTop: 10 }}>{error}</p>
        </div>
      </section>
    );
  }

  if (!data) {
    return (
      <section className="page page--wide" aria-busy="true">
        <LoadingHead title="Live Monitoring" label="Loading live telemetry"
                     sub="Fetching the latest sample, acquisition quality and detection state." />
        <SkeletonTiles n={5} min={190} />
        <SkeletonChart height={260} />
        <div className="grid-2">
          <div className="sk-tile"><span className="sk-label">decision</span><SkeletonChart height={90} /></div>
          <div className="sk-tile"><span className="sk-label">virtual alarm</span><SkeletonChart height={90} /></div>
        </div>
        {slow && <SlowNote>Still loading. The device may be offline or sending delayed telemetry.</SlowNote>}
      </section>
    );
  }

  const synthetic = data.source === "synthetic";
  const predictionText = data.prediction.status === "ready"
    ? data.prediction.label ?? "classified"
    : PREDICTION_TEXT[data.prediction.status] ?? data.prediction.status;
  const toggle = (key: SensorKey) => {
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key); else next.add(key);
      return next;
    });
  };

  return (
    <section className="page page--wide">
      <PageHeader
        title="Live Monitoring"
        sub={<>
          <span className="mono">{data.device_id}</span> / sample {ago(data.sample_age_s * 1000)}
          {data.session ? <> / collecting {data.session.label}</> : null}
        </>}
        right={
          <div className="inline">
            {data.stale ? <Pill tone="warn">stale</Pill> : <Pill tone="ok">fresh</Pill>}
            <Pill tone={synthetic ? "cyan" : "neut"}>{synthetic ? "simulated" : "physical"}</Pill>
          </div>
        }
      />

      {synthetic && (
        <p className="banner" role="note">
          Simulated sample. Values are generated, not measured. Decisions here test the pipeline.
        </p>
      )}
      {data.stale && (
        <p className="banner warn" role="alert">
          Detection suspended. The readings below are the last received sample, not current air.
        </p>
      )}

      <div className="sensor-grid">
        {INSTALLED.map(({ key, label, note }) => {
          const q = data.quality[key];
          const v = data.readings[key];
          const tone = qualityTone(q?.status);
          const base = baseline?.values[key];
          const delta = base != null && v != null ? v - base : null;
          return (
            <article key={key} className={`sensor-card tone-${tone}${data.stale ? " stale" : ""}`}>
              <header>
                <span className="sensor-name">
                  {label}{sockets[key] && <small className="socket-tag">{sockets[key]}</small>}
                </span>
                <span className={`status status-${q?.status ?? "unverified"}`}>
                  {QUALITY_TEXT[q?.status ?? "unverified"] ?? q?.status}
                </span>
              </header>
              <div className="sensor-value">
                {v == null ? "n/a" : Math.round(v)}<span className="unit">mV</span>
              </div>
              <div className="sensor-raw mono">raw {q?.raw ?? "-"} / age {q?.age_ms == null ? "-" : `${q.age_ms} ms`}</div>
              <MiniSpark points={history} sensor={key} />
              <div className="sensor-delta mono">
                {delta == null ? (note.includes("monitoring") ? "monitoring only" : "no baseline")
                  : `${delta > 0 ? "+" : ""}${delta.toFixed(0)} mV from baseline`}
              </div>
            </article>
          );
        })}
        {[
          { key: "temperature_c", label: "Temp", unit: "°C", gpio: cfg.data?.dht11?.gpio ?? 2 },
          { key: "humidity_rh", label: "Humidity", unit: "%RH", gpio: cfg.data?.dht11?.gpio ?? 2 },
        ].map(({ key, label, unit, gpio }) => {
          const q = data.quality[key];
          const v = data.readings[key];
          const tone = qualityTone(q?.status);
          return (
            <article key={key} className={`sensor-card tone-${tone}${data.stale ? " stale" : ""}`}>
              <header>
                <span className="sensor-name">
                  {label}<small className="socket-tag">DHT11 · GPIO{gpio}</small>
                </span>
                <span className={`status status-${q?.status ?? "unverified"}`}>
                  {QUALITY_TEXT[q?.status ?? "unverified"] ?? q?.status}
                </span>
              </header>
              <div className="sensor-value">
                {v == null ? "n/a" : v.toFixed(1)}<span className="unit">{unit}</span>
              </div>
              <div className="sensor-raw mono">age {q?.age_ms == null ? "-" : `${q.age_ms} ms`}</div>
              <div className="sensor-delta mono">SVM environment feature</div>
            </article>
          );
        })}
      </div>

      <div className="chart-panel">
        <div className="chart-toolbar">
          <div className="seg" role="group" aria-label="Chart scale">
            <button aria-pressed={mode === "abs"} onClick={() => setMode("abs")}>absolute mV</button>
            <button aria-pressed={mode === "delta"} disabled={!baseline}
                    title={baseline ? "Shift from the first complete sample in this browser session"
                                    : "A baseline needs one complete sample from every sensor"}
                    onClick={() => setMode("delta")}>
              change from baseline
            </button>
          </div>
          <div className="seg" role="group" aria-label="Time window">
            {WINDOWS.map((w) => (
              <button key={w.label} aria-pressed={windowS === w.value}
                      onClick={() => setWindowS(w.value)}>{w.label}</button>
            ))}
          </div>
          <div className="spacer" />
          <div className="legend-row">
            {SENSORS.map((s) => (
              <button key={s.key} className={`legend-btn ${s.dash ? "dashline" : "plainline"}`}
                      aria-pressed={!hidden.has(s.key)} style={{ color: s.color }}
                      onClick={() => toggle(s.key)}>
                <i />{s.label}
              </button>
            ))}
          </div>
        </div>

        <SensorChart points={history} hidden={hidden} mode={mode} windowS={windowS} height={260} />

        <div className="chart-foot">
          <span>{history.length} samples / current browser session</span>
          <span className="baseline-note">
            {mode === "delta" && baseline
              ? `Baseline ${new Date(baseline.t).toLocaleTimeString()}`
              : baseline ? "" : "Change from baseline needs one complete sample."}
          </span>
        </div>
      </div>

      <div className="detect">
        <Panel title="Decision" className="detect-card">
          <p className={`verdict ${data.decision === "ALARM" ? "v-alarm" : data.decision === "QUIET" ? "v-quiet" : "v-none"}`}>
            {data.decision === "ALARM" ? "Alarm class"
              : data.decision === "QUIET" ? "Quiet class" : "No verdict"}
          </p>
          <dl className="kv">
            <dt>Model</dt>
            <dd>{data.active_model ? `#${data.active_model.id} ${data.active_model.name}` : "none active"}</dd>
            <dt>Prediction</dt>
            <dd>{data.prediction.status === "ready"
              ? <Pill tone="purple">{predictionText}</Pill>
              : <Pill tone="warn">{predictionText}</Pill>}</dd>
            <dt>Pump (GPIO{data.pump?.gpio ?? 10})</dt>
            <dd>
              <Pill tone={(data.pump?.reported_state ?? data.pump?.desired_state) === "on" ? "ok" : "neut"}>
                {(data.pump?.reported_state ?? data.pump?.desired_state ?? "off").toUpperCase()}
              </Pill>
              {data.pump?.linked_session_id ? <span className="dim small"> (session #{data.pump.linked_session_id})</span> : null}
            </dd>
            <dt>Alarm actuation</dt><dd className="dim">disabled (virtual only)</dd>
          </dl>
          <Info label="How to read a verdict">
            A quiet verdict means the model classified this sample as a quiet class. It is not
            a certified statement about air quality or fire risk.
          </Info>
        </Panel>

        <div><AlarmPanel deviceId={deviceId} alarm={data.alarm} /></div>
      </div>

      <details className="tech">
        <summary><Icon name="diagnostics" size={15} /> Technical details</summary>
        <dl className="kv">
          <dt>ADC</dt>
          <dd>{data.adc ? `${data.adc.model ?? "unknown"} / gain ${data.adc.gain ?? "n/a"} / FSR ${data.adc.fsr_mv ?? "n/a"} mV` : "not reported"}</dd>
          <dt>Supply</dt>
          <dd>{data.adc?.vdd_mv == null ? "unmeasured, input limit unknown" : `${data.adc.vdd_mv} mV`}</dd>
          <dt>Sample</dt>
          <dd>{data.sample_age_s.toFixed(2)} s old, {data.stale ? "stale" : "fresh"}</dd>
          <dt>Delivery</dt>
          <dd>{data.buffered ? "server buffer" : "live push"}</dd>
          <dt>Prediction status</dt>
          <dd className="mono">{data.prediction.status}</dd>
          <dt>Alarm policy</dt>
          <dd>{data.alarm.policy.name} v{data.alarm.policy.version}</dd>
          <dt>Pump driver</dt>
          <dd className="mono">
            GPIO {data.pump?.gpio ?? 10} ({(data.pump?.active_level ?? "high").toUpperCase()}) / desired {data.pump?.desired_state ?? "off"} / reported {data.pump?.reported_state ?? "unknown"} / {data.pump?.reason ?? "-"}
          </dd>
        </dl>
      </details>
    </section>
  );
}
