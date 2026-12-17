import { useEffect, useState } from "react";
import { api } from "./api";
import { AlarmPanel } from "./AlarmPanel";
import { usePoll } from "./hooks";
import { setGuard } from "./classify";
import { SensorCards, TimeSeries } from "./LivePanels";
import { PredictionPanel, RadarPanel, type LiveModel } from "./LivePrediction";
import { useReports } from "./research";
import { socketLabels } from "./sensors";
import { lastFrame } from "./stream";
import { PageHeader, Panel, Pill } from "./ui";
import { Icon } from "./Icon";
import { ago } from "./time";

const PREDICTION_TEXT: Record<string, string> = {
  ready: "",
  no_model: "No active model",
  invalid_input: "Sensor input unusable",
  stale: "Telemetry stale",
};
const MODEL_KEY = "scentinel.model";

/** View 1: live monitoring and classification. The streaming widgets read the
 * shared ring buffer (stream.ts) and re-render themselves; this page renders
 * only when the 3 s REST snapshot or a control changes. */
export function Live({ deviceId }: { deviceId: string }) {
  const { data, error } = usePoll(() => api.live(deviceId), 3000, [deviceId]);
  const cfg = usePoll(() => api.config(), 20000);
  const { ev } = useReports();
  useEffect(() => { if (ev) setGuard(ev.demo_guard_config); }, [ev]);
  const [model, setModelState] = useState<LiveModel>(() => {
    try { return window.localStorage.getItem(MODEL_KEY) === "xgboost" ? "xgboost" : "svm"; } catch { return "svm"; }
  });
  const setModel = (m: LiveModel) => {
    setModelState(m);
    try { window.localStorage.setItem(MODEL_KEY, m); } catch { /* memory only */ }
  };
  const sockets = socketLabels(cfg.data ?? undefined) as Record<string, string>;

  if (error && !lastFrame(deviceId)) {
    return (
      <section className="page page--wide">
        <PageHeader title="Live monitoring" right={<Pill tone="bad">unavailable</Pill>} />
        <div className="empty">
          <b>Nothing to show for {deviceId}</b>
          This device has no stored telemetry, or the request was rejected. Pick another device above,
          or start the simulator with <span className="mono">python scripts/simulate.py</span>.
          <p className="error" role="alert" style={{ marginTop: 10 }}>{error}</p>
        </div>
      </section>
    );
  }

  const synthetic = data?.source === "synthetic";
  const predictionText = !data ? "" : data.prediction.status === "ready"
    ? data.prediction.label ?? "classified"
    : PREDICTION_TEXT[data.prediction.status] ?? data.prediction.status;

  return (
    <section className="page page--wide live">
      <PageHeader
        title="Live monitoring"
        sub={data ? <>
          <span className="mono">{data.device_id}</span> / sample {ago(data.sample_age_s * 1000)}
          {data.session ? <> / collecting {data.session.label}</> : null}
        </> : "Loading the latest stored sample"}
        right={data && (
          <div className="inline">
            {data.stale ? <Pill tone="warn">stale</Pill> : <Pill tone="ok">fresh</Pill>}
            <Pill tone={synthetic ? "cyan" : "neut"}>{synthetic ? "simulated" : "physical"}</Pill>
          </div>
        )}
      />

      {synthetic && (
        <p className="banner" role="note">
          Mode replay sesi rekaman.
        </p>
      )}
      {data?.stale && (
        <p className="banner warn" role="alert">
          Telemetri terhenti, menampilkan sampel terakhir.
        </p>
      )}

      <div className="live-hero">
        <PredictionPanel deviceId={deviceId} model={model} onModel={setModel} ev={ev}
                         snapshot={data?.comparison ?? null} />
        <RadarPanel deviceId={deviceId} model={model} ev={ev} />
      </div>

      <SensorCards deviceId={deviceId} sockets={sockets} />
      <TimeSeries deviceId={deviceId} />

      {data && (
        <>
          <div className="detect">
            <Panel title="Keputusan registry" className="detect-card">
              <p className={`verdict ${data.decision === "ALARM" ? "v-alarm" : data.decision === "QUIET" ? "v-quiet" : "v-none"}`}>
                {data.decision === "ALARM" ? "Kelas alarm"
                  : data.decision === "QUIET" ? "Kelas aman" : "Belum ada keputusan"}
              </p>
              <dl className="kv">
                <dt>Model</dt>
                <dd>{data.active_model ? `#${data.active_model.id} ${data.active_model.name}` : "tidak ada"}</dd>
                <dt>Prediksi</dt>
                <dd>{data.prediction.status === "ready"
                  ? <Pill tone="purple">{predictionText}</Pill>
                  : <Pill tone="warn">{predictionText}</Pill>}</dd>
                <dt>Pompa</dt>
                <dd>
                  <Pill tone={(data.pump?.reported_state ?? data.pump?.desired_state) === "on" ? "ok" : "neut"}>
                    {(data.pump?.reported_state ?? data.pump?.desired_state ?? "off").toUpperCase()}
                  </Pill>
                  {data.pump?.linked_session_id ? <span className="dim small"> sesi #{data.pump.linked_session_id}</span> : null}
                </dd>
                <dt>Aktuasi</dt><dd className="dim">Nonaktif</dd>
              </dl>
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
              <dt>XGBoost bundle</dt>
              <dd className="mono">{data.comparison?.bundle ? data.comparison.bundle.slice(0, 12) : "not loaded"}</dd>
              <dt>Alarm policy</dt>
              <dd>{data.alarm.policy.name} v{data.alarm.policy.version}</dd>
              <dt>Pump driver</dt>
              <dd className="mono">
                GPIO {data.pump?.gpio ?? 10} ({(data.pump?.active_level ?? "high").toUpperCase()}) / desired {data.pump?.desired_state ?? "off"} / reported {data.pump?.reported_state ?? "unknown"} / {data.pump?.reason ?? "-"}
              </dd>
            </dl>
          </details>
        </>
      )}
    </section>
  );
}
