import { useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import { Empty, Info, PageHeader, Panel, Pill, Spec } from "./ui";
import { Icon } from "./Icon";
import { SkeletonRows, SlowNote, useSlow } from "./loading";
import { ago } from "./time";

const fmt = (v: number | null | undefined) => (v == null ? "not evaluated" : v.toFixed(3));

// Backend codes are precise but unreadable. Operators get the sentence, engineers
// get the code in the details block.
const HOLDOUT: Record<string, string> = {
  session_grouped: "Session-grouped holdout",
  holdout_unavailable_dataset_too_small: "Not enough sessions for independent evaluation",
};
const humanize = (code: string) => HOLDOUT[code] ?? code.replace(/_/g, " ");

export function Training({ selectedSessions, onTrained, onNavigate }: {
  selectedSessions: number[];
  onTrained: () => void;
  onNavigate?: (v: "datasets" | "registry") => void;
}) {
  const [name, setName] = useState("scentinel-svm");
  const [ack, setAck] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const models = usePoll(() => api.models(), 10000);
  const cfg = usePoll(() => api.config(), 30000);

  const train = async () => {
    setBusy(true); setError(null); setMessage(null);
    try {
      const r = await api.train(selectedSessions, name, ack);
      setMessage(`Model #${r.model_id} trained. Accuracy ${fmt(r.metrics.accuracy)}, macro F1 ${fmt(r.metrics.macro_f1)}. ${humanize(r.metrics.holdout)}.`);
      await models.reload(); onTrained();
    } catch (e) {
      setError(e instanceof Error ? e.message : "training failed");
    } finally {
      setBusy(false);
    }
  };

  const active = models.data?.models.find((m) => m.active) ?? null;
  const enough = selectedSessions.length >= 2;

  return (
    <section className="page page--focus">
      <PageHeader
        title="SVM Training"
        right={active ? <Pill tone="purple">active #{active.id}</Pill> : <Pill tone="neut">no active model</Pill>}
      />

      <Panel title="Readiness" prime
             right={<Pill tone={enough ? "ok" : "warn"}>{enough ? "ready" : "blocked"}</Pill>}>
        <div className="workflow">
          <div className={`step ${enough ? "state-done" : "state-blocked"}`}>
            <span className="step-num">1</span>
            <div className="step-body">
              <div className="step-title">Select labelled sessions</div>
              <div className="step-note">
                {enough ? selectedSessions.join(", ") : "At least two closed sessions are required."}
              </div>
            </div>
            {onNavigate && <button onClick={() => onNavigate("datasets")}>Open Datasets</button>}
          </div>
          <div className="step">
            <span className="step-num">2</span>
            <div className="step-body">
              <div className="step-title">Name the artifact</div>
              <div className="step-note">Stored with its pipeline and evaluation report.</div>
            </div>
            <input value={name} onChange={(e) => setName(e.target.value)} aria-label="model name" />
          </div>
          <div className="step">
            <span className="step-num">3</span>
            <div className="step-body">
              <div className="step-title">Train and store</div>
              <div className="step-note">
                Synthetic-only selections need an explicit acknowledgement.
              </div>
            </div>
            <button className="primary" onClick={train} disabled={busy || !enough}>
              <Icon name="training" size={15} /> {busy ? "training" : "Train model"}
            </button>
          </div>
        </div>
        <label className="check" style={{ marginTop: 12 }}>
          <input type="checkbox" checked={ack} onChange={(e) => setAck(e.target.checked)} />
          acknowledge synthetic-only data
        </label>
        {message && <p className="banner ok" style={{ marginTop: 12 }}>{message}</p>}
        {error && <p className="banner bad" role="alert" style={{ marginTop: 12 }}>{error}</p>}
      </Panel>

      <Panel title="Pipeline">
        <Spec items={[
          { k: "Features", v: (cfg.data?.features ?? ["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv", "temperature_c", "humidity_rh"]).join(", ") },
          { k: "Scaler", v: "MinMaxScaler" },
          { k: "Estimator", v: "SVC, rbf" },
          { k: "Evaluation", v: "Session-grouped holdout" },
        ]} />
        <Info label="Why the holdout matters">
          Entire sessions are held out, so rows from one recording cannot leak into training.
          Synthetic-only runs are marked as software validation and are never presented as
          physical performance.
        </Info>
      </Panel>
    </section>
  );
}

export function Registry() {
  const { data, error, reload } = usePoll(() => api.models(), 8000);
  const slow = useSlow(2500);
  const [actError, setActError] = useState<string | null>(null);

  const act = async (id: number, on: boolean) => {
    try {
      setActError(null);
      on ? await api.activate(id) : await api.deactivate(id);
      await reload();
    } catch (e) {
      setActError(e instanceof Error ? e.message : "activation failed");
    }
  };

  if (error) {
    return (
      <section className="page page--wide">
        <PageHeader title="Model Registry" right={<Pill tone="bad">unavailable</Pill>} />
        <div className="empty"><b>Registry unavailable</b>{error}</div>
      </section>
    );
  }

  if (!data) {
    return (
      <section className="page page--room" aria-busy="true">
        <div className="page-head">
          <div className="page-head-main">
            <h2>Model Registry</h2>
            <p className="sub">Fetching artifacts, metrics and activation state.</p>
          </div>
          <span className="sk-status" role="status"><span className="sk-pulse" aria-hidden="true" />Loading models</span>
        </div>
        <Panel><SkeletonRows n={3} cols={6} /></Panel>
        {slow && <SlowNote>Still loading. The registry may be reading model artifacts from storage.</SlowNote>}
      </section>
    );
  }

  const active = data.models.find((m) => m.active) ?? null;

  return (
    <section className="page page--wide">
      <PageHeader
        title="Model Registry"
        right={active ? <Pill tone="ok">active #{active.id}</Pill> : <Pill tone="neut">nothing active</Pill>}
      />

      {actError && <p className="banner bad" role="alert">{actError}</p>}

      {active && (
        <Panel title="Active model" prime>
          <div className="inline" style={{ gap: 24, flexWrap: "wrap", alignItems: "flex-start" }}>
            <div>
              <div className="mono" style={{ fontSize: "var(--t-metric)", fontWeight: 600 }}>
                #{active.id} {active.name}
              </div>
              <div className="dim small">
                {active.dataset_source} data / {active.labels.length} classes / trained {ago(Date.now() - Date.parse(active.created_at))}
              </div>
            </div>
            <Spec items={[
              { k: "Accuracy", v: fmt(active.metrics.accuracy) },
              { k: "Macro F1", v: fmt(active.metrics.macro_f1) },
              { k: "Evaluation", v: humanize(active.metrics.holdout) },
              { k: "Profile", v: active.profile_id },
            ]} />
          </div>
          <div className="row" style={{ marginBottom: 0 }}>
            <button onClick={() => act(active.id, false)}>Deactivate</button>
          </div>
        </Panel>
      )}

      <Panel title="Artifacts"
             right={<span className="dim small">{data.models.length} model{data.models.length === 1 ? "" : "s"}</span>}>
        {data.models.length === 0 ? (
          <Empty title="No trained models">Train one in SVM Training once two labelled sessions exist.</Empty>
        ) : (
          <div className="table-wrap">
            <table className="eng">
              <thead>
                <tr>
                  <th>#</th><th>Model</th><th>Classes</th><th>Source</th>
                  <th className="num">Accuracy</th><th className="num">Macro F1</th>
                  <th>Evaluation</th><th>Profile</th><th>State</th><th />
                </tr>
              </thead>
              <tbody>
                {data.models.map((m) => (
                  <tr key={m.id} className={m.active ? "hit" : ""}>
                    <td className="mono">{m.id}</td>
                    <td className="mono">{m.name}</td>
                    <td className="small">{m.labels.join(", ")}</td>
                    <td><Pill tone={m.dataset_source === "physical" ? "ok" : "cyan"}>{m.dataset_source}</Pill></td>
                    <td className="mono num">{fmt(m.metrics.accuracy)}</td>
                    <td className="mono num">{fmt(m.metrics.macro_f1)}</td>
                    <td className="small">{humanize(m.metrics.holdout)}</td>
                    <td className="mono small">{m.profile_id}</td>
                    <td>{m.active ? <Pill tone="ok">active</Pill> : <Pill tone="neut">idle</Pill>}</td>
                    <td style={{ textAlign: "right" }}>
                      <button onClick={() => act(m.id, !m.active)}>
                        {m.active ? "deactivate" : "activate"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <Info label="Compatibility">
          A model only runs while its stored profile matches the current hardware profile.
          Activation is refused when the sensor mapping drifted, and artifacts are checked
          against their stored hash on load.
        </Info>
      </Panel>
    </section>
  );
}
