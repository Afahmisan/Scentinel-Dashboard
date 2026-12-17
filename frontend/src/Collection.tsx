import { useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import { baselineOf, SensorChart, useHistory, type SensorKey } from "./TrendChart";
import { INSTALLED, INSTALLED_KEYS, QUALITY_TEXT, qualityTone, socketLabels } from "./sensors";
import { Info, PageHeader, Pill } from "./ui";
import { Icon } from "./Icon";

const LABELS = ["normal", "dupa", "rokok", "kayu", "kain", "kertas", "daun"];
const PHASES = ["baseline", "exposure", "recovery"];
const RECENT_ROWS = 12;

const QUALITY_ORDER = ["ok", "unverified", "warming_up", "missing", "invalid", "saturated", "flatline"];

function worstStatus(q?: Record<string, { status?: string }>): string {
  let worst = "ok";
  for (const entry of Object.values(q ?? {})) {
    const st = entry?.status ?? "unverified";
    if (QUALITY_ORDER.indexOf(st) > QUALITY_ORDER.indexOf(worst)) worst = st;
  }
  return worst;
}

/** Median gap between browser-observed samples, in milliseconds. */
function observedInterval(points: { t: number }[]): number | null {
  if (points.length < 3) return null;
  const gaps: number[] = [];
  for (let i = 1; i < points.length; i++) {
    const d = points[i].t - points[i - 1].t;
    if (d > 0 && d < 120000) gaps.push(d);
  }
  if (!gaps.length) return null;
  gaps.sort((a, b) => a - b);
  return gaps[Math.floor(gaps.length / 2)];
}

const clock = (t: number) => new Date(t).toLocaleTimeString();
const duration = (ms: number) => {
  const s = Math.max(0, Math.round(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

export function Collection({ deviceId }: { deviceId: string }) {
  const live = usePoll(() => api.live(deviceId), 3000, [deviceId]);
  const sessions = usePoll(() => api.sessions(), 3000);
  const cfg = usePoll(() => api.config(), 20000);
  const history = useHistory(deviceId);

  const [label, setLabel] = useState("normal");
  const [phase, setPhase] = useState("baseline");
  const [operator, setOperator] = useState("dewan");
  const [notes, setNotes] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [downloading, setDownloading] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());

  const list = sessions.data?.sessions ?? [];
  const open = list.find((s) => s.status === "open" && s.device_id === deviceId) ?? null;
  const closed = list.filter((s) => s.status === "closed" && s.device_id === deviceId)[0] ?? null;

  useEffect(() => {
    if (!open) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [open?.id]);

  const startMs = open ? Date.parse(open.started_at) : null;
  const sessionHistory = useMemo(
    () => (startMs ? history.filter((p) => p.t >= startMs) : []),
    [history, startMs],
  );
  const chartPoints = open ? sessionHistory : history;
  const baseline = useMemo(() => baselineOf(chartPoints, INSTALLED_KEYS), [chartPoints]);
  const sockets = socketLabels(cfg.data ?? undefined);

  const l = live.data;
  const synthetic = l?.source === "synthetic";
  const stale = l?.stale ?? true;
  const validChannels = INSTALLED_KEYS.filter((k) => l?.quality[k]?.status === "ok").length;
  const interval = observedInterval(sessionHistory);
  const recent = sessionHistory.slice(-RECENT_ROWS).reverse();
  const pumpDesired = l?.pump?.desired_state ?? (open ? "on" : "off");
  const pumpReported = l?.pump?.reported_state;
  const dhtGpio = cfg.data?.dht11?.gpio ?? 2;
  const pumpGpio = l?.pump?.gpio ?? cfg.data?.actuators?.pump?.gpio ?? 10;

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.startSession({ device_id: deviceId, label: label.trim(), phase, operator, notes });
      await sessions.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : "start failed");
    } finally {
      setBusy(false);
    }
  };

  const stop = async () => {
    if (!open) return;
    setBusy(true);
    setError(null);
    try {
      await api.stopSession(open.id);
      await sessions.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : "stop failed");
    } finally {
      setBusy(false);
    }
  };

  const download = async (id: number) => {
    setDownloading(id);
    setError(null);
    try {
      await api.downloadDatasetCsv(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "download failed");
    } finally {
      setDownloading(null);
    }
  };

  return (
    <section className="page page--wide">
      <PageHeader
        title="Data Collection"
        right={
          <div className="inline">
            {open
              ? <span className="rec-chip"><span className="rec-dot" aria-hidden />recording</span>
              : <Pill tone={l?.session ? "warn" : "neut"}>idle</Pill>}
            {l && <Pill tone={synthetic ? "cyan" : "ok"}>{synthetic ? "simulated" : "physical"}</Pill>}
          </div>
        }
      />

      {stale && !open && (
        <p className="banner warn">No fresh telemetry from {deviceId}. The counters below stay at zero until samples arrive.</p>
      )}
      {l?.stale && open && (
        <p className="banner warn" role="alert">
          Telemetry is stale. The session stays open, but no new samples are reaching the backend.
        </p>
      )}
      {synthetic && (
        <p className="banner" role="note">
          Simulated source. Sessions recorded now are synthetic and are marked as such in the dataset.
        </p>
      )}
      {error && <p className="banner bad" role="alert">{error}</p>}

      {open ? (
        <div className="rec-panel">
          <div className="rec-head">
            <div>
              <span className="label">session</span>
              <span className="rec-id">#{open.id}</span>
              <span className="rec-meta">
                {open.label} / {open.phase}
              </span>
            </div>
            <button className="danger" onClick={stop} disabled={busy}>
              {busy ? "stopping" : "Stop recording"}
            </button>
          </div>

          <div className="rec-grid">
            <div><span className="label">elapsed</span><b className="mono">{duration(now - Date.parse(open.started_at))}</b></div>
            <div><span className="label">recorded samples</span><b className="mono">{open.samples}</b></div>
            <div><span className="label">observed in browser</span><b className="mono">{sessionHistory.length}</b></div>
            <div><span className="label">sampling interval</span>
              <b className="mono">{interval == null ? "n/a" : `${Math.round(interval)} ms`}</b></div>
            <div><span className="label">valid channels</span>
              <b className="mono">{validChannels}/{INSTALLED.length}</b></div>
            <div><span className="label">latest sample</span>
              <b className="mono">{sessionHistory.length ? clock(sessionHistory[sessionHistory.length - 1].t) : "none"}</b></div>
            <div><span className="label">pump (GPIO{pumpGpio})</span>
              <b className="mono">
                {pumpDesired.toUpperCase()}
                {pumpReported ? ` / device ${pumpReported.toUpperCase()}` : ""}
              </b></div>
          </div>
          <Info label="Two counters & sampling pump">
            Recorded samples is the backend count for this session. Observed in browser counts
            frames this browser received after the session started, and lags when a frame is
            missed. Starting a session sends ON (10 s renewable TTL) to the pump relay on GPIO {pumpGpio};
            stopping sends OFF.
          </Info>
        </div>
      ) : (
        <div className="card">
          <div className="card-head">
            <h3>New session</h3>
            <span className="dim small">
              pump GPIO {pumpGpio}: {pumpReported ?? pumpDesired} (auto ON when recording)
            </span>
          </div>
          <div className="row">
            <label>Label
              <input value={label} onChange={(e) => setLabel(e.target.value)} list="labels" />
              <datalist id="labels">{LABELS.map((l) => <option key={l} value={l} />)}</datalist>
            </label>
            <label>Phase
              <select value={phase} onChange={(e) => setPhase(e.target.value)}>
                {PHASES.map((p) => <option key={p}>{p}</option>)}
              </select>
            </label>
            <label>Operator<input value={operator} onChange={(e) => setOperator(e.target.value)} /></label>
            <label>Notes<input value={notes} onChange={(e) => setNotes(e.target.value)} /></label>
            <button className="primary" onClick={start} disabled={busy || !label.trim()}>
              <Icon name="collection" size={15} /> {busy ? "starting" : "Start recording"}
            </button>
          </div>
          <Info label="When recording starts">
            On the next sample the backend accepts for {deviceId}, and the pump relay on GPIO {pumpGpio} is
            energized (active HIGH) until Stop recording is pressed. Labels are written by the operator,
            never by a prediction.
          </Info>
        </div>
      )}

      <div className="sensor-grid">
        {INSTALLED.map(({ key, label: name }) => {
          const q = l?.quality[key];
          const v = l?.readings[key];
          const tone = qualityTone(q?.status);
          const base = baseline?.values[key];
          const delta = base != null && v != null ? v - base : null;
          return (
            <div className={`sensor-card compact tone-${tone}`} key={key}>
              <header>
                <span className="sensor-name">{name}{sockets[key] && <small className="socket-tag">{sockets[key]}</small>}</span>
                <span className={`status status-${q?.status ?? "unverified"}`}>
                  {QUALITY_TEXT[q?.status ?? "unverified"] ?? q?.status ?? "no data"}
                </span>
              </header>
              <div className="sensor-value">{v == null ? "n/a" : Math.round(v)}<span className="unit">mV</span></div>
              <div className="sensor-raw mono">raw {q?.raw ?? "-"} / {q?.age_ms == null ? "no age" : `${q.age_ms} ms`}</div>
              <div className="sensor-raw mono">
                {delta == null ? "no baseline" : `${delta > 0 ? "+" : ""}${delta.toFixed(0)} mV from baseline`}
              </div>
            </div>
          );
        })}
        {[
          { key: "temperature_c", name: "Temp", unit: "°C" },
          { key: "humidity_rh", name: "Humidity", unit: "%RH" },
        ].map(({ key, name, unit }) => {
          const q = l?.quality[key];
          const v = l?.readings[key];
          const tone = qualityTone(q?.status);
          return (
            <div className={`sensor-card compact tone-${tone}`} key={key}>
              <header>
                <span className="sensor-name">{name}<small className="socket-tag">GPIO{dhtGpio}</small></span>
                <span className={`status status-${q?.status ?? "unverified"}`}>
                  {QUALITY_TEXT[q?.status ?? "unverified"] ?? q?.status ?? "no data"}
                </span>
              </header>
              <div className="sensor-value">{v == null ? "n/a" : v.toFixed(1)}<span className="unit">{unit}</span></div>
              <div className="sensor-raw mono">DHT11 / {q?.age_ms == null ? "no age" : `${q.age_ms} ms`}</div>
            </div>
          );
        })}
      </div>

      <div className="chart-panel">
        <div className="chart-toolbar">
          <span className="label">{open ? "session experiment chart" : "live telemetry, not recorded"}</span>
          <span className="spacer" />
          <span className="dim small">
            {open
              ? `${sessionHistory.length} samples since session start ${clock(Date.parse(open.started_at))}`
              : `${history.length} samples received in this browser`}
          </span>
        </div>
        <SensorChart points={chartPoints} hidden={new Set<SensorKey>()} mode="abs" windowS={null} height={260} />
        <div className="chart-foot">
          <span>
            {open
              ? "Only samples received after the session started are drawn. Pre-session frames are not part of the dataset."
              : "Start a session to begin a separate session chart. Nothing here is stored while idle."}
          </span>
          <span className="baseline-note">
            {sessionHistory.length && open
              ? ""
              : baseline ? `Baseline available from ${clock(baseline.t)}` : "No baseline sample in the buffer."}
          </span>
        </div>
      </div>

      {open && (
        <div className="card">
          <div className="card-head">
            <h3>Recent samples</h3>
            <span className="dim small">last {Math.min(RECENT_ROWS, recent.length)} observed in this browser</span>
          </div>
          {recent.length === 0 ? (
            <div className="empty">
              <b>No sample yet</b>
              The session is open. Rows appear as soon as telemetry arrives.
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Time</th><th>Seq</th>
                    {INSTALLED.map((s) => <th key={s.key}>{s.label}</th>)}
                    <th>Temp</th><th>RH</th><th>Quality</th>
                  </tr>
                </thead>
                <tbody>
                  {recent.map((p) => (
                    <tr key={`${p.t}-${p.seq ?? 0}`}>
                      <td className="mono small">{clock(p.t)}</td>
                      <td className="mono small">{p.seq ?? "-"}</td>
                      {INSTALLED.map((s) => (
                        <td key={s.key} className="mono">
                          {p.values[s.key] == null ? "-" : Math.round(p.values[s.key] as number)}
                        </td>
                      ))}
                      <td className="mono">{p.values.temperature_c == null ? "-" : `${p.values.temperature_c.toFixed(1)}°`}</td>
                      <td className="mono">{p.values.humidity_rh == null ? "-" : `${p.values.humidity_rh.toFixed(0)}%`}</td>
                      <td><span className={`status status-${worstStatus(p.quality)}`}>{QUALITY_TEXT[worstStatus(p.quality)] ?? worstStatus(p.quality)}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <Info label="Browser view or database rows">
            Rows are frames this browser received. The recorded count above is the database
            count. There is no per-sample endpoint for an open session, so confirmed rows
            arrive with the dataset export.
          </Info>
        </div>
      )}

      {!open && closed && (
        <div className="card">
          <div className="card-head">
            <h3>Last session</h3>
            <button onClick={() => download(closed.id)} disabled={downloading === closed.id}>
              <Icon name="datasets" size={15} /> {downloading === closed.id ? "preparing" : "Download CSV"}
            </button>
          </div>
          <dl className="kv">
            <dt>Session</dt><dd className="mono">#{closed.id} {closed.label} / {closed.phase}</dd>
            <dt>Samples</dt><dd className="mono">{closed.samples} persisted</dd>
            <dt>Duration</dt>
            <dd className="mono">
              {closed.stopped_at
                ? duration(Date.parse(closed.stopped_at) - Date.parse(closed.started_at))
                : "not closed"}
            </dd>
            <dt>Operator</dt><dd>{closed.operator || "not recorded"}</dd>
            <dt>Profile</dt><dd className="mono">{closed.hardware_profile}</dd>
            <dt>Channels</dt>
            <dd>
              {(() => {
                const from = Date.parse(closed.started_at);
                const to = closed.stopped_at ? Date.parse(closed.stopped_at) : Infinity;
                const win = history.filter((p) => p.t >= from && p.t <= to);
                if (!win.length) return "not observed in this browser";
                const seen = INSTALLED.filter((s) => win.some((p) => p.values[s.key] != null));
                const worst = win.reduce((w, p) => {
                  const next = worstStatus(p.quality);
                  return QUALITY_ORDER.indexOf(next) > QUALITY_ORDER.indexOf(w) ? next : w;
                }, "ok");
                return `${seen.length}/${INSTALLED.length} reporting, worst quality ${QUALITY_TEXT[worst] ?? worst}`;
              })()}
            </dd>
          </dl>
          <Info label="Where these numbers come from">
            Count and duration are backend facts. Channel availability and quality come from
            frames this browser still holds, so they read “not observed” once the buffer has
            moved on. The dataset export is authoritative.
          </Info>
        </div>
      )}

      <div className="card">
        <div className="card-head">
          <h3>Session history</h3>
          <span className="dim small">{(sessions.data?.sessions ?? []).length} sessions</span>
        </div>
        {list.length === 0 ? (
          <div className="empty"><b>No sessions yet</b>Start a recording to create the first one.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>#</th><th>Device</th><th>Label</th><th>Phase</th><th>Status</th><th>Samples</th><th>Started</th><th>Profile</th></tr>
              </thead>
              <tbody>
                {list.map((s) => (
                  <tr key={s.id}>
                    <td className="mono">{s.id}</td>
                    <td className="mono">{s.device_id}</td>
                    <td>{s.label}</td>
                    <td>{s.phase}</td>
                    <td>
                      <span className={`status ${s.status === "open" ? "status-warming_up" : "status-ok"}`}>
                        {s.status === "open" ? "recording" : "closed"}
                      </span>
                    </td>
                    <td className="mono">{s.samples}</td>
                    <td className="mono small">{new Date(s.started_at).toLocaleString()}</td>
                    <td className="mono small">{s.hardware_profile}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}
