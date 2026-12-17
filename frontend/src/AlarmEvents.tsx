import { api } from "./api";
import { usePoll } from "./hooks";
import { AlarmPanel } from "./AlarmPanel";
import { ErrorNote, Info, PageHeader, Panel, Pill } from "./ui";
import { SkeletonRows, SkeletonTiles, SlowNote, useSlow } from "./loading";

const KIND: Record<string, string> = {
  detection: "detection",
  model: "model",
  mode: "mode",
  alarm: "alarm",
  trigger: "alarm trigger",
  recovery: "recovery",
  ack: "acknowledged",
  state_change: "state change",
};

interface HistoryRow {
  key: string;
  at: string;
  kind: string;
  tone: "warn" | "ok";
  detail: string;
  device: string;
}

export function AlarmEvents({ deviceId }: { deviceId: string }) {
  const alarm = usePoll(() => api.alarmState(deviceId), 6000, [deviceId]);
  const policy = usePoll(() => api.alarmPolicy(), 30000);
  const alarmEvs = usePoll(() => api.alarmEvents(deviceId), 6000, [deviceId]);
  const events = usePoll(() => api.events(), 10000);
  const slow = useSlow(2500, deviceId);

  if (alarm.error) {
    return (
      <section className="page page--wide">
        <PageHeader title="Alarm & Events" right={<Pill tone="bad">unavailable</Pill>} />
        <ErrorNote what="Alarm" message={alarm.error} />
      </section>
    );
  }

  if (!alarm.data) {
    return (
      <section className="page page--wide" aria-busy="true">
        <div className="page-head">
          <div className="page-head-main">
            <h2>Alarm &amp; Events</h2>
            <p className="sub">Fetching the virtual alarm state, policy and event history.</p>
          </div>
          <span className="sk-status" role="status"><span className="sk-pulse" aria-hidden="true" />Loading alarm state</span>
        </div>
        <SkeletonTiles n={2} min={260} />
        <Panel><SkeletonRows n={4} cols={3} /></Panel>
        {slow && <SlowNote>Still loading. The device may be offline.</SlowNote>}
      </section>
    );
  }

  const classMap = (policy.data?.class_map ?? {}) as Record<string, string>;
  const groups = Object.entries(classMap).reduce<Record<string, string[]>>((acc, [k, v]) => {
    (acc[v] ??= []).push(k);
    return acc;
  }, {});

  const history: HistoryRow[] = [
    ...(alarmEvs.data?.events ?? []).map((e) => ({
      key: `a-${e.id}`,
      at: e.at,
      kind: e.kind,
      tone: (e.to === "ALARM" || e.kind === "trigger" ? "warn" : "ok") as "warn" | "ok",
      detail: `${e.from} -> ${e.to}${e.label ? ` (${e.label})` : ""}`,
      device: deviceId,
    })),
    ...(events.data?.events ?? [])
      .filter((e) => e.device_id === deviceId || e.device_id === "system")
      .map((e) => {
        const d = (e.detail ?? {}) as Record<string, unknown>;
        const detail = d.label ? `${String(d.label)} (${String(d.decision ?? e.kind)})`
          : d.kind ? `${String(d.kind)}${d.model_id ? ` #${String(d.model_id)}` : ""}` : "-";
        return {
          key: `e-${e.id}`,
          at: e.at,
          kind: e.kind,
          tone: (e.kind === "detection" ? "warn" : "ok") as "warn" | "ok",
          detail,
          device: e.device_id,
        };
      }),
  ].sort((a, b) => Date.parse(b.at) - Date.parse(a.at));

  const historyReady = Boolean(alarmEvs.data || events.data);

  return (
    <section className="page page--wide alarm-page">
      <PageHeader
        title="Alarm & Events"
        right={<Pill tone="neut">actuation disabled</Pill>}
      />

      <AlarmPanel deviceId={deviceId} alarm={alarm.data} onAck={() => { alarm.reload(); alarmEvs.reload(); }} />

      <div className="alarm-grid">
        <Panel title="Policy">
          {policy.data ? (
            <>
              <dl className="spec spec-2col">
                <div><dt>Name</dt><dd>{String(policy.data.name)}</dd></div>
                <div><dt>Version</dt><dd>v{String(policy.data.version)}</dd></div>
                <div><dt>Trigger</dt><dd>{String((policy.data.defaults as Record<string, unknown>)?.trigger_consecutive)} consecutive</dd></div>
                <div><dt>Recovery</dt><dd>{String((policy.data.defaults as Record<string, unknown>)?.recovery_consecutive)} consecutive</dd></div>
              </dl>
              {Object.entries(groups).map(([verdict, labels]) => (
                <div key={verdict} className="acq-row">
                  <Pill tone={verdict === "ALARM" ? "bad" : verdict === "QUIET" ? "ok" : "warn"}>{verdict}</Pill>
                  <span className="dim small mono">{labels.join(", ")}</span>
                  <span />
                </div>
              ))}
              <Info label="Virtual or actuated">
                The alarm is a versioned policy over model predictions. No actuator route exists
                in the backend, so nothing physical ever fires from this state.
              </Info>
            </>
          ) : <p className="loading">loading policy</p>}
        </Panel>

        <Panel title="Event history"
               right={<span className="dim small">{history.length} recorded</span>}>
          {(events.error || alarmEvs.error) && <ErrorNote what="Events" message={events.error ?? alarmEvs.error ?? ""} />}
          {!historyReady ? <p className="loading">loading events</p> : history.length === 0 ? (
            <div className="empty">
              <b>No events yet</b>
              Alarm changes, model actions and session events appear here.
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Time</th><th>Kind</th><th>Detail</th><th>Device</th></tr></thead>
                <tbody>
                  {history.slice(0, 14).map((e) => (
                    <tr key={e.key}>
                      <td className="mono small ev-time">{new Date(e.at).toLocaleTimeString()}</td>
                      <td>
                        <span className={`status status-${e.tone === "warn" ? "warming_up" : "ok"}`}>
                          {KIND[e.kind] ?? e.kind}
                        </span>
                      </td>
                      <td className="mono small">{e.detail}</td>
                      <td className="mono small dim">{e.device}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </section>
  );
}
