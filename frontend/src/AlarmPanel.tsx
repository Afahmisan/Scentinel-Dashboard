import { useState } from "react";
import { AlertTriangle, Flame, ShieldCheck } from "lucide-react";
import { api } from "./api";

export function AlarmPanel({ deviceId, alarm, onAck }: {
  deviceId: string;
  alarm: {
    state: "QUIET" | "ALARM" | "UNKNOWN"; alarm_streak: number; quiet_streak: number;
    last_label: string | null; acked_at: string | null; acked_by: string | null;
    policy: { version: number; name: string }; actuation_enabled: boolean;
  };
  onAck?: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState("");

  const ack = async () => {
    setBusy(true); setError(null);
    try {
      await api.ackAlarm(deviceId, note);
      onAck?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : "ack failed");
    } finally {
      setBusy(false);
    }
  };

  const cls = alarm.state === "ALARM" ? "alarm-state alarm-on"
    : alarm.state === "QUIET" ? "alarm-state alarm-quiet" : "alarm-state alarm-unknown";
  const StateIcon = alarm.state === "ALARM" ? Flame : alarm.state === "QUIET" ? ShieldCheck : AlertTriangle;

  return (
    <div className={cls}>
      <h3>Virtual alarm</h3>
      <p className="alarm-state-value alarm-state-head" data-testid="alarm-state">
        <StateIcon size={24} strokeWidth={2} aria-hidden="true" />
        {alarm.state}
      </p>
      <dl className="kv">
        <dt>Policy</dt><dd>{alarm.policy.name} v{alarm.policy.version}</dd>
        <dt>Last label</dt><dd>{alarm.last_label ?? "-"}</dd>
        <dt>Streaks</dt><dd>{alarm.alarm_streak} alarm / {alarm.quiet_streak} quiet</dd>
        <dt>Acknowledged</dt>
        <dd>{alarm.acked_at ? `${alarm.acked_by} @ ${alarm.acked_at}` : "no"}</dd>
        <dt>Actuation</dt><dd className="dim">nonaktif (virtual)</dd>
      </dl>
      {alarm.state === "ALARM" && (
        <div className="row">
          <input placeholder="acknowledgement note" value={note}
                 onChange={(e) => setNote(e.target.value)} />
          <button onClick={ack} disabled={busy}>Acknowledge</button>
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {alarm.state === "UNKNOWN" && (
        <p className="banner warn alarm-warn-row">
          <AlertTriangle size={16} strokeWidth={1.8} aria-hidden="true" />
          Belum ada prediksi valid. Status udara belum dapat dipastikan.
        </p>
      )}
    </div>
  );
}
