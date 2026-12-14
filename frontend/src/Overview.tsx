import { api } from "./api";
import { usePoll } from "./hooks";
import { Empty, ErrorNote, Info, PageHeader, Panel, Pill, Spec } from "./ui";
import { SensorChart, useHistory } from "./TrendChart";
import { INSTALLED } from "./sensors";
import { ago } from "./time";

const SOCKETS = ["S1", "S2", "S3", "S4", "S5", "S6"];
const COLS = [86, 210, 334];
const ROWS = [96, 206];

type SocketState = {
  id: string;
  sensorKey: string | null;
  reserved: boolean;
  name: string;
  addr: string | null;
  channel: string | null;
  mv: number | null;
};

const hex = (n: number | null | undefined) => (n == null ? null : `0x${n.toString(16).toUpperCase()}`);

function SocketBoard({ sockets }: { sockets: SocketState[] }) {
  return (
    <div className="board">
      <svg viewBox="0 0 420 308" role="img"
           aria-label={`Sensor socket array, three columns by two rows: ${sockets.map((s) => `${s.id} ${s.name}`).join(", ")}`}>
        <rect className="b-pcb" x="8" y="8" width="404" height="292" rx="7" />
        {[[20, 20], [400, 20], [20, 288], [400, 288]].map(([cx, cy]) => (
          <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r="4" fill="none" stroke="#2b3038" strokeWidth="1" />
        ))}
        {sockets.map((s, i) => {
          const cx = COLS[i % 3];
          const cy = ROWS[Math.floor(i / 3)];
          const meta = s.reserved ? "empty by design" : [s.addr, s.channel].filter(Boolean).join(" ");
          return (
            <g key={s.id} className={s.reserved ? "b-reserved" : ""}>
              <text className="b-silk" x={cx - 38} y={cy + 4} textAnchor="end">{s.id}</text>
              <circle className="b-can" cx={cx} cy={cy} r="26" />
              {!s.reserved && (
                <>
                  <circle className="b-can-inner" cx={cx} cy={cy} r="17" />
                  <path className="b-vent"
                        d={`M${cx - 10} ${cy - 4}h20M${cx - 10} ${cy + 1}h20M${cx - 10} ${cy + 6}h20`} />
                </>
              )}
              <text className="b-name" x={cx} y={cy + 44} textAnchor="middle">{s.name}</text>
              <text className="b-chan" x={cx} y={cy + 58} textAnchor="middle">{meta}</text>
              {!s.reserved && (
                <text className="b-value" x={cx} y={cy + 71} textAnchor="middle">
                  {s.mv == null ? "no reading" : `${Math.round(s.mv)} mV`}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function Overview({ deviceId, onSelect }: {
  deviceId: string;
  onSelect?: (id: string) => void;
}) {
  const devices = usePoll(() => api.devices(), 12000);
  const cfg = usePoll(() => api.config(), 15000);
  const models = usePoll(() => api.models(), 20000);
  const live = usePoll(() => api.live(deviceId), 6000, [deviceId]);
  const history = useHistory(deviceId);

  if (devices.error) return <ErrorNote what="Overview" message={devices.error} />;
  if (!devices.data) return <p className="loading">loading fleet state</p>;

  const list = devices.data.devices;
  const active = models.data?.models.find((m) => m.active) ?? null;
  const socketsCfg = cfg.data?.sockets ?? {};
  const sensorMap = cfg.data?.sensor_map ?? {};
  const l = live.data;
  const noData = !l;
  const stale = l?.stale ?? true;
  const synthetic = l?.source === "synthetic";
  const inFleet = list.some((d) => d.device_id === deviceId);

  const sockets: SocketState[] = SOCKETS.map((id) => {
    const key = socketsCfg[id];
    const reserved = !key || key === "reserved";
    const sensor = key && !reserved ? sensorMap[key] : undefined;
    return {
      id,
      sensorKey: key ?? null,
      reserved,
      name: reserved ? "Reserved" : (key?.toUpperCase().replace("MQ", "MQ-") ?? "Unconfigured"),
      addr: hex(sensor?.adc_address),
      channel: sensor?.adc_channel != null ? `A${sensor.adc_channel}` : null,
      mv: reserved ? null : l?.readings[`${key}_mv`] ?? null,
    };
  });

  const populated = sockets.filter((s) => !s.reserved);
  const okNow = populated.filter((s) => s.sensorKey && l?.quality[`${s.sensorKey}_mv`]?.status === "ok").length;
  const dhtCfg = cfg.data?.dht11;
  const pumpCfg = cfg.data?.actuators?.pump;
  const temp = l?.readings.temperature_c;
  const hum = l?.readings.humidity_rh;
  const tempQ = l?.quality.temperature_c?.status ?? "unverified";
  const humQ = l?.quality.humidity_rh?.status ?? "unverified";
  const pumpDesired = l?.pump?.desired_state ?? (l?.session ? "on" : "off");
  const pumpReported = l?.pump?.reported_state;
  const pumpDisplay = pumpReported ? `${pumpReported}${pumpReported !== pumpDesired ? ` (want ${pumpDesired})` : ""}` : pumpDesired;

  const alarmState = noData ? "UNKNOWN" : l?.alarm.state ?? "UNKNOWN";
  const stateClass = alarmState === "ALARM" ? "s-alarm" : alarmState === "QUIET" ? "s-quiet" : active ? "s-unknown" : "s-nomodel";
  const stateNote = alarmState === "ALARM"
    ? "Alarm class on the latest sample. Virtual only, no actuator is wired."
    : alarmState === "QUIET"
      ? "Classified as a quiet class. Not a safety certificate."
      : noData ? "No telemetry yet, so there is no detection state."
        : active ? "No usable prediction for the latest sample. Unknown is not safe."
          : "No model active. Train one to get detection states.";

  return (
    <section className="page page--wide">
      <PageHeader
        title="Overview"
        right={<span className="dim mono small">{list.length} device{list.length === 1 ? "" : "s"} in fleet</span>}
      />

      <div className="hero">
        <div>
          <span className="label">device</span>
          <div className="hero-id">
            <h1>{deviceId}</h1>
            {!inFleet && <Pill tone="warn">not in fleet</Pill>}
            {noData ? <Pill tone="warn">no telemetry</Pill>
              : stale ? <Pill tone="warn">stale</Pill>
              : <Pill tone="ok">receiving</Pill>}
            {!noData && <Pill tone={synthetic ? "cyan" : "neut"}>{synthetic ? "simulated" : "physical"}</Pill>}
          </div>

          <div className={`hero-state ${stateClass}`}>
            <p className="hero-state-value">{alarmState}</p>
            <p className="hero-state-note">{stateNote}</p>
          </div>
          {stale && !noData && (
            <p className="dim small" style={{ marginTop: 10 }}>
              Readings below are from the last sample, {ago((l?.sample_age_s ?? 0) * 1000)}.
            </p>
          )}
        </div>

        <div className="hero-side">
          <Spec items={[
            { k: "Sensors ok", v: `${okNow}/${populated.length}`, big: true },
            { k: "Sample age", v: noData ? "n/a" : ago((l?.sample_age_s ?? 0) * 1000), big: false },
            { k: "Model", v: active ? `#${active.id}` : "none", big: false },
            { k: "Pump (GPIO10)", v: pumpDisplay, big: false },
          ]} />
          <div className="dim small">
            {cfg.data?.profile_id ?? "profile unavailable"} /{" "}
            {cfg.data?.profile_verified ? "verified" : "unverified mapping"}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <Panel title="Sensor acquisition"
               right={<Pill tone={okNow === populated.length ? "ok" : "warn"}>
                 {okNow === populated.length ? "nominal" : "check"}
               </Pill>}>
          <div className="acq-list">
            {populated.map((s) => {
              const q = s.sensorKey ? l?.quality[`${s.sensorKey}_mv`] : undefined;
              return (
                <div className="acq-row" key={s.id}>
                  <span className="acq-name">{s.name}</span>
                  <span className="dim mono small">
                    {s.id} {s.addr} {s.channel}
                  </span>
                  <span className="acq-val">
                    {s.mv == null ? "no reading" : `${Math.round(s.mv)} mV`}
                    {"  "}
                    <span className={`status status-${q?.status ?? "unverified"}`}>
                      {q?.status === "warming_up" ? "warming up" : q?.status ?? "unverified"}
                    </span>
                  </span>
                </div>
              );
            })}
            <div className="acq-row">
              <span className="acq-name">DHT11 Temp</span>
              <span className="dim mono small">GPIO {dhtCfg?.gpio ?? 2}</span>
              <span className="acq-val">
                {temp == null ? "no reading" : `${temp.toFixed(1)} °C`}
                {"  "}
                <span className={`status status-${tempQ}`}>{tempQ}</span>
              </span>
            </div>
            <div className="acq-row">
              <span className="acq-name">DHT11 RH</span>
              <span className="dim mono small">GPIO {dhtCfg?.gpio ?? 2}</span>
              <span className="acq-val">
                {hum == null ? "no reading" : `${hum.toFixed(1)} %`}
                {"  "}
                <span className={`status status-${humQ}`}>{humQ}</span>
              </span>
            </div>
            <div className="acq-row">
              <span className="acq-name">Pump Relay</span>
              <span className="dim mono small">
                GPIO {pumpCfg?.gpio ?? 10} {(pumpCfg?.active_level ?? "high").toUpperCase()}
              </span>
              <span className="acq-val">
                <span className={`status ${pumpDisplay.startsWith("on") ? "status-ok" : "status-unverified"}`}>
                  {pumpDisplay}
                </span>
              </span>
            </div>
          </div>
        </Panel>

        <Panel title="Recent telemetry"
               right={<span className="dim small">{history.length} samples</span>}>
          <SensorChart points={history} hidden={new Set()} mode="abs" windowS={null} height={168} />
          <p className="footnote" style={{ marginTop: 6 }}>Current browser session.</p>
        </Panel>
      </div>

      <Panel title="Physical sensor array"
             right={<Pill tone="warn">mapping not measured</Pill>}>
        <div className="board-wrap">
          <SocketBoard sockets={sockets} />
          <ul className="board-notes">
            <li><b>3 x 2 layout</b> matching the board outline, as designed.</li>
            <li><b>S6 carries MQ-135</b> for monitoring; the classifier uses MQ-2/5/7/8 + DHT11 (GPIO 2).</li>
            <li><b>Sampling pump on GPIO 10</b> (active HIGH, K1/Q3) turns ON when recording starts and OFF when stopped; fire alarm stays virtual.</li>
            <li>
              <b>Channel mapping</b> is reference derived until measured on the bench.
              <Info label="What this means">
                Socket to ADC channel assignment follows the EasyEDA design file. Nothing has
                been confirmed with a meter on the physical board yet.
              </Info>
            </li>
          </ul>
        </div>
      </Panel>

      <Panel title="Device fleet" right={<span className="dim small">selection persists across pages</span>}>
        {list.length === 0 ? (
          <Empty title="No device has sent telemetry">
            Start the simulator or connect the board to populate the fleet.
          </Empty>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Device</th><th>Source</th><th className="num">Samples</th>
                  <th>Last seen</th><th>Profile</th><th />
                </tr>
              </thead>
              <tbody>
                {list.map((d) => (
                  <tr key={d.device_id}>
                    <td className="mono">{d.device_id}</td>
                    <td><Pill tone={d.last_source === "physical" ? "ok" : "cyan"}>{d.last_source}</Pill></td>
                    <td className="mono num">{d.samples}</td>
                    <td className="mono small">{ago(Date.now() - Date.parse(d.last_seen))}</td>
                    <td className="mono small">{d.hardware_profile}</td>
                    <td style={{ textAlign: "right" }}>
                      {onSelect && d.device_id !== deviceId
                        ? <button onClick={() => onSelect(d.device_id)}>Select</button>
                        : <span className="dim small">selected</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </section>
  );
}
