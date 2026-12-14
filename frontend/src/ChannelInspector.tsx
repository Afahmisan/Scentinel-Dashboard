import { useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import { Bar, SkeletonTable, SlowNote, useSlow } from "./loading";
import type { ChannelRegister } from "./types";
import { Info, PageHeader, Panel, Pill } from "./ui";
import { Icon } from "./Icon";

const SOURCE_LABEL: Record<string, string> = {
  physically_verified: "verified",
  reference_derived: "reference",
  proposed: "proposed",
  unconfigured: "unconfigured",
};

const TITLE = "Diagnostics";
const BLOCKS = [
  { name: "adc1", address: "0x48" },
  { name: "adc2", address: "0x49" },
];

function ChannelRow({ reg, hit }: { reg: ChannelRegister; hit: boolean }) {
  return (
    <tr className={`${reg.mapped ? "" : "unmapped"}${hit ? " hit" : ""}`}
        data-testid={`channel-${reg.adc}-${reg.channel}`}>
      <td>{reg.adc}</td>
      <td className="mono">{reg.address_hex}</td>
      <td className="mono">{reg.channel.toUpperCase()}</td>
      <td>{reg.sensor ?? <span className="dim">unmapped</span>}
        {reg.socket && <span className="dim small"> ({reg.socket})</span>}
      </td>
      <td><span className={`src src-${reg.sensor_source}`}>{SOURCE_LABEL[reg.sensor_source] ?? reg.sensor_source}</span></td>
      <td className="mono num">{reg.raw ?? "-"}</td>
      <td className="mono num">{reg.mv === null ? "-" : reg.mv.toFixed(0)}</td>
      <td><span className={`status status-${reg.status}`}>{reg.status}</span></td>
      <td className="mono num">{reg.age_ms === null ? "-" : `${reg.age_ms} ms`}</td>
    </tr>
  );
}

export function ChannelInspector({ deviceId }: { deviceId: string }) {
  const { data, error, reload } = usePoll(() => api.channels(deviceId), 4000, [deviceId]);
  const slow = useSlow(2500, deviceId);
  const [socket, setSocket] = useState<string | null>(null);

  if (error) {
    return (
      <section className="page page--wide">
        <PageHeader title={TITLE} right={<Pill tone="bad">register map unavailable</Pill>} />
        <div className="empty">
          <b>No register map for {deviceId}</b>
          The backend did not return the channel list. A device that has not sent telemetry
          yet, or an expired session, is the usual cause.
          <p className="error" role="alert" style={{ marginTop: 10 }}>Channel inspector: {error}</p>
          <button onClick={reload} style={{ marginTop: 10 }}>
            <Icon name="refresh" size={15} /> Retry
          </button>
        </div>
      </section>
    );
  }

  if (!data) {
    return (
      <section className="page page--wide" aria-busy="true">
        <div className="page-head">
          <div className="page-head-main">
            <h2>{TITLE}</h2>
            <p className="sub">Fetching ADC status, channel mapping and latest sensor readings.</p>
          </div>
          <span className="sk-status" role="status"><span className="sk-pulse" aria-hidden="true" />Loading channel map</span>
        </div>

        <p className="banner sk-note" aria-hidden="true">Reading sample source and freshness.</p>

        <div className="adc-facts" aria-hidden="true">
          {["ADC", "Gain", "Rate", "VDD", "Registers"].map((k) => (
            <div key={k}>
              <span className="sk-label">{k}</span>
              <Bar w="72%" h={13} style={{ marginTop: 7 }} />
            </div>
          ))}
        </div>

        {BLOCKS.map((b) => (
          <div className="adc-block" key={b.name} aria-hidden="true">
            <div className="sk-head">
              <span className="sk-h3">{b.name}</span>
              <span className="sk-addr mono">{b.address}</span>
            </div>
            <SkeletonTable rows={4} cols={9} />
          </div>
        ))}

        <p className="sk-caption">Checking latest telemetry and preparing the ADC register view.</p>
        {slow && <SlowNote>Still loading. The device may be offline or sending delayed telemetry.</SlowNote>}
      </section>
    );
  }

  const groups = new Map<string, ChannelRegister[]>();
  for (const ch of data.channels) {
    groups.set(ch.adc, [...(groups.get(ch.adc) ?? []), ch]);
  }

  const selected = socket ? data.channels.find((c) => c.socket === socket) : null;
  const sockets = data.sockets ?? {};
  const socketIds = Object.keys(sockets).filter((k) => k.startsWith("S"));

  return (
    <section className="page page--wide">
      <PageHeader
        title={TITLE}
        sub={<>
          <span className="mono">{data.device_id}</span> / profile <span className="mono">{data.profile_id}</span>
        </>}
        right={<Pill tone={data.verified ? "ok" : "warn"}>{data.verified ? "physically verified" : "unverified mapping"}</Pill>}
      />

      {(() => {
        if (!data.sample) {
          return <p className="banner warn" role="alert">No telemetry received from {data.device_id} yet.</p>;
        }
        if (data.sample.stale) {
          return <p className="banner warn" role="alert">Last sample is stale. Values below are the last known readings.</p>;
        }
        if (data.sample.source === "synthetic") {
          return <p className="banner" role="note">Synthetic data. Pipeline test only, not a measurement.</p>;
        }
        return <p className="banner ok" role="note">Physical sample {new Date(data.sample.received_at).toLocaleTimeString()}.</p>;
      })()}

      <dl className="adc-facts">
        <div><dt>ADC</dt><dd>{data.adc.model ?? "unconfigured"} ({data.adc.source})</dd></div>
        <div><dt>Gain</dt><dd>{data.adc.gain ?? "-"} / {data.adc.fsr_mv ?? "-"} mV FSR</dd></div>
        <div><dt>Rate</dt><dd>{data.adc.data_rate_sps ?? "-"} SPS x {data.adc.averaging ?? "-"}</dd></div>
        <div><dt>VDD nominal</dt><dd>{data.adc.vdd_mv === null ? "not measured" : `${data.adc.vdd_mv} mV`}</dd></div>
        <div><dt>Registers</dt><dd>{data.mapped_count} mapped of {data.register_count}</dd></div>
      </dl>

      <div className="inline" style={{ gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
        {socketIds.map((id) => (
          <button key={id}
                  aria-pressed={socket === id}
                  className={socket === id ? "primary" : ""}
                  onClick={() => setSocket(socket === id ? null : id)}>
            <span className="mono">{id}</span>
            <span className="dim small">{(sockets[id] ?? "").toUpperCase().replace("MQ", "MQ-") || "reserved"}</span>
          </button>
        ))}
        <Info label="ADC maths">
          Millivolts are derived from the configured gain. Input limit unknown: the supply
          is nominal in the profile and has not been measured. No ppm conversion exists.
        </Info>
      </div>

      {selected && (
        <Panel title={`${selected.socket} / ${selected.sensor ?? "unmapped"}`}
               right={<button className="link" onClick={() => setSocket(null)}>clear</button>}>
          <dl className="kv">
            <dt>Register</dt><dd className="mono">{selected.adc} {selected.address_hex} {selected.channel.toUpperCase()}</dd>
            <dt>Raw</dt><dd className="mono">{selected.raw ?? "-"}</dd>
            <dt>Voltage</dt><dd className="mono">{selected.mv === null ? "-" : `${selected.mv.toFixed(1)} mV`}</dd>
            <dt>Status</dt><dd><span className={`status status-${selected.status}`}>{selected.status}</span></dd>
            <dt>Age</dt><dd className="mono">{selected.age_ms === null ? "-" : `${selected.age_ms} ms`}</dd>
            <dt>Evidence</dt><dd><span className={`src src-${selected.sensor_source}`}>{SOURCE_LABEL[selected.sensor_source]}</span></dd>
          </dl>
        </Panel>
      )}

      {[...groups.entries()].map(([adc, rows]) => (
        <div key={adc} className="adc-block">
          <h3>{adc} <span className="mono dim">({rows[0]?.address_hex})</span></h3>
          <div className="table-wrap">
            <table className="eng">
              <thead><tr>
                <th>ADC</th><th>Addr</th><th>Ch</th><th>Sensor (socket)</th><th>Source</th>
                <th className="num">Raw</th><th className="num">mV</th><th>Status</th><th className="num">Age</th>
              </tr></thead>
              <tbody>{rows.map((r) => (
                <ChannelRow key={`${r.adc}-${r.channel}`} reg={r} hit={!!socket && r.socket === socket} />
              ))}</tbody>
            </table>
          </div>
        </div>
      ))}

      {(data.dht11 || data.actuators) && (
        <div className="adc-block">
          <h3>Peripherals <span className="mono dim">(GPIO)</span></h3>
          <div className="table-wrap">
            <table className="eng">
              <thead><tr>
                <th>Device</th><th>Pin / Path</th><th>Source</th><th>Reading / State</th><th>Status</th><th className="num">Age / Detail</th>
              </tr></thead>
              <tbody>
                {data.dht11 && (
                  <tr data-testid="peripheral-dht11">
                    <td>dht11</td>
                    <td className="mono">{data.dht11.gpio == null ? "unconfigured" : `GPIO ${data.dht11.gpio}`}</td>
                    <td><span className={`src src-${data.dht11.source}`}>{SOURCE_LABEL[data.dht11.source] ?? data.dht11.source}</span></td>
                    <td className="mono">
                      {data.dht11.temperature_c == null ? "-" : `${data.dht11.temperature_c.toFixed(1)} °C`}
                      {" / "}
                      {data.dht11.humidity_rh == null ? "-" : `${data.dht11.humidity_rh.toFixed(1)} %RH`}
                    </td>
                    <td><span className={`status status-${data.dht11.temperature_status}`}>{data.dht11.temperature_status}</span></td>
                    <td className="mono num">{data.dht11.age_ms == null ? "-" : `${data.dht11.age_ms} ms`}</td>
                  </tr>
                )}
                {data.actuators?.pump && (
                  <tr data-testid="peripheral-pump">
                    <td>pump relay</td>
                    <td className="mono">
                      GPIO {data.actuators.pump.gpio ?? "-"} ({(data.actuators.pump.active_level ?? "-").toUpperCase()})
                      {data.actuators.pump.contacts ? ` · ${data.actuators.pump.contacts}` : ""}
                    </td>
                    <td><span className={`src src-${data.actuators.pump.source}`}>{SOURCE_LABEL[data.actuators.pump.source] ?? data.actuators.pump.source}</span></td>
                    <td className="mono">{data.actuators.pump.reported_state ?? "unknown"}</td>
                    <td>
                      <span className={`status ${data.actuators.pump.ready ? "status-ok" : "status-unverified"}`}>
                        {data.actuators.pump.ready === true ? "ready" : data.actuators.pump.ready === false ? "blocked" : "unreported"}
                      </span>
                    </td>
                    <td className="mono num">{data.actuators.pump.reason ?? (data.actuators.pump.purpose_verified ? "verified" : "unverified")}</td>
                  </tr>
                )}
                {data.actuators?.alarm && (
                  <tr data-testid="peripheral-alarm">
                    <td>alarm buzzer</td>
                    <td className="mono">{data.actuators.alarm.gpio == null ? "unconfigured" : `GPIO ${data.actuators.alarm.gpio}`}</td>
                    <td><span className={`src src-${data.actuators.alarm.source}`}>{SOURCE_LABEL[data.actuators.alarm.source] ?? data.actuators.alarm.source}</span></td>
                    <td className="mono">virtual only</td>
                    <td><span className="status status-unverified">inert</span></td>
                    <td className="mono num">disabled</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
