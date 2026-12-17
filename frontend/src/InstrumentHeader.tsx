import { useEffect, useId, useState, type ReactNode } from "react";
import { AlertTriangle, Check, Lock, Minus, Wind, X, type LucideIcon } from "lucide-react";
import {
  baselineOf, captureV0, CORE, frameAge, GAP_S, lastFrame, linkState, streamRate, useStream,
} from "./stream";
import { ago } from "./time";

/** Firmware warm-up window (Scentinel-Firmware src/main.cpp kWarmupMs). */
export const WARMUP_S = 180;
export const DRIFT_T_C = 45;
export const DRIFT_RH = 25;
const V0_SECONDS = 8;

const CHIP_ICONS: Record<string, LucideIcon> = {
  check: Check,
  alert: AlertTriangle,
  x: X,
  dash: Minus,
  lock: Lock,
  pump: Wind,
};

function useClock(ms = 1000) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { const t = window.setInterval(() => setNow(Date.now()), ms); return () => window.clearInterval(t); }, [ms]);
  return now;
}

/** Status chip: the word carries the state, the icon shape repeats it, colour is third. */
function Chip({ tone, icon, children, title }: {
  tone: "ok" | "warn" | "bad" | "neut"; icon: "check" | "alert" | "x" | "dash" | "lock" | "pump"; children: ReactNode; title?: string;
}) {
  return (
    <span className={`chip chip-${tone}`} title={title}>
      <ChipIcon kind={icon} />{children}
    </span>
  );
}

function ChipIcon({ kind }: { kind: string }) {
  const Cmp = CHIP_ICONS[kind];
  if (!Cmp) return null;
  return <Cmp className="chip-icon" size={14} strokeWidth={1.8} aria-hidden="true" focusable="false" />;
}

export function InstrumentHeader({ deviceId, deviceSelect, right }: {
  deviceId: string; deviceSelect: ReactNode; right: ReactNode;
}) {
  useStream();
  const now = useClock();
  const tipId = useId();
  const f = lastFrame(deviceId);
  const age = frameAge(deviceId, now);
  const link = linkState();
  const rate = streamRate(deviceId);

  // Link: the socket can be open while this device is silent; say which.
  let linkChip: ReactNode;
  if (link === "live" && age != null && age <= GAP_S) {
    linkChip = <Chip tone="ok" icon="check">Live <span className="num">~{(rate ?? 1).toFixed(1)}</span> Hz</Chip>;
  } else if (link === "reconnecting" || link === "connecting") {
    linkChip = <Chip tone="warn" icon="alert">Reconnecting</Chip>;
  } else if (link === "live") {
    linkChip = <Chip tone="bad" icon="x" title="Socket open, no frames from this device">
      Offline{age != null ? <>, last frame {ago(age * 1000)}</> : <>, no frames yet</>}
    </Chip>;
  } else {
    linkChip = <Chip tone="bad" icon="x">Offline</Chip>;
  }

  const warming = f ? CORE.some((k) => f.status[k] === "warming_up") : false;
  const remaining = warming && f?.uptimeMs != null ? Math.max(0, WARMUP_S - f.uptimeMs / 1000) : null;

  const pumpOn = f?.pump?.state === "on";
  const pumpText = f?.pump?.state == null ? "Pump unknown"
    : pumpOn ? (f.pump.session != null ? "Sampling" : "Purging") : "Idle";

  const t = f?.values.temperature_c ?? null;
  const rh = f?.values.humidity_rh ?? null;
  const drift = (t != null && t > DRIFT_T_C) || (rh != null && rh < DRIFT_RH);

  return (
    <header className="ihead" aria-label="Instrument status">
      <div className="ihead-group">{deviceSelect}</div>
      <div className="ihead-group">
        {linkChip}
        {warming
          ? <Chip tone="warn" icon="lock" title="Sensors report warming_up; the classifier waits for stable heaters">
              Preheating{remaining != null && <> <span className="num">{Math.ceil(remaining)}</span> s</>}
            </Chip>
          : f && <Chip tone="neut" icon="check">Sensors stable</Chip>}
        <Chip tone="neut" icon="pump"
              title={f?.pump?.session != null ? `Recording session #${f.pump.session}` : "No open collection session"}>
          {pumpText}
        </Chip>
      </div>
      <div className="ihead-group">
        <span className="dht" title="DHT11 chamber temperature and humidity (drift diagnostics only)">
          <span className="dht-k">Chamber</span>
          <span className="num">{t == null ? "-" : t.toFixed(1)}</span>&thinsp;°C
          <span className="num">{rh == null ? "-" : rh.toFixed(0)}</span>&thinsp;%RH
        </span>
        {drift && (
          <span className="tip-host">
            <button type="button" className="chip chip-drift" aria-describedby={tipId}>
              <ChipIcon kind="alert" />Drift warning
            </button>
            <span role="tooltip" id={tipId} className="tip">
              {t != null && t > DRIFT_T_C ? `Suhu ruang ${t.toFixed(1)} °C (> ${DRIFT_T_C} °C). ` : ""}
              {rh != null && rh < DRIFT_RH ? `Kelembapan ${rh.toFixed(0)} % (< ${DRIFT_RH} %). ` : ""}
              DHT11 hanya untuk diagnostik drift, tidak masuk input model gas.
            </span>
          </span>
        )}
        <CalibrateV0 deviceId={deviceId} disabled={!f || warming || age == null || age > GAP_S}
                     reason={!f ? "No live frames yet" : warming ? "Wait for warm-up to finish" : "Device is not streaming"} />
      </div>
      <div className="ihead-group ihead-end">{right}</div>
    </header>
  );
}

function CalibrateV0({ deviceId, disabled, reason }: { deviceId: string; disabled: boolean; reason: string }) {
  useStream();
  const now = useClock(500);
  const [until, setUntil] = useState<number | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const v0 = baselineOf(deviceId);

  useEffect(() => { setUntil(null); setMsg(null); }, [deviceId]);
  useEffect(() => {
    if (until == null || now < until) return;
    setUntil(null);
    setMsg(captureV0(deviceId, V0_SECONDS) ? null
      : `Too few clean samples in ${V0_SECONDS} s; V₀ unchanged`);
  }, [now, until, deviceId]);

  const left = until == null ? null : Math.max(0, Math.ceil((until - now) / 1000));
  return (
    <span className="v0">
      <button type="button" className="btn-quiet" disabled={disabled || until != null}
              title={disabled ? reason : `Rata-rata ${V0_SECONDS} detik udara bersih untuk baseline V₀`}
              onClick={() => { setMsg(null); setUntil(Date.now() + V0_SECONDS * 1000); }}>
        {until != null ? <>Ukur V₀ <span className="num">{left}</span> dtk</> : v0 ? "Ulang V₀" : "Kalibrasi V₀"}
      </button>
      {(msg || v0) && (
        <span className="v0-state" role="status" title={v0 ? `V₀ diset ${ago(now - v0.at)}` : undefined}>
          {msg ?? "V₀ aktif"}
        </span>
      )}
    </span>
  );
}
