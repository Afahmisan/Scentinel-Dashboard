/** Single-stream telemetry store.
 *
 * One WebSocket (opened in App) fans every 1 Hz frame into this module. Each
 * device keeps a 300-slot Float32Array ring per channel, outside React state,
 * so a frame costs one write per channel and never re-renders the tree.
 * Widgets subscribe with useStream(), which returns a monotonically
 * increasing version; charts read the rings imperatively on that tick.
 *
 * Gaps are real: a frame arriving more than GAP_S after the previous one is
 * preceded by a NaN row, which every chart draws as a break rather than a
 * fabricated flat line. A reboot (boot_id change) is a gap too.
 */
import { useSyncExternalStore } from "react";
import { __resetTracks, feed } from "./classify";

export const CAPACITY = 300;          // 5 minutes at 1 Hz
export const GAP_S = 3;
export const CORE = ["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv"] as const;
export type CoreKey = (typeof CORE)[number];
export const CHANNELS = [...CORE, "mq135_mv", "temperature_c", "humidity_rh"] as const;
export type ChannelKey = (typeof CHANNELS)[number];

/** Mirrors backend/app/comparison.py observe(). */
export type ModelOut = { proba: Record<string, number>; label: string; ms: number };
export type Comparison = {
  status: "ready" | "filling" | "locked_warmup" | "invalid_input" | "unavailable";
  window: number; bundle: string | null; have?: number; reason?: string | null;
  models?: Record<string, ModelOut>;
  ood?: { distance: number; threshold: number; nearest: string; is_ood: boolean };
  /** ‖ΔV‖ of the window against the pipeline V₀ vs demo_guard activity gate. */
  activity?: { l2_mv: number; gate_mv: number; active: boolean };
  projection?: { lda: [number, number] };
  /** Regularised-L2 ΔV shape against the pipeline V₀, MQ-2/5/7/8. */
  radar?: number[];
};
export const FLAGS = ["pump", "warm"] as const;
export type FlagKey = (typeof FLAGS)[number];
export type Frame = {
  t: number; seq: number | null; boot: string | null; uptimeMs: number | null;
  values: Partial<Record<ChannelKey, number | null>>;
  status: Partial<Record<ChannelKey, string>>;
  pump: { state?: string | null; desired?: string | null; session?: number | null } | null;
  prediction: { status?: string; label?: string | null } | null;
  comparison: Comparison | null;
};

export class Ring {
  readonly t = new Float64Array(CAPACITY);
  readonly v: Record<ChannelKey, Float32Array>;
  /** 1 / 0 per row, NaN on a gap row: pump running, any core sensor warming up. */
  readonly f: Record<FlagKey, Float32Array>;
  head = 0;    // next write slot
  size = 0;
  constructor() {
    this.v = Object.fromEntries(CHANNELS.map((k) => [k, new Float32Array(CAPACITY)])) as Ring["v"];
    this.f = Object.fromEntries(FLAGS.map((k) => [k, new Float32Array(CAPACITY)])) as Ring["f"];
  }
  push(t: number, values: Partial<Record<ChannelKey, number | null>>,
       flags: Partial<Record<FlagKey, boolean | null>> = {}) {
    this.t[this.head] = t;
    for (const k of CHANNELS) {
      const x = values[k];
      this.v[k][this.head] = x == null || !Number.isFinite(x) ? NaN : x;
    }
    for (const k of FLAGS) {
      const b = flags[k];
      this.f[k][this.head] = b == null ? NaN : b ? 1 : 0;
    }
    this.head = (this.head + 1) % CAPACITY;
    this.size = Math.min(this.size + 1, CAPACITY);
  }
  /** Chronological copy of the last `n` rows (all if omitted). */
  series(keys: readonly ChannelKey[], n = this.size): { t: number[]; v: (number | null)[][] } {
    const m = Math.min(n, this.size);
    const start = (this.head - m + CAPACITY) % CAPACITY;
    const t: number[] = new Array(m);
    const v = keys.map(() => new Array<number | null>(m));
    for (let i = 0; i < m; i++) {
      const j = (start + i) % CAPACITY;
      t[i] = this.t[j];
      keys.forEach((k, ki) => { const x = this.v[k][j]; v[ki][i] = Number.isNaN(x) ? null : x; });
    }
    return { t, v };
  }
  /** Chronological flag track over the same rows as series(). */
  flags(key: FlagKey, n = this.size): (0 | 1 | null)[] {
    const m = Math.min(n, this.size);
    const start = (this.head - m + CAPACITY) % CAPACITY;
    const out = new Array<0 | 1 | null>(m);
    for (let i = 0; i < m; i++) {
      const x = this.f[key][(start + i) % CAPACITY];
      out[i] = Number.isNaN(x) ? null : x ? 1 : 0;
    }
    return out;
  }
  /** Mean of the last `n` finite values per key; null when none. */
  mean(keys: readonly ChannelKey[], n: number): (number | null)[] {
    const { v } = this.series(keys, n);
    return v.map((col) => {
      const f = col.filter((x): x is number => x != null);
      return f.length ? f.reduce((a, b) => a + b, 0) / f.length : null;
    });
  }
}

type DeviceState = {
  ring: Ring; last: Frame | null; lastT: number; lastBoot: string | null; v0: V0 | null;
  arrivals: number[];
};
export type V0 = { mv: number[]; at: number; n: number };
export type Link = "connecting" | "live" | "reconnecting" | "offline";

const devices = new Map<string, DeviceState>();
const listeners = new Set<() => void>();
let version = 0;
let link: Link = "connecting";

function emit() { version++; listeners.forEach((l) => l()); }
function device(id: string): DeviceState {
  let d = devices.get(id);
  if (!d) {
    d = { ring: new Ring(), last: null, lastT: 0, lastBoot: null, v0: loadV0(id), arrivals: [] };
    devices.set(id, d);
  }
  return d;
}

const num = (x: unknown) => (typeof x === "number" && Number.isFinite(x) ? x : null);

/** Feed one websocket telemetry message. */
export function ingest(msg: {
  device_id: string; sample?: Record<string, unknown>;
  pump?: Record<string, unknown> | null; prediction?: Record<string, unknown> | null;
  comparison?: Comparison | null;
}, now = Date.now()) {
  const s = (msg.sample ?? {}) as {
    seq?: number; boot_id?: string; uptime_ms?: number;
    readings?: Record<string, unknown>; quality?: Record<string, { status?: string }>;
  };
  const d = device(msg.device_id);
  const t = now / 1000;
  const values: Frame["values"] = {};
  const status: Frame["status"] = {};
  for (const k of CHANNELS) {
    values[k] = num(s.readings?.[k]);
    status[k] = s.quality?.[k]?.status ?? (values[k] == null ? "missing" : "ok");
    // A channel that is not "ok" is not a measurement: keep it off the chart.
    if (status[k] !== "ok") values[k] = null;
  }
  const boot = s.boot_id ?? null;
  if (d.ring.size && (t - d.lastT > GAP_S || (boot && d.lastBoot && boot !== d.lastBoot))) {
    d.ring.push(d.lastT + 0.001, {});            // NaN row: an honest break
  }
  const p = msg.pump ?? null;
  const pumpState = (p?.reported_state as string | null | undefined) ?? null;
  d.ring.push(t, values, {
    pump: pumpState == null ? null : pumpState === "on",
    warm: CORE.some((k) => status[k] === "warming_up"),
  });
  d.lastT = t; d.lastBoot = boot;
  d.last = {
    t, seq: num(s.seq), boot, uptimeMs: num(s.uptime_ms), values, status,
    pump: p ? { state: (p.reported_state as string) ?? null, desired: (p.desired_state as string) ?? null,
                session: (p.linked_session_id as number) ?? null } : null,
    prediction: (msg.prediction as Frame["prediction"]) ?? null,
    comparison: msg.comparison ?? null,
  };
  feed(msg.device_id, d.last.comparison);
  d.arrivals.push(t);
  while (d.arrivals.length > 10) d.arrivals.shift();
  emit();
}

export function setLink(next: Link) { if (next !== link) { link = next; emit(); } }

export function subscribe(l: () => void) { listeners.add(l); return () => { listeners.delete(l); }; }
const getVersion = () => version;
/** Re-render on every frame or link change; read data with the getters below. */
export function useStream(): number { return useSyncExternalStore(subscribe, getVersion, getVersion); }

export const ringOf = (id: string) => device(id).ring;
export const lastFrame = (id: string) => devices.get(id)?.last ?? null;
export const linkState = () => link;
/** Frames per second over the last 10 arrivals from this device. */
export function streamRate(id: string): number | null {
  const a = devices.get(id)?.arrivals ?? [];
  return a.length >= 3 ? (a.length - 1) / (a[a.length - 1] - a[0]) : null;
}
/** Seconds since the last frame from this device, null if none this session. */
export const frameAge = (id: string, now = Date.now()) => {
  const f = devices.get(id)?.last; return f ? now / 1000 - f.t : null;
};

/* Session baseline V0 capture */
const V0_KEY = (id: string) => `scentinel.v0.${id}`;
function loadV0(id: string): V0 | null {
  try {
    const raw = window.localStorage.getItem(V0_KEY(id));
    const v = raw ? JSON.parse(raw) : null;
    return v && Array.isArray(v.mv) && v.mv.length === 4 ? v : null;
  } catch { return null; }
}
export const baselineOf = (id: string) => device(id).v0;
/** Average the last `seconds` of live core readings into V0. Null if the
 * window holds fewer than half its expected samples on any core channel. */
export function captureV0(id: string, seconds = 8): V0 | null {
  const r = device(id).ring;
  const { v } = r.series(CORE, seconds);
  const mv: number[] = [];
  for (const col of v) {
    const f = col.filter((x): x is number => x != null);
    if (f.length < Math.ceil(seconds / 2)) return null;
    mv.push(f.reduce((a, b) => a + b, 0) / f.length);
  }
  const v0 = { mv, at: Date.now(), n: seconds };
  device(id).v0 = v0;
  try { window.localStorage.setItem(V0_KEY(id), JSON.stringify(v0)); } catch { /* memory only */ }
  emit();
  return v0;
}
export function clearV0(id: string) {
  device(id).v0 = null;
  try { window.localStorage.removeItem(V0_KEY(id)); } catch { /* ignore */ }
  emit();
}

/** Regularised-L2 radar vector of (V - V0), same formula as the study
 * (backend/app/fingerprint.py radar_vector). */
export function radarVector(mv: (number | null)[], v0: number[], sigma0 = 50): number[] | null {
  if (mv.some((x) => x == null)) return null;
  const d = mv.map((x, i) => Math.max((x as number) - v0[i], 0));
  const norm = Math.sqrt(d.reduce((a, b) => a + b * b, 0) + sigma0 * sigma0);
  return d.map((x) => x / norm);
}

/** Least-squares slope (mV/s) over the last n finite points. */
export function slope(r: Ring, key: ChannelKey, n = 10): number | null {
  const { t, v } = r.series([key], n);
  const pts = t.map((x, i) => [x, v[0][i]] as const).filter((p): p is readonly [number, number] => p[1] != null);
  if (pts.length < 4) return null;
  const mt = pts.reduce((a, p) => a + p[0], 0) / pts.length;
  const mv = pts.reduce((a, p) => a + p[1], 0) / pts.length;
  let num_ = 0, den = 0;
  for (const [x, y] of pts) { num_ += (x - mt) * (y - mv); den += (x - mt) ** 2; }
  return den ? num_ / den : null;
}

/** Test hook. */
export function __resetStream() { devices.clear(); link = "connecting"; version = 0; __resetTracks(); }
