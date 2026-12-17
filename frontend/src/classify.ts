/** Anti-flicker read-out of the live XGBoost probabilities, using the
 * pipeline's demo_guard_config (evaluation_report.json):
 *   1. activity gate: ‖ΔV‖ below gate_mv is clean air, no model is asked;
 *   2. EMA (ema_alpha) over the per-window probabilities;
 *   3. a new verdict replaces the held one only after dwell_time_ticks frames
 *      and, against a held class, by at least hysteresis_delta_p.
 * Weak or high-entropy frames are "ambiguous"; the Mahalanobis guard gives OOD.
 * The raw model output stays visible beside the smoothed bars. */
import type { GuardConfig } from "./research";

export const DEFAULT_GUARD: GuardConfig = {
  activity_gate_mv: 350, ema_alpha: 0.3, hysteresis_delta_p: 0.15, min_confidence: 0.55,
  dwell_time_ticks: 3, ambiguous_max_prob: 0.5, ambiguous_norm_entropy: 0.75,
};
let guard = DEFAULT_GUARD;
export const setGuard = (g: GuardConfig) => { guard = g; };
export const guardConfig = () => guard;

export type Verdict = string | "__ambiguous" | "__ood" | "__clean";
export type Track = { ema: number[] | null; classes: string[]; cand: Verdict | null; candN: number; held: Verdict | null };
export const emptyTrack = (): Track => ({ ema: null, classes: [], cand: null, candN: 0, held: null });

function entropyNorm(p: number[]) {
  const h = -p.reduce((s, x) => s + (x > 0 ? x * Math.log(x) : 0), 0);
  return p.length > 1 ? h / Math.log(p.length) : 0;
}

export function step(prev: Track, classes: string[], proba: Record<string, number>,
                     flags: { ood: boolean; active: boolean }, g: GuardConfig = guard): Track {
  if (!flags.active) {
    // Clean air: the EMA restarts so the next exposure is not dragged by old smoke.
    const cand: Verdict = "__clean";
    const candN = prev.cand === cand ? prev.candN + 1 : 1;
    return { ema: null, classes, cand, candN, held: candN >= g.dwell_time_ticks ? cand : prev.held };
  }
  const p = classes.map((c) => proba[c] ?? 0);
  const ema = prev.ema && prev.ema.length === p.length
    ? prev.ema.map((e, i) => g.ema_alpha * p[i] + (1 - g.ema_alpha) * e) : p;
  const top = Math.max(...ema);
  const lead = classes[ema.indexOf(top)];
  let cand: Verdict = flags.ood ? "__ood"
    : top < g.ambiguous_max_prob || entropyNorm(ema) > g.ambiguous_norm_entropy || top < g.min_confidence
      ? "__ambiguous" : lead;
  // Hysteresis: a held class keeps the read-out unless the challenger beats it clearly.
  const heldIdx = prev.held ? classes.indexOf(prev.held) : -1;
  if (heldIdx >= 0 && cand !== prev.held && !cand.startsWith("__") && top - ema[heldIdx] < g.hysteresis_delta_p) {
    cand = prev.held!;
  }
  const candN = cand === prev.cand ? prev.candN + 1 : 1;
  return { ema, classes, cand, candN, held: candN >= g.dwell_time_ticks ? cand : prev.held };
}

/* Per-device track, stepped once per frame by stream.ingest so every panel
   reads the same verdict and React renders never advance state. */
type Block = {
  status: string; models?: Record<string, { proba: Record<string, number> }>;
  ood?: { is_ood: boolean }; activity?: { active: boolean };
} | null;
const tracks = new Map<string, Track>();

export function feed(deviceId: string, cmp: Block) {
  const m = cmp?.status === "ready" ? cmp.models?.xgboost : undefined;
  if (!m) { tracks.delete(deviceId); return; }
  tracks.set(deviceId, step(tracks.get(deviceId) ?? emptyTrack(), Object.keys(m.proba), m.proba,
    { ood: !!cmp!.ood?.is_ood, active: cmp!.activity?.active ?? true }));
}
export const trackOf = (deviceId: string): Track | null => tracks.get(deviceId) ?? null;
export function __resetTracks() { tracks.clear(); }

/** Frames the current candidate has held, capped at the dwell length. */
export const lockCount = (t: Track) => Math.min(t.candN, guard.dwell_time_ticks);
export const isLocked = (t: Track) => t.held != null && t.held === t.cand && t.candN >= guard.dwell_time_ticks;
