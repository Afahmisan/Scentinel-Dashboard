import { useState } from "react";
import { AlertTriangle, BellOff, Flame, Info as InfoIcon, ShieldCheck } from "lucide-react";
import { guardConfig, isLocked, lockCount, trackOf, type Verdict } from "./classify";
import { Radar } from "./charts";
import { LABEL } from "./LivePanels";
import {
  CLASS_META, TIER, canonClass, className, classColor, tierOf, type Evaluation, type TierKey,
} from "./research";
import { CORE, baselineOf, lastFrame, radarVector, ringOf, useStream, type Comparison } from "./stream";

/** The two live models the team agreed on. The other four are benchmarks (View 2). */
export const LIVE_MODELS = [
  { key: "svm", label: "SVM (Baseline)", note: "Model 1, SVM registry" },
  { key: "xgboost", label: "XGBoost (Pembanding)", note: "Model 2, 15 fitur gas" },
] as const;
export type LiveModel = (typeof LIVE_MODELS)[number]["key"];

export function verdictText(v: Verdict | null): string {
  if (v == null) return "Menunggu";
  if (v === "__ood") return "Tidak dikenal (OOD)";
  if (v === "__ambiguous") return "Asap campuran";
  if (v === "__clean" || canonClass(v) === "netral") return "Udara netral";
  return className(v);
}

const NOT_READY: Record<Exclude<Comparison["status"], "ready">, string> = {
  filling: "Mengisi jendela 10 detik",
  locked_warmup: "Pemanasan sensor",
  invalid_input: "Input sensor tidak valid",
  unavailable: "Bundle XGBoost belum dimuat",
};

export function Marker({ cls }: { cls: string }) {
  const m = CLASS_META[canonClass(cls)]?.marker ?? "circle";
  const c = classColor(cls);
  return (
    <svg className="marker" viewBox="0 0 10 10" aria-hidden="true">
      {m === "circle" && <circle cx="5" cy="5" r="4" fill={c} />}
      {m === "square" && <rect x="1.2" y="1.2" width="7.6" height="7.6" fill={c} />}
      {m === "triangle" && <polygon points="5,0.8 9.4,9 0.6,9" fill={c} />}
      {m === "diamond" && <polygon points="5,0.5 9.5,5 5,9.5 0.5,5" fill={c} />}
      {m === "cross" && <path d="M1.5 1.5 8.5 8.5 M8.5 1.5 1.5 8.5" stroke={c} strokeWidth="2.2" />}
    </svg>
  );
}

/** The verdict each live model holds right now, as a class or a guard state. */
function liveVerdict(deviceId: string, model: LiveModel, cmp: Comparison | null): Verdict | null {
  if (model === "xgboost") { const t = trackOf(deviceId); return t?.held ?? t?.cand ?? null; }
  const p = lastFrame(deviceId)?.prediction;
  if (p?.status !== "ready" || !p.label) return null;
  return cmp?.ood?.is_ood ? "__ood" : p.label;
}

/* Fire safety 3-tier status strip */
export function TierBanner({ ev, verdict }: { ev: Evaluation | null; verdict: Verdict | null }) {
  const key: TierKey | null = !ev || verdict == null || verdict === "__ambiguous" ? null
    : verdict === "__clean" ? "safe" : tierOf(ev, verdict);
  if (!key) {
    return (
      <div className="tier tier-none" role="status">
        <div className="tier-top">
          <InfoIcon size={16} strokeWidth={1.8} aria-hidden="true" />
          <b>Menunggu klasifikasi</b>
        </div>
        <p className="tier-sub">{verdict === "__ambiguous" ? "Sinyal lemah atau asap campuran." : "Menunggu jendela 10 detik stabil."}</p>
      </div>
    );
  }
  const t = TIER[key];
  const TierIcon = key === "safe" ? ShieldCheck : key === "nuisance_smoke" ? BellOff
    : key === "fire_hazard" ? Flame : AlertTriangle;
  return (
    <div className={`tier ${t.tone}`} role="status" aria-live="polite" aria-atomic="true">
      <div className="tier-top">
        <TierIcon size={16} strokeWidth={1.9} aria-hidden="true" />
        <b>{t.label}</b>
        <span className="tier-tag">{t.tag}</span>
      </div>
      <p className="tier-sub">{t.sub}</p>
    </div>
  );
}

/* Live prediction panel */
export function PredictionPanel({ deviceId, model, onModel, ev, snapshot }: {
  deviceId: string; model: LiveModel; onModel: (m: LiveModel) => void;
  ev: Evaluation | null; snapshot: Comparison | null;
}) {
  useStream();
  const g = guardConfig();
  const cmp = lastFrame(deviceId)?.comparison ?? snapshot;
  const pred = lastFrame(deviceId)?.prediction;
  const track = trackOf(deviceId);
  const verdict = liveVerdict(deviceId, model, cmp);
  const other = liveVerdict(deviceId, model === "svm" ? "xgboost" : "svm", cmp);
  const classes = ev?.classes ?? [];

  return (
    <section className="card pred" aria-labelledby="pred-h">
      <div className="card-head">
        <h3 id="pred-h">Live prediction</h3>
        <span className="note">{LIVE_MODELS.find((m) => m.key === model)!.note}</span>
      </div>
      <div className="switcher" role="group" aria-label="Live model">
        {LIVE_MODELS.map((m) => (
          <button key={m.key} type="button" aria-pressed={m.key === model} onClick={() => onModel(m.key)}>{m.label}</button>
        ))}
      </div>

      {model === "svm" && pred?.status !== "ready" ? (
        <Waiting title={pred?.status === "no_model" ? "No active SVM in the Model Registry" : `SVM ${pred?.status ?? "waiting"}`}
                 body="Activate a model under Model registry; the SVM pipeline itself is unchanged." />
      ) : model === "xgboost" && (cmp?.status !== "ready" || !track) ? (
        <Waiting title={cmp ? NOT_READY[cmp.status as keyof typeof NOT_READY] ?? cmp.status : "Waiting for telemetry"}
                 body={cmp?.status === "filling" ? `${cmp.have ?? 0} of ${cmp.window} samples. A new boot, warm-up or a hole over 15 s restarts it.`
                   : cmp?.status === "unavailable" ? cmp.reason ?? "Run research/import_pipeline.py." : "No frame from this device yet."} />
      ) : (
        <>
          <div className="pred-verdict">
            <p className="pred-label" style={{ color: verdict && !verdict.startsWith("__") ? classColor(verdict) : "var(--color-ink)" }}>
              {verdictText(verdict)}
            </p>
            {model === "xgboost" && track && (
              <span className={`chip ${isLocked(track) ? "chip-ok" : "chip-neutral"}`}>
                {isLocked(track) ? `Locked ${g.dwell_time_ticks}/${g.dwell_time_ticks} s` : `Settling ${lockCount(track)}/${g.dwell_time_ticks} s`}
              </span>
            )}
          </div>
          {model === "xgboost" && track?.ema && cmp?.models?.xgboost
            ? <ConfidenceBars classes={classes} ema={track.ema} trackClasses={track.classes} raw={cmp.models.xgboost.proba} />
            : model === "xgboost"
              ? <p className="note">Udara bersih (‖ΔV‖ {cmp?.activity?.l2_mv.toFixed(0)} mV di bawah batas {g.activity_gate_mv} mV).</p>
              : <p className="note">SVM registry hanya mengembalikan label kelas.</p>}
          <p className="agree">
            {LIVE_MODELS.find((m) => m.key !== model)!.label}: <b>{verdictText(other)}</b>
            {other != null && verdict != null && verdictText(other) === verdictText(verdict) ? " (sepakat)" : other != null ? " (berbeda)" : ""}
          </p>
        </>
      )}
      <TierBanner ev={ev} verdict={verdict} />
      {cmp?.ood && <OodMeter ood={cmp.ood} p97={ev?.ood_config.threshold_p97} />}
    </section>
  );
}

function Waiting({ title, body }: { title: string; body: string }) {
  return (
    <div className="pred-wait" role="status">
      <p className="pred-label" style={{ color: "var(--color-ink-2)" }}>{title}</p>
      <p className="note">{body}</p>
    </div>
  );
}

function ConfidenceBars({ classes, ema, trackClasses, raw }: {
  classes: string[]; ema: number[]; trackClasses: string[]; raw: Record<string, number>;
}) {
  const rows = classes.map((c) => ({ c, v: ema[trackClasses.indexOf(c)] ?? 0, r: raw[c] ?? 0 }))
    .sort((a, b) => b.v - a.v);
  return (
    <ul className="bars" aria-label="Smoothed class probabilities, XGBoost">
      {rows.map(({ c, v, r }) => (
        <li key={c} className="bar-row" title={`Smoothed EMA: ${(v * 100).toFixed(1)}% (instant window: ${(r * 100).toFixed(0)}%)`}>
          <span className="bar-name"><Marker cls={c} />{className(c)}</span>
          <span className="bar-track" aria-hidden="true">
            <span className="bar-fill" style={{ transform: `scaleX(${Math.max(v, 0.002)})`, background: classColor(c) }} />
          </span>
          <span className="num bar-val">{(v * 100).toFixed(1)}%</span>
        </li>
      ))}
    </ul>
  );
}

function OodMeter({ ood, p97 }: { ood: NonNullable<Comparison["ood"]>; p97?: number }) {
  const max = (p97 ?? ood.threshold) * 1.4;
  const pos = Math.min(ood.distance / max, 1);
  return (
    <div className="ood">
      <div className="ood-head">
        <span>Jarak OOD ke {className(ood.nearest)}</span>
        <b className="num" style={{ color: ood.is_ood ? "var(--color-warn)" : "var(--color-ink)" }}>{ood.distance.toFixed(2)}</b>
      </div>
      <div className="ood-track" role="meter" aria-valuemin={0} aria-valuemax={Number(max.toFixed(2))}
           aria-valuenow={Number(ood.distance.toFixed(2))} aria-label="OOD distance">
        <span className="ood-normal" style={{ transform: `scaleX(${ood.threshold / max})` }} />
        <span className="ood-mark" style={{ left: `${pos * 100}%` }} />
        <span className="ood-limit" style={{ left: `${(ood.threshold / max) * 100}%` }} />
      </div>
      <div className="ood-legend">
        <span>Normal</span>
        <span>Batas p95: <span className="num">{ood.threshold.toFixed(2)}</span></span>
      </div>
    </div>
  );
}

/* Normalized L2 odor fingerprint radar */
export function RadarPanel({ deviceId, model, ev }: { deviceId: string; model: LiveModel; ev: Evaluation | null }) {
  useStream();
  const [pick, setPick] = useState<string>("auto");
  const cmp = lastFrame(deviceId)?.comparison;
  const v0 = baselineOf(deviceId);
  // Prefer session V0 from header calibration, then backend radar, then pipeline v0_production_mv over live ring mean.
  const prodV0 = ev ? [ev.v0_production_mv.mq2_mv, ev.v0_production_mv.mq5_mv, ev.v0_production_mv.mq7_mv, ev.v0_production_mv.mq8_mv] : null;
  const live = v0
    ? radarVector(ringOf(deviceId).mean(CORE, 10), v0.mv, 50)
    : cmp?.radar ?? (prodV0 ? radarVector(ringOf(deviceId).mean(CORE, 10), prodV0, 50) : null);
  const held = liveVerdict(deviceId, model, cmp ?? null);
  const auto = held && !held.startsWith("__") ? canonClass(held) : null;
  const refCls = pick === "auto" ? auto : pick;
  const c = refCls ? ev?.radar_centroids[refCls] : null;
  const reference = c ? [c.mq2, c.mq5, c.mq7, c.mq8] : null;

  return (
    <section className="card radar-card" aria-labelledby="radar-h">
      <div className="card-head">
        <h3 id="radar-h">Odor fingerprint</h3>
        <label className="inline-field">
          <span>Compare with</span>
          <select id="radar-ref-select" name="radarRef" value={pick} onChange={(e) => setPick(e.target.value)}>
            <option value="auto">Predicted class{auto ? ` (${className(auto)})` : ""}</option>
            {(ev?.classes ?? []).map((k) => <option key={k} value={k}>{className(k)}</option>)}
          </select>
        </label>
      </div>
      <div className="radar-body">
        <Radar live={live} reference={reference} refColor={refCls ? classColor(refCls) : "var(--color-ink-2)"}
               liveColor="var(--color-ink)" refLabel={refCls ? `${className(refCls)} centroid` : "none"} />
        <div className="radar-side">
          <ul className="radar-legend">
            <li><span className="sw sw-live" />Live (10 dtk)</li>
            <li><span className="sw sw-ref" style={{ borderColor: refCls ? classColor(refCls) : undefined }} />
              {refCls ? `Centroid ${className(refCls)}` : "Tanpa centroid"}</li>
          </ul>
          <dl className="radar-vals">
            {CORE.map((k, i) => (
              <div key={k}>
                <dt>{LABEL[k]}</dt>
                <dd className="num">{live ? live[i].toFixed(2) : "-"}</dd>
                <dd className="num dim">{reference ? reference[i].toFixed(2) : ""}</dd>
              </div>
            ))}
          </dl>
          <p className="note">
            Normalisasi L2 ΔV/V₀ (0 sampai 1). V₀: {v0 ? `kalibrasi ${new Date(v0.at).toLocaleTimeString()}` : "referensi pipeline"}.
          </p>
        </div>
      </div>
    </section>
  );
}
