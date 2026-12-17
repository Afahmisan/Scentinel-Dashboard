/** The team's pipeline outputs (e:\study\notes\IOT\outputs, 25 curated
 * sessions) are the single source of truth for every offline figure. They are
 * copied to public/data/ by research/import_pipeline.py and fetched once. */
import { useEffect, useState } from "react";

export type Confusion = number[][];
export type FireSafety = {
  nuisance_false_alarms: number; nuisance_total: number; nuisance_far: number;
  false_alarm_reduction: number; non_fire_false_alarms: number; non_fire_total: number;
  non_fire_far: number; fire_detected: number; fire_total: number; fire_recall: number;
  missed_fires: number;
};
export type EvalModel = {
  id: string; name: string; family: string; is_baseline: boolean;
  window_macro_f1: number; window_balanced_acc: number; session_acc: number;
  session_correct: number; session_total: number; brier_score: number; latency_ms: number;
  loso_window_macro_f1: number; loso_session_acc: number; loso_session_correct: number;
  confusion_matrix_window: Confusion; confusion_matrix_session: Confusion;
  feature_importance: { feature: string; score: number }[];
  misclassified_sessions: { session_id: number; filename: string; true_label: string; pred_label: string; confidence: number; correct: boolean }[];
  fire_safety: { window: FireSafety; session: FireSafety };
};
export type ProjPoint = { x: number; y: number; label: string; session_id: number };
export type Evaluation = {
  generated_at: string; cv_protocol: string; classes: string[]; feature_names: string[];
  v0_production_mv: Record<string, number>; recommended_model_id: string; project_title: string;
  models: EvalModel[];
  ablation: { naive_random_split_svm_f1: number; gas_only_f1: number; with_dht11_f1: number;
              gas_only_session_acc: number; with_dht11_session_acc: number; note: string };
  radar_centroids: Record<string, Record<"mq2" | "mq5" | "mq7" | "mq8", number>>;
  projections: { pca: ProjPoint[]; lda: ProjPoint[]; pca_var_pct: [number, number] };
  ood_config: { threshold_p95: number; threshold_p97: number; oof_median_dist: number };
  demo_guard_config: GuardConfig;
  risk_tiers: Record<TierKey, { classes: string[]; alarm_action: string; label: string }>;
  fire_safety_summary: Record<string, number>;
};
export type GuardConfig = {
  activity_gate_mv: number; ema_alpha: number; hysteresis_delta_p: number; min_confidence: number;
  dwell_time_ticks: number; ambiguous_max_prob: number; ambiguous_norm_entropy: number;
};
export type TimelineRow = { t_sec: number; mq2: number; mq5: number; mq7: number; mq8: number;
                            temp: number; rh: number; kept: boolean; reason: string };
export type DiagSession = {
  session_id: number; class_label: string; filename: string; day: string; day_num: number;
  raw_rows: number; kept_rows: number; kept_pct: number; warmup_rows: number; boot_count: number;
  gap_gt3s_count: number; window_count: number; temp_min: number; temp_max: number;
  rh_min: number; rh_max: number; is_outlier: boolean; outlier_note: string;
  cosine_similarity: number | null; timeline: TimelineRow[];
};
export type DriftRow = { session_id: number; class_label: string; filename: string; day: string;
  mq2_median: number; mq5_median: number; mq7_median: number; mq8_median: number;
  temp_mean: number; rh_mean: number };
export type Diagnostics = {
  generated_at: string; selection_rule: string; v0_ambient_reference_mv: Record<string, number>;
  outlier_audit: { session_id: number; filename: string; cosine_vs_other4_dupa: number; decision: string;
                   norm_mv: number; other4_dupa_mean_norm_mv: number };
  summary: { total_sessions: number; sessions_per_class: number; total_raw_rows: number;
             valid_rows: number; valid_pct: number; total_windows: number; warmup_incidents: number;
             reboot_incidents: number; day1_vs_day2_mq5_shift_mv: number };
  sessions: DiagSession[];
  drift_by_day: { day1: DriftRow[]; day2: DriftRow[] };
};

export type Marker = "circle" | "square" | "triangle" | "diamond" | "cross";
export const CLASS_META: Record<string, { name: string; color: string; marker: Marker }> = {
  netral: { name: "Netral", color: "var(--cls-netral)", marker: "circle" },
  dupa: { name: "Dupa", color: "var(--cls-dupa)", marker: "square" },
  rokok: { name: "Rokok", color: "var(--cls-rokok)", marker: "triangle" },
  tissue: { name: "Tissue", color: "var(--cls-tissue)", marker: "diamond" },
  kardus: { name: "Kardus", color: "var(--cls-kardus)", marker: "cross" },
};
/** Labels the registry SVM may carry from operator-typed collection sessions. */
const ALIAS: Record<string, string> = { normal: "netral", tissu: "tissue", karsua: "kardus" };
export const canonClass = (c: string) => ALIAS[c.toLowerCase()] ?? c.toLowerCase();
export const className = (c: string) => CLASS_META[canonClass(c)]?.name ?? c;
export const classColor = (c: string) => CLASS_META[canonClass(c)]?.color ?? "var(--color-ink-2)";

/** Roles agreed by the team: two live models, four evaluation benchmarks. */
export const ROLE: Record<string, { badge: string; tone: "base" | "pick" | "bench" }> = {
  svm_rbf: { badge: "Model 1", tone: "base" },
  xgboost: { badge: "Model 2", tone: "pick" },
};
export const roleOf = (id: string) => ROLE[id] ?? { badge: "Benchmark", tone: "bench" as const };
const CLEAN_MODEL_NAMES: Record<string, string> = {
  svm_rbf: "SVM RBF",
  xgboost: "XGBoost Shallow",
  soft_voting: "Soft Voting",
  random_forest: "Random Forest",
  shrinkage_lda: "Shrinkage LDA",
  extra_trees: "Extra Trees",
};
export const modelName = (m: EvalModel) => CLEAN_MODEL_NAMES[m.id] ?? m.name.replace(/\s*\([^)]*\)/g, "").trim();

/* Three-tier fire-safety reading of a class (risk_tiers in evaluation_report). */
export type TierKey = "safe" | "nuisance_smoke" | "fire_hazard" | "unknown_ood";
export const TIER: Record<TierKey, { label: string; sub: string; tag: string; tone: string }> = {
  safe: { label: "Aman", sub: "Udara netral, alarm nonaktif.", tag: "Tier 1", tone: "tier-safe" },
  nuisance_smoke: { label: "Alarm ditahan", sub: "Asap non-kebakaran, tanpa sirine.", tag: "Tier 2", tone: "tier-nuisance" },
  fire_hazard: { label: "Bahaya kebakaran", sub: "Alarm virtual aktif.", tag: "Tier 3", tone: "tier-fire" },
  unknown_ood: { label: "Pola tidak dikenal", sub: "Di luar 5 kelas latih.", tag: "OOD", tone: "tier-ood" },
};
export function tierOf(ev: Evaluation, cls: string | "__ood"): TierKey | null {
  if (cls === "__ood") return "unknown_ood";
  const c = canonClass(cls);
  for (const [k, t] of Object.entries(ev.risk_tiers)) if (t.classes.includes(c)) return k as TierKey;
  return null;
}

async function getJson<T>(name: string): Promise<T> {
  const res = await fetch(`${import.meta.env.BASE_URL}data/${name}`);
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return res.json() as Promise<T>;
}
let cache: Promise<{ ev: Evaluation; diag: Diagnostics }> | null = null;
export function loadReports() {
  cache ??= Promise.all([getJson<Evaluation>("evaluation_report.json"), getJson<Diagnostics>("diagnostics_report.json")])
    .then(([ev, diag]) => ({ ev, diag }))
    .catch((e) => { cache = null; throw e; });
  return cache;
}
export function useReports(): { ev: Evaluation | null; diag: Diagnostics | null; error: string | null } {
  const [state, setState] = useState<{ ev: Evaluation | null; diag: Diagnostics | null; error: string | null }>(
    { ev: null, diag: null, error: null });
  useEffect(() => {
    let alive = true;
    loadReports().then((r) => { if (alive) setState({ ...r, error: null }); })
      .catch((e) => { if (alive) setState({ ev: null, diag: null, error: e instanceof Error ? e.message : "load failed" }); });
    return () => { alive = false; };
  }, []);
  return state;
}

const mq = (s: string) => s.replace(/^mq(\d+)$/i, "MQ-$1");
export function featureLabel(f: string): string {
  let m: RegExpMatchArray | null;
  if ((m = f.match(/^dv_frac_(mq\d+)$/))) return `ΔV/V₀ ${mq(m[1])}`;
  if ((m = f.match(/^l2_(mq\d+)$/))) return `L2 share ${mq(m[1])}`;
  if ((m = f.match(/^log_rs_(mq\d+)_(mq\d+)$/))) return `log Rs ${mq(m[1])} / ${mq(m[2])}`;
  if (f === "dv_l2_norm") return "‖ΔV‖ magnitude";
  return f;
}
