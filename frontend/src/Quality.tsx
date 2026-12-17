import { useMemo, useState } from "react";
import { LineChart, SENSOR_SERIES } from "./charts";
import { className, classColor, useReports, type DiagSession, type Diagnostics, type DriftRow } from "./research";
import { Empty, PageHeader } from "./ui";

const REASON: Record<string, string> = {
  valid_baseline: "kept, baseline", valid_exposure: "kept, exposure",
  warming_up: "dropped, sensor warming up", pump_off_init: "dropped, pump not yet on",
};

function Kpis({ d }: { d: Diagnostics }) {
  const s = d.summary;
  const items = [
    { k: "Sessions", v: `${s.total_sessions}`, n: `${s.sessions_per_class} per class, latest 5` },
    { k: "Valid rows after filtering", v: `${s.valid_pct}%`, n: `${s.valid_rows.toLocaleString()} of ${s.total_raw_rows.toLocaleString()}` },
    { k: "Warm-up and reboot incidents", v: `${s.warmup_incidents} / ${s.reboot_incidents}`, n: "sessions with warming_up rows / with a reboot" },
    { k: "MQ-5 baseline shift, day 1 to day 2", v: `+${s.day1_vs_day2_mq5_shift_mv} mV`, n: `${s.total_windows} windows used for training` },
  ];
  return (
    <dl className="kpis">
      {items.map((i) => (
        <div key={i.k} className="card kpi">
          <dt>{i.k}</dt><dd className="num kpi-v">{i.v}</dd><dd className="note">{i.n}</dd>
        </div>
      ))}
    </dl>
  );
}

function segments(s: DiagSession) {
  const out: { kept: boolean; reason: string; a: number; b: number }[] = [];
  for (const r of s.timeline) {
    const last = out[out.length - 1];
    if (last && last.reason === r.reason) last.b = r.t_sec; else out.push({ kept: r.kept, reason: r.reason, a: r.t_sec, b: r.t_sec });
  }
  return out;
}

function Timeline({ d }: { d: Diagnostics }) {
  const [sel, setSel] = useState(d.outlier_audit.session_id);
  const s = d.sessions.find((x) => x.session_id === sel) ?? d.sessions[0];
  const maxT = Math.max(...d.sessions.map((x) => x.timeline[x.timeline.length - 1]?.t_sec ?? 0));
  const data = useMemo(() => [s.timeline.map((r) => r.t_sec),
    ...(["mq2", "mq5", "mq7", "mq8"] as const).map((k) => s.timeline.map((r) => r[k]))] as unknown as import("uplot").AlignedData, [s]);
  const bands = useMemo(() => segments(s).filter((g) => !g.kept)
    .map((g) => ({ from: g.a, to: g.b + 2, color: "rgb(251 146 60 / 0.14)" })), [s]);

  return (
    <section className="card" aria-labelledby="tl-h">
      <div className="card-head">
        <h3 id="tl-h">Session timeline explorer</h3>
        <span className="note">Bars: kept rows solid, dropped rows hatched orange. Select a session to inspect it.</span>
      </div>
      <ul className="tl" role="listbox" aria-label="Sessions">
        {d.sessions.map((x) => (
          <li key={x.session_id}>
            <button type="button" role="option" aria-selected={x.session_id === sel} className="tl-row" onClick={() => setSel(x.session_id)}>
              <span className="tl-name"><span className="swatch" style={{ background: classColor(x.class_label) }} aria-hidden="true" />{x.filename}</span>
              <span className="tl-bar" aria-hidden="true">
                {segments(x).map((g, i) => (
                  <span key={i} className={g.kept ? "tl-kept" : "tl-drop"}
                        style={{ left: `${(g.a / maxT) * 100}%`, width: `${(Math.max(g.b - g.a, 2) / maxT) * 100}%` }} />
                ))}
              </span>
              <span className="num tl-pct">{x.kept_pct}%</span>
              {x.cosine_similarity != null && <span className="chip chip-warn">audit, cos {x.cosine_similarity.toFixed(4)}</span>}
            </button>
          </li>
        ))}
      </ul>
      <div className="tl-detail">
        <h4>{s.filename}, {className(s.class_label)}, day {s.day_num} ({s.day})</h4>
        <p className="note">
          {s.kept_rows} of {s.raw_rows} rows kept, {s.window_count} windows, {s.warmup_rows} warm-up rows,
          {" "}{s.boot_count} boot{s.boot_count === 1 ? "" : "s"}, {s.gap_gt3s_count} gaps over 3 s.
          DHT11 {s.temp_min} to {s.temp_max} °C, {s.rh_min} to {s.rh_max} %RH.
          {" "}Dropped reasons: {[...new Set(s.timeline.filter((r) => !r.kept).map((r) => REASON[r.reason] ?? r.reason))].join(", ") || "none"}.
        </p>
        {s.session_id === d.outlier_audit.session_id && (
          <p className="callout">
            Audit: cosine similarity {d.outlier_audit.cosine_vs_other4_dupa.toFixed(4)} to the other four dupa sessions,
            response norm {d.outlier_audit.norm_mv.toFixed(0)} mV against {d.outlier_audit.other4_dupa_mean_norm_mv.toFixed(0)} mV.
            {" "}{d.outlier_audit.decision}
          </p>
        )}
        <LineChart series={SENSOR_SERIES} data={data} bands={bands} height={220} yLabel="mV" xTime={false}
                   ariaLabel={`Sensor readings of ${s.filename}`} />
      </div>
    </section>
  );
}

function Drift({ d }: { d: Diagnostics }) {
  const rows: (DriftRow & { dn: 1 | 2 })[] = [...d.drift_by_day.day1.map((r) => ({ ...r, dn: 1 as const })),
    ...d.drift_by_day.day2.map((r) => ({ ...r, dn: 2 as const }))];
  const tMin = 30, tMax = 55, mMin = 2800, mMax = 4300;
  const W = 720, H = 280, PL = 54, PR = 20, PT = 20, PB = 40;
  const sx = (t: number) => PL + ((t - tMin) / (tMax - tMin)) * (W - PL - PR);
  const sy = (v: number) => H - PB - ((v - mMin) / (mMax - mMin)) * (H - PT - PB);
  const yTicks = [3000, 3400, 3800, 4200];
  return (
    <section className="card" aria-labelledby="dr-h">
      <div className="card-head">
        <h3 id="dr-h">Cross-day drift: MQ-5 median against DHT11 temperature</h3>
        <span className="note">Circles day 1, squares day 2. Why DHT11 is kept out of the model.</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="drift-svg" role="img" aria-label="MQ-5 median against chamber temperature per session">
        <rect x={PL} y={PT} width={W - PL - PR} height={H - PT - PB} className="proj-frame" />
        <rect x={sx(50)} y={PT} width={sx(52.5) - sx(50)} height={H - PT - PB} className="drift-hot" />
        <text x={sx(51.25)} y={H - PB - 8} className="proj-axis" textAnchor="middle">50 to 52 °C</text>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={PL} x2={W - PR} y1={sy(v)} y2={sy(v)} stroke="var(--color-grid)" strokeWidth="1" />
            <text x={PL - 8} y={sy(v)} className="proj-axis" textAnchor="end" dominantBaseline="middle">{v}</text>
          </g>
        ))}
        {rows.map((r) => {
          const x = sx(r.temp_mean), y = sy(r.mq5_median), c = classColor(r.class_label);
          return r.dn === 1
            ? <circle key={r.session_id} cx={x} cy={y} r="5.5" fill={c}><title>{`${r.filename}: ${r.mq5_median} mV at ${r.temp_mean} °C`}</title></circle>
            : <rect key={r.session_id} x={x - 5.5} y={y - 5.5} width="11" height="11" fill={c}><title>{`${r.filename}: ${r.mq5_median} mV at ${r.temp_mean} °C`}</title></rect>;
        })}
        {[30, 35, 40, 45, 50, 55].map((t) => <text key={t} x={sx(t)} y={H - PB + 16} className="proj-axis" textAnchor="middle">{t}</text>)}
        <text x={(PL + W - PR) / 2} y={H - 4} className="proj-axis" textAnchor="middle">chamber temperature, °C</text>
        <text x={14} y={(PT + H - PB) / 2} className="proj-axis" textAnchor="middle" transform={`rotate(-90 14 ${(PT + H - PB) / 2})`}>MQ-5 median, mV</text>
      </svg>
      <p className="note">
        All five kardus sessions ran on day 2 near 50 to 52 °C, where the MQ-5 baseline sits {d.summary.day1_vs_day2_mq5_shift_mv} mV
        higher. A model fed temperature could learn “hot means kardus”, which fails in a cooler room.
      </p>
    </section>
  );
}

/** View 3: dataset and diagnostics, from outputs/diagnostics_report.json. */
export function Quality() {
  const { diag, error } = useReports();
  if (error) {
    return (
      <section className="page page--wide">
        <PageHeader title="Dataset quality" />
        <Empty title="Diagnostics report not found">Run <span className="mono">python research/import_pipeline.py</span>. ({error})</Empty>
      </section>
    );
  }
  if (!diag) return <section className="page page--wide" aria-busy="true"><PageHeader title="Dataset quality" sub="Loading the diagnostics report" /></section>;
  return (
    <section className="page page--wide quality">
      <PageHeader title="Dataset quality" sub={diag.selection_rule} />
      <Kpis d={diag} />
      <Timeline d={diag} />
      <Drift d={diag} />
    </section>
  );
}
