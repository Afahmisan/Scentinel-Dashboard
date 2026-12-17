import { useState } from "react";
import { ConfusionMatrix } from "./Confusion";
import { ProjectionMap } from "./Projection";
import { featureLabel, modelName, roleOf, useReports, type EvalModel, type Evaluation } from "./research";
import { Empty, PageHeader } from "./ui";

const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;

function RoleBadge({ id }: { id: string }) {
  const r = roleOf(id);
  return <span className={`role role-${r.tone}`}>{r.badge}</span>;
}

function Leaderboard({ ev, pick, onPick }: { ev: Evaluation; pick: string; onPick: (id: string) => void }) {
  const best = Math.max(...ev.models.map((m) => m.window_macro_f1));
  return (
    <section className="card" aria-labelledby="lb-h">
      <div className="card-head">
        <h3 id="lb-h">Leaderboard, six models on 25 sessions</h3>
        <span className="note">5-fold StratifiedGroupKFold by session, and leave-one-session-out. 15 gas features, no DHT11.</span>
      </div>
      <div className="table-scroll">
        <table className="lb">
          <thead>
            <tr>
              <th scope="col">Model</th><th scope="col">Role</th>
              <th scope="col" className="num">Window macro-F1</th><th scope="col" className="num">Balanced acc.</th>
              <th scope="col" className="num">Sessions (CV)</th><th scope="col" className="num">Sessions (LOSO)</th>
              <th scope="col" className="num">Brier</th><th scope="col" className="num">Latency</th>
            </tr>
          </thead>
          <tbody>
            {ev.models.map((m) => (
              <tr key={m.id} className={m.id === pick ? "lb-pick" : undefined}>
                <th scope="row">
                  <button type="button" className="link" aria-pressed={m.id === pick} onClick={() => onPick(m.id)}>
                    {modelName(m)}
                  </button>
                  <span className="dim small"> {m.family}</span>
                </th>
                <td><RoleBadge id={m.id} /></td>
                <td className="num">
                  <span className="lb-bar" aria-hidden="true"><span style={{ transform: `scaleX(${m.window_macro_f1})` }} /></span>
                  {pct(m.window_macro_f1)}{m.window_macro_f1 === best ? " (best)" : ""}
                </td>
                <td className="num">{pct(m.window_balanced_acc)}</td>
                <td className="num">{m.session_correct}/{m.session_total}</td>
                <td className="num">{m.loso_session_correct}/{m.session_total}</td>
                <td className="num">{m.brier_score.toFixed(3)}</td>
                <td className="num">{m.latency_ms.toFixed(2)} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">Brier makin kecil makin terkalibrasi. Klik nama model untuk lihat confusion matrix dan fitur utama.</p>
    </section>
  );
}

function FireSafety({ ev }: { ev: Evaluation }) {
  const s0 = ev.models[0].fire_safety.session;
  return (
    <section className="card" aria-labelledby="fs-h">
      <div className="card-head">
        <h3 id="fs-h">Evaluasi pengurangan false alarm</h3>
        <span className="note">Tier 2 (dupa, rokok) ditahan, tier 3 (tissue, kardus) memicu alarm.</span>
      </div>
      <div className="table-scroll">
        <table className="lb">
          <thead>
            <tr>
              <th scope="col">Detektor</th>
              <th scope="col" className="num">False alarm, sesi</th><th scope="col" className="num">Pengurangan, sesi</th>
              <th scope="col" className="num">Pengurangan, window</th><th scope="col" className="num">Fire recall, sesi</th>
              <th scope="col" className="num">Fire recall, window</th>
            </tr>
          </thead>
          <tbody>
            <tr className="lb-conv">
              <th scope="row">Detektor asap konvensional</th>
              <td className="num">{s0.nuisance_total}/{s0.nuisance_total}</td>
              <td className="num">0%</td><td className="num">0%</td>
              <td className="num">{s0.fire_total}/{s0.fire_total}</td><td className="num">100%</td>
            </tr>
            {ev.models.map((m) => {
              const s = m.fire_safety.session, w = m.fire_safety.window;
              return (
                <tr key={m.id}>
                  <th scope="row">{modelName(m)} <RoleBadge id={m.id} /></th>
                  <td className="num">{s.nuisance_false_alarms}/{s.nuisance_total}</td>
                  <td className="num">{pct(s.false_alarm_reduction, 0)}</td>
                  <td className="num">{pct(w.false_alarm_reduction)}</td>
                  <td className="num">{s.fire_detected}/{s.fire_total}</td>
                  <td className="num">{pct(w.fire_recall)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="note">
        Detektor konvensional memicu alarm pada semua {s0.nuisance_total} sesi dupa dan rokok. Pengurangan dihitung dari penurunan false alarm terhadap baseline tersebut.
      </p>
    </section>
  );
}

function Ablation({ ev }: { ev: Evaluation }) {
  const a = ev.ablation;
  const rows = [
    { k: "Split acak per baris (bocor)", v: a.naive_random_split_svm_f1, note: "sampel 1 detik bertetangga masuk train dan test" },
    { k: "Group CV, 15 fitur gas (dipakai)", v: a.gas_only_f1, note: `${pct(a.gas_only_session_acc, 0)} sesi benar` },
    { k: "Group CV, gas + DHT11", v: a.with_dht11_f1, note: "tampak lebih tinggi, tetapi shortcut suhu Hari 2" },
  ];
  return (
    <section className="card" aria-labelledby="ab-h">
      <h3 id="ab-h">Ablasi SVM: kenapa angka yang lebih tinggi ditolak</h3>
      <dl className="ablation">
        {rows.map((r) => (
          <div key={r.k}>
            <dt>{r.k}</dt>
            <dd><span className="num ab-v">{pct(r.v)}</span><span className="note">{r.note}</span></dd>
          </div>
        ))}
      </dl>
      <p className="note">{a.note}</p>
    </section>
  );
}

function Importance({ ev, model }: { ev: Evaluation; model: EvalModel }) {
  const top = [...model.feature_importance].sort((a, b) => b.score - a.score).slice(0, 10);
  const max = Math.max(...top.map((f) => f.score), 1e-9);
  return (
    <section className="card" aria-labelledby="fi-h">
      <div className="card-head">
        <h3 id="fi-h">Feature importance, top 10: {modelName(model)}</h3>
        <span className="note">Permutation importance (drop in macro-F1), {ev.feature_names.length} features.</span>
      </div>
      <ol className="fi">
        {top.map((f) => (
          <li key={f.feature}>
            <span className="fi-name">{featureLabel(f.feature)}</span>
            <span className="fi-track" aria-hidden="true"><span style={{ transform: `scaleX(${f.score / max})` }} /></span>
            <span className="num">{f.score.toFixed(3)}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

/** View 2: model comparison and evaluation, from outputs/evaluation_report.json. */
export function Comparison({ deviceId }: { deviceId: string }) {
  const { ev, error } = useReports();
  const [pick, setPick] = useState("svm_rbf");
  if (error) {
    return (
      <section className="page page--wide">
        <PageHeader title="Model comparison" />
        <Empty title="Evaluation report not found">
          Run <span className="mono">python research/import_pipeline.py</span> to copy the pipeline outputs into
          <span className="mono"> frontend/public/data/</span>. ({error})
        </Empty>
      </section>
    );
  }
  if (!ev) return <section className="page page--wide" aria-busy="true"><PageHeader title="Model comparison" sub="Loading the evaluation report" /></section>;
  const model = ev.models.find((m) => m.id === pick) ?? ev.models[0];

  return (
    <section className="page page--wide comparison">
      <PageHeader title="Model comparison"
        sub={<>SVM baseline against five comparators, report of {new Date(ev.generated_at).toLocaleString()}</>} />
      <Leaderboard ev={ev} pick={model.id} onPick={setPick} />
      <FireSafety ev={ev} />
      <div className="grid-6-6">
        <section className="card" aria-labelledby="cm-h">
          <div className="card-head"><h3 id="cm-h">Confusion matrix: {modelName(model)}</h3><RoleBadge id={model.id} /></div>
          <ConfusionMatrix classes={ev.classes} model={model} />
        </section>
        <ProjectionMap ev={ev} deviceId={deviceId} />
      </div>
      <div className="grid-6-6">
        <Importance ev={ev} model={model} />
        <Ablation ev={ev} />
      </div>
    </section>
  );
}
