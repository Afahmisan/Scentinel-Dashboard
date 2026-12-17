import { useState } from "react";
import { CLASS_META, canonClass, className, classColor, type Evaluation } from "./research";
import { lastFrame, useStream } from "./stream";

const W = 520, H = 360, PAD = 28;

function glyph(m: string, x: number, y: number, c: string, r = 3.2) {
  if (m === "square") return <rect x={x - r} y={y - r} width={2 * r} height={2 * r} fill={c} />;
  if (m === "triangle") return <polygon points={`${x},${y - r * 1.2} ${x + r * 1.1},${y + r} ${x - r * 1.1},${y + r}`} fill={c} />;
  if (m === "diamond") return <polygon points={`${x},${y - r * 1.3} ${x + r * 1.3},${y} ${x},${y + r * 1.3} ${x - r * 1.3},${y}`} fill={c} />;
  if (m === "cross") return <path d={`M${x - r} ${y - r}L${x + r} ${y + r}M${x + r} ${y - r}L${x - r} ${y + r}`} stroke={c} strokeWidth="1.8" />;
  return <circle cx={x} cy={y} r={r} fill={c} />;
}

/** PCA vs Shrinkage-LDA 2D maps of the 480 study windows, one marker shape per
 * class, with the live window's LDA position as a crosshair (backend applies
 * projections.lda_transform to the live features). */
export function ProjectionMap({ ev, deviceId }: { ev: Evaluation; deviceId: string }) {
  useStream();
  const [space, setSpace] = useState<"lda" | "pca">("lda");
  const pts = ev.projections[space];
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const live = space === "lda" ? lastFrame(deviceId)?.comparison?.projection?.lda ?? null : null;
  const x0 = Math.min(...xs, live?.[0] ?? Infinity), x1 = Math.max(...xs, live?.[0] ?? -Infinity);
  const y0 = Math.min(...ys, live?.[1] ?? Infinity), y1 = Math.max(...ys, live?.[1] ?? -Infinity);
  const sx = (v: number) => PAD + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * PAD);
  const sy = (v: number) => H - PAD - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * PAD);
  const [pv1, pv2] = ev.projections.pca_var_pct;

  return (
    <section className="card" aria-labelledby="proj-h">
      <div className="card-head">
        <h3 id="proj-h">Class separation, 2D</h3>
        <div className="seg" role="group" aria-label="Projection">
          <button type="button" aria-pressed={space === "lda"} onClick={() => setSpace("lda")}>Shrinkage LDA</button>
          <button type="button" aria-pressed={space === "pca"} onClick={() => setSpace("pca")}>PCA</button>
        </div>
      </div>
      <svg className="proj" viewBox={`0 0 ${W} ${H}`} role="img"
           aria-label={`${space.toUpperCase()} projection of ${pts.length} windows${live ? ", with the live window marked" : ""}`}>
        <rect x={PAD} y={PAD} width={W - 2 * PAD} height={H - 2 * PAD} className="proj-frame" />
        {pts.map((p, i) => <g key={i} opacity="0.7">{glyph(CLASS_META[canonClass(p.label)]?.marker ?? "circle", sx(p.x), sy(p.y), classColor(p.label))}</g>)}
        {live && (
          <g className="proj-live">
            <line x1={sx(live[0])} x2={sx(live[0])} y1={PAD} y2={H - PAD} />
            <line y1={sy(live[1])} y2={sy(live[1])} x1={PAD} x2={W - PAD} />
            <circle cx={sx(live[0])} cy={sy(live[1])} r="6" />
          </g>
        )}
        <text x={W / 2} y={H - 6} className="proj-axis" textAnchor="middle">
          {space === "pca" ? `PC1, ${pv1.toFixed(1)}% variance` : "LD1"}
        </text>
        <text x={10} y={H / 2} className="proj-axis" textAnchor="middle" transform={`rotate(-90 10 ${H / 2})`}>
          {space === "pca" ? `PC2, ${pv2.toFixed(1)}%` : "LD2"}
        </text>
      </svg>
      <ul className="proj-legend">
        {ev.classes.map((c) => (
          <li key={c}>
            <svg viewBox="0 0 10 10" className="marker" aria-hidden="true">{glyph(CLASS_META[c]?.marker ?? "circle", 5, 5, classColor(c), 3.6)}</svg>
            {className(c)}
          </li>
        ))}
        {space === "lda" && <li><span className="sw sw-live" />Live window{live ? "" : " (waiting for a ready XGBoost window)"}</li>}
      </ul>
      <p className="note">
        PCA keeps the raw variance, so dupa, rokok and tissue overlap; the shrinkage-LDA axes are fitted to
        separate the classes, which is why the cellulose smokes pull apart there.
      </p>
    </section>
  );
}
