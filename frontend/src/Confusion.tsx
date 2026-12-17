import { useState } from "react";
import { classColor, className, type EvalModel } from "./research";

/** Confusion matrix as a table: counts are text, the cell tint is a second
 * channel only, so the matrix reads without colour. */
export function ConfusionMatrix({ classes, model }: { classes: string[]; model: EvalModel }) {
  const [level, setLevel] = useState<"window" | "session">("window");
  const mat = level === "window" ? model.confusion_matrix_window : model.confusion_matrix_session;
  const rowSums = mat.map((r) => r.reduce((a, b) => a + b, 0));

  return (
    <div className="cm-wrap">
      <div className="seg" role="group" aria-label="Granularity">
        <button type="button" aria-pressed={level === "window"} onClick={() => setLevel("window")}>Window level</button>
        <button type="button" aria-pressed={level === "session"} onClick={() => setLevel("session")}>Session level</button>
      </div>
      <div className="table-scroll">
        <table className="cm">
          <caption className="visually-hidden">
            Rows are the true class, columns the predicted class; each cell counts
            {level === "window" ? " 10-second windows" : " sessions"}, 5-fold StratifiedGroupKFold out-of-fold.
          </caption>
          <thead>
            <tr>
              <th scope="col">true \ predicted</th>
              {classes.map((c) => <th key={c} scope="col">{className(c)}</th>)}
              <th scope="col">recall</th>
            </tr>
          </thead>
          <tbody>
            {mat.map((row, i) => (
              <tr key={classes[i]}>
                <th scope="row">
                  <span className="swatch" style={{ background: classColor(classes[i]) }} aria-hidden="true" />
                  {className(classes[i])}
                </th>
                {row.map((n, j) => (
                  <td key={j} className={`num${i === j ? " cm-diag" : n ? " cm-miss" : ""}`}
                      style={{ ["--share" as string]: (rowSums[i] ? n / rowSums[i] : 0).toFixed(3) }}>{n}</td>
                ))}
                <td className="num">{rowSums[i] ? `${Math.round((row[i] / rowSums[i]) * 100)}%` : "--"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
