"""Import the offline ML pipeline's results into the dashboard.

The pipeline (e:/study/notes/IOT/pipeline, stages 1, 2 and 2b) is the single
source of truth for every number the dashboard shows. This script:

1. loads the live comparator, XGBoost (outputs/models/xgboost.joblib). The
   other live model is the registry SVM already in the backend; the other
   four pipeline models are evaluation benchmarks only (View 2). BalancedXGB
   was pickled as __main__.BalancedXGB by `python stage2_train_compare.py`,
   so the pipeline module is imported to unpickle it, then the fitted object
   is re-homed onto app.estimators; probabilities are asserted identical;
2. writes research/artifacts/comparison.joblib (+ .sha256) holding XGBoost,
   the OOD Mahalanobis guard and the LDA projection, for the live
   comparison in backend/app/comparison.py;
3. copies evaluation_report.json, diagnostics_report.json and
   shrinkage_lda_browser.json to frontend/public/data/ for Views 1 to 3.

Usage:
  python research/import_pipeline.py --outputs ../outputs --pipeline ../pipeline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))

from app import estimators  # noqa: E402
from app.fingerprint import FEATURES, WINDOW  # noqa: E402

MODEL_IDS = ("xgboost",)
REPORTS = ("evaluation_report.json", "diagnostics_report.json")


def rehome(obj):
    """Point the pipeline's BalancedXGB at app.estimators, walking Pipelines."""
    if type(obj).__name__ == "BalancedXGB":
        obj.__class__ = estimators.BalancedXGB
    for _, step in getattr(obj, "steps", []):
        rehome(step)
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--pipeline", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.pipeline.resolve()))
    import __main__

    import stage2_train_compare as s2  # noqa: E402 - only for unpickling
    __main__.BalancedXGB = s2.BalancedXGB

    report = json.loads((args.outputs / "evaluation_report.json").read_text(encoding="utf-8"))
    classes = report["classes"]
    if tuple(report["feature_names"]) != FEATURES:
        raise SystemExit("pipeline feature_names differ from app.fingerprint.FEATURES")

    ood = report["ood_config"]
    rng = np.random.default_rng(0)
    probe = np.asarray(ood["scaler_mean"]) + rng.standard_normal((64, len(FEATURES))) * np.asarray(ood["scaler_scale"])

    models, v0 = {}, None
    for mid in MODEL_IDS:
        blob = joblib.load(args.outputs / "models" / f"{mid}.joblib")
        if list(blob["classes"]) != classes or list(blob["feature_names"]) != list(FEATURES):
            raise SystemExit(f"{mid}: classes or features differ from the report")
        if v0 is not None and not np.allclose(v0, blob["v0_mv"]):
            raise SystemExit(f"{mid}: v0_mv differs between models")
        v0 = np.asarray(blob["v0_mv"], dtype=float)
        before = blob["model"].predict_proba(probe)
        model = rehome(blob["model"])
        after = model.predict_proba(probe)
        if not np.array_equal(before, after):
            raise SystemExit(f"{mid}: probabilities changed after re-homing")
        models[mid] = model
        print(f"  {mid:14s} ok ({type(model).__name__})")

    lt = report["projections"]["lda_transform"]
    bundle = {
        "source": {"report_generated_at": report["generated_at"], "cv_protocol": report["cv_protocol"]},
        "classes": classes, "features": FEATURES, "window": WINDOW, "v0_mv": v0,
        "models": models,
        "ood": {"mean": np.asarray(ood["scaler_mean"]), "scale": np.asarray(ood["scaler_scale"]),
                "centroids": np.asarray([ood["classes_centroids"][c] for c in classes]),
                "precision": np.asarray(ood["cov_inv"]), "threshold": float(ood["threshold_p95"])},
        "lda": {"mean": np.asarray(lt["mean"]), "scale": np.asarray(lt["scale"]),
                "xbar": np.asarray(lt["xbar"]), "components": np.asarray(lt["components"])},
        "activity_gate_mv": float(report["demo_guard_config"]["activity_gate_mv"]),
    }
    art = REPO / "research" / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    path = art / "comparison.joblib"
    joblib.dump(bundle, path, compress=3)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (art / "comparison.joblib.sha256").write_text(digest + "\n", encoding="utf-8")

    pub = REPO / "frontend" / "public" / "data"
    pub.mkdir(parents=True, exist_ok=True)
    for name in REPORTS:
        shutil.copyfile(args.outputs / name, pub / name)
    shutil.copyfile(args.outputs / "models" / "shrinkage_lda_browser.json", pub / "shrinkage_lda_browser.json")
    print(f"bundle {path.relative_to(REPO)} sha256 {digest[:12]}; reports copied to frontend/public/data/")


if __name__ == "__main__":
    main()
