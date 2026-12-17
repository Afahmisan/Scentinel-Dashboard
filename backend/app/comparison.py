"""Live comparator: XGBoost (Shallow) from the offline pipeline, display only.

The live switcher compares two models on the same stream: the registry SVM
the backend already runs (prediction field, untouched here) and this
XGBoost, trained by pipeline/stage2_train_compare.py on 15 gas features
without DHT11 and imported by research/import_pipeline.py. It never feeds
detection, alarms or the pump. A missing, tampered or incompatible bundle
yields status "unavailable" with the reason, never a guess.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

from .config import ROOT
from .fingerprint import (FEATURES, MA_WINDOW, MAX_GAP_S, SENSORS, WINDOW, radar_vector,
                          window_features)

log = logging.getLogger("scentinel.comparison")

ARTIFACTS = Path(os.environ.get("SCENTINEL_RESEARCH_DIR", ROOT / "research" / "artifacts"))
BUNDLE = ARTIFACTS / "comparison.joblib"
# Enough rows for WINDOW fully averaged ticks; shorter runs mirror the start of
# a segment in the pipeline, where the moving average is still expanding.
RUN = WINDOW + MA_WINDOW - 1

_bundle: dict | None = None
_bundle_error: str | None = None
_runs: dict[str, deque] = {}
_last: dict[str, dict] = {}


def _load() -> dict | None:
    """Load once. joblib executes pickle code, so the digest written by the
    import script is checked against the bytes before anything is unpickled."""
    global _bundle, _bundle_error
    if _bundle is not None or _bundle_error is not None:
        return _bundle
    try:
        data = BUNDLE.read_bytes()
        expected = BUNDLE.with_suffix(".joblib.sha256").read_text(encoding="utf-8").strip()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("bundle sha256 mismatch")
        import joblib
        bundle = joblib.load(io.BytesIO(data))
        if tuple(bundle.get("features") or ()) != FEATURES or bundle.get("window") != WINDOW:
            raise ValueError("bundle features differ from app.fingerprint")
        bundle["sha256"] = expected
        _bundle = bundle
    except FileNotFoundError:
        _bundle_error = "bundle_missing"
    except Exception as exc:  # noqa: BLE001 - reported, never raised into ingest
        _bundle_error = f"bundle_invalid: {exc}"
        log.error("comparison bundle rejected: %s", exc)
    return _bundle


def last(device_id: str) -> dict | None:
    return _last.get(device_id)


def _block(status: str, **extra) -> dict:
    return {"status": status, "window": WINDOW,
            "bundle": None if _bundle is None else _bundle["sha256"][:12], **extra}


def observe(device_id: str, payload: dict) -> dict:
    """Feed one fresh (non-buffered, non-duplicate) sample, return the block."""
    bundle = _load()
    if bundle is None:
        out = _block("unavailable", reason=_bundle_error)
        _last[device_id] = out
        return out

    readings = payload.get("readings") or {}
    quality = payload.get("quality") or {}
    mv = [readings.get(k) for k in SENSORS]
    states = [(quality.get(k) or {}).get("status") for k in SENSORS]
    t_s = float(payload.get("uptime_ms") or 0) / 1000.0
    run = _runs.setdefault(device_id, deque(maxlen=RUN))

    if any(s == "warming_up" for s in states):
        run.clear()
        out = _block("locked_warmup", have=0)
    elif any(v is None for v in mv) or any(s != "ok" for s in states):
        run.clear()
        out = _block("invalid_input", have=0)
    else:
        boot = payload.get("boot_id")
        if run and (run[-1][0] != boot or not 0 < t_s - run[-1][1] <= MAX_GAP_S):
            run.clear()  # reboot or a hole in the stream: a new segment starts
        run.append((boot, t_s, [float(v) for v in mv]))
        out = (_block("filling", have=len(run)) if len(run) < WINDOW
               else _infer(bundle, np.array([r[2] for r in run])))
    _last[device_id] = out
    return out


def _infer(bundle: dict, rows: np.ndarray) -> dict:
    v0 = bundle["v0_mv"]
    x, m = window_features(rows, v0)
    x = x.reshape(1, -1)
    classes = bundle["classes"]
    models = {}
    for key, model in bundle["models"].items():
        t0 = time.perf_counter()
        p = model.predict_proba(x)[0]
        models[key] = {"proba": {c: round(float(v), 4) for c, v in zip(classes, p)},
                       "label": classes[int(p.argmax())],
                       "ms": round((time.perf_counter() - t0) * 1000, 2)}
    ood = bundle["ood"]
    z = (x[0] - ood["mean"]) / ood["scale"]
    d = z[None, :] - ood["centroids"]
    dist = np.sqrt(np.einsum("kf,fg,kg->k", d, ood["precision"], d))
    lda = bundle["lda"]
    zl = (x[0] - lda["mean"]) / lda["scale"] - lda["xbar"]
    l2 = float(x[0][FEATURES.index("dv_l2_norm")])
    return _block(
        "ready", have=WINDOW, models=models,
        ood={"distance": round(float(dist.min()), 3), "threshold": round(ood["threshold"], 4),
             "nearest": classes[int(dist.argmin())], "is_ood": bool(dist.min() > ood["threshold"])},
        activity={"l2_mv": round(l2, 1), "gate_mv": bundle["activity_gate_mv"],
                  "active": l2 >= bundle["activity_gate_mv"]},
        projection={"lda": [round(float(v), 3) for v in lda["components"] @ zl]},
        radar=radar_vector(m, v0))
