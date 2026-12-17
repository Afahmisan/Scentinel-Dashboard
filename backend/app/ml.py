"""SVM training, evaluation and inference.

Design constraints from docs/ML_METHODOLOGY.md:
- MinMaxScaler and SVC(kernel="rbf") inside one sklearn Pipeline,
- grid search for C/gamma with group-aware CV,
- holdout by independent session (group), never by adjacent rows,
- the complete pipeline is stored, not just the estimator,
- synthetic rows are never used for research metrics; a synthetic-only training
  run must be explicitly acknowledged and is marked as such in the metadata.
"""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import json
import uuid
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import (GridSearchCV, GroupShuffleSplit,
                                     StratifiedGroupKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from .storage import get_store, sha256

FEATURES = ["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv", "temperature_c", "humidity_rh"]
# Decision mapping is a *policy*, deliberately narrow: only classes that this
# project treats as fire sources raise a virtual alarm. Actuation stays off.
ALARM_CLASSES = {"tissue", "kardus", "kayu", "kertas", "daun"}
MIN_GROUPS_PER_CLASS = 1  # explicit feasibility floor; report it, never hide it


class TrainingError(Exception):
    pass


def extract_dataset(samples) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    X, y, groups = [], [], []
    for s in samples:
        p = s.as_dict()
        readings = p.get("readings") or {}
        quality = p.get("quality") or {}
        if not s.label:
            continue
        values = []
        usable = True
        for f in FEATURES:
            v = readings.get(f)
            st = (quality.get(f) or {}).get("status")
            if v is None or st != "ok":
                usable = False
                break
            values.append(float(v))
        if not usable:
            continue
        X.append(values)
        y.append(s.label)
        groups.append(str(s.session_id or s.boot_id))
    return np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups), list(FEATURES)


def dataset_hash(samples) -> str:
    h = hashlib.sha256()
    for s in sorted(samples, key=lambda r: (r.device_id, r.boot_id, r.seq)):
        h.update(f"{s.device_id}|{s.boot_id}|{s.seq}|{s.label}|".encode())
    return h.hexdigest()[:16]


def train_svm(samples, *, name: str, profile: dict, dataset_source: str,
              session_ids: list[int], notes: str = "") -> dict:
    X, y, groups, feature_order = extract_dataset(samples)
    if len(X) == 0:
        raise TrainingError("no usable labelled rows (all features must be status ok)")

    classes = sorted(set(y))
    counts = Counter(y)
    group_counts = Counter({c: len({g for g, lab in zip(groups, y) if lab == c}) for c in classes})
    if len(classes) < 2:
        raise TrainingError(f"need at least 2 classes, found {classes}")
    if min(group_counts.values()) < MIN_GROUPS_PER_CLASS:
        raise TrainingError(f"not enough independent sessions per class: {dict(group_counts)}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    if len(set(y_train)) < 2:
        # tiny datasets cannot hold out a class; report it instead of pretending
        X_train, y_train = X, y
        X_test, y_test = X, y
        holdout_note = "holdout_unavailable_dataset_too_small"
    else:
        holdout_note = "ok"

    pipe = Pipeline([("scaler", MinMaxScaler()),
                     ("svc", SVC(kernel="rbf"))])
    n_groups = len(set(groups[train_idx]))
    n_splits = min(3, n_groups)
    if n_splits >= 2 and min(Counter(y_train).values()) >= n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        search = GridSearchCV(pipe, {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.1]},
                              scoring="f1_macro", cv=cv, n_jobs=1)
        search.fit(X_train, y_train, groups=groups[train_idx])
        best = search.best_estimator_
        cv_note = {"cv_splits": n_splits, "best_params": search.best_params_,
                   "best_cv_macro_f1": round(float(search.best_score_), 4)}
    else:
        best = pipe.fit(X_train, y_train)
        cv_note = {"cv_splits": 0, "best_params": {"svc__C": 1, "svc__gamma": "scale"},
                   "best_cv_macro_f1": None}

    y_pred = best.predict(X_test)
    labels_present = sorted(set(list(y_test) + list(y_pred)))
    honest = holdout_note == "ok"
    metrics = {
        # With no separable holdout the score is training-set accuracy. Reporting
        # it as accuracy would be a lie, so it is nulled and the reason stays in
        # "holdout".
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4) if honest else None,
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4) if honest else None,
        "per_class": classification_report(y_test, y_pred, output_dict=True,
                                          zero_division=0, labels=labels_present),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels_present).tolist(),
        "labels": labels_present,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "groups": {"total": len(set(groups)), "per_class": dict(group_counts)},
        "holdout": holdout_note,
        "cv": cv_note,
        "class_counts": dict(counts),
        "dataset_source": dataset_source,
        "feature_order": feature_order,
        "eval_groups": {"train": sorted({str(g) for g in groups[train_idx]}),
                        "test": sorted({str(g) for g in groups[test_idx]})},
    }

    model_id = uuid.uuid4().hex[:12]
    store = get_store()
    buffer = io.BytesIO()
    joblib.dump({"pipeline": best, "feature_order": feature_order, "labels": labels_present},
                buffer, compress=3)
    artifact = buffer.getvalue()
    key = f"model_{model_id}.joblib"
    checksum = store.put(key, artifact)

    return {
        "model_id": model_id,
        "name": name,
        "artifact_key": key,
        "artifact_sha256": checksum,
        "storage_backend": store.backend,
        "labels": labels_present,
        "feature_order": feature_order,
        "metrics": metrics,
        "dataset_hash": dataset_hash(samples),
        "dataset_source": dataset_source,
        "session_ids": session_ids,
        "profile": profile,
        "notes": notes,
    }


def load_pipeline(artifact_key: str, expected_sha256: str | None = None):
    """Load the exact bytes that were verified, and only those.

    joblib.load executes pickle code, so the trust boundary is the checksum:
    the digest is computed on the bytes written to disk right before loading,
    never on a second download that could differ.
    """
    store = get_store()
    data = store.get(artifact_key)
    digest = sha256(data)
    if expected_sha256 and digest != expected_sha256:
        raise TrainingError(f"artifact integrity check failed for {artifact_key}")
    fd, path = tempfile.mkstemp(prefix="scentinel-model-", suffix=".joblib")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        blob = joblib.load(path)
    finally:
        try:
            Path(path).unlink()
        except OSError:
            pass
    return blob["pipeline"], blob["feature_order"], blob["labels"]


def feature_vector(payload: dict) -> tuple[list[float] | None, str]:
    """Return features or a reason they are unavailable. Never fills gaps."""
    readings = payload.get("readings") or {}
    quality = payload.get("quality") or {}
    values = []
    for f in FEATURES:
        v = readings.get(f)
        st = (quality.get(f) or {}).get("status")
        if v is None:
            return None, "invalid_input"
        if st != "ok":
            return None, "invalid_input" if st in ("invalid", "missing") else "stale"
        values.append(float(v))
    return values, "ok"


def compatibility(profile: dict, model_profile: dict, feature_order: list[str]) -> tuple[bool, str]:
    if profile.get("profile_id") != model_profile.get("profile_id"):
        return False, "profile_id_mismatch"
    current = {k: (v.get("adc_address"), v.get("adc_channel"))
               for k, v in (profile.get("sensors") or {}).items() if v.get("enabled")}
    stored = {k: (v.get("adc_address"), v.get("adc_channel"))
              for k, v in (model_profile.get("sensors") or {}).items() if v.get("enabled")}
    if current != stored:
        return False, "sensor_mapping_changed"
    cur_dht = profile.get("dht11") or {}
    old_dht = model_profile.get("dht11") or {}
    if (bool(cur_dht.get("enabled")), cur_dht.get("gpio")) != (bool(old_dht.get("enabled")), old_dht.get("gpio")):
        return False, "dht11_config_changed"
    if feature_order != FEATURES:
        return False, "feature_order_mismatch"
    return True, "ok"


def decide(label: str) -> str:
    return "ALARM" if label in ALARM_CLASSES else "QUIET"


def metrics_summary(metrics: dict) -> str:
    return json.dumps({"accuracy": metrics.get("accuracy"),
                       "macro_f1": metrics.get("macro_f1")})
