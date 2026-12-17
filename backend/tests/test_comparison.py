"""Live XGBoost comparator: pipeline feature recipe, the causal window, the
warm-up lock, gap reset, bundle integrity, OOD/activity/projection block, and
that buffered samples never advance the window. Uses a small bundle built
here, so the suite does not depend on the imported research artifact."""
import hashlib

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from app import comparison
from app.fingerprint import FEATURES, SENSORS, WINDOW, features_from_mean, radar_vector, window_features

CLASSES = ["netral", "dupa", "rokok", "tissue", "kardus"]
V0 = np.array([355.908, 2957.3365, 1365.255, 528.842])  # pipeline v0_production_mv


def test_feature_vector_matches_pipeline_definition():
    m = V0 + np.array([1200.0, 400.0, 900.0, 1500.0])
    x = features_from_mean(m, V0)
    assert len(x) == len(FEATURES) == 15
    dv = m - V0
    assert x[:4] == pytest.approx(dv / V0)
    assert x[4:8] == pytest.approx(dv / np.sqrt((dv ** 2).sum() + 50.0 ** 2))
    assert x[8] == pytest.approx(np.linalg.norm(dv))
    rs = np.log((5000.0 - m) / m)
    assert x[FEATURES.index("log_rs_mq2_mq7")] == pytest.approx(rs[0] - rs[2])
    assert x[FEATURES.index("log_rs_mq8_mq5")] == pytest.approx(rs[3] - rs[1])


def test_window_mean_uses_causal_ma3_over_the_run():
    run = V0 + np.arange(12)[:, None] * np.array([10.0, 0, 5, 20])
    _, m = window_features(run, V0)
    ma = np.array([run[max(0, i - 2): i + 1].mean(axis=0) for i in range(12)])
    assert m == pytest.approx(ma[-WINDOW:].mean(axis=0))


def test_radar_vector_is_bounded_and_quiet_in_clean_air():
    assert max(radar_vector(V0 + 2.0, V0)) < 0.1
    u = np.array(radar_vector(V0 + np.array([2000, 400, 1200, 2200]), V0))
    assert np.all((u >= 0) & (u <= 1)) and np.linalg.norm(u) < 1


@pytest.fixture()
def bundle_dir(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, len(FEATURES)))
    y = np.array(CLASSES)[np.arange(100) % 5]
    X[np.arange(100), np.arange(100) % 5] += 4.0
    mean, scale = X.mean(axis=0), X.std(axis=0)
    z = (X - mean) / scale
    bundle = {"classes": CLASSES, "features": FEATURES, "window": WINDOW, "v0_mv": V0,
              "models": {"xgboost": LogisticRegression(max_iter=500).fit(X, y)},
              "ood": {"mean": mean, "scale": scale,
                      "centroids": np.stack([z[y == c].mean(axis=0) for c in CLASSES]),
                      "precision": np.linalg.pinv(np.cov(z.T)), "threshold": 8.0573},
              "lda": {"mean": mean, "scale": scale, "xbar": np.zeros(len(FEATURES)),
                      "components": rng.normal(size=(2, len(FEATURES)))},
              "activity_gate_mv": 350.0}
    path = tmp_path / "comparison.joblib"
    joblib.dump(bundle, path)
    (tmp_path / "comparison.joblib.sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "\n", encoding="utf-8")
    monkeypatch.setattr(comparison, "BUNDLE", path)
    monkeypatch.setattr(comparison, "_bundle", None)
    monkeypatch.setattr(comparison, "_bundle_error", None)
    monkeypatch.setattr(comparison, "_runs", {})
    monkeypatch.setattr(comparison, "_last", {})
    return tmp_path


def sample(t_s, mv=(1500.0, 3400.0, 2600.0, 2500.0), status="ok", boot="b1"):
    return {"boot_id": boot, "uptime_ms": int(t_s * 1000),
            "readings": dict(zip(SENSORS, mv)),
            "quality": {k: {"status": status} for k in SENSORS}}


def test_window_fills_then_xgboost_answers(bundle_dir):
    for t in range(WINDOW - 1):
        out = comparison.observe("d", sample(t))
    assert out["status"] == "filling" and out["have"] == WINDOW - 1
    out = comparison.observe("d", sample(WINDOW - 1))
    assert out["status"] == "ready" and set(out["models"]) == {"xgboost"}
    m = out["models"]["xgboost"]
    assert sum(m["proba"].values()) == pytest.approx(1.0, abs=1e-3) and m["label"] in CLASSES
    assert {"distance", "threshold", "nearest", "is_ood"} <= set(out["ood"])
    assert out["activity"]["active"] is True and out["activity"]["gate_mv"] == 350.0
    assert len(out["projection"]["lda"]) == 2 and len(out["radar"]) == 4
    assert comparison.last("d") is out


def test_clean_air_is_below_the_activity_gate(bundle_dir):
    for t in range(WINDOW):
        out = comparison.observe("d", sample(t, mv=tuple(V0 + 20.0)))
    assert out["activity"]["active"] is False


def test_warmup_locks_and_clears_the_window(bundle_dir):
    for t in range(5):
        comparison.observe("d", sample(t))
    assert comparison.observe("d", sample(5, status="warming_up"))["status"] == "locked_warmup"
    assert comparison.observe("d", sample(6))["have"] == 1


def test_gap_or_reboot_restarts_the_window(bundle_dir):
    for t in range(5):
        comparison.observe("d", sample(t))
    assert comparison.observe("d", sample(12))["have"] == 6           # 8 s Wi-Fi jitter tolerated
    assert comparison.observe("d", sample(30))["have"] == 1           # 18 s hole restarts
    assert comparison.observe("d", sample(31, boot="b2"))["have"] == 1  # reboot restarts


def test_missing_reading_is_invalid_input(bundle_dir):
    s = sample(0)
    s["readings"]["mq7_mv"] = None
    assert comparison.observe("d", s)["status"] == "invalid_input"


def test_tampered_bundle_is_refused(bundle_dir):
    with open(comparison.BUNDLE, "ab") as fh:
        fh.write(b"tamper")
    out = comparison.observe("d", sample(0))
    assert out["status"] == "unavailable" and "sha256" in out["reason"]


def test_missing_bundle_is_reported(bundle_dir, monkeypatch):
    monkeypatch.setattr(comparison, "BUNDLE", bundle_dir / "absent.joblib")
    assert comparison.observe("d", sample(0))["reason"] == "bundle_missing"


def test_buffered_sample_does_not_advance_window(bundle_dir, client, headers):
    from tests.test_api import payload, post
    dev = "cmp-buf-1"
    assert post(client, headers, payload(1, device=dev)).status_code == 200
    have = comparison.last(dev)["have"]
    h_buf = {**headers, "X-Scentinel-Buffered": "1"}
    assert post(client, h_buf, payload(2, device=dev)).status_code == 200
    assert comparison.last(dev)["have"] == have
    live = client.get(f"/api/v1/devices/{dev}/live").json()
    assert live["comparison"]["have"] == have


def test_real_bundle_loads_and_matches_features():
    """The imported artifact, when present, loads under the digest check."""
    if not comparison.BUNDLE.exists():
        pytest.skip("run research/import_pipeline.py first")
    comparison._bundle = comparison._bundle_error = None
    b = comparison._load()
    assert b is not None, comparison._bundle_error
    assert set(b["models"]) == {"xgboost"} and b["classes"] == CLASSES
