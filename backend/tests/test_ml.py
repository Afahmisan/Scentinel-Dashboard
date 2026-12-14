"""Unit tests for the pure logic: SVM compatibility, decisions, response stats."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ml import FEATURES, compatibility, decide, feature_vector
from app.stats import analyse_response, describe

PROFILE = json.loads((Path(__file__).resolve().parent.parent.parent / "hardware.profile.example.json")
                     .read_text(encoding="utf-8"))


def payload(**mv):
    base = {
        "mq2_mv": 400, "mq5_mv": 300, "mq7_mv": 200, "mq8_mv": 250,
        "temperature_c": 27.5, "humidity_rh": 62.0,
    }
    base.update(mv)
    return {"readings": base,
            "quality": {f: {"status": "ok", "age_ms": 0, "raw": None if f in ("temperature_c", "humidity_rh") else 1}
                        for f in FEATURES}}


def test_describe_empty_and_normal():
    assert describe([])["n"] == 0
    d = describe([1.0, 2.0, 3.0])
    assert d["min"] == 1.0 and d["max"] == 3.0 and d["mean"] == 2.0
    assert d["std"] == pytest.approx(0.816, abs=1e-3)


def test_features_require_all_six_channels_ok():
    v, why = feature_vector(payload())
    assert why == "ok" and v == [400, 300, 200, 250, 27.5, 62.0]


def test_missing_dht_blocks_inference():
    p = payload()
    p["readings"]["temperature_c"] = None
    v, why = feature_vector(p)
    assert v is None and why == "invalid_input"

    p2 = payload()
    p2["quality"]["humidity_rh"]["status"] = "missing"
    v2, why2 = feature_vector(p2)
    assert v2 is None and why2 == "invalid_input"


def test_missing_channel_blocks_inference():
    p = payload()
    p["readings"]["mq7_mv"] = None
    v, why = feature_vector(p)
    assert v is None and why == "invalid_input"


def test_non_ok_status_blocks_inference():
    p = payload()
    p["quality"]["mq5_mv"]["status"] = "warming_up"
    v, why = feature_vector(p)
    assert v is None and why == "stale"


def test_decision_policy_alarms_only_fire_classes():
    assert decide("kayu") == "ALARM"
    assert decide("dupa") == "QUIET"
    assert decide("normal") == "QUIET"


def test_compatibility_detects_mapping_change():
    model_profile = copy.deepcopy(PROFILE)
    ok, reason = compatibility(PROFILE, model_profile, FEATURES)
    assert ok and reason == "ok"

    changed = copy.deepcopy(PROFILE)
    changed["sensors"]["mq7"]["adc_channel"] = 3
    ok, reason = compatibility(PROFILE, changed, FEATURES)
    assert not ok and reason == "sensor_mapping_changed"


def test_compatibility_detects_profile_id_dht_and_feature_drift():
    other = copy.deepcopy(PROFILE)
    other["profile_id"] = "different-board"
    assert compatibility(PROFILE, other, FEATURES)[1] == "profile_id_mismatch"

    no_dht = copy.deepcopy(PROFILE)
    no_dht["dht11"]["gpio"] = None
    assert compatibility(PROFILE, no_dht, FEATURES)[1] == "dht11_config_changed"

    assert compatibility(PROFILE, PROFILE, ["mq2_mv"])[1] == "feature_order_mismatch"


def _pt(t, mv):
    return {"t_ms": t, "mv": mv, "raw": 0, "status": "ok"}


def test_response_analysis_detects_response_peak_and_recovery():
    points = ([_pt(i * 1000, 300.0) for i in range(0, 5)]          # baseline 0-4 s
              + [_pt(5000 + i * 1000, 300 + 40 * i) for i in range(1, 4)]   # rising
              + [_pt(9000 + i * 1000, 420 - 120 * i) for i in range(1, 4)])  # falling
    a = analyse_response(points, baseline_ms=5000)
    assert a["detail"] == "ok"
    assert a["baseline"]["mean"] == 300.0
    assert a["response"]["t_ms"] == 6000
    assert a["peak"]["mv"] == 420.0
    assert a["recovered"] is True
    assert a["recovery"]["t_ms"] >= a["peak"]["t_ms"]


def test_response_analysis_reports_no_response_honestly():
    points = [_pt(i * 1000, 300.0) for i in range(0, 8)]
    a = analyse_response(points, baseline_ms=5000)
    assert a["detail"] == "no_response_detected"
    assert a["response"] is None


def test_response_analysis_ignores_non_ok_samples():
    points = [_pt(i * 1000, 300.0) for i in range(0, 5)] + [
        {"t_ms": 6000, "mv": 900.0, "raw": 0, "status": "saturated"}]
    a = analyse_response(points, baseline_ms=5000)
    assert a["n_usable"] == 5
    assert a["response"] is None


def test_response_analysis_without_data():
    assert analyse_response([], 5000)["detail"] == "not_enough_data"


def test_feature_variant_models_are_refused():
    """One feature schema is supported. A model trained on a smaller or reordered
    set (the A/B/C style variants) is refused instead of silently mis-fed."""
    variants = [
        ["mq2_mv"],
        ["mq2_mv", "mq5_mv", "mq7_mv"],
        ["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv"],
        ["mq8_mv", "mq5_mv", "mq2_mv", "mq7_mv", "temperature_c", "humidity_rh"],
    ]
    for order in variants:
        ok, reason = compatibility(PROFILE, PROFILE, order)
        assert not ok and reason == "feature_order_mismatch", order
