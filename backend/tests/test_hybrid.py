"""Hybrid-readiness tests: alarm policy, auth, storage integrity, retention,
buffered telemetry, dataset provenance, restart restore."""
import copy
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import alarm as alarm_mod
from app import auth as auth_mod
from app.db import (AlarmState, CollectionSession, HourlyAggregate, Model, Sample,
                    SessionLocal, as_utc, utcnow)
from app.retention import aggregate_and_prune, safety_report
from app.storage import LocalStore, sha256


def pred(status="ready", label="kayu", model_id=1):
    return {"status": status, "label": label, "model_id": model_id}


# ---------------------------------------------------------------- policy ----
def test_policy_is_versioned_and_actuation_cannot_be_enabled():
    policy = alarm_mod.load_policy()
    assert policy["version"] >= 1
    assert policy["defaults"]["actuation_enabled"] is False
    bad = copy.deepcopy(policy)
    bad["defaults"]["actuation_enabled"] = True
    with pytest.raises(alarm_mod.PolicyError):
        alarm_mod.save_policy(bad)


def test_policy_rejects_unknown_verdict_values():
    policy = alarm_mod.load_policy()
    bad = copy.deepcopy(policy)
    bad["class_map"]["kayu"] = "FIRE"
    with pytest.raises(alarm_mod.PolicyError):
        alarm_mod.save_policy(bad)


def test_unmapped_class_is_unknown_not_quiet():
    policy = alarm_mod.load_policy()
    assert alarm_mod.classify(policy, "mystery_smoke") == "UNKNOWN"


# ----------------------------------------------------------- state machine ---
def _db():
    return SessionLocal()


def test_three_consecutive_alarm_predictions_trigger():
    with _db() as db:
        policy = alarm_mod.load_policy()
        for i in range(2):
            r = alarm_mod.evaluate(db, "st-1", pred(), policy)
            assert r["state"] != "ALARM", f"triggered too early at {i}"
        r = alarm_mod.evaluate(db, "st-1", pred(), policy)
        assert r["state"] == "ALARM"
        assert any(e["kind"] == "trigger" for e in r["events"])
        assert r["actuation"] is False
        db.rollback()


def test_five_consecutive_quiet_predictions_recover():
    with _db() as db:
        policy = alarm_mod.load_policy()
        for _ in range(3):
            alarm_mod.evaluate(db, "st-2", pred(), policy)
        state = "ALARM"
        for _ in range(4):
            r = alarm_mod.evaluate(db, "st-2", pred(label="dupa"), policy)
            assert r["state"] == "ALARM"  # not yet 5
        r = alarm_mod.evaluate(db, "st-2", pred(label="dupa"), policy)
        assert r["state"] == "QUIET"
        assert any(e["kind"] == "recovery" for e in r["events"])
        db.rollback()


def test_unavailable_data_never_clears_an_alarm():
    with _db() as db:
        policy = alarm_mod.load_policy()
        for _ in range(3):
            alarm_mod.evaluate(db, "st-3", pred(), policy)
        r = alarm_mod.evaluate(db, "st-3", pred(status="no_model", label=None), policy)
        assert r["state"] == "ALARM"
        assert r["reason"] == "alarm_held_unavailable_data"
        db.rollback()


def test_unknown_state_when_never_seen_data():
    with _db() as db:
        policy = alarm_mod.load_policy()
        r = alarm_mod.evaluate(db, "st-4", {"status": "invalid_input", "label": None,
                                            "model_id": 1}, policy)
        assert r["state"] == "UNKNOWN"
        db.rollback()


def test_buffered_prediction_moves_nothing():
    with _db() as db:
        policy = alarm_mod.load_policy()
        for _ in range(3):
            alarm_mod.evaluate(db, "st-5", pred(), policy)
        r = alarm_mod.evaluate(db, "st-5", pred(label="dupa"), policy, fresh=False)
        assert r["state"] == "ALARM"
        assert r["reason"] == "buffered_sample_ignored"
        db.rollback()


def test_acknowledgement_is_recorded_and_does_not_clear_alarm():
    with _db() as db:
        policy = alarm_mod.load_policy()
        for _ in range(3):
            alarm_mod.evaluate(db, "st-6", pred(), policy)
        result = alarm_mod.acknowledge(db, "st-6", "dewan", "checked the room")
        assert result["acknowledged"] is True
        assert result["state"] == "ALARM"
        view = alarm_mod.state_view(db, "st-6")
        assert view["acked_by"] == "dewan"
        events = alarm_mod.events_for(db, "st-6")
        assert any(e["kind"] == "ack" for e in events)
        db.rollback()


# ------------------------------------------------------------------ api ------
def test_alarm_endpoints(client, headers):
    r = client.post("/api/v1/devices/alarm-dev/telemetry",
                    json=_telemetry(1, "alarm-dev"), headers=headers)
    assert r.status_code == 200
    body = client.get("/api/v1/devices/alarm-dev/alarm").json()
    assert body["state"] in ("UNKNOWN", "QUIET", "ALARM")
    assert body["actuation_enabled"] is False
    policy = client.get("/api/v1/alarm/policy").json()
    assert policy["defaults"]["actuation_enabled"] is False


def test_buffered_telemetry_is_stored_but_not_evaluated(client, headers):
    h = dict(headers)
    h["X-Scentinel-Buffered"] = "1"
    r = client.post("/api/v1/devices/buf-dev/telemetry",
                    json=_telemetry(1, "buf-dev"), headers=h)
    assert r.status_code == 200
    assert r.json()["prediction"]["status"] == "stale_buffer"
    live = client.get("/api/v1/devices/buf-dev/live").json()
    assert live["buffered"] is True


def test_dataset_hash_is_stable_and_exclusion_blocks_training(client, headers):
    device = "hash-dev"
    client.post(f"/api/v1/devices/{device}/telemetry",
                json=_telemetry(1, device, source="physical"), headers=headers)
    sid = client.post("/api/v1/collection/sessions",
                      json={"device_id": device, "label": "kayu"}).json()["id"]
    for i in range(2, 6):
        client.post(f"/api/v1/devices/{device}/telemetry",
                    json=_telemetry(i, device, source="physical"), headers=headers)
    client.post(f"/api/v1/collection/sessions/{sid}/stop")

    h1 = next(d for d in client.get("/api/v1/datasets").json()["datasets"]
              if d["session_id"] == sid)["immutable_hash"]
    h2 = next(d for d in client.get("/api/v1/datasets").json()["datasets"]
              if d["session_id"] == sid)["immutable_hash"]
    assert h1 == h2 and len(h1) == 16

    ex = client.post(f"/api/v1/collection/sessions/{sid}/exclude",
                     json={"reason": "sensor unplugged mid-session"})
    assert ex.status_code == 200 and ex.json()["excluded_reason"]

    train = client.post("/api/v1/training/jobs", json={"session_ids": [sid]})
    assert train.status_code == 422
    assert "excluded" in json.dumps(train.json())


# ------------------------------------------------------------------ auth -----
def test_dev_token_is_accepted(client):
    r = client.post("/api/v1/hardware/profile/import",
                    json=json.loads((Path(__file__).resolve().parent.parent.parent /
                                     "hardware.profile.example.json").read_text()),
                    headers={"Authorization": "Bearer dev"})
    assert r.status_code == 200


def test_jwt_verification_and_rejection(monkeypatch):
    # HS256 here is the test-only path; hybrid uses JWKS and rejects this secret.
    monkeypatch.setattr(auth_mod, "JWT_SECRET", "test-secret-value", raising=False)
    monkeypatch.setattr(auth_mod, "JWKS_URL", "", raising=False)
    import jwt as pyjwt
    token = pyjwt.encode({"sub": "user-1", "email": "a@b.c",
                          "exp": int(time.time()) + 60}, "test-secret-value",
                         algorithm="HS256")
    claims = auth_mod.verify_jwt(token)
    assert claims["sub"] == "user-1"

    with pytest.raises(Exception):
        auth_mod.verify_jwt(token + "tampered")
    with pytest.raises(Exception):
        auth_mod.verify_jwt(pyjwt.encode({"sub": "x", "exp": int(time.time()) + 60},
                                         "wrong-secret", algorithm="HS256"))


def test_ws_rejects_when_jwt_mode_requires_token(client, monkeypatch):
    monkeypatch.setattr(auth_mod, "JWT_SECRET", "test-secret-value", raising=False)
    monkeypatch.setattr(auth_mod, "ALLOW_DEV_AUTH", False, raising=False)
    with pytest.raises(Exception):
        with client.websocket_connect("/api/v1/ws") as ws:
            ws.receive_text()


# --------------------------------------------------------------- storage -----
def test_local_store_checksum_roundtrip(tmp_path):
    store = LocalStore(tmp_path)
    digest = store.put("model_x.joblib", b"payload")
    assert digest == sha256(b"payload")
    assert store.get("model_x.joblib") == b"payload"
    assert store.exists("model_x.joblib")
    assert store.local_path("model_x.joblib").read_bytes() == b"payload"


def test_tampered_artifact_is_rejected(client, headers):
    from app.ml import load_pipeline
    key = "tamper-test.joblib"
    LocalStore(Path(__file__).resolve().parent.parent.parent / "local-data" / "models").put(
        key, b"not-a-joblib")
    with pytest.raises(Exception):
        load_pipeline(key, "0" * 64)  # checksum mismatch


def test_active_model_survives_restart(client, headers):
    from app.main import restore_active_model
    device = "restart-dev"
    ids = []
    # distinct sequence ranges per label: seq is the idempotency key, so reusing
    # 1..7 would make the second session's samples duplicates
    for offset, (label, base) in enumerate((("kayu", 500), ("dupa", 100))):
        start = 1 + offset * 100
        client.post(f"/api/v1/devices/{device}/telemetry",
                    json=_telemetry(start, device, source="physical", base=base), headers=headers)
        sid = client.post("/api/v1/collection/sessions",
                          json={"device_id": device, "label": label}).json()["id"]
        for i in range(1, 7):
            client.post(f"/api/v1/devices/{device}/telemetry",
                        json=_telemetry(start + i, device, source="physical", base=base + i),
                        headers=headers)
        client.post(f"/api/v1/collection/sessions/{sid}/stop")
        ids.append(sid)

    job = client.post("/api/v1/training/jobs",
                      json={"session_ids": ids, "name": "restart-model"})
    assert job.status_code == 200, job.text
    mid = job.json()["model_id"]
    assert client.post(f"/api/v1/models/{mid}/activate").status_code == 200

    restored = restore_active_model()
    assert restored is not None and restored["id"] == mid
    assert restored["storage"] == "local"


# ------------------------------------------------------------- retention -----
def test_retention_prunes_monitoring_but_never_research_data(client, headers):
    device = "ret-dev"
    client.post(f"/api/v1/devices/{device}/telemetry",
                json=_telemetry(1, device, source="physical"), headers=headers)
    sid = client.post("/api/v1/collection/sessions",
                      json={"device_id": device, "label": "normal"}).json()["id"]
    client.post(f"/api/v1/devices/{device}/telemetry",
                json=_telemetry(2, device, source="physical"), headers=headers)
    client.post(f"/api/v1/collection/sessions/{sid}/stop")

    with SessionLocal() as db:
        old = Sample(device_id=device, boot_id="old-boot", seq=999,
                     uptime_ms=1000, received_at=utcnow() - timedelta(days=30),
                     source="physical", protocol_version=2,
                     hardware_profile="enose-v1-ref", payload=json.dumps(
                         _telemetry(999, device, source="physical")),
                     kind="monitoring")
        db.add(old)
        db.commit()
        result = aggregate_and_prune(db, days=7, bucket_minutes=60, dry_run=False)
        assert result["deleted"] >= 1
        remaining = db.query(Sample).filter(Sample.device_id == device).all()
        assert any(s.kind == "collection" for s in remaining)
        assert not any(s.kind == "monitoring" and as_utc(s.received_at) <
                       utcnow() - timedelta(days=7) for s in remaining)
        assert db.query(HourlyAggregate).count() >= 1


def _telemetry(seq, device, source="synthetic", base=400):
    return {
        "protocol_version": 2, "device_id": device, "boot_id": f"boot-{device}",
        "seq": seq, "uptime_ms": seq * 1000, "hardware_profile": "enose-v1-ref",
        "source": source,
        "readings": {"mq2_mv": base, "mq5_mv": base - 100, "mq7_mv": base - 200,
                     "mq8_mv": base - 150, "temperature_c": 27.5, "humidity_rh": 62.0},
        "quality": {k: {"status": "ok", "age_ms": 0, "raw": 1000}
                    for k in ("mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv")} |
                   {"temperature_c": {"status": "ok", "age_ms": 0, "raw": None},
                    "humidity_rh": {"status": "ok", "age_ms": 0, "raw": None}},
        "adc": {"model": "ads1115", "gain": "twothirds", "fsr_mv": 6144,
                "data_rate_sps": 860, "averaging": 4, "vdd_mv": None,
                "raw_channels": {"adc1": {"a0": 1000, "a1": 1000, "a2": 1000, "a3": 1000},
                                 "adc2": {"a0": 0, "a1": 0, "a2": 0, "a3": 0}}},
    }
