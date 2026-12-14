"""Security and behaviour hardening tests: fail-closed config, auth coverage,
WS auth, out-of-order telemetry, staleness transitions."""
import json

import pytest

from app import alarm as alarm_mod
from app import auth as auth_mod
from app.config import validate_runtime
from app.db import SessionLocal, utcnow

JWT_SECRET = "unit-test-secret-0123456789"


def _jwt(monkeypatch):
    import jwt as pyjwt
    monkeypatch.setattr(auth_mod, "JWT_SECRET", JWT_SECRET, raising=False)
    monkeypatch.setattr(auth_mod, "JWKS_URL", "", raising=False)
    monkeypatch.setattr(auth_mod, "ALLOW_DEV_AUTH", False, raising=False)
    return pyjwt.encode({"sub": "u-1", "email": "u@example.test", "exp": 9999999999},
                        JWT_SECRET, algorithm="HS256")


# ---------------------------------------------------------------- config -----
def test_local_config_is_accepted():
    assert validate_runtime({"SCENTINEL_ALLOW_DEV_AUTH": "1"}) == []


def test_hybrid_plus_dev_auth_fails_closed():
    problems = validate_runtime({
        "DATABASE_URL": "postgresql://u:p@db.example/postgres",
        "SCENTINEL_ALLOW_DEV_AUTH": "1",
    })
    assert any("dev bypass" in p for p in problems)


def test_hybrid_without_jwt_config_fails_closed():
    problems = validate_runtime({
        "DATABASE_URL": "postgresql://u:p@db.example/postgres",
        "SCENTINEL_ALLOW_DEV_AUTH": "0",
    })
    assert any("SUPABASE_JWKS_URL" in p for p in problems)


def test_supabase_storage_requires_key_and_postgres():
    problems = validate_runtime({
        "SCENTINEL_STORAGE": "supabase",
        "DATABASE_URL": "sqlite:///tmp/x.db",
        "SCENTINEL_ALLOW_DEV_AUTH": "1",
    })
    assert any("SUPABASE_SECRET_KEY" in p for p in problems)
    assert any("non-PostgreSQL" in p for p in problems)


def test_legacy_service_role_key_is_rejected():
    problems = validate_runtime({
        "SUPABASE_SERVICE_ROLE_KEY": "eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "DATABASE_URL": "postgresql://u:p@db.example/postgres",
        "SUPABASE_JWKS_URL": "https://ref.supabase.co/auth/v1/.well-known/jwks.json",
        "SUPABASE_JWT_AUD": "authenticated",
        "SUPABASE_JWT_ISSUER": "https://ref.supabase.co/auth/v1",
        "SCENTINEL_ALLOW_DEV_AUTH": "0",
    })
    assert any("legacy" in p for p in problems)


def test_shared_jwt_secret_is_rejected_in_hybrid():
    problems = validate_runtime({
        "DATABASE_URL": "postgresql://u:p@db.example/postgres",
        "SUPABASE_JWKS_URL": "https://ref.supabase.co/auth/v1/.well-known/jwks.json",
        "SUPABASE_JWT_AUD": "authenticated",
        "SUPABASE_JWT_ISSUER": "https://ref.supabase.co/auth/v1",
        "SUPABASE_JWT_SECRET": "shared-secret",
        "SCENTINEL_ALLOW_DEV_AUTH": "0",
    })
    assert any("JWKS-only" in p for p in problems)


def test_placeholder_values_are_rejected():
    problems = validate_runtime({
        "DATABASE_URL": "postgresql://u:p@db.example/postgres",
        "SUPABASE_URL": "https://PROJECT_REF.supabase.co",
        "SUPABASE_JWKS_URL": "https://ref.supabase.co/auth/v1/.well-known/jwks.json",
        "SUPABASE_JWT_AUD": "authenticated",
        "SUPABASE_JWT_ISSUER": "https://ref.supabase.co/auth/v1",
        "SUPABASE_SECRET_KEY": "sb_secret_short",
        "SUPABASE_MODEL_BUCKET": "scentinel-models",
        "SCENTINEL_ALLOW_DEV_AUTH": "0",
    })
    assert any("placeholder" in p for p in problems)
    assert any("SUPABASE_SECRET_KEY" in p for p in problems)


def test_transaction_pooler_is_rejected():
    problems = validate_runtime({
        "DATABASE_URL": "postgresql://u:p@aws-1-ap.pooler.supabase.com:6543/postgres",
        "SCENTINEL_ALLOW_DEV_AUTH": "0",
        "SUPABASE_JWKS_URL": "https://ref.supabase.co/auth/v1/.well-known/jwks.json",
        "SUPABASE_JWT_AUD": "authenticated",
        "SUPABASE_JWT_ISSUER": "https://ref.supabase.co/auth/v1",
    })
    assert any("6543" in p for p in problems)


def test_session_pooler_is_accepted():
    problems = validate_runtime({
        "DATABASE_URL": "postgresql://u:p@aws-1-ap.pooler.supabase.com:5432/postgres",
        "SCENTINEL_STORAGE": "supabase",
        "SUPABASE_URL": "https://ref.supabase.co",
        "SUPABASE_SECRET_KEY": "sb_secret_" + "a" * 40,
        "SUPABASE_JWKS_URL": "https://ref.supabase.co/auth/v1/.well-known/jwks.json",
        "SUPABASE_JWT_AUD": "authenticated",
        "SUPABASE_JWT_ISSUER": "https://ref.supabase.co/auth/v1",
        "SCENTINEL_DEVICE_KEY": "k" * 32,
        "SCENTINEL_ALLOW_DEV_AUTH": "0",
    })
    assert problems == []


def test_non_local_cors_counts_as_hybrid():
    problems = validate_runtime({
        "SCENTINEL_CORS_ORIGINS": "https://app.vercel.app",
        "SCENTINEL_ALLOW_DEV_AUTH": "1",
    })
    assert any("dev bypass" in p for p in problems)


def test_default_device_key_rejected_when_dev_auth_off():
    problems = validate_runtime({"SCENTINEL_ALLOW_DEV_AUTH": "0",
                                 "SUPABASE_JWT_SECRET": "x"})
    assert any("device key" in p for p in problems)


# ------------------------------------------------------- auth coverage -------
def test_jwt_mode_blocks_reads(client, monkeypatch):
    token = _jwt(monkeypatch)
    assert client.get("/api/v1/config").status_code == 401
    ok = client.get("/api/v1/config", headers={"Authorization": f"Bearer {token}"})
    assert ok.status_code == 200


def test_jwt_mode_keeps_health_open(client, monkeypatch):
    _jwt(monkeypatch)
    assert client.get("/api/v1/health").status_code == 200


def test_jwt_mode_allows_telemetry_with_device_key_only(client, headers, monkeypatch):
    _jwt(monkeypatch)
    r = client.post("/api/v1/devices/auth-dev/telemetry",
                    json=_telemetry("auth-dev"), headers=headers)
    assert r.status_code == 200
    assert client.post("/api/v1/devices/auth-dev/telemetry",
                       json=_telemetry("auth-dev")).status_code == 401


def test_ws_requires_first_frame_token(client, monkeypatch):
    token = _jwt(monkeypatch)
    with client.websocket_connect("/api/v1/ws") as ws:
        ws.send_json({"token": token})
        ws.send_text("ping")
    with pytest.raises(Exception):
        with client.websocket_connect("/api/v1/ws") as ws:
            ws.send_json({"token": "not-a-token"})
            ws.receive_text()


def test_ws_rejects_silent_client(client, monkeypatch):
    _jwt(monkeypatch)
    with pytest.raises(Exception):
        with client.websocket_connect("/api/v1/ws") as ws:
            ws.receive_text()


# --------------------------------------------------------------- ingest ------
def test_invalid_source_is_rejected(client, headers):
    body = _telemetry("src-dev")
    body["source"] = "mixed"
    assert client.post("/api/v1/devices/src-dev/telemetry", json=body,
                       headers=headers).status_code == 422


def test_backwards_sequence_is_not_live(client, headers):
    client.post("/api/v1/devices/ooo-dev/telemetry",
                json=_telemetry("ooo-dev", seq=10), headers=headers)
    r = client.post("/api/v1/devices/ooo-dev/telemetry",
                    json=_telemetry("ooo-dev", seq=3), headers=headers)
    assert r.status_code == 200
    assert r.json()["prediction"]["status"] == "stale_buffer"


# ----------------------------------------------------------- staleness ------
def test_staleness_marks_unknown_and_keeps_alarm():
    with SessionLocal() as db:
        policy = alarm_mod.load_policy()
        alarm_mod.evaluate(db, "stale-a", {"status": "ready", "label": "normal"}, policy)
        r = alarm_mod.mark_unavailable(db, "stale-a", "no_telemetry_30s")
        assert r["state"] == "UNKNOWN" and r["changed"] is True
        again = alarm_mod.mark_unavailable(db, "stale-a")
        assert again["changed"] is False

        alarm_mod.evaluate(db, "stale-b", {"status": "ready", "label": "kayu"}, policy)
        alarm_mod.evaluate(db, "stale-b", {"status": "ready", "label": "kayu"}, policy)
        alarm_mod.evaluate(db, "stale-b", {"status": "ready", "label": "kayu"}, policy)
        held = alarm_mod.mark_unavailable(db, "stale-b", "no_telemetry_30s")
        assert held["state"] == "ALARM"
        db.rollback()


# ------------------------------------------------------------- aliases ------
def test_policy_aliases_wood_and_kayu_are_alarm():
    policy = alarm_mod.load_policy()
    for label in ("kayu", "wood", "Wood", "KAYU"):
        assert alarm_mod.classify(policy, label) == "ALARM", label
    for label in ("normal", "dupa", "cigarette"):
        assert alarm_mod.classify(policy, label) == "QUIET", label


def _telemetry(device, seq=1):
    return {
        "protocol_version": 2, "device_id": device, "boot_id": f"boot-{device}",
        "seq": seq, "uptime_ms": seq * 1000, "hardware_profile": "enose-v1-ref",
        "source": "physical",
        "readings": {"mq2_mv": 500, "mq5_mv": 400, "mq7_mv": 300, "mq8_mv": 350,
                     "temperature_c": 27.5, "humidity_rh": 62.0},
        "quality": {k: {"status": "ok", "age_ms": 0, "raw": 1000}
                    for k in ("mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv")} |
                   {"temperature_c": {"status": "ok", "age_ms": 0, "raw": None},
                    "humidity_rh": {"status": "ok", "age_ms": 0, "raw": None}},
        "adc": {"model": "ads1115", "gain": "twothirds", "fsr_mv": 6144,
                "data_rate_sps": 860, "averaging": 4, "vdd_mv": None,
                "raw_channels": {"adc1": {"a0": 1000, "a1": 1000, "a2": 1000, "a3": 1000},
                                 "adc2": {"a0": 0, "a1": 0, "a2": 0, "a3": 0}}},
    }
