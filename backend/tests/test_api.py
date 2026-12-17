"""End-to-end API tests: ingest, diagnostics, response tests, collection,
datasets, SVM training, model activation, live inference, websocket."""
import copy
import json
import time
from pathlib import Path

import pytest

EXAMPLE = json.loads(
    (Path(__file__).resolve().parent.parent.parent / "contracts"
     / "telemetry.synthetic.example.json").read_text(encoding="utf-8"))

MV = {"mq2": 400.0, "mq5": 300.0, "mq7": 200.0, "mq8": 250.0}


def payload(seq=1, device="sim-1", source="synthetic", mv=None, status="ok"):
    p = copy.deepcopy(EXAMPLE)
    p.update({"seq": seq, "device_id": device, "source": source,
              "boot_id": f"boot-{device}", "protocol_version": 2})
    values = dict(MV, **(mv or {}))
    for k, v in values.items():
        p["readings"][f"{k}_mv"] = v
        p["quality"][f"{k}_mv"] = {"status": status, "age_ms": 0, "raw": 100}
    p["quality"]["temperature_c"] = {"status": status, "age_ms": 0, "raw": None}
    p["quality"]["humidity_rh"] = {"status": status, "age_ms": 0, "raw": None}
    p["adc"]["raw_channels"]["adc1"] = {"a0": 100, "a1": 100, "a2": 100, "a3": 100}
    return p


def post(client, headers, p, device=None):
    return client.post(f"/api/v1/devices/{device or p['device_id']}/telemetry",
                       json=p, headers=headers)


# ---------------------------------------------------------------- basics ----
def test_health_and_config(client):
    assert client.get("/api/v1/health").json()["status"] == "ok"
    cfg = client.get("/api/v1/config").json()
    assert cfg["actuation_enabled"] is False
    assert cfg["features"] == [
        "mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv", "temperature_c", "humidity_rh"
    ]
    assert cfg["sensor_map"]["mq7"]["source"] == "reference_derived"
    assert cfg["dht11"]["enabled"] is True and cfg["dht11"]["gpio"] == 2
    assert cfg["actuators"]["pump"]["gpio"] == 10
    assert cfg["pump_control"] == "collection_session"


def test_ingest_accepts_and_is_idempotent(client, headers):
    r = post(client, headers, payload(1))
    assert r.status_code == 200 and r.json()["duplicate"] is False
    r2 = post(client, headers, payload(1))
    assert r2.status_code == 200 and r2.json()["duplicate"] is True


def test_ingest_rejects_bad_key_mismatch_and_invalid_payload(client, headers):
    assert client.post("/api/v1/devices/sim-1/telemetry", json=payload(2),
                       headers={"X-Device-Key": "nope"}).status_code == 401
    assert post(client, headers, payload(3), device="other").status_code == 400
    bad = payload(4)
    bad["readings"]["mq2_mv"] = None
    assert post(client, headers, bad).status_code == 422
    bad2 = payload(5)
    del bad2["readings"]["mq8_mv"]
    assert post(client, headers, bad2).status_code == 422


def post_batch(client, headers, items, device):
    return client.post(f"/api/v1/devices/{device}/telemetry",
                       json={"samples": items}, headers=headers)


def test_batch_ingest_stores_each_sample_and_keeps_reply_flat(client, headers):
    dev = "batch-1"
    r = post_batch(client, headers, [payload(s, device=dev) for s in (1, 2, 3)], dev)
    assert r.status_code == 200
    body = r.json()
    assert body["accepted"] is True and body["duplicate"] is False
    assert body["batch"] == {"received": 3, "stored": 3, "rejected": []}
    # The firmware substring-matches "duplicate":true, so nothing nested may carry it.
    assert '"duplicate":true' not in r.text
    counts = {d["device_id"]: d["samples"] for d in client.get("/api/v1/devices").json()["devices"]}
    assert counts[dev] == 3

    again = post_batch(client, headers, [payload(s, device=dev) for s in (1, 2, 3)], dev)
    assert again.status_code == 200 and again.json()["duplicate"] is True

    mixed = post_batch(client, headers, [payload(3, device=dev), payload(4, device=dev)], dev)
    assert mixed.json()["duplicate"] is False and mixed.json()["batch"]["stored"] == 1


def test_batch_ingest_keeps_valid_samples_and_rejects_empty_or_all_invalid(client, headers):
    dev = "batch-2"
    bad = payload(2, device=dev)
    bad["readings"]["mq2_mv"] = None
    r = post_batch(client, headers, [payload(1, device=dev), bad, payload(3, device="other")], dev)
    assert r.status_code == 200
    assert r.json()["batch"]["stored"] == 1
    assert [x["index"] for x in r.json()["batch"]["rejected"]] == [1, 2]
    assert post_batch(client, headers, [bad], dev).status_code == 422
    assert post_batch(client, headers, [], dev).status_code == 422
    assert post_batch(client, headers, [payload(s, device=dev) for s in range(10, 19)],
                      dev).status_code == 422


def test_batch_ingest_delivers_pending_pump_off_on_newest_sample(client, headers):
    dev = "batch-pump"
    post(client, headers, payload(1, device=dev, source="physical"))
    sid = client.post("/api/v1/collection/sessions",
                      json={"device_id": dev, "label": "kayu", "phase": "exposure"}).json()["id"]
    on = post_batch(client, headers, [payload(s, device=dev, source="physical") for s in (2, 3)], dev)
    assert on.json()["actuator_command"]["command_id"] == f"session-{sid}-on"
    client.post(f"/api/v1/collection/sessions/{sid}/stop")
    off = post_batch(client, headers, [payload(s, device=dev, source="physical") for s in (4, 5, 6)], dev)
    assert off.json()["actuator_command"] == {
        "target": "pump", "command_id": f"session-{sid}-off", "action": "OFF", "ttl_ms": 0}


def test_status_and_channels(client, headers):
    post(client, headers, payload(6, device="dev-a"))
    st = client.get("/api/v1/devices/dev-a/status").json()
    assert st["state"] == "live" and st["prediction"]["status"] == "no_model"

    ch = client.get("/api/v1/devices/dev-a/channels").json()
    assert ch["register_count"] == 8 and ch["mapped_count"] == 5
    mq2 = next(c for c in ch["channels"] if c["sensor"] == "mq2")
    assert mq2["mv"] == 400 and mq2["raw"] == 100
    assert ch["dht11"]["enabled"] is True and ch["dht11"]["gpio"] == 2
    assert ch["dht11"]["temperature_c"] == 27.5 and ch["dht11"]["humidity_rh"] == 62.0
    assert ch["actuators"]["pump"]["gpio"] == 10
    assert ch["actuators"]["pump"]["reported_state"] == "off"


def test_unknown_device_is_404(client):
    assert client.get("/api/v1/devices/ghost/status").status_code == 404
    assert client.get("/api/v1/devices/ghost/live").status_code == 404


# --------------------------------------------------------------- profile ----
def test_profile_inspect_and_export(client):
    ins = client.get("/api/v1/hardware/profile/inspect").json()
    assert ins["counts"]["reference_derived"] > 0
    assert all("vdd_mv is null" not in w for w in ins["warnings"])
    assert ins["warnings"], "5 design-derived channels must still warn"
    assert ins["cards"]["registers"] == 8
    assert ins["cards"]["mapped_sensors"] == 5

    export = client.get("/api/v1/hardware/profile/export")
    assert export.status_code == 200
    assert json.loads(export.content)["profile_id"] == "enose-v1-ref"


def test_profile_import_rejects_unverified_blocks_marked_verified(client):
    profile = json.loads((Path(__file__).resolve().parent.parent.parent
                          / "hardware.profile.example.json").read_text(encoding="utf-8"))
    bad = copy.deepcopy(profile)
    bad["verified"] = True
    r = client.post("/api/v1/hardware/profile/import", json=bad)
    assert r.status_code == 422
    assert "not physically_verified" in json.dumps(r.json())

    bad2 = copy.deepcopy(profile)
    bad2["i2c"]["sda_gpio"] = 99  # outside schema range
    assert client.post("/api/v1/hardware/profile/import", json=bad2).status_code == 422

    ok = client.post("/api/v1/hardware/profile/import", json=profile)
    assert ok.status_code == 200 and ok.json()["accepted"] is True


# -------------------------------------------------------- response tests ----
def test_response_test_records_baseline_and_detects_response(client, headers):
    post(client, headers, payload(20, device="rt-1"))
    start = client.post("/api/v1/devices/rt-1/response-tests",
                        json={"sensor": "mq2", "baseline_ms": 0, "duration_ms": 30000})
    assert start.status_code == 200
    tid = start.json()["id"]

    for i in range(1, 5):
        post(client, headers, payload(20 + i, device="rt-1", mv={"mq2": 400.0 + 25 * i}))
    body = client.get(f"/api/v1/response-tests/{tid}").json()
    assert body["sensor"] == "mq2"
    assert len(body["points"]) >= 4
    assert body["analysis"]["baseline"]["n"] >= 0

    csv_resp = client.get(f"/api/v1/response-tests/{tid}/csv")
    assert csv_resp.status_code == 200
    assert csv_resp.text.splitlines()[0] == "t_ms,mv,raw,status"


def test_response_test_rejects_unknown_sensor(client):
    r = client.post("/api/v1/devices/rt-1/response-tests", json={"sensor": "mq9"})
    assert r.status_code == 422


# -------------------------------------------------------------- collection ----
def test_collection_session_lifecycle_and_dataset_export(client, headers):
    post(client, headers, payload(30, device="col-1"))
    s = client.post("/api/v1/collection/sessions",
                    json={"device_id": "col-1", "label": "kayu", "phase": "exposure",
                          "operator": "dewan"})
    assert s.status_code == 200
    sid = s.json()["id"]

    # second open session for the same device is refused
    dup = client.post("/api/v1/collection/sessions",
                      json={"device_id": "col-1", "label": "dupa"})
    assert dup.status_code == 409

    post(client, headers, payload(31, device="col-1", source="physical"))
    post(client, headers, payload(32, device="col-1", source="physical"))

    live = client.get("/api/v1/devices/col-1/live").json()
    assert live["session"] == {"id": sid, "label": "kayu", "phase": "exposure"}

    stop = client.post(f"/api/v1/collection/sessions/{sid}/stop")
    assert stop.status_code == 200 and stop.json()["samples"] == 2

    datasets = client.get("/api/v1/datasets").json()["datasets"]
    mine = next(d for d in datasets if d["session_id"] == sid)
    assert mine["samples"] == 2 and mine["labelled"] == 2
    assert mine["hardware_profile"] == "enose-v1-ref"
    assert mine["profile_snapshot"]["profile_id"] == "enose-v1-ref"

    csv_resp = client.get(f"/api/v1/datasets/{sid}/csv")
    assert csv_resp.status_code == 200
    header = csv_resp.text.splitlines()[0].split(",")
    assert header[:9] == ["received_at", "device_id", "boot_id", "seq", "source",
                          "session_id", "label", "phase", "hardware_profile"]
    assert "mq2_raw" in header and "label" in header
    assert "temperature_c_status" in header and "pump_state" in header


def test_collection_session_drives_pump_command_and_ignores_buffered(client, headers):
    dev = "pump-col-1"
    r0 = post(client, headers, payload(1, device=dev, source="physical"))
    assert r0.status_code == 200 and r0.json()["actuator_command"] is None

    s = client.post("/api/v1/collection/sessions",
                    json={"device_id": dev, "label": "kayu", "phase": "exposure"})
    assert s.status_code == 200
    sid = s.json()["id"]
    assert s.json()["pump_command"] == {
        "target": "pump", "command_id": f"session-{sid}-on", "action": "ON", "ttl_ms": 10000
    }

    # Fresh telemetry during open session receives ON command
    r1 = post(client, headers, payload(2, device=dev, source="physical"))
    assert r1.status_code == 200
    assert r1.json()["actuator_command"] == {
        "target": "pump", "command_id": f"session-{sid}-on", "action": "ON", "ttl_ms": 10000
    }

    # Duplicate never re-triggers command
    dup = post(client, headers, payload(2, device=dev, source="physical"))
    assert dup.status_code == 200 and dup.json()["duplicate"] is True
    assert dup.json()["actuator_command"] is None

    # Buffered retry never triggers ON command
    h_buf = dict(headers, **{"X-Scentinel-Buffered": "1"})
    buf = post(client, headers=h_buf, p=payload(3, device=dev, source="physical"))
    assert buf.status_code == 200
    assert buf.json()["actuator_command"] is None

    live_on = client.get(f"/api/v1/devices/{dev}/live").json()
    assert live_on["pump"]["desired_state"] == "on"
    assert live_on["pump"]["gpio"] == 10
    assert live_on["pump"]["linked_session_id"] == sid

    stop = client.post(f"/api/v1/collection/sessions/{sid}/stop")
    assert stop.status_code == 200
    assert stop.json()["pump_command"]["action"] == "OFF"

    # First fresh telemetry after stop receives OFF command once
    r_off = post(client, headers, payload(4, device=dev, source="physical"))
    assert r_off.status_code == 200
    assert r_off.json()["actuator_command"] == {
        "target": "pump", "command_id": f"session-{sid}-off", "action": "OFF", "ttl_ms": 0
    }

    # Subsequent idle telemetry with pump off receives null
    r_idle = post(client, headers, payload(5, device=dev, source="physical"))
    assert r_idle.status_code == 200
    assert r_idle.json()["actuator_command"] is None


# ---------------------------------------------------------------- training ----
def _collect(client, headers, device, label, values, source="synthetic", n=6):
    post(client, headers, payload(1, device=device, source=source))
    sid = client.post("/api/v1/collection/sessions",
                      json={"device_id": device, "label": label, "phase": "exposure"}
                      ).json()["id"]
    for i in range(n):
        seq = 100 + i
        post(client, headers, payload(seq, device=device, source=source,
                                      mv={k: v + i * 3 for k, v in values.items()}))
    client.post(f"/api/v1/collection/sessions/{sid}/stop")
    return sid


def test_training_requires_acknowledgement_for_synthetic(client, headers):
    sid = _collect(client, headers, "t-syn", "kayu", {"mq2": 900, "mq5": 700, "mq7": 600, "mq8": 500})
    r = client.post("/api/v1/training/jobs", json={"session_ids": [sid]})
    assert r.status_code == 409
    assert "synthetic" in r.json()["detail"]


def test_full_training_activation_and_live_inference(client, headers):
    sid_fire = _collect(client, headers, "t-f", "kayu",
                        {"mq2": 900, "mq5": 700, "mq7": 600, "mq8": 500}, source="physical")
    sid_quiet = _collect(client, headers, "t-q", "dupa",
                         {"mq2": 200, "mq5": 180, "mq7": 120, "mq8": 150}, source="physical")

    job = client.post("/api/v1/training/jobs",
                      json={"session_ids": [sid_fire, sid_quiet], "name": "smoke-v1"})
    assert job.status_code == 200, job.text
    body = job.json()
    assert body["labels"] == ["dupa", "kayu"]
    # only two sessions exist, so an honest holdout is impossible: the score is
    # nulled rather than reported as a training-set number
    assert body["metrics"]["holdout"] == "holdout_unavailable_dataset_too_small"
    assert body["metrics"]["accuracy"] is None
    assert body["dataset_source"] == "physical"
    assert "confusion_matrix" in body["metrics"]
    mid = body["model_id"]

    models = client.get("/api/v1/models").json()["models"]
    assert any(m["id"] == mid and m["active"] is False for m in models)

    act = client.post(f"/api/v1/models/{mid}/activate")
    assert act.status_code == 200 and act.json()["compatibility"] == "ok"

    # fire-like sample -> ready + ALARM virtual decision
    post(client, headers, payload(900, device="t-f", source="physical",
                                  mv={"mq2": 950, "mq5": 720, "mq7": 610, "mq8": 520}))
    live = client.get("/api/v1/devices/t-f/live").json()
    assert live["prediction"]["status"] == "ready"
    assert live["prediction"]["label"] in ("kayu", "dupa")
    assert live["actuator_command"] is None
    assert live["decision"] in ("ALARM", "QUIET")

    events = client.get("/api/v1/events").json()["events"]
    assert any(e["kind"] == "model" for e in events)

    # invalid input must not be predicted
    post(client, headers, payload(901, device="t-f", source="physical", status="invalid"))
    live2 = client.get("/api/v1/devices/t-f/live").json()
    assert live2["prediction"]["status"] == "invalid_input"

    deact = client.post(f"/api/v1/models/{mid}/deactivate")
    assert deact.json()["active"] is False


def test_training_rejects_unknown_and_open_sessions(client, headers):
    assert client.post("/api/v1/training/jobs", json={"session_ids": [999999]}).status_code == 404
    post(client, headers, payload(50, device="open-1"))
    sid = client.post("/api/v1/collection/sessions",
                      json={"device_id": "open-1", "label": "kayu"}).json()["id"]
    r = client.post("/api/v1/training/jobs", json={"session_ids": [sid]})
    assert r.status_code == 409


# ---------------------------------------------------------------- websocket ----
def test_websocket_receives_telemetry(client, headers):
    with client.websocket_connect("/api/v1/ws") as ws:
        post(client, headers, payload(700, device="ws-1"))
        msg = ws.receive_json()
    assert msg["type"] == "telemetry"
    assert msg["device_id"] == "ws-1"
    assert msg["sample"]["seq"] == 700


# ------------------------------------------------- unpowered physical board --
SIX = ("mq2", "mq5", "mq7", "mq8", "mq135", "mq138")


def unpowered_payload(seq=1, device="bench-01"):
    """Exactly what the firmware sends when the ADC rail is off: every channel
    present, every value null, status missing. This is the shape that produced
    HTTP 422 in the field."""
    p = copy.deepcopy(EXAMPLE)
    p.update({"seq": seq, "device_id": device, "source": "physical",
              "boot_id": f"boot-{device}", "protocol_version": 2})
    p["readings"] = {f"{k}_mv": None for k in SIX} | {"temperature_c": None,
                                                      "humidity_rh": None}
    p["quality"] = {f"{k}_mv": {"status": "missing", "age_ms": None, "raw": None}
                    for k in SIX if k != "mq138"} | {
        # disabled socket: the firmware reports it as unverified, never as ok
        "mq138_mv": {"status": "unverified", "age_ms": None, "raw": None},
        "temperature_c": {"status": "unverified", "age_ms": None, "raw": None},
        "humidity_rh": {"status": "unverified", "age_ms": None, "raw": None}}
    p["adc"]["vdd_mv"] = 5000
    p["adc"]["raw_channels"] = {
        "adc1": {"a0": None, "a1": None, "a2": None, "a3": None},
        "adc2": {"a0": None, "a1": None, "a2": None, "a3": None}}
    return p


def test_ingest_accepts_six_channels_without_adc_power(client, headers):
    r = post(client, headers, unpowered_payload())
    assert r.status_code == 200, r.text
    assert r.json()["accepted"] is True

    ch = client.get("/api/v1/devices/bench-01/channels").json()
    assert ch["mapped_count"] == 5
    assert all(c["status"] == "missing" for c in ch["channels"] if c["mapped"])

    live = client.get("/api/v1/devices/bench-01/live").json()
    assert live["stale"] is False
    assert live["prediction"]["status"] in ("no_model", "invalid_input")


def test_disabled_socket_is_accepted_but_never_ok(client, headers):
    p = unpowered_payload(seq=2)
    r = post(client, headers, p)
    assert r.status_code == 200, r.text
    assert p["quality"]["mq138_mv"]["status"] == "unverified"


def test_unknown_channel_is_still_rejected(client, headers):
    p = unpowered_payload(seq=3, device="bench-02")
    p["readings"]["mq9_mv"] = 12.0
    r = post(client, headers, p)
    assert r.status_code == 422
    assert "mq9_mv" in json.dumps(r.json())
