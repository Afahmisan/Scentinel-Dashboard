"""Scentinel API: telemetry, diagnostics, collection, SVM, models, virtual alarm.

No actuator route exists. Two configurations, no code change:
  LOCAL  sqlite + local model files, dev auth allowed
  HYBRID DATABASE_URL=postgresql://..., SCENTINEL_STORAGE=supabase, Supabase JWT
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from datetime import timedelta

from fastapi import (Depends, FastAPI, Header, HTTPException, Path, Query, Request,
                     WebSocket, WebSocketDisconnect)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .alarm import (PolicyError, acknowledge, evaluate, events_for, load_policy,
                    mark_unavailable, save_policy, state_view)
from .auth import User, auth_mode, current_user, verify_jwt
from .channels import build_channels
from .config import (AUTH_RATE_LIMIT_PER_MINUTE, CORS_ORIGINS, DEVICE_KEY,
                     DEVICE_RATE_LIMIT_PER_MINUTE, MAX_BODY_BYTES,
                     RATE_LIMIT_PER_MINUTE, STALE_AFTER_S, validate_runtime)
from .db import (CollectionSession, Device, Event, Model, ResponseTest, Sample,
                 SessionLocal, as_utc, init_db, latest_sample, utcnow)
from . import comparison
from .ml import (FEATURES, TrainingError, compatibility, decide, feature_vector,
                 load_pipeline, train_svm)
from .profile_io import export_bytes, import_profile, inspect
from .retention import aggregate_and_prune, safety_report
from .stats import analyse_response, csv_bytes, series
from .validation import ValidationFailure, load_profile, validate_telemetry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("scentinel")

app = FastAPI(title="Scentinel API", version="0.5.0")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"],
                   allow_headers=["*"])

# Fail closed before touching the database: an unsafe hybrid combination must
# never reach a working state, and must not even depend on the database being
# reachable first.
_problems = validate_runtime(dict(os.environ))
if _problems:
    for _problem in _problems:
        log.error("configuration: %s", _problem)
    raise RuntimeError("unsafe configuration; refusing to start: " + "; ".join(_problems))

init_db()

PHASES = {"baseline", "exposure", "recovery"}
RESPONSE_TEST_SENSORS = {"mq2", "mq5", "mq7", "mq8", "mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv"}
PUMP_TTL_MS = 10000
_rate: dict[str, list[float]] = {}
_pump_pending_off: dict[str, str] = {}


def _pump_command_for(
    device_id: str,
    open_session: CollectionSession | None,
    reported_pump: dict | None,
    *,
    consume_pending: bool = False,
) -> dict | None:
    if open_session is not None:
        return {
            "target": "pump",
            "command_id": f"session-{open_session.id}-on",
            "action": "ON",
            "ttl_ms": PUMP_TTL_MS,
        }
    if device_id in _pump_pending_off or (reported_pump and reported_pump.get("state") == "on"):
        cmd_id = (
            _pump_pending_off.pop(device_id, "idle-off")
            if consume_pending
            else _pump_pending_off.get(device_id, "idle-off")
        )
        return {
            "target": "pump",
            "command_id": cmd_id,
            "action": "OFF",
            "ttl_ms": 0,
        }
    return None


def _pump_view(
    profile: dict,
    open_session: CollectionSession | None,
    reported_pump: dict | None,
) -> dict:
    pump_cfg = (profile.get("actuators") or {}).get("pump") or {}
    return {
        "configured": bool(pump_cfg.get("enabled")) and pump_cfg.get("gpio") is not None,
        "gpio": pump_cfg.get("gpio"),
        "active_level": pump_cfg.get("active_level"),
        "desired_state": "on" if open_session is not None else "off",
        "reported_state": reported_pump.get("state") if reported_pump else None,
        "ready": reported_pump.get("ready") if reported_pump else None,
        "reason": reported_pump.get("reason") if reported_pump else None,
        "last_command_id": reported_pump.get("last_command_id") if reported_pump else None,
        "linked_session_id": open_session.id if open_session is not None else None,
    }


def _rate_ok(key: str, limit: int) -> bool:
    now = time.time()
    if len(_rate) > 4096:  # bound the counter map
        for k in [k for k, v in _rate.items() if not v or now - v[-1] > 60]:
            _rate.pop(k, None)
    bucket = [t for t in _rate.get(key, []) if now - t < 60]
    if len(bucket) >= limit:
        _rate[key] = bucket
        return False
    bucket.append(now)
    _rate[key] = bucket
    return True


@app.middleware("http")
async def guards(request: Request, call_next):
    if request.method == "POST" and request.url.path.endswith("/telemetry"):
        length = request.headers.get("content-length")
        if length and int(length) > MAX_BODY_BYTES:
            return Response('{"detail":"payload too large"}', status_code=413,
                            media_type="application/json")
    client = request.client.host if request.client else "unknown"
    segments = [s for s in request.url.path.split("/") if s]
    if request.url.path.endswith("/telemetry") and len(segments) >= 4:
        key, limit = f"{client}:dev:{segments[3]}", DEVICE_RATE_LIMIT_PER_MINUTE
    else:
        key = f"{client}:{(segments[2] if len(segments) > 2 else 'root')}"
        limit = (AUTH_RATE_LIMIT_PER_MINUTE if request.headers.get("authorization")
                 else RATE_LIMIT_PER_MINUTE)
    if not _rate_ok(key, limit):
        return Response('{"detail":"rate limit exceeded"}', status_code=429,
                        media_type="application/json")

    if auth_mode() == "jwt" and request.method != "OPTIONS":
        path = request.url.path
        device_ingest = path.endswith("/telemetry") and request.method == "POST"
        open_path = path in ("/api/v1/health", "/api/v1/ws")
        if not (device_ingest or open_path):
            header = request.headers.get("authorization") or ""
            if not header.lower().startswith("bearer "):
                return Response('{"detail":"authentication required"}', status_code=401,
                                media_type="application/json")
            try:
                verify_jwt(header.split(" ", 1)[1].strip())
            except HTTPException as exc:
                return Response(json.dumps({"detail": exc.detail}), status_code=exc.status_code,
                                media_type="application/json")
    return await call_next(request)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def require_device_key(x_device_key: str | None = Header(default=None)) -> None:
    presented = (x_device_key or "").encode()
    if not hmac.compare_digest(presented, DEVICE_KEY.encode()):
        raise HTTPException(status_code=401, detail="invalid device key")


async def require_user(authorization: str | None = Header(default=None)) -> User:
    mode = auth_mode()
    if mode == "jwt" or (authorization and authorization.lower().startswith("bearer ")):
        return await current_user(authorization)
    if mode == "dev":
        return User(subject="dev-user", email="dev@local", mode="dev")
    raise HTTPException(status_code=401, detail="authentication required")


def _event(db: Session, device_id: str, kind: str, detail: dict) -> None:
    db.add(Event(device_id=device_id, at=utcnow(), kind=kind, detail=json.dumps(detail)))


def _active_model(db: Session) -> Model | None:
    return db.execute(select(Model).where(Model.active.is_(True))).scalars().first()


def _infer(db: Session, payload: dict) -> dict:
    model = _active_model(db)
    if model is None:
        return {"status": "no_model", "label": None, "model_id": None, "decision": None,
                "reason": "no_active_model"}
    ok, reason = compatibility(load_profile(), json.loads(model.profile_json),
                               json.loads(model.feature_order_json))
    if not ok:
        return {"status": "error", "label": None, "model_id": model.id, "decision": None,
                "reason": reason}
    values, why = feature_vector(payload)
    if values is None:
        return {"status": why, "label": None, "model_id": model.id, "decision": None,
                "reason": why}
    try:
        pipeline, _order, _labels = load_pipeline(model.pipeline_path, model.artifact_sha256)
    except Exception as exc:  # noqa: BLE001 - integrity failure must not kill ingest
        log.error("model load failed: %s", exc)
        return {"status": "error", "label": None, "model_id": model.id, "decision": None,
                "reason": "artifact_unavailable"}
    label = str(pipeline.predict([values])[0])
    return {"status": "ready", "label": label, "model_id": model.id,
            "decision": decide(label), "reason": "ok"}


def restore_active_model() -> dict | None:
    with SessionLocal() as db:
        model = _active_model(db)
        if model is None:
            log.info("startup: no active model")
            return None
        try:
            load_pipeline(model.pipeline_path, model.artifact_sha256)
            log.info("startup: active model %s restored", model.id)
            return {"id": model.id, "name": model.name, "storage": model.storage_backend}
        except Exception as exc:  # noqa: BLE001
            log.error("startup: active model %s unavailable: %s", model.id, exc)
            model.active = False
            _event(db, "system", "model", {"kind": "restore_failed", "model_id": model.id})
            db.commit()
            return None


_last_seq: dict[tuple[str, str], int] = {}


async def _staleness_watcher() -> None:
    """Transition alarms to UNKNOWN when telemetry stops, with no new samples."""
    while True:
        await asyncio.sleep(5)
        try:
            with SessionLocal() as db:
                for device in db.execute(select(Device)).scalars().all():
                    sample = latest_sample(db, device.device_id)
                    if sample is None:
                        continue
                    age = (utcnow() - as_utc(sample.received_at)).total_seconds()
                    if age > STALE_AFTER_S:
                        mark_unavailable(db, device.device_id, f"no_telemetry_{int(age)}s")
                db.commit()
        except Exception as exc:  # noqa: BLE001 - the watcher must not die
            log.warning("staleness watcher: %s", exc)


@app.on_event("startup")
async def _startup() -> None:
    problems = validate_runtime(dict(os.environ))
    if problems:
        for problem in problems:
            log.error("configuration: %s", problem)
        raise RuntimeError("unsafe configuration; refusing to start: " + "; ".join(problems))
    restore_active_model()
    asyncio.create_task(_staleness_watcher())


class Hub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def broadcast(self, message: dict) -> None:
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


hub = Hub()


@app.websocket("/api/v1/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    if auth_mode() == "jwt":
        # No token in the URL: query strings land in access logs. Browsers
        # cannot set WS headers, so the first frame may carry it.
        token = ""
        header = ws.headers.get("authorization") or ""
        if header.lower().startswith("bearer "):
            token = header.split(" ", 1)[1].strip()
        if not token:
            try:
                first = await asyncio.wait_for(ws.receive_json(), timeout=5)
                token = str(first.get("token", "")) if isinstance(first, dict) else ""
            except Exception:  # noqa: BLE001
                token = ""
        if not token:
            await ws.close(code=1008)
            return
        try:
            verify_jwt(token)
        except HTTPException:
            await ws.close(code=1008)
            return
    hub.clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        hub.clients.discard(ws)
    except Exception:  # noqa: BLE001
        hub.clients.discard(ws)


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok", "stale_after_s": STALE_AFTER_S, "version": app.version,
            "auth_mode": auth_mode()}


@app.get("/api/v1/config")
def runtime_config() -> dict:
    profile = load_profile()
    return {"profile_id": profile.get("profile_id"),
            "profile_verified": profile.get("verified"),
            "features": FEATURES,
            "sockets": profile.get("sockets"),
            "sensor_map": {k: {"adc_address": v.get("adc_address"),
                               "adc_channel": v.get("adc_channel"),
                               "socket": v.get("socket"),
                               "socket_source": v.get("socket_source"),
                               "reserved": v.get("reserved", False),
                               "source": v.get("source")}
                           for k, v in (profile.get("sensors") or {}).items()},
            "actuation_enabled": False,
            "pump_control": "collection_session",
            "dht11": profile.get("dht11"),
            "actuators": profile.get("actuators"),
            "stale_after_s": STALE_AFTER_S,
            "auth_mode": auth_mode()}


MAX_BATCH_SAMPLES = 8


def _check_sample(device_id: str, payload: dict) -> None:
    if payload.get("device_id") != device_id:
        raise HTTPException(status_code=400, detail="path and body device_id differ")
    if payload.get("source") not in ("physical", "synthetic"):
        raise HTTPException(status_code=422, detail="source must be physical or synthetic")
    try:
        validate_telemetry(payload)
    except ValidationFailure as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors})


@app.post("/api/v1/devices/{device_id}/telemetry")
async def ingest(payload: dict, device_id: str = Path(..., min_length=1, max_length=64),
                 db: Session = Depends(get_db),
                 _: None = Depends(require_device_key),
                 x_scentinel_buffered: str | None = Header(default=None)) -> dict:
    buffered = (x_scentinel_buffered or "") in ("1", "true", "True")
    if "samples" not in payload:
        _check_sample(device_id, payload)
        return await _ingest_sample(db, device_id, payload, buffered, issue_command=True)

    # Firmware >= 92e303b batches up to 3 queued samples on a slow link:
    # {"samples": [<telemetry>, ...]}, oldest first. Each element takes the
    # single-sample path. Only the newest element may issue (and consume) a
    # pump command, because the response carries exactly one. The reply stays
    # flat: the firmware matches "duplicate":true / "accepted":true as
    # substrings, so no per-element flags may appear in the body.
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples or len(samples) > MAX_BATCH_SAMPLES:
        raise HTTPException(status_code=422,
                            detail=f"samples must be a list of 1..{MAX_BATCH_SAMPLES}")
    valid, rejected = [], []
    for i, item in enumerate(samples):
        try:
            if not isinstance(item, dict):
                raise HTTPException(status_code=422, detail="sample is not an object")
            _check_sample(device_id, item)
            valid.append(item)
        except HTTPException as exc:
            rejected.append({"index": i, "status": exc.status_code})
    if not valid:
        raise HTTPException(status_code=422, detail={"rejected": rejected})
    results = [await _ingest_sample(db, device_id, item, buffered,
                                    issue_command=(i == len(valid) - 1))
               for i, item in enumerate(valid)]
    newest = results[-1]
    return {"protocol_version": newest["protocol_version"], "accepted": True,
            "duplicate": all(r["duplicate"] for r in results),
            "mode": newest["mode"], "prediction": newest["prediction"],
            "actuator_command": newest["actuator_command"],
            "batch": {"received": len(samples), "stored": sum(not r["duplicate"] for r in results),
                      "rejected": rejected}}


async def _ingest_sample(db: Session, device_id: str, payload: dict, buffered: bool,
                         *, issue_command: bool) -> dict:
    if db.execute(select(Sample).where(Sample.device_id == device_id,
                                       Sample.boot_id == payload["boot_id"],
                                       Sample.seq == payload["seq"])
                  ).scalar_one_or_none() is not None:
        return {"protocol_version": payload["protocol_version"], "accepted": True,
                "duplicate": True, "mode": "idle", "prediction": None,
                "actuator_command": None}

    now = utcnow()
    # A sequence that goes backwards is a retransmit or a skewed queue: keep it
    # for the record, never treat it as the newest measurement.
    key = (device_id, payload["boot_id"])
    seq = int(payload["seq"])
    if seq <= _last_seq.get(key, -1):
        buffered = True
    else:
        _last_seq[key] = seq
    device = db.get(Device, device_id)
    if device is None:
        device = Device(device_id=device_id, first_seen=now, last_seen=now,
                        last_source=payload["source"],
                        hardware_profile=payload["hardware_profile"])
        db.add(device)
    else:
        device.last_seen = now
        device.last_source = payload["source"]
        device.hardware_profile = payload["hardware_profile"]

    session = db.execute(select(CollectionSession).where(
        CollectionSession.device_id == device_id,
        CollectionSession.status == "open")).scalars().first()
    active_test = db.execute(select(ResponseTest).where(
        ResponseTest.device_id == device_id,
        ResponseTest.status == "recording")).scalars().first()
    kind = "collection" if session else ("response_test" if active_test else "monitoring")

    reported_pump = (payload.get("actuators") or {}).get("pump")
    if buffered:
        prediction = {"status": "stale_buffer", "label": None, "model_id": None,
                      "decision": None, "reason": "buffered_sample"}
        alarm_result = {"state": None, "changed": False,
                        "reason": "buffered_sample_ignored", "actuation": False}
        actuator_command = None
    else:
        prediction = _infer(db, payload)
        alarm_result = evaluate(db, device_id, prediction, load_policy(), now, fresh=True)
        actuator_command = (_pump_command_for(device_id, session, reported_pump,
                                              consume_pending=True)
                            if issue_command else None)

    db.add(Sample(device_id=device_id, boot_id=payload["boot_id"], seq=payload["seq"],
                  uptime_ms=payload["uptime_ms"], received_at=now,
                  source=payload["source"], protocol_version=payload["protocol_version"],
                  hardware_profile=payload["hardware_profile"], payload=json.dumps(payload),
                  kind=kind, buffered=buffered,
                  session_id=session.id if session else None,
                  label=session.label if session else None,
                  phase=session.phase if session else None,
                  pred_status=prediction["status"], pred_label=prediction["label"],
                  pred_model_id=prediction["model_id"]))
    if prediction["status"] == "ready" and prediction["decision"] == "ALARM":
        _event(db, device_id, "detection",
               {"label": prediction["label"], "model_id": prediction["model_id"],
                "decision": "ALARM", "actuated": False})
    db.commit()

    pump_state = _pump_view(load_profile(), session, reported_pump)
    # Display-only six-model comparison. A buffered (late) sample is stored but
    # must not advance the live window, same rule as detection.
    compare = None if buffered else comparison.observe(device_id, payload)
    await hub.broadcast({"type": "telemetry", "device_id": device_id, "sample": payload,
                         "prediction": prediction, "alarm": alarm_result,
                         "pump": pump_state, "comparison": compare})
    return {"protocol_version": payload["protocol_version"], "accepted": True,
            "duplicate": False, "mode": "collect" if session else "idle",
            "prediction": prediction, "alarm": alarm_result,
            "actuator_command": actuator_command}


@app.get("/api/v1/devices")
def list_devices(db: Session = Depends(get_db)) -> dict:
    devices = db.execute(select(Device).order_by(Device.last_seen.desc())).scalars().all()
    counts = dict(db.execute(select(Sample.device_id, func.count(Sample.id))
                             .group_by(Sample.device_id)).all())
    return {"devices": [{"device_id": d.device_id,
                         "last_seen": as_utc(d.last_seen).isoformat(),
                         "last_source": d.last_source,
                         "hardware_profile": d.hardware_profile,
                         "samples": counts.get(d.device_id, 0)} for d in devices]}


@app.get("/api/v1/devices/{device_id}/status")
def device_status(device_id: str, db: Session = Depends(get_db)) -> dict:
    device = db.get(Device, device_id)
    if device is None:
        raise HTTPException(status_code=404, detail="unknown device")
    sample = latest_sample(db, device_id)
    age = (utcnow() - as_utc(sample.received_at)).total_seconds() if sample else None
    model = _active_model(db)
    return {"device_id": device_id, "hardware_profile": device.hardware_profile,
            "last_source": device.last_source,
            "last_seen": as_utc(device.last_seen).isoformat(),
            "sample_age_s": age, "stale": age is None or age > STALE_AFTER_S,
            "state": "no_data" if age is None else ("stale" if age > STALE_AFTER_S else "live"),
            "active_model": None if model is None else {"id": model.id, "name": model.name},
            "prediction": {"status": "no_model" if model is None else "not_running",
                           "label": None, "model_id": None if model is None else model.id}}


@app.get("/api/v1/devices/{device_id}/channels")
def device_channels(device_id: str, db: Session = Depends(get_db)) -> dict:
    data = build_channels(load_profile(), latest_sample(db, device_id))
    data["device_id"] = device_id
    return data


@app.get("/api/v1/devices/{device_id}/live")
def live_view(device_id: str, db: Session = Depends(get_db)) -> dict:
    sample = latest_sample(db, device_id)
    if sample is None:
        raise HTTPException(status_code=404, detail="no telemetry from this device")
    payload = sample.as_dict()
    age = (utcnow() - as_utc(sample.received_at)).total_seconds()
    model = _active_model(db)
    open_session = db.execute(select(CollectionSession).where(
        CollectionSession.device_id == device_id,
        CollectionSession.status == "open")).scalars().first()
    reported_pump = (payload.get("actuators") or {}).get("pump")
    return {"device_id": device_id, "sample_age_s": age, "stale": age > STALE_AFTER_S,
            "source": sample.source, "buffered": sample.buffered,
            "readings": payload.get("readings"), "quality": payload.get("quality"),
            "adc": payload.get("adc"),
            "session": None if sample.session_id is None else {
                "id": sample.session_id, "label": sample.label, "phase": sample.phase},
            "active_model": None if model is None else {
                "id": model.id, "name": model.name, "labels": json.loads(model.labels_json)},
            "prediction": {"status": sample.pred_status or "not_running",
                           "label": sample.pred_label, "model_id": sample.pred_model_id},
            "decision": None if sample.pred_label is None else decide(sample.pred_label),
            "alarm": state_view(db, device_id),
            "pump": _pump_view(load_profile(), open_session, reported_pump),
            "actuator_command": _pump_command_for(device_id, open_session, reported_pump,
                                                  consume_pending=False),
            "comparison": comparison.last(device_id)}


# ------------------------------------------------------------------ profile --
@app.get("/api/v1/hardware/profile")
def hardware_profile() -> dict:
    return load_profile()


@app.get("/api/v1/hardware/profile/inspect")
def hardware_profile_inspect() -> dict:
    return inspect(load_profile())


@app.get("/api/v1/hardware/profile/export")
def hardware_profile_export() -> Response:
    return Response(export_bytes(), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="hardware.profile.json"'})


@app.post("/api/v1/hardware/profile/import")
def hardware_profile_import(payload: dict, _: User = Depends(require_user)) -> dict:
    try:
        return {"accepted": True, "inspect": import_profile(payload)}
    except ValidationFailure as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors})


# ----------------------------------------------------------- response tests --
@app.post("/api/v1/devices/{device_id}/response-tests")
def start_response_test(device_id: str, body: dict, db: Session = Depends(get_db),
                        _: User = Depends(require_user)) -> dict:
    sensor = body.get("sensor")
    if sensor not in RESPONSE_TEST_SENSORS:
        raise HTTPException(status_code=422, detail=f"unknown sensor {sensor!r}")
    if db.get(Device, device_id) is None:
        raise HTTPException(status_code=404, detail="no telemetry from this device yet")
    test = ResponseTest(device_id=device_id, sensor=sensor, started_at=utcnow(),
                        baseline_ms=int(body.get("baseline_ms", 5000)),
                        duration_ms=int(body.get("duration_ms", 30000)),
                        status="recording", profile_snapshot=json.dumps(load_profile()))
    db.add(test)
    db.commit()
    db.refresh(test)
    return {"id": test.id, "device_id": device_id, "sensor": sensor, "status": test.status,
            "baseline_ms": test.baseline_ms, "duration_ms": test.duration_ms}


@app.get("/api/v1/response-tests/{test_id}")
def get_response_test(test_id: int, db: Session = Depends(get_db)) -> dict:
    test = db.get(ResponseTest, test_id)
    if test is None:
        raise HTTPException(status_code=404, detail="unknown response test")
    started = as_utc(test.started_at)
    end = min(utcnow(), started + timedelta(milliseconds=test.duration_ms))
    rows = db.execute(select(Sample).where(Sample.device_id == test.device_id,
                                           Sample.received_at >= started,
                                           Sample.received_at <= end)
                      .order_by(Sample.received_at)).scalars().all()
    sensor = test.sensor.replace("_mv", "")
    points = series(rows, sensor)
    try:
        analysis = analyse_response(points, test.baseline_ms)
    except Exception as exc:  # noqa: BLE001
        analysis = {"detail": f"analysis_failed: {exc}"}
    if utcnow() >= started + timedelta(milliseconds=test.duration_ms) and test.status != "complete":
        test.status = "complete"
        test.ended_at = end
        test.baseline_json = json.dumps(analysis.get("baseline"))
        test.stats_json = json.dumps(analysis)
        db.commit()
    return {"id": test.id, "device_id": test.device_id, "sensor": sensor,
            "status": test.status, "baseline_ms": test.baseline_ms,
            "duration_ms": test.duration_ms,
            "elapsed_ms": int((utcnow() - started).total_seconds() * 1000),
            "points": points, "analysis": analysis,
            "profile_id": json.loads(test.profile_snapshot).get("profile_id")}


@app.get("/api/v1/response-tests/{test_id}/csv")
def response_test_csv(test_id: int, db: Session = Depends(get_db)) -> Response:
    test = db.get(ResponseTest, test_id)
    if test is None:
        raise HTTPException(status_code=404, detail="unknown response test")
    rows = db.execute(select(Sample).where(Sample.device_id == test.device_id,
                                           Sample.received_at >= as_utc(test.started_at))
                      .order_by(Sample.received_at)).scalars().all()
    points = series(rows, test.sensor.replace("_mv", ""))
    data = csv_bytes(["t_ms", "mv", "raw", "status"],
                     [[p["t_ms"], p["mv"], p["raw"], p["status"]] for p in points])
    return Response(data, media_type="text/csv",
                    headers={"Content-Disposition":
                             f'attachment; filename="response_test_{test_id}.csv"'})


# -------------------------------------------------------------- collection ---
@app.post("/api/v1/collection/sessions")
def start_session(body: dict, db: Session = Depends(get_db),
                  _: User = Depends(require_user)) -> dict:
    device_id, label = body.get("device_id"), body.get("label")
    phase = body.get("phase", "exposure")
    if not device_id or not label:
        raise HTTPException(status_code=422, detail="device_id and label are required")
    if phase not in PHASES:
        raise HTTPException(status_code=422, detail=f"phase must be one of {sorted(PHASES)}")
    if db.get(Device, device_id) is None:
        raise HTTPException(status_code=404, detail="device has not sent telemetry yet")
    if db.execute(select(CollectionSession).where(
            CollectionSession.device_id == device_id,
            CollectionSession.status == "open")).scalars().first():
        raise HTTPException(status_code=409, detail="a session is already open for this device")
    profile = load_profile()
    s = CollectionSession(device_id=device_id, label=label, phase=phase,
                          scenario=body.get("scenario", ""),
                          operator=body.get("operator", ""), notes=body.get("notes", ""),
                          status="open", started_at=utcnow(),
                          hardware_profile=profile.get("profile_id"),
                          profile_snapshot=json.dumps(profile))
    db.add(s)
    db.flush()
    _pump_pending_off.pop(device_id, None)
    pump_cmd = {"target": "pump", "command_id": f"session-{s.id}-on",
                "action": "ON", "ttl_ms": PUMP_TTL_MS}
    _event(db, device_id, "actuator", {"target": "pump", "action": "ON",
                                       "session_id": s.id, "trigger": "collection_start"})
    db.commit()
    db.refresh(s)
    return {"id": s.id, "label": s.label, "phase": s.phase, "status": s.status,
            "device_id": s.device_id, "started_at": as_utc(s.started_at).isoformat(),
            "pump_command": pump_cmd}


@app.post("/api/v1/collection/sessions/{session_id}/stop")
def stop_session(session_id: int, db: Session = Depends(get_db),
                 _: User = Depends(require_user)) -> dict:
    s = db.get(CollectionSession, session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="unknown session")
    if s.status == "closed":
        return {"id": s.id, "status": "closed", "samples": 0}
    s.status = "closed"
    s.stopped_at = utcnow()
    n = db.execute(select(func.count(Sample.id)).where(Sample.session_id == s.id)).scalar_one()
    cmd_id = f"session-{s.id}-off"
    _pump_pending_off[s.device_id] = cmd_id
    pump_cmd = {"target": "pump", "command_id": cmd_id, "action": "OFF", "ttl_ms": 0}
    _event(db, s.device_id, "actuator", {"target": "pump", "action": "OFF",
                                         "session_id": s.id, "trigger": "collection_stop"})
    db.commit()
    return {"id": s.id, "status": "closed", "samples": int(n), "pump_command": pump_cmd}


@app.post("/api/v1/collection/sessions/{session_id}/exclude")
def exclude_session(session_id: int, body: dict, db: Session = Depends(get_db),
                    _: User = Depends(require_user)) -> dict:
    s = db.get(CollectionSession, session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="unknown session")
    reason = (body.get("reason") or "").strip()
    if not reason:
        raise HTTPException(status_code=422, detail="reason is required")
    s.excluded_reason = reason
    _event(db, s.device_id, "mode", {"kind": "session_excluded", "session_id": s.id,
                                     "reason": reason})
    db.commit()
    return {"id": s.id, "excluded_reason": reason}


@app.get("/api/v1/collection/sessions")
def list_sessions(db: Session = Depends(get_db)) -> dict:
    rows = db.execute(select(CollectionSession).order_by(CollectionSession.id.desc())).scalars().all()
    counts = dict(db.execute(select(Sample.session_id, func.count(Sample.id))
                             .where(Sample.session_id.is_not(None))
                             .group_by(Sample.session_id)).all())
    return {"sessions": [{"id": s.id, "device_id": s.device_id, "label": s.label,
                          "phase": s.phase, "scenario": s.scenario, "operator": s.operator,
                          "status": s.status, "started_at": as_utc(s.started_at).isoformat(),
                          "stopped_at": as_utc(s.stopped_at).isoformat() if s.stopped_at else None,
                          "hardware_profile": s.hardware_profile,
                          "excluded_reason": s.excluded_reason,
                          "samples": counts.get(s.id, 0)} for s in rows]}


# ----------------------------------------------------------------- datasets ---
def _session_samples(db: Session, session_id: int, labels_only: bool = False):
    rows = db.execute(select(Sample).where(Sample.session_id == session_id)
                      .order_by(Sample.received_at)).scalars().all()
    return [r for r in rows if r.label] if labels_only else rows


def _session_hash(db: Session, session_id: int) -> str:
    h = hashlib.sha256()
    for s in _session_samples(db, session_id):
        h.update(f"{s.device_id}|{s.boot_id}|{s.seq}|{s.label}|{s.received_at.isoformat()}|{s.payload}".encode())
    return h.hexdigest()[:16]


@app.get("/api/v1/datasets")
def list_datasets(db: Session = Depends(get_db)) -> dict:
    out = []
    for s in db.execute(select(CollectionSession).order_by(CollectionSession.id)).scalars().all():
        rows = _session_samples(db, s.id)
        out.append({"session_id": s.id, "label": s.label, "phase": s.phase,
                    "status": s.status, "samples": len(rows),
                    "labelled": sum(1 for r in rows if r.label),
                    "sources": sorted({r.source for r in rows}),
                    "hardware_profile": s.hardware_profile,
                    "immutable_hash": _session_hash(db, s.id),
                    "excluded_reason": s.excluded_reason,
                    "profile_snapshot": json.loads(s.profile_snapshot)})
    return {"datasets": out}


DATASET_COLUMNS = ["received_at", "device_id", "boot_id", "seq", "source", "session_id",
                   "label", "phase", "hardware_profile",
                   "mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv",
                   "mq2_raw", "mq5_raw", "mq7_raw", "mq8_raw",
                   "mq2_status", "mq5_status", "mq7_status", "mq8_status",
                   "temperature_c", "humidity_rh",
                   "temperature_c_status", "humidity_rh_status", "pump_state"]


@app.get("/api/v1/datasets/{session_id}/csv")
def dataset_csv(session_id: int, db: Session = Depends(get_db)) -> Response:
    s = db.get(CollectionSession, session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="unknown session")
    rows = []
    for sample in _session_samples(db, session_id):
        p = sample.as_dict()
        r, q = p.get("readings") or {}, p.get("quality") or {}
        pump = (p.get("actuators") or {}).get("pump") or {}
        rows.append([as_utc(sample.received_at).isoformat(), sample.device_id,
                     sample.boot_id, sample.seq, sample.source, sample.session_id,
                     sample.label, sample.phase, sample.hardware_profile,
                     *[r.get(f"{k}_mv") for k in ("mq2", "mq5", "mq7", "mq8")],
                     *[(q.get(f"{k}_mv") or {}).get("raw") for k in ("mq2", "mq5", "mq7", "mq8")],
                     *[(q.get(f"{k}_mv") or {}).get("status") for k in ("mq2", "mq5", "mq7", "mq8")],
                     r.get("temperature_c"), r.get("humidity_rh"),
                     (q.get("temperature_c") or {}).get("status"),
                     (q.get("humidity_rh") or {}).get("status"),
                     pump.get("state")])
    return Response(csv_bytes(DATASET_COLUMNS, rows), media_type="text/csv",
                    headers={"Content-Disposition":
                             f'attachment; filename="dataset_session_{session_id}.csv"'})


# ----------------------------------------------------------------- training ---
@app.post("/api/v1/training/jobs")
async def training_job(body: dict, db: Session = Depends(get_db),
                       _: User = Depends(require_user)) -> dict:
    session_ids = body.get("session_ids")
    if not session_ids:
        raise HTTPException(status_code=422, detail="session_ids is required")
    sessions = [db.get(CollectionSession, sid) for sid in session_ids]
    missing = [sid for sid, s in zip(session_ids, sessions) if s is None]
    if missing:
        raise HTTPException(status_code=404, detail=f"unknown sessions: {missing}")
    if any(s.status == "open" for s in sessions):
        raise HTTPException(status_code=409, detail="stop sessions before training")
    excluded = [s.id for s in sessions if s.excluded_reason]
    if excluded:
        raise HTTPException(status_code=422,
                            detail=f"excluded sessions cannot train: {excluded}")

    samples = []
    for sid in session_ids:
        samples.extend(_session_samples(db, sid, labels_only=True))
    if not samples:
        raise HTTPException(status_code=422, detail="no labelled samples in these sessions")
    sources = sorted({r.source for r in samples})
    if sources == ["synthetic"] and not body.get("acknowledge_synthetic"):
        raise HTTPException(status_code=409,
                            detail="synthetic-only selection; research models require physical "
                                   "rows. Re-submit with acknowledge_synthetic=true to test the "
                                   "pipeline only.")
    dataset_source = "mixed" if len(sources) > 1 else sources[0]
    profile = load_profile()
    try:
        result = await asyncio.to_thread(
            train_svm, samples, name=body.get("name", f"scentinel-svm-{int(time.time())}"),
            profile=profile, dataset_source=dataset_source,
            session_ids=[int(x) for x in session_ids], notes=body.get("notes", ""))
    except TrainingError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"training failed: {exc}")

    model = Model(name=result["name"], created_at=utcnow(),
                  labels_json=json.dumps(result["labels"]),
                  feature_order_json=json.dumps(result["feature_order"]),
                  profile_json=json.dumps(result["profile"]),
                  profile_id=result["profile"].get("profile_id", ""),
                  sensor_map_json=json.dumps(runtime_sensor_map(result["profile"])),
                  metrics_json=json.dumps(result["metrics"]),
                  dataset_hash=result["dataset_hash"], dataset_source=dataset_source,
                  session_ids_json=json.dumps(result["session_ids"]),
                  pipeline_path=result["artifact_key"],
                  artifact_sha256=result["artifact_sha256"],
                  storage_backend=result["storage_backend"],
                  eval_group_ids_json=json.dumps(result["metrics"].get("eval_groups", {})),
                  active=False, notes=result["notes"])
    db.add(model)
    _event(db, "system", "model", {"kind": "trained", "name": model.name,
                                   "dataset_source": dataset_source})
    db.commit()
    db.refresh(model)
    return {"model_id": model.id, "name": model.name, "metrics": result["metrics"],
            "labels": result["labels"], "feature_order": result["feature_order"],
            "dataset_hash": result["dataset_hash"], "dataset_source": dataset_source,
            "artifact_sha256": result["artifact_sha256"],
            "storage_backend": result["storage_backend"], "active": False}


def runtime_sensor_map(profile: dict) -> dict:
    return {k: [v.get("adc_address"), v.get("adc_channel")]
            for k, v in (profile.get("sensors") or {}).items() if v.get("enabled")}


# ------------------------------------------------------------------- models ---
@app.get("/api/v1/models")
def list_models(db: Session = Depends(get_db)) -> dict:
    rows = db.execute(select(Model).order_by(Model.id.desc())).scalars().all()
    return {"models": [_model_view(m) for m in rows]}


def _model_view(m: Model) -> dict:
    return {"id": m.id, "name": m.name, "active": m.active,
            "created_at": as_utc(m.created_at).isoformat(), "profile_id": m.profile_id,
            "dataset_source": m.dataset_source, "dataset_hash": m.dataset_hash,
            "artifact_sha256": m.artifact_sha256, "storage_backend": m.storage_backend,
            "labels": json.loads(m.labels_json), "metrics": json.loads(m.metrics_json)}


@app.post("/api/v1/models/{model_id}/activate")
def activate_model(model_id: int, db: Session = Depends(get_db),
                   _: User = Depends(require_user)) -> dict:
    model = db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="unknown model")
    ok, reason = compatibility(load_profile(), json.loads(model.profile_json),
                               json.loads(model.feature_order_json))
    if not ok:
        raise HTTPException(status_code=409, detail=f"incompatible with current profile: {reason}")
    try:
        load_pipeline(model.pipeline_path, model.artifact_sha256)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=409, detail=f"artifact unusable: {exc}")
    for m in db.execute(select(Model).where(Model.active.is_(True))).scalars().all():
        m.active = False
    model.active = True
    _event(db, "system", "model", {"kind": "activated", "model_id": model.id})
    db.commit()
    return {"id": model.id, "active": True, "compatibility": reason}


@app.post("/api/v1/models/{model_id}/deactivate")
def deactivate_model(model_id: int, db: Session = Depends(get_db),
                     _: User = Depends(require_user)) -> dict:
    model = db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="unknown model")
    model.active = False
    _event(db, "system", "model", {"kind": "deactivated", "model_id": model.id})
    db.commit()
    return {"id": model.id, "active": False}


# -------------------------------------------------------------------- alarm ---
@app.get("/api/v1/alarm/policy")
def alarm_policy() -> dict:
    return load_policy()


@app.put("/api/v1/alarm/policy")
def update_alarm_policy(body: dict, _: User = Depends(require_user)) -> dict:
    try:
        return save_policy(body)
    except PolicyError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/v1/devices/{device_id}/alarm")
def alarm_state(device_id: str, db: Session = Depends(get_db)) -> dict:
    return state_view(db, device_id)


@app.post("/api/v1/devices/{device_id}/alarm/ack")
def alarm_ack(device_id: str, body: dict, db: Session = Depends(get_db),
              user: User = Depends(require_user)) -> dict:
    result = acknowledge(db, device_id, user.email or user.subject, body.get("note", ""))
    db.commit()
    return result


@app.get("/api/v1/devices/{device_id}/alarm/events")
def alarm_events(device_id: str, limit: int = Query(default=50, ge=1, le=500),
                 db: Session = Depends(get_db)) -> dict:
    return {"events": events_for(db, device_id, limit)}


# ------------------------------------------------------------------- events ---
@app.get("/api/v1/events")
def list_events(limit: int = Query(default=50, ge=1, le=500),
                db: Session = Depends(get_db)) -> dict:
    rows = db.execute(select(Event).order_by(Event.id.desc()).limit(limit)).scalars().all()
    return {"events": [{"id": e.id, "device_id": e.device_id,
                        "at": as_utc(e.at).isoformat(), "kind": e.kind,
                        "detail": e.as_dict()} for e in rows]}


# ---------------------------------------------------------------- retention ---
@app.get("/api/v1/retention/report")
def retention_report(db: Session = Depends(get_db)) -> dict:
    return safety_report(db)


@app.post("/api/v1/retention/run")
def retention_run(body: dict, db: Session = Depends(get_db),
                  _: User = Depends(require_user)) -> dict:
    days = int(body.get("days", 7))
    bucket = int(body.get("bucket_minutes", 60))
    dry = bool(body.get("dry_run", True))
    return aggregate_and_prune(db, days, bucket, dry_run=dry)
