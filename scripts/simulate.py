"""Device simulator. Emits contract-shaped telemetry, labelled synthetic by default.

Isolation: --source synthetic rows are quarantined by the backend
(db.physical_samples). The same payload shape is used so the UI and the ML
pipeline can be exercised without pretending the data is physical.

Scenarios exist so failures can be *seen* end to end, not just unit tested:
  normal       slow baselines, one drifting unmapped channel on 0x49
  rising       mq2 ramps up (response-test material)
  saturation   raw codes pinned near full scale, status invalid
  flatline     every mapped channel constant
  disconnect   mapped channels report missing, mV null
  warmup       mapped channels report warming_up
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import urllib.request
import uuid

GAIN_FSR_MV = 6144.0
# The device key is a credential: take it from the environment, never hardcode a
# value that could work against a deployed backend.
AUTH = os.environ.get("SCENTINEL_DEVICE_KEY", "")
SENSOR_CHANNELS = {"mq2": "a0", "mq7": "a1", "mq8": "a2", "mq5": "a3"}


def code_for_mv(mv: float) -> int:
    return max(0, min(32767, int(round(mv / GAIN_FSR_MV * 32768))))


def make_payload(seq: int, boot_id: str, device_id: str, source: str,
                 profile: str, uptime_ms: int, scenario: str = "normal",
                 pump_state: dict | None = None) -> dict:
    t = time.time()
    bases = {
        "mq2": 380.0 + 25 * math.sin(t / 40),
        "mq5": 260.0 + 18 * math.sin(t / 55),
        "mq7": 120.0 + 10 * math.sin(t / 25),
        "mq8": 205.0 + 14 * math.sin(t / 33),
        "mq135": 150.0 + 12 * math.sin(t / 47),
    }
    status = {k: "ok" for k in bases}
    dht_status = "ok"
    temp_c = round(27.5 + 0.8 * math.sin(t / 90), 1)
    hum_rh = round(61.0 + 2.0 * math.cos(t / 110), 1)
    if scenario == "rising":
        bases["mq2"] = 380.0 + 12.0 * (uptime_ms / 1000.0)
    elif scenario == "saturation":
        for k in bases:
            bases[k] = 6100.0
            status[k] = "invalid"
    elif scenario == "flatline":
        for k in bases:
            bases[k] = 300.0
    elif scenario == "disconnect":
        for k in bases:
            status[k] = "missing"
        dht_status = "missing"
    elif scenario == "warmup":
        for k in bases:
            status[k] = "warming_up"

    readings, quality, raw_channels = {}, {}, {"adc1": {}, "adc2": {}}
    for sensor, ch in SENSOR_CHANNELS.items():
        if status[sensor] == "missing":
            readings[f"{sensor}_mv"] = None
            quality[f"{sensor}_mv"] = {"status": "missing", "age_ms": None, "raw": None}
            raw_channels["adc1"][ch] = None
            continue
        raw = code_for_mv(bases[sensor])
        readings[f"{sensor}_mv"] = round(raw * GAIN_FSR_MV / 32768.0, 1)
        quality[f"{sensor}_mv"] = {"status": status[sensor], "age_ms": 0, "raw": raw}
        raw_channels["adc1"][ch] = raw

    if dht_status == "missing":
        readings["temperature_c"] = None
        readings["humidity_rh"] = None
        quality["temperature_c"] = {"status": "missing", "age_ms": None, "raw": None}
        quality["humidity_rh"] = {"status": "missing", "age_ms": None, "raw": None}
    else:
        readings["temperature_c"] = temp_c
        readings["humidity_rh"] = hum_rh
        quality["temperature_c"] = {"status": "ok", "age_ms": 0, "raw": None}
        quality["humidity_rh"] = {"status": "ok", "age_ms": 0, "raw": None}
    raw_channels["adc2"] = {"a0": 0, "a1": 0,
                            "a2": int(random.randint(0, 3)), "a3": 0}

    p_state = pump_state or {"on": False, "last_command_id": None}
    return {
        "protocol_version": 2,
        "device_id": device_id,
        "boot_id": boot_id,
        "seq": seq,
        "uptime_ms": uptime_ms,
        "hardware_profile": profile,
        "source": source,
        "readings": readings,
        "quality": quality,
        "adc": {
            "model": "ads1115", "gain": "twothirds", "fsr_mv": 6144,
            "data_rate_sps": 860, "averaging": 4, "vdd_mv": None,
            "raw_channels": raw_channels,
        },
        "actuators": {
            "pump": {
                "ready": True,
                "state": "on" if p_state.get("on") else "off",
                "last_command_id": p_state.get("last_command_id"),
                "reason": "ready",
            }
        },
    }


def post(url: str, payload: dict) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "X-Device-Key": AUTH})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    global AUTH
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--key", default="", help="device key (default: SCENTINEL_DEVICE_KEY)")
    ap.add_argument("--device", default="scentinel-sim")
    ap.add_argument("--profile", default="enose-v1-ref")
    ap.add_argument("--source", choices=["synthetic", "physical"], default="synthetic")
    ap.add_argument("--scenario", default="normal",
                    choices=["normal", "rising", "saturation", "flatline", "disconnect", "warmup"])
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--count", type=int, default=0, help="0 = run until interrupted")
    ap.add_argument("--once", action="store_true", help="print one payload, do not post")
    args = ap.parse_args()
    if args.key:
        AUTH = args.key
    if not args.once and not AUTH:
        print("no device key: set SCENTINEL_DEVICE_KEY or pass --key", file=__import__("sys").stderr)
        return 2

    boot_id = "sim-" + uuid.uuid4().hex[:8]
    seq = 0
    pump_state = {"on": False, "last_command_id": None, "expires_at": 0.0}
    while True:
        seq += 1
        now = time.monotonic()
        if pump_state["on"] and now >= pump_state["expires_at"]:
            pump_state["on"] = False
        payload = make_payload(seq, boot_id, args.device, args.source, args.profile,
                               int(seq * args.interval * 1000), args.scenario, pump_state)
        if args.once:
            print(json.dumps(payload, indent=2))
            return 0
        try:
            resp = post(f"{args.url}/api/v1/devices/{args.device}/telemetry", payload)
            cmd = resp.get("actuator_command")
            if cmd and cmd.get("target") == "pump":
                if cmd.get("action") == "ON":
                    pump_state["on"] = True
                    pump_state["expires_at"] = time.monotonic() + (cmd.get("ttl_ms") or 10000) / 1000.0
                    pump_state["last_command_id"] = cmd.get("command_id")
                elif cmd.get("action") == "OFF":
                    pump_state["on"] = False
                    pump_state["last_command_id"] = cmd.get("command_id")
            elif cmd is None and not resp.get("duplicate"):
                pump_state["on"] = False
        except Exception as exc:  # noqa: BLE001 - a simulator keeps going
            print(f"post failed: {exc}")
        if args.count and seq >= args.count:
            print(f"sent {seq} samples as {args.source} ({args.scenario})")
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
