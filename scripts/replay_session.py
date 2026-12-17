"""Replay a recorded session CSV as live telemetry, ~1 Hz.

For demos and UI checks without the board. Rows are posted with
source=synthetic, so the backend quarantines them from datasets, training and
evaluation exactly like simulator output; the readings are the real recorded
millivolts, which is what makes the live classifier and the radar meaningful.

  python scripts/replay_session.py "../data/Dataset Final/Rokok/3.csv"
  python scripts/replay_session.py FILE --device scentinel-replay --rate 1.0 --loop

Set SCENTINEL_DEVICE_KEY to the backend's device key when it requires one.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
import uuid

CORE = ["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv"]
ENV = {"temperature_c": "temperature_c_status", "humidity_rh": "humidity_rh_status"}


def to_num(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def payload(row: dict, device: str, boot: str, seq: int, uptime_ms: int) -> dict:
    readings, quality = {}, {}
    for k in CORE:
        readings[k] = to_num(row.get(k))
        quality[k] = {"status": row.get(k.replace("_mv", "_status")) or "ok", "age_ms": 0,
                      "raw": int(float(row[k.replace("_mv", "_raw")])) if row.get(k.replace("_mv", "_raw")) else None}
    for k, sk in ENV.items():
        readings[k] = to_num(row.get(k))
        quality[k] = {"status": row.get(sk) or "ok", "age_ms": 0}
    for k in ("mq135_mv", "mq138_mv"):
        readings[k] = None
        quality[k] = {"status": "missing", "age_ms": None}
    pump = (row.get("pump_state") or "off").lower()
    return {
        "protocol_version": 2, "device_id": device, "boot_id": boot, "seq": seq,
        "uptime_ms": uptime_ms, "source": "synthetic",
        "hardware_profile": row.get("hardware_profile") or "enose-v1-ref",
        "readings": readings, "quality": quality,
        "adc": {"model": "ADS1115", "gain": "2/3", "fsr_mv": 6144, "vdd_mv": None},
        "actuators": {"pump": {"ready": True, "state": pump, "last_command_id": None, "reason": "replay"}},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--base", default="http://127.0.0.1:8010")
    ap.add_argument("--device", default="scentinel-replay")
    ap.add_argument("--rate", type=float, default=1.0, help="samples per second")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--warmup-s", type=int, default=200,
                    help="pretend uptime at start; > 180 s skips the firmware warm-up countdown")
    a = ap.parse_args()

    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("empty csv")
    url = f"{a.base}/api/v1/devices/{a.device}/telemetry"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("SCENTINEL_DEVICE_KEY"):
        headers["X-Device-Key"] = os.environ["SCENTINEL_DEVICE_KEY"]

    boot, seq = f"replay-{uuid.uuid4().hex[:8]}", 0
    print(f"replaying {len(rows)} rows from {a.csv} as {a.device} (synthetic) at {a.rate} Hz")
    while True:
        for row in rows:
            seq += 1
            body = json.dumps(payload(row, a.device, boot, seq, (a.warmup_s + seq) * 1000)).encode()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    r.read()
            except urllib.error.HTTPError as e:
                print(f"seq {seq}: HTTP {e.code} {e.read()[:200]!r}")
            except urllib.error.URLError as e:
                print(f"seq {seq}: {e.reason}")
            time.sleep(1.0 / a.rate)
        if not a.loop:
            break


if __name__ == "__main__":
    main()
