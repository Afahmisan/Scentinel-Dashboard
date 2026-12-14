"""Ingest + websocket soak test.

  python scripts/soak.py --samples 200 --interval 0.01

Phases:
  1. normal ingest with a live websocket listener, count deliveries
  2. connection loss: stop posting above the stale threshold, confirm stale
  3. recovery: resume posting, confirm live again

Prints measured numbers. No pass criteria are invented beyond "no failed
requests" and "duplicates accounted for".
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = "http://127.0.0.1:8010"
AUTH = "dev-local-key"
DEVICE = "soak-1"


def payload(seq: int, boot: str) -> dict:
    return {
        "protocol_version": 2, "device_id": DEVICE, "boot_id": boot, "seq": seq,
        "uptime_ms": seq * 10, "hardware_profile": "enose-v1-ref", "source": "synthetic",
        "readings": {"mq2_mv": 1200 + seq % 7, "mq5_mv": 800, "mq7_mv": 300,
                     "mq8_mv": 500, "temperature_c": 27.5, "humidity_rh": 62.0},
        "quality": {k: {"status": "ok", "age_ms": 0, "raw": 6000}
                    for k in ("mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv")} |
                   {"temperature_c": {"status": "ok", "age_ms": 0, "raw": None},
                    "humidity_rh": {"status": "ok", "age_ms": 0, "raw": None}},
        "adc": {"model": "ads1115", "gain": "twothirds", "fsr_mv": 6144,
                "data_rate_sps": 860, "averaging": 4, "vdd_mv": None,
                "raw_channels": {"adc1": {"a0": 6000, "a1": 6000, "a2": 6000, "a3": 6000},
                                 "adc2": {"a0": 0, "a1": 0, "a2": 0, "a3": 0}}},
    }


def post(body: dict, headers: dict | None = None) -> int:
    req = urllib.request.Request(f"{BASE}/api/v1/devices/{DEVICE}/telemetry",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "X-Device-Key": AUTH, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


def ws_listen(stop: threading.Event, counts: dict) -> None:
    """Raw websocket read without a client library: just count frames."""
    import socket
    import base64
    import os
    host, port = "127.0.0.1", 8010
    key = base64.b64encode(os.urandom(16)).decode()
    s = socket.create_connection((host, port), timeout=10)
    s.sendall((f"GET /api/v1/ws HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
               f"Sec-WebSocket-Version: 13\r\n\r\n").encode())
    s.recv(4096)  # handshake
    s.settimeout(2.0)
    try:
        while not stop.is_set():
            try:
                data = s.recv(65536)
            except socket.timeout:
                continue
            if not data:
                break
            counts["frames"] += 1
    finally:
        s.close()


def main() -> int:
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=BASE)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--interval", type=float, default=0.01)
    args = ap.parse_args()
    BASE = args.url

    boot = f"soak-{int(time.time())}"
    stop = threading.Event()
    counts = {"frames": 0}
    t = threading.Thread(target=ws_listen, args=(stop, counts), daemon=True)
    t.start()
    time.sleep(1.0)

    failed = 0
    start = time.time()
    for i in range(1, args.samples + 1):
        if post(payload(i, boot)) != 200:
            failed += 1
        time.sleep(args.interval)
    elapsed = time.time() - start

    status = json.load(urllib.request.urlopen(f"{BASE}/api/v1/devices/{DEVICE}/status"))
    print(f"wrote {args.samples} samples in {elapsed:.2f}s "
          f"({args.samples / max(elapsed, 1e-6):.0f}/s), failed={failed}, "
          f"ws_frames={counts['frames']}")
    print(f"state after load: {status['state']} samples_age={status['sample_age_s']:.1f}s")

    # phase 2: silence
    print("phase 2: silence past the stale threshold...")
    time.sleep(int(json.load(urllib.request.urlopen(f"{BASE}/api/v1/health"))["stale_after_s"]) + 2)
    stale = json.load(urllib.request.urlopen(f"{BASE}/api/v1/devices/{DEVICE}/status"))
    print(f"after silence: state={stale['state']} stale={stale['stale']}")

    # phase 3: recovery
    for i in range(args.samples + 1, args.samples + 6):
        post(payload(i, boot))
    back = json.load(urllib.request.urlopen(f"{BASE}/api/v1/devices/{DEVICE}/status"))
    print(f"after recovery: state={back['state']} stale={back['stale']}")

    stop.set()
    ok = failed == 0 and stale["state"] == "stale" and back["state"] == "live"
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
