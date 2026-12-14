"""Hardware profile: inspect, validate, export, import.

Import guard: `verified: true` is only accepted when every block is
`physically_verified`. That makes it impossible to promote a reference-derived
map to VERIFIED by editing JSON, which is the whole point of the evidence levels.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .config import PROFILE
from .validation import ValidationFailure, validate_profile

BLOCKS = ("board", "power", "i2c", "adc", "dht11", "led")


def _all_sources(profile: dict) -> list[tuple[str, str]]:
    out = []
    for b in BLOCKS:
        out.append((b, (profile.get(b) or {}).get("source", "unconfigured")))
    for k, v in (profile.get("sensors") or {}).items():
        out.append((f"sensors.{k}", v.get("source", "unconfigured")))
    for k, v in (profile.get("actuators") or {}).items():
        out.append((f"actuators.{k}", v.get("source", "unconfigured")))
    for d in (profile.get("adc") or {}).get("devices", []):
        out.append((f"adc.devices.{d.get('name')}", d.get("source", "unconfigured")))
    return out


def inspect(profile: dict) -> dict:
    sources = _all_sources(profile)
    by_source: dict[str, list[str]] = {}
    for name, src in sources:
        by_source.setdefault(src, []).append(name)

    mapped = [k for k, v in (profile.get("sensors") or {}).items() if v.get("enabled")]
    registers = len((profile.get("adc") or {}).get("devices", [])) * 4
    warnings = []
    if profile.get("verified") and any(s != "physically_verified" for _, s in sources):
        warnings.append("verified=true but not every block is physically_verified")
    if (profile.get("adc") or {}).get("vdd_mv") is None:
        warnings.append("adc.vdd_mv is null: analogue input limit is unknown, full-scale "
                        "range is being used as the ceiling")
    proposed = [n for n, s in sources if s == "proposed"]
    if proposed:
        warnings.append(f"proposed mappings present: {', '.join(proposed)}")
    ref_derived = [n for n, s in sources if s == "reference_derived"]
    if ref_derived:
        warnings.append(
            f"reference-derived blocks still require physical verification: {', '.join(ref_derived)}"
        )
    reserved = [s.get("socket") for s in (profile.get("sensors") or {}).values()
                if s.get("reserved")]
    if reserved:
        warnings.append(f"reserved sockets (unpopulated, not faults): {', '.join(reserved)}")
    if (profile.get("dht11") or {}).get("source") == "unconfigured":
        warnings.append("dht11 is unconfigured: environment features unavailable")
    for name, act in (profile.get("actuators") or {}).items():
        if act.get("enabled") and not act.get("purpose_verified"):
            warnings.append(f"actuator {name} exists but its purpose is unverified: inert")

    return {
        "profile_id": profile.get("profile_id"),
        "schema_version": profile.get("schema_version"),
        "verified": bool(profile.get("verified")),
        "sources": {k: sorted(v) for k, v in by_source.items()},
        "sockets": profile.get("sockets"),
        "reserved_sockets": reserved,
        "counts": {k: len(v) for k, v in by_source.items()},
        "cards": {"registers": registers, "mapped_sensors": len(mapped),
                  "mapped": mapped},
        "warnings": warnings,
    }


def import_profile(payload: dict) -> dict:
    try:
        validate_profile(payload)
    except ValidationFailure as exc:
        raise
    if payload.get("verified"):
        bad = [name for name, src in _all_sources(payload) if src != "physically_verified"]
        if bad:
            raise ValidationFailure([
                "verified=true rejected: these blocks are not physically_verified: "
                + ", ".join(bad)
            ])
    if not payload.get("profile_id"):
        raise ValidationFailure(["profile_id is required"])

    target = Path(PROFILE)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=target.parent, suffix=".tmp",
                                     delete=False, encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
        tmp = Path(fh.name)
    tmp.replace(target)
    return inspect(payload)


def export_bytes() -> bytes:
    return Path(PROFILE).read_bytes()
