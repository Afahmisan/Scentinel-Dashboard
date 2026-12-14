"""Honest held-out SVM evaluation on synthetic sessions.

SOFTWARE VALIDATION ONLY. These numbers say nothing about the physical device,
the sensors, the chamber, or fire safety. The point is to prove the pipeline
splits by session (no leakage), tunes inside the training split only, and
reports its own uncertainty instead of a training-set accuracy dressed up as
performance.

  python scripts/eval_synthetic.py --sessions 6 --per-session 30
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.ml import FEATURES, train_svm  # noqa: E402
from app.validation import load_profile  # noqa: E402


class FakeSample:
    __slots__ = ("device_id", "boot_id", "seq", "session_id", "label", "readings",
                 "quality")

    def __init__(self, device_id, boot_id, seq, session_id, label, readings, quality):
        self.device_id = device_id
        self.boot_id = boot_id
        self.seq = seq
        self.session_id = session_id
        self.label = label
        self.readings = readings
        self.quality = quality

    def as_dict(self):
        return {"readings": self.readings, "quality": self.quality}


# Per class: relative response per sensor. Synthetic and clearly labelled as such.
CLASSES = {
    "normal": {"mq2_mv": 340, "mq5_mv": 320, "mq7_mv": 300, "mq8_mv": 330, "temperature_c": 27.0, "humidity_rh": 62.0},
    "dupa": {"mq2_mv": 520, "mq5_mv": 380, "mq7_mv": 410, "mq8_mv": 470, "temperature_c": 28.5, "humidity_rh": 58.0},
    "kayu": {"mq2_mv": 900, "mq5_mv": 640, "mq7_mv": 520, "mq8_mv": 700, "temperature_c": 31.0, "humidity_rh": 52.0},
    "kain": {"mq2_mv": 700, "mq5_mv": 880, "mq7_mv": 430, "mq8_mv": 610, "temperature_c": 30.0, "humidity_rh": 54.0},
    "plastik": {"mq2_mv": 640, "mq5_mv": 560, "mq7_mv": 880, "mq8_mv": 760, "temperature_c": 30.5, "humidity_rh": 53.0},
}


def quality() -> dict:
    return {f: {"status": "ok", "age_ms": 0, "raw": None if f in ("temperature_c", "humidity_rh") else 1000}
            for f in FEATURES}


def make_dataset(sessions: int, per_session: int, seed: int = 42,
                 noise: float = 22.0, gain: float = 0.15):
    rng = random.Random(seed)
    samples = []
    sid = 0
    for label, base in CLASSES.items():
        for s in range(sessions):
            sid += 1
            # session-level offset: the same gas smells differently on a cold vs
            # warm sensor, which is exactly what a session-level split must
            # respect
            # session gain: same gas, different sensitivity (aging sensor, temp)
            g = rng.gauss(1.0, gain)
            offset = {f: rng.uniform(-0.06, 0.06) * v for f, v in base.items()}
            for i in range(per_session):
                readings = {}
                for f in FEATURES:
                    if f in ("temperature_c", "humidity_rh"):
                        readings[f] = round(base[f] + rng.gauss(0, 0.4), 1)
                    else:
                        drift = 1.0 + 0.02 * (i / max(per_session - 1, 1))
                        readings[f] = round(base[f] * g * drift * (1 + offset[f] / base[f])
                                            + rng.gauss(0, noise), 2)
                samples.append(FakeSample("synthetic-eval", f"boot-{sid}", i + 1, sid,
                                          label, readings, quality()))
    return samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--per-session", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "docs" / "SYNTHETIC_EVAL.md"))
    ap.add_argument("--noise", type=float, default=22.0,
                    help="per-sample noise in mV; 0 gives a trivially separable set")
    ap.add_argument("--gain", type=float, default=0.15,
                    help="session-to-session gain spread (fraction)")
    args = ap.parse_args()

    samples = make_dataset(args.sessions, args.per_session, noise=args.noise, gain=args.gain)
    result = train_svm(samples, name="synthetic-eval-only",
                       profile=load_profile(), dataset_source="synthetic",
                       session_ids=[], notes="SOFTWARE VALIDATION ONLY - synthetic data")
    m = result["metrics"]

    lines = [
        "# Synthetic SVM evaluation",
        "",
        "**SOFTWARE VALIDATION ONLY.** Synthetic features, synthetic sessions, no",
        "physical sensor data. This validates the pipeline and its honesty about",
        "leakage, nothing about the hardware or fire safety.",
        "",
        f"- generated: {len(samples)} samples, {args.sessions} sessions per class, "
        f"{len(CLASSES)} classes",
        f"- holdout: {m['holdout']} ({m['n_train']} train / {m['n_test']} test rows)",
        f"- groups: total {m['groups']['total']}, per class {m['groups']['per_class']}",
        f"- train/test sessions overlap: "
        f"{sorted(set(m['eval_groups']['train']) & set(m['eval_groups']['test']))}",
        f"- tuning: {m['cv']}",
        f"- accuracy: {m['accuracy']}",
        f"- macro F1: {m['macro_f1']}",
        "",
        "## Per class",
        "",
        "| class | precision | recall | f1 | support |",
        "|---|---|---|---|---|",
    ]
    for label, row in m["per_class"].items():
        if isinstance(row, dict) and "precision" in row:
            lines.append(f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | "
                         f"{row['f1-score']:.3f} | {row['support']} |")
    lines += ["", "## Confusion matrix", "", f"labels: {m['labels']}", "", "```",
              json.dumps(m["confusion_matrix"]), "```", "",
              "Artifact: " + result["artifact_key"],
              f"SHA256: {result['artifact_sha256']}", ""]

    Path(args.out).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
