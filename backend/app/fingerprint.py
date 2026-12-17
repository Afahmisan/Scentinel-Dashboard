"""Window features for the six-model comparison, byte-for-byte the recipe of
the offline pipeline (e:/study/notes/IOT/pipeline, stage1_preprocess.py
compute_features_from_window_means). The live comparison must compute the
same numbers the models were trained on, so nothing here is tuned.

Per window of WINDOW contiguous 1 Hz rows:
  smooth = causal 3-tick moving average of the raw mV (restarts at a gap)
  m      = mean of the last WINDOW smoothed rows
  dv     = m - V0                          (V0: clean-air reference)
  15 features = dv/V0 (4), dv / sqrt(|dv|^2 + sigma0^2) (4), |dv| (1),
                6 log(Rs) pair differences with Rs from Vc = 5000 mV.
DHT11 is deliberately absent (cross-day confounding, see ablation).
"""
from __future__ import annotations

import numpy as np

SENSORS = ("mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv")
WINDOW = 10
MA_WINDOW = 3
# Live tolerance for a hole between two samples of the same boot before the
# window restarts. The pipeline split training runs at 3 s; live ESP32 Wi-Fi
# jitter of 3-10 s without a reboot would otherwise keep the window from ever
# filling during a demo. A new boot_id or any warming_up still clears at once.
# The dashboard chart keeps its own 3 s honest-gap rule (frontend stream.ts).
MAX_GAP_S = 15.0
SIGMA0_MV = 50.0
VC_MV = 5000.0
# (i, j) over SENSORS, in the pipeline's FEATURE_NAMES order.
RS_PAIRS = ((0, 2), (3, 1), (0, 3), (2, 1), (0, 1), (2, 3))
FEATURES = (
    "dv_frac_mq2", "dv_frac_mq5", "dv_frac_mq7", "dv_frac_mq8",
    "l2_mq2", "l2_mq5", "l2_mq7", "l2_mq8",
    "dv_l2_norm",
    "log_rs_mq2_mq7", "log_rs_mq8_mq5", "log_rs_mq2_mq8",
    "log_rs_mq7_mq5", "log_rs_mq2_mq5", "log_rs_mq7_mq8",
)


def causal_ma(rows: np.ndarray, window: int = MA_WINDOW) -> np.ndarray:
    out = np.empty_like(rows, dtype=float)
    for i in range(len(rows)):
        out[i] = rows[max(0, i - window + 1): i + 1].mean(axis=0)
    return out


def features_from_mean(m: np.ndarray, v0: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    dv = m - v0
    dv_frac = dv / np.maximum(v0, 1.0)
    l2_norm = float(np.linalg.norm(dv))
    l2_unit = dv / np.sqrt(np.sum(dv ** 2) + SIGMA0_MV ** 2)
    clip = np.clip(m, 10.0, VC_MV - 50.0)
    log_rs = np.log((VC_MV - clip) / clip)
    ratios = [log_rs[i] - log_rs[j] for i, j in RS_PAIRS]
    return np.concatenate([dv_frac, l2_unit, [l2_norm], ratios])


def window_features(run: np.ndarray, v0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """run: (n >= WINDOW, 4) contiguous raw mV, oldest first; the moving
    average sees the whole run, as stage 1 sees the whole segment.
    Returns (15 features, window mean mV)."""
    run = np.asarray(run, dtype=float)
    if run.ndim != 2 or run.shape[1] != 4 or len(run) < WINDOW:
        raise ValueError("run must be (n >= WINDOW, 4)")
    m = causal_ma(run)[-WINDOW:].mean(axis=0)
    return features_from_mean(m, v0), m


def radar_vector(m: np.ndarray, v0: np.ndarray) -> list[float]:
    """The radar axes the pipeline's radar_centroids use: the regularised-L2
    unit response, clipped to 0..1."""
    dv = np.asarray(m, dtype=float) - np.asarray(v0, dtype=float)
    unit = dv / np.sqrt(np.sum(dv ** 2) + SIGMA0_MV ** 2)
    return [round(float(x), 4) for x in np.clip(unit, 0.0, 1.0)]
