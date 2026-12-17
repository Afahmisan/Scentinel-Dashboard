"""Stage 1: data audit, cleaning, causal feature extraction, and diagnostics export."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    CLASSES,
    CLASS_COLORS,
    CLASS_LABELS_DISPLAY,
    CORE_SENSORS,
    DATA_DIR,
    EMA_FAST_ALPHA,
    EMA_SLOW_ALPHA,
    FEATURE_NAMES,
    GAP_SPLIT_SEC,
    GAP_WARN_SEC,
    MA_WINDOW,
    OUTPUT_DIR,
    PLOTS_DIR,
    RS_PAIRS,
    SELECTED_FILES,
    SENSOR_COLORS,
    SIGMA0_L2,
    STATUS_COLS,
    TAU_EXP_MV,
    THEME,
    VC_MV,
    WIN_SIZE,
    WIN_STRIDE_TRAIN,
)


def compute_log_rs(v_mv: np.ndarray) -> np.ndarray:
    """Return ln(Rs / RL) clipped away from 0 mV and Vc to prevent division by zero."""
    v_clip = np.clip(v_mv, 10.0, VC_MV - 50.0)
    return np.log((VC_MV - v_clip) / v_clip)


def compute_features_from_window_means(
    raw_means: np.ndarray,
    v0: np.ndarray,
) -> np.ndarray:
    """Build the 15 concentration-invariant features; reused inside Stage 2 CV with fold-only V0."""
    dv = raw_means - v0[None, :]
    dv_frac = dv / np.maximum(v0[None, :], 1.0)

    l2_norm = np.linalg.norm(dv, axis=1, keepdims=True)
    reg_denom = np.sqrt(np.sum(dv ** 2, axis=1, keepdims=True) + SIGMA0_L2 ** 2)
    l2_unit = dv / reg_denom

    log_rs = compute_log_rs(raw_means)
    rs_ratios = np.column_stack([log_rs[:, i] - log_rs[:, j] for (_, _, i, j) in RS_PAIRS])
    return np.hstack([dv_frac, l2_unit, l2_norm, rs_ratios])


def causal_ma(arr: np.ndarray, window: int = MA_WINDOW) -> np.ndarray:
    """Causal moving average using only current and past ticks."""
    out = np.empty_like(arr, dtype=float)
    for idx in range(len(arr)):
        start = max(0, idx - window + 1)
        out[idx] = arr[start : idx + 1].mean(axis=0)
    return out


def causal_ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for idx in range(1, len(arr)):
        out[idx] = alpha * arr[idx] + (1.0 - alpha) * out[idx - 1]
    return out


def load_and_audit_sessions() -> tuple[pd.DataFrame, dict, np.ndarray]:
    """Unify the two CSV schemas across 25 sessions and flag kept vs dropped rows."""
    frames: list[pd.DataFrame] = []

    for cls in CLASSES:
        folder_name, file_list = SELECTED_FILES[cls]
        for fname in file_list:
            fpath = DATA_DIR / folder_name / fname
            df = pd.read_csv(fpath)

            ts = pd.to_datetime(df["received_at"], utc=True)
            t_sec = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
            dt_sec = np.diff(t_sec, prepend=t_sec[0])

            out = pd.DataFrame({
                "class_label": cls,
                "filename": f"{folder_name}/{fname}",
                "session_id": df["session_id"].astype(int),
                "received_at": df["received_at"].astype(str),
                "day": ts.dt.strftime("%Y-%m-%d"),
                "day_num": np.where(ts.dt.strftime("%Y-%m-%d") == "2026-12-14", 1, 2),
                "t_sec": np.round(t_sec, 3),
                "dt_sec": np.round(dt_sec, 3),
                "boot_id": df["boot_id"].astype(str),
                "raw_label": df["label"].astype(str),
                "raw_phase": df["phase"].astype(str),
                "pump_state": df["pump_state"].astype(str) if "pump_state" in df.columns else "unknown",
                "mq2_mv": pd.to_numeric(df["mq2_mv"], errors="coerce"),
                "mq5_mv": pd.to_numeric(df["mq5_mv"], errors="coerce"),
                "mq7_mv": pd.to_numeric(df["mq7_mv"], errors="coerce"),
                "mq8_mv": pd.to_numeric(df["mq8_mv"], errors="coerce"),
                "temperature_c": pd.to_numeric(df["temperature_c"], errors="coerce"),
                "humidity_rh": pd.to_numeric(df["humidity_rh"], errors="coerce"),
            })

            # Two missing DHT11 rows exist in Dupa/dataset_session_22.csv; imputed for diagnostics only.
            out["temperature_c"] = out["temperature_c"].ffill().bfill()
            out["humidity_rh"] = out["humidity_rh"].ffill().bfill()

            is_warm = np.zeros(len(df), dtype=bool)
            for sc in STATUS_COLS:
                if sc in df.columns:
                    is_warm |= (df[sc].astype(str) != "ok").to_numpy()
            out["is_warming_up"] = is_warm

            boot_vals = out["boot_id"].to_numpy()
            boot_changed = np.zeros(len(out), dtype=bool)
            boot_changed[1:] = boot_vals[1:] != boot_vals[:-1]
            out["boot_changed"] = boot_changed

            # Flag silent brownout if >=3 sensors drop >30% simultaneously within 3 seconds.
            vals = out[CORE_SENSORS].to_numpy(dtype=float)
            silent_drop = np.zeros(len(out), dtype=bool)
            for i in range(1, len(out)):
                if dt_sec[i] <= 3.0:
                    prev = np.maximum(vals[i - 1], 1.0)
                    if int(np.sum((vals[i - 1] - vals[i]) / prev > 0.30)) >= 3:
                        silent_drop[i] = True
            out["silent_drop"] = silent_drop

            seg_break = boot_changed | silent_drop | (dt_sec > GAP_SPLIT_SEC)
            out["segment_id"] = np.cumsum(seg_break)
            frames.append(out)

    all_df = pd.concat(frames, ignore_index=True)

    # Ambient reference V0 for EDA/diagnostics; Stage 2 CV recomputes V0 per training fold.
    netral_ok = all_df[(all_df["class_label"] == "netral") & (~all_df["is_warming_up"])]
    v0_ambient = netral_ok[CORE_SENSORS].median().to_numpy(dtype=float)

    kept = np.ones(len(all_df), dtype=bool)
    reason = np.full(len(all_df), "valid_exposure", dtype=object)

    is_netral = (all_df["class_label"] == "netral").to_numpy()
    reason[is_netral] = "valid_baseline"

    # ESP32 firmware holds warming_up for ~165-180s after boot, covering post-reboot transients.
    warm_mask = all_df["is_warming_up"].to_numpy()
    kept[warm_mask] = False
    reason[warm_mask] = "warming_up"

    for _, grp in all_df.groupby("session_id"):
        first_idx = grp.index[0]
        if all_df.loc[first_idx, "pump_state"] == "off" and kept[first_idx]:
            kept[first_idx] = False
            reason[first_idx] = "pump_off_init"

        if grp["boot_changed"].any():
            for _, sgrp in grp.groupby("segment_id"):
                seg_kept_idx = [i for i in sgrp.index if kept[i]]
                if 0 < len(seg_kept_idx) < WIN_SIZE:
                    kept[seg_kept_idx] = False
                    reason[seg_kept_idx] = "pre_reboot_fragment"

    dv_norm = np.linalg.norm(all_df[CORE_SENSORS].to_numpy(dtype=float) - v0_ambient[None, :], axis=1)
    all_df["dv_l2_ambient"] = np.round(dv_norm, 2)
    pre_exp_mask = kept & (~is_netral) & (dv_norm < TAU_EXP_MV)
    kept[pre_exp_mask] = False
    reason[pre_exp_mask] = "pre_exposure_low_amp"

    all_df["kept"] = kept
    all_df["reason"] = reason

    dupa_medians = {}
    for sid, grp in all_df[(all_df["class_label"] == "dupa") & (all_df["kept"])].groupby("session_id"):
        dupa_medians[int(sid)] = grp[CORE_SENSORS].median().to_numpy(dtype=float) - v0_ambient

    other4_dupa = np.mean([v for k, v in dupa_medians.items() if k != 20], axis=0)
    dv_20 = dupa_medians[20]
    cos_20_dupa = float(np.dot(dv_20, other4_dupa) / (np.linalg.norm(dv_20) * np.linalg.norm(other4_dupa)))

    cos_20_by_class = {}
    for cls in CLASSES:
        sub = all_df[(all_df["class_label"] == cls) & (all_df["kept"])]
        if cls == "dupa":
            sub = sub[sub["session_id"] != 20]
        cvec = sub.groupby("session_id")[CORE_SENSORS].median().mean().to_numpy(dtype=float) - v0_ambient
        norm_c = float(np.linalg.norm(cvec))
        cos_20_by_class[cls] = round(float(np.dot(dv_20, cvec) / (np.linalg.norm(dv_20) * norm_c)), 4) if norm_c > 1e-6 else 0.0

    audit_meta = {
        "v0_ambient": {s: round(float(v), 2) for s, v in zip(CORE_SENSORS, v0_ambient)},
        "dupa_session_20_cosine_vs_other4_dupa": round(cos_20_dupa, 4),
        "dupa_session_20_cosine_by_class": cos_20_by_class,
        "dupa_session_20_norm_mv": round(float(np.linalg.norm(dv_20)), 2),
        "dupa_other4_mean_norm_mv": round(float(np.linalg.norm(other4_dupa)), 2),
    }
    return all_df, audit_meta, v0_ambient


def extract_sliding_windows(all_df: pd.DataFrame, v0_ambient: np.ndarray) -> pd.DataFrame:
    """Apply causal MA-3 and multi-scale EMA per contiguous segment, then build 10-tick windows."""
    win_records: list[dict] = []

    for (cls, sid), grp in all_df[all_df["kept"]].groupby(["class_label", "session_id"], sort=False):
        fname = grp["filename"].iloc[0]
        day_num = int(grp["day_num"].iloc[0])

        for _, sgrp in grp.groupby("segment_id"):
            sgrp = sgrp.sort_values("t_sec")
            if len(sgrp) < WIN_SIZE:
                continue

            raw_vals = sgrp[CORE_SENSORS].to_numpy(dtype=float)
            temp_vals = sgrp["temperature_c"].to_numpy(dtype=float)
            rh_vals = sgrp["humidity_rh"].to_numpy(dtype=float)
            t_vals = sgrp["t_sec"].to_numpy(dtype=float)

            smooth = causal_ma(raw_vals, MA_WINDOW)
            ema_diff = causal_ema(smooth, EMA_FAST_ALPHA) - causal_ema(smooth, EMA_SLOW_ALPHA)

            for start in range(0, len(sgrp) - WIN_SIZE + 1, WIN_STRIDE_TRAIN):
                end = start + WIN_SIZE
                w_smooth = smooth[start:end]
                w_mean = w_smooth.mean(axis=0)
                w_std = w_smooth.std(axis=0)
                w_ema_diff = ema_diff[start:end].mean(axis=0)

                t_rel = t_vals[start:end] - t_vals[start]
                t_c = t_rel - t_rel.mean()
                denom = float(np.sum(t_c ** 2))
                slopes = (t_c @ (w_smooth - w_mean)) / denom if denom > 1e-6 else np.zeros(4)

                feats = compute_features_from_window_means(w_mean[None, :], v0_ambient)[0]

                # Keep raw smoothed means and DHT11 means for fold-safe V0 and ablation study in Stage 2.
                rec = {
                    "session_id": int(sid),
                    "class_label": cls,
                    "filename": fname,
                    "day_num": day_num,
                    "t_start": round(float(t_vals[start]), 2),
                    "t_end": round(float(t_vals[end - 1]), 2),
                    "raw_mq2": round(float(w_mean[0]), 3),
                    "raw_mq5": round(float(w_mean[1]), 3),
                    "raw_mq7": round(float(w_mean[2]), 3),
                    "raw_mq8": round(float(w_mean[3]), 3),
                    "std_mq2": round(float(w_std[0]), 3),
                    "std_mq5": round(float(w_std[1]), 3),
                    "std_mq7": round(float(w_std[2]), 3),
                    "std_mq8": round(float(w_std[3]), 3),
                    "ema_diff_mq2": round(float(w_ema_diff[0]), 3),
                    "ema_diff_mq5": round(float(w_ema_diff[1]), 3),
                    "ema_diff_mq7": round(float(w_ema_diff[2]), 3),
                    "ema_diff_mq8": round(float(w_ema_diff[3]), 3),
                    "slope_mq2": round(float(slopes[0]), 3),
                    "slope_mq5": round(float(slopes[1]), 3),
                    "slope_mq7": round(float(slopes[2]), 3),
                    "slope_mq8": round(float(slopes[3]), 3),
                    "temp_mean": round(float(temp_vals[start:end].mean()), 2),
                    "rh_mean": round(float(rh_vals[start:end].mean()), 2),
                }
                for fn, fv in zip(FEATURE_NAMES, feats):
                    rec[fn] = round(float(fv), 6)
                win_records.append(rec)

    return pd.DataFrame(win_records)


def build_diagnostics_json(
    all_df: pd.DataFrame,
    win_df: pd.DataFrame,
    audit_meta: dict,
) -> dict:
    """Serialize diagnostics_report.json matching Dashboard View 3 contract."""
    sessions_list = []
    drift_day1 = []
    drift_day2 = []
    warmup_incidents = 0
    reboot_incidents = 0

    for cls in CLASSES:
        folder_name, file_list = SELECTED_FILES[cls]
        for fname in file_list:
            full_name = f"{folder_name}/{fname}"
            grp = all_df[all_df["filename"] == full_name].sort_values("t_sec")
            sid = int(grp["session_id"].iloc[0])
            day_str = str(grp["day"].iloc[0])
            day_num = int(grp["day_num"].iloc[0])
            raw_rows = int(len(grp))
            kept_rows = int(grp["kept"].sum())
            warm_rows = int(grp["is_warming_up"].sum())
            boot_count = int(grp["boot_id"].nunique())
            gap_count = int((grp["dt_sec"] > GAP_WARN_SEC).sum())
            n_windows = int((win_df["session_id"] == sid).sum())

            if warm_rows > 0:
                warmup_incidents += 1
            if boot_count > 1:
                reboot_incidents += 1

            is_outlier = sid == 20
            outlier_note = (
                f"Low-concentration incense smoke (||dV||={audit_meta['dupa_session_20_norm_mv']} mV vs "
                f"mean {audit_meta['dupa_other4_mean_norm_mv']} mV), cosine similarity="
                f"{audit_meta['dupa_session_20_cosine_vs_other4_dupa']} against other 4 Dupa sessions. "
                "Evaluated in both 25-session full and 24-session curated CV."
                if is_outlier
                else ""
            )

            # Downsample long sessions 2x to keep browser payload under ~450 KB.
            step = 2 if raw_rows > 150 else 1
            timeline = [
                {
                    "t_sec": round(float(r.t_sec), 1),
                    "mq2": round(float(r.mq2_mv), 1),
                    "mq5": round(float(r.mq5_mv), 1),
                    "mq7": round(float(r.mq7_mv), 1),
                    "mq8": round(float(r.mq8_mv), 1),
                    "temp": round(float(r.temperature_c), 1),
                    "rh": round(float(r.humidity_rh), 1),
                    "kept": bool(r.kept),
                    "reason": str(r.reason),
                }
                for r in grp.iloc[::step].itertuples(index=False)
            ]

            kept_grp = grp[grp["kept"]]
            med = kept_grp[CORE_SENSORS].median()
            drift_entry = {
                "session_id": sid,
                "class_label": cls,
                "filename": full_name,
                "day": day_str,
                "mq2_median": round(float(med["mq2_mv"]), 1),
                "mq5_median": round(float(med["mq5_mv"]), 1),
                "mq7_median": round(float(med["mq7_mv"]), 1),
                "mq8_median": round(float(med["mq8_mv"]), 1),
                "temp_mean": round(float(kept_grp["temperature_c"].mean()), 1),
                "rh_mean": round(float(kept_grp["humidity_rh"].mean()), 1),
            }
            if day_num == 1:
                drift_day1.append(drift_entry)
            else:
                drift_day2.append(drift_entry)

            sessions_list.append({
                "session_id": sid,
                "class_label": cls,
                "filename": full_name,
                "day": day_str,
                "day_num": day_num,
                "raw_rows": raw_rows,
                "kept_rows": kept_rows,
                "kept_pct": round(100.0 * kept_rows / raw_rows, 1),
                "warmup_rows": warm_rows,
                "boot_count": boot_count,
                "gap_gt3s_count": gap_count,
                "window_count": n_windows,
                "temp_min": round(float(grp["temperature_c"].min()), 1),
                "temp_max": round(float(grp["temperature_c"].max()), 1),
                "rh_min": round(float(grp["humidity_rh"].min()), 1),
                "rh_max": round(float(grp["humidity_rh"].max()), 1),
                "is_outlier": is_outlier,
                "outlier_note": outlier_note,
                "cosine_similarity": audit_meta["dupa_session_20_cosine_vs_other4_dupa"] if is_outlier else None,
                "timeline": timeline,
            })

    d1_smoke_mq5 = float(all_df[(all_df["day_num"] == 1) & (all_df["kept"])]["mq5_mv"].median())
    d2_kardus_mq5 = float(all_df[(all_df["class_label"] == "kardus") & (all_df["kept"])]["mq5_mv"].median())
    mq5_shift = round(d2_kardus_mq5 - d1_smoke_mq5, 1)

    total_raw = int(len(all_df))
    valid_rows = int(all_df["kept"].sum())

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "5 latest sessions per class (25 total); excludes exact MD5 duplicate Rokok/1.csv==2.csv and 9-row test file dataset_session_9.csv.",
        "v0_ambient_reference_mv": audit_meta["v0_ambient"],
        "outlier_audit": {
            "session_id": 20,
            "filename": "Dupa/dataset_session_20.csv",
            "cosine_vs_other4_dupa": audit_meta["dupa_session_20_cosine_vs_other4_dupa"],
            "cosine_by_class": audit_meta["dupa_session_20_cosine_by_class"],
            "norm_mv": audit_meta["dupa_session_20_norm_mv"],
            "other4_dupa_mean_norm_mv": audit_meta["dupa_other4_mean_norm_mv"],
            "decision": "Retained as valid low-concentration Dupa (cos=0.921 >= 0.92); also benchmarked in 24-session curated sensitivity test.",
        },
        "summary": {
            "total_sessions": 25,
            "sessions_per_class": 5,
            "total_raw_rows": total_raw,
            "valid_rows": valid_rows,
            "valid_pct": round(100.0 * valid_rows / total_raw, 1),
            "total_windows": int(len(win_df)),
            "warmup_incidents": warmup_incidents,
            "reboot_incidents": reboot_incidents,
            "day1_vs_day2_mq5_shift_mv": mq5_shift,
        },
        "sessions": sessions_list,
        "drift_by_day": {
            "day1": drift_day1,
            "day2": drift_day2,
        },
    }


def apply_chart_tokens() -> None:
    """Apply dark-slate Hallmark and antislop-ui data-viz tokens: solid hairline grids, clean spines."""
    plt.rcParams.update({
        "figure.facecolor": THEME["bg"],
        "axes.facecolor": THEME["card"],
        "axes.edgecolor": THEME["rule"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": THEME["muted"],
        "axes.titlecolor": THEME["ink"],
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": THEME["ink"],
        "xtick.color": THEME["muted"],
        "ytick.color": THEME["muted"],
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": THEME["rule"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.55,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9.5,
    })


def style_axes_hairline(ax: plt.Axes, grid_axis: str = "y", n_ticks: int = 4) -> None:
    ax.grid(True, axis=grid_axis, linestyle="-", linewidth=0.7, color=THEME["rule"], alpha=0.55)
    ax.set_axisbelow(True)
    if grid_axis in ("y", "both"):
        ax.yaxis.set_major_locator(plt.MaxNLocator(n_ticks))
    if grid_axis in ("x", "both"):
        ax.xaxis.set_major_locator(plt.MaxNLocator(n_ticks))


def generate_stage1_plots(all_df: pd.DataFrame, win_df: pd.DataFrame) -> None:
    """Render 4 presentation charts following Hallmark data-viz and antislop-ui discipline."""
    apply_chart_tokens()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    kept_df = all_df[all_df["kept"]]

    # Chart 1: answers whether raw voltage alone separates the 5 smoke classes.
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6), dpi=180)
    fig.text(
        0.055, 0.955,
        "Tegangan mentah saling bertumpuk pada asap Dupa, Rokok, dan Tissue",
        fontsize=14, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.055, 0.922,
        "Distribusi 4.970 baris valid dari 25 sesi. Warna amber menandai kelas Kardus Hari 2 yang terpengaruh suhu chamber 50-52 °C.",
        fontsize=9.8, color=THEME["muted"],
    )

    plot_specs = [
        ("mq2_mv", "MQ-2 (Asap / LPG)", "mV (mulai 0)", (0, 3800)),
        ("mq5_mv", "MQ-5 (LPG / Gas Alam)", "mV (mulai 2.700)", (2700, 4300)),
        ("mq7_mv", "MQ-7 (CO / Gas Reduksi)", "mV (mulai 1.100)", (1100, 3600)),
        ("mq8_mv", "MQ-8 (Hidrogen H2)", "mV (mulai 0)", (0, 3600)),
        ("temperature_c", "DHT11 Suhu Chamber (Diagnostik)", "°C (mulai 32)", (32, 54)),
        ("humidity_rh", "DHT11 Kelembapan (Diagnostik)", "%RH (mulai 10)", (10, 86)),
    ]
    # Emphasis palette: Kardus in single accent amber, Day-1 smoke group in calm slate-blue, Netral muted.
    box_palette = {
        "netral": "#475569",
        "dupa": "#60A5FA",
        "rokok": "#60A5FA",
        "tissue": "#60A5FA",
        "kardus": THEME["accent"],
    }

    for ax, (col, title, ylabel, ylim) in zip(axes.flat, plot_specs):
        data_by_cls = [kept_df[kept_df["class_label"] == c][col].to_numpy() for c in CLASSES]
        bp = ax.boxplot(
            data_by_cls,
            patch_artist=True,
            widths=0.50,
            showfliers=False,
            medianprops=dict(color=THEME["ink"], linewidth=2.0),
            whiskerprops=dict(color=THEME["subtle"], linewidth=1.1),
            capprops=dict(color=THEME["subtle"], linewidth=1.1),
        )
        for patch, c in zip(bp["boxes"], CLASSES):
            patch.set_facecolor(box_palette[c])
            patch.set_alpha(0.82 if c == "kardus" else 0.58)
            patch.set_edgecolor(THEME["ink"] if c == "kardus" else THEME["subtle"])
            patch.set_linewidth(1.1 if c == "kardus" else 0.8)

        ax.set_xticklabels([CLASS_LABELS_DISPLAY[c] for c in CLASSES], fontsize=9.2)
        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.set_ylim(*ylim)
        style_axes_hairline(ax, grid_axis="y", n_ticks=4)

        if col == "mq2_mv":
            ax.axhspan(1700, 3050, color="#60A5FA", alpha=0.07)
            ax.text(0.62, 3560, "Zona overlap Hari 1 (1.700-3.050 mV)", fontsize=8.1, color=THEME["muted"])
        elif col == "mq5_mv":
            ax.annotate(
                "Lonjakan +663 mV",
                xy=(5, 4120), xytext=(3.15, 4160),
                fontsize=8.3, color=THEME["ink"],
                arrowprops=dict(arrowstyle="->", color=THEME["muted"], lw=0.9),
            )
        elif col == "temperature_c":
            ax.axhline(45, color=THEME["accent"], linestyle="-", linewidth=1.0, alpha=0.85)
            ax.text(0.65, 46.0, "Ambang drift 45 °C", fontsize=8.2, color=THEME["muted"])
        elif col == "humidity_rh":
            ax.axhline(25, color=THEME["accent"], linestyle="-", linewidth=1.0, alpha=0.85)
            ax.text(0.65, 27.0, "Ambang kering 25 %RH", fontsize=8.2, color=THEME["muted"])

    fig.subplots_adjust(left=0.055, right=0.975, top=0.86, bottom=0.07, wspace=0.26, hspace=0.36)
    fig.savefig(PLOTS_DIR / "01_eda_sensor_profiles_by_class.png", facecolor=THEME["bg"])
    plt.close(fig)

    # Chart 2: answers why DHT11 must be excluded from ML input features.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.9), dpi=180)
    fig.text(
        0.06, 0.94,
        "Suhu dan kelembapan memisahkan kelas berdasarkan hari perekaman, bukan jenis gas",
        fontsize=13.5, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.06, 0.895,
        "Tiap titik adalah 1 sesi (total 25 sesi). Kardus Hari 2 (amber) terisolasi pada suhu tinggi sehingga DHT11 ditaruh di jalur diagnostik saja.",
        fontsize=9.5, color=THEME["muted"],
    )

    sess_agg = kept_df.groupby(["session_id", "class_label", "day_num"]).agg(
        temp=("temperature_c", "mean"),
        rh=("humidity_rh", "mean"),
        mq5=("mq5_mv", "median"),
    ).reset_index()

    # One focal accent (Kardus Hari 2 in amber), Netral in soft cyan, Hari 1 smoke classes in calm neutral markers.
    c2_style = {
        "netral": ("#38BDF8", "^", "Netral (Hari 2)", 95),
        "dupa": ("#94A3B8", "o", "Dupa (Hari 1)", 85),
        "rokok": ("#CBD5E1", "s", "Rokok (Hari 1)", 85),
        "tissue": ("#64748B", "D", "Tissue (Hari 1)", 85),
        "kardus": (THEME["accent"], "^", "Kardus (Hari 2)", 135),
    }

    for c in CLASSES:
        sub = sess_agg[sess_agg["class_label"] == c]
        col_c, mkr, lbl, sz = c2_style[c]
        edge = THEME["ink"] if c == "kardus" else THEME["bg"]
        ax1.scatter(sub["temp"], sub["rh"], s=sz, color=col_c, marker=mkr, edgecolors=edge, linewidth=1.1, label=lbl, zorder=4)
        ax2.scatter(sub["temp"], sub["mq5"], s=sz, color=col_c, marker=mkr, edgecolors=edge, linewidth=1.1, label=lbl, zorder=4)

    ax1.axvline(45, color=THEME["rule"], linestyle="-", linewidth=1.1)
    ax1.text(45.3, 66.5, "Batas drift 45 °C", fontsize=8.5, color=THEME["muted"])
    ax1.annotate(
        "3 sesi Kardus di 50-52 °C",
        xy=(50.9, 36.0), xytext=(43.2, 33.5),
        fontsize=8.6, color=THEME["ink"],
        arrowprops=dict(arrowstyle="->", color=THEME["muted"], lw=0.9),
    )
    ax1.set_title("Posisi 25 sesi pada ruang Suhu vs Kelembapan", pad=10)
    ax1.set_xlabel("Rata-rata suhu chamber (°C, mulai 33)")
    ax1.set_ylabel("Rata-rata kelembapan (%RH, mulai 30)")
    ax1.set_xlim(33, 52.5)
    ax1.set_ylim(30, 71)
    style_axes_hairline(ax1, grid_axis="y", n_ticks=4)

    ax2.axvline(45, color=THEME["rule"], linestyle="-", linewidth=1.1)
    ax2.annotate(
        "MQ-5 Hari 2 naik +663 mV",
        xy=(50.8, 4135), xytext=(40.0, 3980),
        fontsize=8.6, color=THEME["ink"],
        arrowprops=dict(arrowstyle="->", color=THEME["muted"], lw=0.9),
    )
    ax2.set_title("Pergeseran median MQ-5 lintas hari terhadap suhu", pad=10)
    ax2.set_xlabel("Rata-rata suhu chamber (°C, mulai 33)")
    ax2.set_ylabel("Median MQ-5 (mV, mulai 2.800)")
    ax2.set_xlim(33, 52.5)
    ax2.set_ylim(2800, 4280)
    style_axes_hairline(ax2, grid_axis="y", n_ticks=4)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.058, 0.875),
        ncol=5, frameon=False, fontsize=9.0, labelcolor=THEME["muted"], handletextpad=0.4, columnspacing=1.3,
    )
    fig.subplots_adjust(left=0.06, right=0.975, top=0.77, bottom=0.11, wspace=0.22)
    fig.savefig(PLOTS_DIR / "02_day1_vs_day2_drift_dht11.png", facecolor=THEME["bg"])
    plt.close(fig)

    # Chart 3: answers which segments were dropped (warming_up/reboot) vs retained across anomalous sessions.
    inspect_files = [
        ("Rokok/5.csv", "Rokok sesi 41: reboot di 207 dtk"),
        ("Rokok/6.csv", "Rokok sesi 42: sisa warming-up awal (65 baris)"),
        ("Tissue/4.csv", "Tissue sesi 55: warming-up awal (82 baris)"),
        ("Tissue/5.csv", "Tissue sesi 56: reboot di 16 dtk + warming-up"),
        ("Kardus/1.csv", "Kardus sesi 77: warming-up awal Hari 2"),
        ("Dupa/dataset_session_20.csv", "Dupa sesi 20: sinyal rendah valid (cos 0,921)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.6), dpi=180)
    fig.text(
        0.055, 0.955,
        "Audit pembersihan data membuang 498 baris anomali (9,1%) dari 5.468 baris mentah",
        fontsize=13.5, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.055, 0.922,
        "Area blok gelap-amber menandai segmen yang dibuang (warming_up atau pra-pompa). Garis tegak merah menandai ESP32 reboot.",
        fontsize=9.6, color=THEME["muted"],
    )

    for ax, (fname, title) in zip(axes.flat, inspect_files):
        grp = all_df[all_df["filename"] == fname].sort_values("t_sec")
        t = grp["t_sec"].to_numpy()
        for col, short in zip(CORE_SENSORS, ["MQ-2", "MQ-5", "MQ-7", "MQ-8"]):
            ax.plot(t, grp[col].to_numpy(), color=SENSOR_COLORS[col], linewidth=1.6, label=short)

        dropped = ~grp["kept"].to_numpy()
        if dropped.any():
            in_span = False
            s0 = 0.0
            for idx_i, is_d in enumerate(dropped):
                if is_d and not in_span:
                    s0 = t[idx_i]
                    in_span = True
                elif not is_d and in_span:
                    ax.axvspan(s0, t[idx_i], color=THEME["accent"], alpha=0.16)
                    in_span = False
            if in_span:
                ax.axvspan(s0, t[-1], color=THEME["accent"], alpha=0.16)

        if grp["boot_changed"].any():
            for bt in grp[grp["boot_changed"]]["t_sec"]:
                ax.axvline(bt, color=THEME["danger"], linestyle="-", linewidth=1.3, alpha=0.9)
                ax.text(bt + 4, 4050, f"Reboot {int(bt)}s", fontsize=8.0, color=THEME["ink"])

        ax.set_title(title, pad=8)
        ax.set_xlabel("Waktu (detik)", fontsize=8.8)
        ax.set_ylabel("mV (mulai 0)", fontsize=8.8)
        ax.set_ylim(0, 4400)
        style_axes_hairline(ax, grid_axis="y", n_ticks=4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.052, 0.903),
        ncol=4, frameon=False, fontsize=9.2, labelcolor=THEME["muted"], columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.075, wspace=0.22, hspace=0.36)
    fig.savefig(PLOTS_DIR / "03_cleaning_timeline_anomalies.png", facecolor=THEME["bg"])
    plt.close(fig)

    # Chart 4: answers how L2 normalization and log-Rs ratios separate overlapping smoke classes.
    fig = plt.figure(figsize=(14.4, 7.2), dpi=180)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.28)
    ax_rad = fig.add_subplot(gs[0, 0], polar=True)
    ax_bar = fig.add_subplot(gs[0, 1])

    fig.text(
        0.045, 0.945,
        "Normalisasi vektor L2 dan log-rasio resistansi memisahkan pola 5 kelas asap",
        fontsize=13.5, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.045, 0.903,
        "Kiri: sidik jari vektor L2 ternormalisasi (tahan perubahan kepekatan). Kanan: rata-rata log-rasio resistansi per kelas (basis 0).",
        fontsize=9.4, color=THEME["muted"],
    )

    ax_rad.set_facecolor(THEME["card"])
    angles = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    labels_axis = ["MQ-2\n(Asap / LPG)", "MQ-5\n(Gas Alam)", "MQ-7\n(CO / Reduksi)", "MQ-8\n(Hidrogen H2)"]

    for c in CLASSES:
        sub = win_df[win_df["class_label"] == c][["l2_mq2", "l2_mq5", "l2_mq7", "l2_mq8"]].mean().to_numpy()
        vals_plot = np.clip(sub, 0.0, 1.0).tolist()
        vals_closed = vals_plot + [vals_plot[0]]
        lw = 2.4 if c != "netral" else 1.8
        ax_rad.plot(angles_closed, vals_closed, color=CLASS_COLORS[c], linewidth=lw, label=CLASS_LABELS_DISPLAY[c])
        ax_rad.fill(angles_closed, vals_closed, color=CLASS_COLORS[c], alpha=0.10)

    ax_rad.set_xticks(angles)
    ax_rad.set_xticklabels(labels_axis, color=THEME["ink"], fontsize=9.4)
    ax_rad.tick_params(axis="x", pad=22)
    ax_rad.set_ylim(0, 0.85)
    ax_rad.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_rad.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], color=THEME["muted"], fontsize=8.3)
    ax_rad.grid(color=THEME["rule"], alpha=0.65, linestyle="-", linewidth=0.7)
    ax_rad.spines["polar"].set_color(THEME["rule"])
    ax_rad.spines["polar"].set_linewidth(0.8)
    fig.text(0.045, 0.825, "Sidik jari L2 ternormalisasi (skala 0 sampai 0,85)", fontsize=10.5, fontweight="bold", color=THEME["ink"])

    y_pos = np.arange(len(CLASSES))
    r_mq2_mq7 = [win_df[win_df["class_label"] == c]["log_rs_mq2_mq7"].mean() for c in CLASSES]
    r_mq8_mq5 = [win_df[win_df["class_label"] == c]["log_rs_mq8_mq5"].mean() for c in CLASSES]

    bar_h = 0.34
    ax_bar.barh(y_pos - bar_h / 2, r_mq2_mq7, height=bar_h, color="#60A5FA", label="ln(Rs MQ-2 / Rs MQ-7)")
    ax_bar.barh(y_pos + bar_h / 2, r_mq8_mq5, height=bar_h, color=THEME["accent"], label="ln(Rs MQ-8 / Rs MQ-5)")

    for idx_c, (v1, v2) in enumerate(zip(r_mq2_mq7, r_mq8_mq5)):
        ax_bar.text(v1 + 0.06, y_pos[idx_c] - bar_h / 2, f"{v1:.2f}", va="center", ha="left", fontsize=8.8, color=THEME["ink"])
        ax_bar.text(v2 + 0.06, y_pos[idx_c] + bar_h / 2, f"{v2:.2f}", va="center", ha="left", fontsize=8.8, color=THEME["ink"])

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([CLASS_LABELS_DISPLAY[c] for c in CLASSES], color=THEME["ink"], fontsize=9.8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 3.1)
    ax_bar.set_xlabel("Rata-rata log-rasio resistansi (mulai 0, bebas konstanta RL)")
    fig.text(0.555, 0.825, "Perbandingan rasio kimia antar sensor per kelas", fontsize=10.5, fontweight="bold", color=THEME["ink"])
    ax_bar.grid(True, axis="x", linestyle="-", linewidth=0.7, color=THEME["rule"], alpha=0.55)
    ax_bar.set_axisbelow(True)
    ax_bar.legend(loc="center right", frameon=False, fontsize=9.0, labelcolor=THEME["muted"])

    h_rad, l_rad = ax_rad.get_legend_handles_labels()
    fig.legend(
        h_rad, l_rad, loc="upper left", bbox_to_anchor=(0.042, 0.880),
        ncol=5, frameon=False, fontsize=9.0, labelcolor=THEME["muted"], columnspacing=1.3,
    )
    fig.subplots_adjust(left=0.075, right=0.965, top=0.72, bottom=0.11)
    fig.savefig(PLOTS_DIR / "04_radar_odor_fingerprint.png", facecolor=THEME["bg"])
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    all_df, audit_meta, v0_ambient = load_and_audit_sessions()
    win_df = extract_sliding_windows(all_df, v0_ambient)

    all_df.to_csv(OUTPUT_DIR / "clean_rows.csv", index=False)
    win_df.to_csv(OUTPUT_DIR / "window_features.csv", index=False)

    diag = build_diagnostics_json(all_df, win_df, audit_meta)
    with open(OUTPUT_DIR / "diagnostics_report.json", "w", encoding="utf-8") as fp:
        json.dump(diag, fp, indent=2, ensure_ascii=False)

    generate_stage1_plots(all_df, win_df)

    s = diag["summary"]
    print(f"Sessions: {s['total_sessions']} | Rows: {s['total_raw_rows']} -> {s['valid_rows']} ({s['valid_pct']}%) | Windows: {s['total_windows']}")
    print(f"Drops: {all_df[~all_df['kept']]['reason'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
