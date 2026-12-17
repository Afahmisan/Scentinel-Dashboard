"""Stage 2b: compute fire-safety false-alarm reduction metrics, update evaluation_report.json, and render Chart 9."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import OUTPUT_DIR, PLOTS_DIR, THEME
from stage1_preprocess import apply_chart_tokens, style_axes_hairline

# Risk tier indices over CLASSES = ["netral", "dupa", "rokok", "tissue", "kardus"]
SAFE_IDX = [0]
NUISANCE_IDX = [1, 2]
NON_FIRE_IDX = [0, 1, 2]
FIRE_IDX = [3, 4]


def compute_fire_metrics_from_cm(cm: np.ndarray) -> dict:
    nuis_total = int(cm[NUISANCE_IDX, :].sum())
    nuis_fp = int(cm[np.ix_(NUISANCE_IDX, FIRE_IDX)].sum())
    nonfire_total = int(cm[NON_FIRE_IDX, :].sum())
    nonfire_fp = int(cm[np.ix_(NON_FIRE_IDX, FIRE_IDX)].sum())
    fire_total = int(cm[FIRE_IDX, :].sum())
    fire_tp = int(cm[np.ix_(FIRE_IDX, FIRE_IDX)].sum())
    missed_fire = fire_total - fire_tp

    far_nuis = nuis_fp / nuis_total if nuis_total else 0.0
    far_all = nonfire_fp / nonfire_total if nonfire_total else 0.0
    fire_rec = fire_tp / fire_total if fire_total else 0.0
    return {
        "nuisance_false_alarms": nuis_fp,
        "nuisance_total": nuis_total,
        "nuisance_far": round(far_nuis, 4),
        "false_alarm_reduction": round(1.0 - far_nuis, 4),
        "non_fire_false_alarms": nonfire_fp,
        "non_fire_total": nonfire_total,
        "non_fire_far": round(far_all, 4),
        "fire_detected": fire_tp,
        "fire_total": fire_total,
        "fire_recall": round(fire_rec, 4),
        "missed_fires": missed_fire,
    }


def render_chart_9(models: list[dict]) -> None:
    """Render 09_false_alarm_reduction_tradeoff.png following Hallmark data-viz and antislop-ui rules."""
    apply_chart_tokens()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Order with Conventional Smoke Detector at top, then models by window false-alarm reduction.
    ordered = sorted(
        models,
        key=lambda m: (m["fire_safety"]["window"]["false_alarm_reduction"], m["fire_safety"]["window"]["fire_recall"]),
        reverse=True,
    )
    labels = ["Detektor Konvensional\n(Ambang MQ-2)"] + [m["name"] for m in ordered]
    far_red_win = [0.0] + [100.0 * m["fire_safety"]["window"]["false_alarm_reduction"] for m in ordered]
    far_red_sess = [0.0] + [100.0 * m["fire_safety"]["session"]["false_alarm_reduction"] for m in ordered]
    fire_rec_win = [100.0] + [100.0 * m["fire_safety"]["window"]["fire_recall"] for m in ordered]
    fire_rec_sess = [100.0] + [100.0 * m["fire_safety"]["session"]["fire_recall"] for m in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.4), dpi=180, sharey=True)
    fig.text(
        0.045, 0.942,
        "SVM dan XGBoost memangkas 100% false alarm level sesi (93,1% window) dengan 90% deteksi api",
        fontsize=13.2, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.045, 0.898,
        "Klasifikasi 3 tier keselamatan: Aman (Netral), Asap Gangguan (Dupa, Rokok -> alarm ditahan), Bahaya Api (Tissue, Kardus -> alarm aktif).",
        fontsize=9.4, color=THEME["muted"],
    )

    y_pos = np.arange(len(labels))
    bar_h = 0.34

    # Left: False Alarm Reduction on nuisance smoke (Dupa + Rokok).
    c_win = [THEME["danger"]] + [THEME["accent"] if i == 0 else "#60A5FA" for i in range(len(ordered))]
    c_ses = ["#475569"] + ["#FDE68A" if i == 0 else "#334155" for i in range(len(ordered))]

    from matplotlib.patches import Patch

    ax1.barh(y_pos - bar_h / 2, far_red_win, height=bar_h, color=c_win)
    ax1.barh(y_pos + bar_h / 2, far_red_sess, height=bar_h, color=c_ses, edgecolor=THEME["subtle"], linewidth=0.6)

    for i, (vw, vs) in enumerate(zip(far_red_win, far_red_sess)):
        if i == 0:
            ax1.text(2.0, y_pos[i], "0% (10/10 alarm palsu)", va="center", fontsize=8.8, color=THEME["ink"])
        else:
            m = ordered[i - 1]["fire_safety"]
            ax1.text(vw + 1.3, y_pos[i] - bar_h / 2, f"{vw:.1f}%", va="center", fontsize=8.6, color=THEME["ink"])
            ax1.text(vs + 1.3, y_pos[i] + bar_h / 2, f"{vs:.0f}% ({m['session']['nuisance_false_alarms']}/10 FA)", va="center", fontsize=8.3, color=THEME["muted"])

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, color=THEME["ink"], fontsize=9.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 128)
    ax1.set_xlabel("Pengurangan false alarm (%, mulai 0%, makin tinggi makin baik)")
    ax1.set_title("Pengurangan false alarm (asap Dupa & Rokok)", pad=10)
    style_axes_hairline(ax1, grid_axis="x", n_ticks=5)

    # Right: Fire Hazard Recall (Tissue + Kardus).
    c_fw = ["#475569"] + [THEME["accent"] if m["id"] == "svm_rbf" else "#38BDF8" for m in ordered]
    c_fs = ["#334155"] + ["#FDE68A" if m["id"] == "svm_rbf" else "#475569" for m in ordered]
    ax2.barh(y_pos - bar_h / 2, fire_rec_win, height=bar_h, color=c_fw)
    ax2.barh(y_pos + bar_h / 2, fire_rec_sess, height=bar_h, color=c_fs, edgecolor=THEME["subtle"], linewidth=0.6)

    for i, (vw, vs) in enumerate(zip(fire_rec_win, fire_rec_sess)):
        if i == 0:
            ax2.text(vw + 1.5, y_pos[i], "100% (picu alarm palsu)", va="center", fontsize=8.5, color=THEME["muted"])
        else:
            m = ordered[i - 1]["fire_safety"]
            ax2.text(vw + 1.3, y_pos[i] - bar_h / 2, f"{vw:.1f}%", va="center", fontsize=8.6, color=THEME["ink"])
            ax2.text(vs + 1.3, y_pos[i] + bar_h / 2, f"{vs:.0f}% ({m['session']['fire_detected']}/10 api)", va="center", fontsize=8.3, color=THEME["muted"])

    ax2.set_xlim(0, 145)
    ax2.set_xlabel("Fire Recall (%, mulai 0%, makin tinggi makin aman)")
    ax2.set_title("Kepekaan deteksi bahaya kebakaran (Tissue & Kardus)", pad=10)
    style_axes_hairline(ax2, grid_axis="x", n_ticks=5)

    legend_handles = [
        Patch(facecolor=THEME["accent"], label="Peringkat 1 Window (SVM)"),
        Patch(facecolor="#60A5FA", label="Level Window (420 asap / 334 api)"),
        Patch(facecolor="#475569", edgecolor=THEME["subtle"], label="Level Sesi (10 asap / 10 api)"),
    ]
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.043, 0.878), ncol=3, frameon=False, fontsize=8.8, labelcolor=THEME["muted"])
    fig.subplots_adjust(left=0.195, right=0.975, top=0.77, bottom=0.11, wspace=0.10)
    fig.savefig(PLOTS_DIR / "09_false_alarm_reduction_tradeoff.png", facecolor=THEME["bg"])
    plt.close(fig)


def main() -> None:
    eval_path = OUTPUT_DIR / "evaluation_report.json"
    with open(eval_path, encoding="utf-8") as fp:
        ev = json.load(fp)

    ev["project_title"] = (
        "Pengembangan Electronic Nose Berbasis Sensor Gas MQ dan Internet of Things "
        "untuk Klasifikasi Sumber Asap dalam Mendukung Pengurangan False Alarm pada Sistem Deteksi Kebakaran"
    )
    ev["risk_tiers"] = {
        "safe": {"classes": ["netral"], "alarm_action": "none", "label": "Aman (Udara Netral)"},
        "nuisance_smoke": {"classes": ["dupa", "rokok"], "alarm_action": "suppress", "label": "Asap Non-Kebakaran (Alarm Ditahan)"},
        "fire_hazard": {"classes": ["tissue", "kardus"], "alarm_action": "trigger", "label": "Bahaya Kebakaran (Alarm Aktif)"},
        "unknown_ood": {"classes": ["ood"], "alarm_action": "verify", "label": "Bau Tidak Dikenal (Perlu Verifikasi)"},
    }

    for m in ev["models"]:
        cm_win = np.array(m["confusion_matrix_window"])
        cm_sess = np.array(m["confusion_matrix_session"])
        m["fire_safety"] = {
            "window": compute_fire_metrics_from_cm(cm_win),
            "session": compute_fire_metrics_from_cm(cm_sess),
        }

    # Summarize headline safety comparison vs conventional single-threshold detector.
    svm_fs = next(m for m in ev["models"] if m["id"] == "svm_rbf")["fire_safety"]
    xgb_fs = next(m for m in ev["models"] if m["id"] == "xgboost")["fire_safety"]
    ev["fire_safety_summary"] = {
        "conventional_baseline_nuisance_far": 1.0,
        "svm_session_far_reduction": svm_fs["session"]["false_alarm_reduction"],
        "svm_window_far_reduction": svm_fs["window"]["false_alarm_reduction"],
        "svm_session_fire_recall": svm_fs["session"]["fire_recall"],
        "xgb_session_far_reduction": xgb_fs["session"]["false_alarm_reduction"],
        "xgb_window_far_reduction": xgb_fs["window"]["false_alarm_reduction"],
        "xgb_session_fire_recall": xgb_fs["session"]["fire_recall"],
    }

    with open(eval_path, "w", encoding="utf-8") as fp:
        json.dump(ev, fp, indent=2, ensure_ascii=False)

    render_chart_9(ev["models"])
    print("Updated evaluation_report.json with fire_safety metrics and rendered 09_false_alarm_reduction_tradeoff.png")


if __name__ == "__main__":
    main()
