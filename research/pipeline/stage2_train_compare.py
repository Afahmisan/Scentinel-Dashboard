"""Stage 2: leakage-free 5-fold Group CV, LOSO, 6-model comparison, OOD calibration, and exports."""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from config import (
    CLASSES,
    CLASS_COLORS,
    CLASS_LABELS_DISPLAY,
    FEATURE_NAMES,
    MODELS_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
    THEME,
)
from stage1_preprocess import (
    apply_chart_tokens,
    compute_features_from_window_means,
    style_axes_hairline,
)

warnings.filterwarnings("ignore", category=UserWarning)

RAW_MEAN_COLS = ["raw_mq2", "raw_mq5", "raw_mq7", "raw_mq8"]
EMA_DIFF_COLS = ["ema_diff_mq2", "ema_diff_mq5", "ema_diff_mq7", "ema_diff_mq8"]
DHT_COLS = ["temp_mean", "rh_mean"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray, n_classes: int = 5) -> float:
    one_hot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def compute_fold_v0(df_train: pd.DataFrame) -> np.ndarray:
    """Compute clean-air V0 strictly from training-fold Netral windows to prevent leakage."""
    netral_rows = df_train[df_train["class_label"] == "netral"]
    return netral_rows[RAW_MEAN_COLS].median().to_numpy(dtype=float)


def build_feature_matrix(
    df: pd.DataFrame,
    v0: np.ndarray,
    mode: str = "gas_15",
) -> np.ndarray:
    raw_m = df[RAW_MEAN_COLS].to_numpy(dtype=float)
    if mode == "raw_4":
        return raw_m
    feats_15 = compute_features_from_window_means(raw_m, v0)
    if mode == "gas_15":
        return feats_15
    if mode == "gas_15_dht11":
        return np.hstack([feats_15, df[DHT_COLS].to_numpy(dtype=float)])
    raise ValueError(f"Unknown feature mode: {mode}")


class BalancedXGB(BaseEstimator, ClassifierMixin):
    """Thin wrapper applying balanced sample weights during fit for XGBoost."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_ = np.unique(y)
        self.model_ = XGBClassifier(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            reg_alpha=0.5,
            min_child_weight=10,
            objective="multi:softprob",
            num_class=len(self.classes_),
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=1,
        )
        sw = compute_sample_weight("balanced", y)
        self.model_.fit(X, y, sample_weight=sw)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


class SoftVotingTrio(BaseEstimator, ClassifierMixin):
    """Weighted soft-voting ensemble [2, 1, 2] over calibrated SVM, Shrinkage LDA, and Extra Trees."""

    def __init__(self, svm_c: float = 1.0, random_state: int = 42):
        self.svm_c = svm_c
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None):
        self.classes_ = np.unique(y)
        inner_cv = make_inner_group_splits(y, groups, n_splits=4) if groups is not None else 3
        self.svm_ = make_calibrated_svm(self.svm_c, inner_cv)
        self.lda_ = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ])
        self.et_ = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", ExtraTreesClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=15,
                max_features="sqrt", class_weight="balanced", random_state=self.random_state,
            )),
        ])
        self.svm_.fit(X, y)
        self.lda_.fit(X, y)
        self.et_.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_svm = self.svm_.predict_proba(X)
        p_lda = self.lda_.predict_proba(X)
        p_et = self.et_.predict_proba(X)
        return (2.0 * p_svm + 1.0 * p_lda + 2.0 * p_et) / 5.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def make_inner_group_splits(y: np.ndarray, groups: np.ndarray, n_splits: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic inner StratifiedGroupKFold splits capped by minimum sessions per class."""
    min_sess = min(len(np.unique(groups[y == c])) for c in np.unique(y))
    k = max(2, min(n_splits, min_sess))
    sgkf = StratifiedGroupKFold(n_splits=k)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def make_calibrated_svm(c_val: float, cv_splits) -> Pipeline:
    base = SVC(kernel="rbf", C=c_val, gamma="scale", class_weight="balanced")
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=cv_splits)
    return Pipeline([("scaler", StandardScaler()), ("clf", cal)])


def select_svm_c_nested(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray) -> float:
    """Select SVM C in {0.5, 1.0, 3.0} inside training fold via inner StratifiedGroupKFold."""
    inner_splits = make_inner_group_splits(y_tr, g_tr, n_splits=4)
    best_c, best_score = 1.0, -1.0
    for c_val in (0.5, 1.0, 3.0):
        scores = []
        for i_tr, i_va in inner_splits:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=c_val, gamma="scale", class_weight="balanced")),
            ])
            pipe.fit(X_tr[i_tr], y_tr[i_tr])
            scores.append(f1_score(y_tr[i_va], pipe.predict(X_tr[i_va]), average="macro"))
        mean_sc = float(np.mean(scores))
        if mean_sc > best_score:
            best_score = mean_sc
            best_c = c_val
    return best_c


def fit_model_by_id(model_id: str, X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, fast_c: float | None = None):
    inner_splits = make_inner_group_splits(y_tr, g_tr, n_splits=4)
    if model_id == "svm_rbf":
        best_c = fast_c if fast_c is not None else select_svm_c_nested(X_tr, y_tr, g_tr)
        m = make_calibrated_svm(best_c, inner_splits)
        m.fit(X_tr, y_tr)
        return m, {"selected_C": best_c}
    if model_id == "shrinkage_lda":
        m = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ])
        m.fit(X_tr, y_tr)
        return m, {}
    if model_id == "extra_trees":
        m = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", ExtraTreesClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=15,
                max_features="sqrt", class_weight="balanced", random_state=42,
            )),
        ])
        m.fit(X_tr, y_tr)
        return m, {}
    if model_id == "random_forest":
        m = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=20,
                max_features="sqrt", ccp_alpha=0.01, class_weight="balanced", random_state=42,
            )),
        ])
        m.fit(X_tr, y_tr)
        return m, {}
    if model_id == "xgboost":
        m = Pipeline([("scaler", StandardScaler()), ("clf", BalancedXGB(random_state=42))])
        m.fit(X_tr, y_tr)
        return m, {}
    if model_id == "soft_voting":
        best_c = fast_c if fast_c is not None else select_svm_c_nested(X_tr, y_tr, g_tr)
        m = SoftVotingTrio(svm_c=best_c, random_state=42)
        m.fit(X_tr, y_tr, groups=g_tr)
        return m, {"selected_C": best_c}
    raise ValueError(model_id)


def aggregate_session_predictions(
    df: pd.DataFrame,
    y_true: np.ndarray,
    oof_proba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Aggregate window-level probabilities to session-level soft-probability mean predictions."""
    sess_ids = df["session_id"].to_numpy()
    unique_sids = sorted(np.unique(sess_ids))
    s_true, s_pred, details = [], [], []
    for sid in unique_sids:
        mask = sess_ids == sid
        mean_p = oof_proba[mask].mean(axis=0)
        yt = int(y_true[mask][0])
        yp = int(np.argmax(mean_p))
        s_true.append(yt)
        s_pred.append(yp)
        details.append({
            "session_id": int(sid),
            "filename": str(df.loc[mask, "filename"].iloc[0]),
            "true_label": CLASSES[yt],
            "pred_label": CLASSES[yp],
            "confidence": round(float(mean_p[yp]), 4),
            "correct": bool(yt == yp),
        })
    return np.array(s_true), np.array(s_pred), details


def evaluate_5fold_group_cv(
    win_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    model_id: str,
    feature_mode: str = "gas_15",
    compute_perm: bool = False,
) -> dict:
    y = win_df["class_label"].map(CLASS_TO_IDX).to_numpy()
    groups = win_df["session_id"].to_numpy()
    oof_proba = np.zeros((len(win_df), len(CLASSES)), dtype=float)
    perm_scores_list = []
    chosen_cs = []

    for tr_idx, va_idx in splits:
        df_tr, df_va = win_df.iloc[tr_idx], win_df.iloc[va_idx]
        v0_fold = compute_fold_v0(df_tr)
        X_tr = build_feature_matrix(df_tr, v0_fold, mode=feature_mode)
        X_va = build_feature_matrix(df_va, v0_fold, mode=feature_mode)

        model, info = fit_model_by_id(model_id, X_tr, y[tr_idx], groups[tr_idx])
        if "selected_C" in info:
            chosen_cs.append(info["selected_C"])
        oof_proba[va_idx] = model.predict_proba(X_va)

        if compute_perm and feature_mode == "gas_15":
            pi = permutation_importance(
                model, X_va, y[va_idx], scoring="f1_macro", n_repeats=12, random_state=42
            )
            perm_scores_list.append(pi.importances_mean)

    oof_pred = np.argmax(oof_proba, axis=1)
    win_f1 = float(f1_score(y, oof_pred, average="macro"))
    win_bal = float(balanced_accuracy_score(y, oof_pred))
    brier = multiclass_brier_score(y, oof_proba, len(CLASSES))
    cm_win = confusion_matrix(y, oof_pred, labels=list(range(len(CLASSES)))).tolist()

    s_true, s_pred, s_details = aggregate_session_predictions(win_df, y, oof_proba)
    sess_correct = int(np.sum(s_true == s_pred))
    sess_total = int(len(s_true))
    sess_acc = float(sess_correct / sess_total)
    cm_sess = confusion_matrix(s_true, s_pred, labels=list(range(len(CLASSES)))).tolist()

    feat_imp = []
    if perm_scores_list:
        mean_imp = np.mean(perm_scores_list, axis=0)
        for fn, sc in sorted(zip(FEATURE_NAMES, mean_imp), key=lambda x: x[1], reverse=True):
            feat_imp.append({"feature": fn, "score": round(float(sc), 5)})

    return {
        "window_macro_f1": round(win_f1, 4),
        "window_balanced_acc": round(win_bal, 4),
        "session_acc": round(sess_acc, 4),
        "session_correct": sess_correct,
        "session_total": sess_total,
        "brier_score": round(brier, 4),
        "confusion_matrix_window": cm_win,
        "confusion_matrix_session": cm_sess,
        "session_details": s_details,
        "feature_importance": feat_imp,
        "chosen_C": chosen_cs,
    }


def evaluate_loso(win_df: pd.DataFrame, model_id: str, modal_c: float | None = None) -> dict:
    """25-fold Leave-One-Session-Out CV with pooled global confusion matrix."""
    y = win_df["class_label"].map(CLASS_TO_IDX).to_numpy()
    groups = win_df["session_id"].to_numpy()
    logo = LeaveOneGroupOut()
    oof_proba = np.zeros((len(win_df), len(CLASSES)), dtype=float)

    for tr_idx, va_idx in logo.split(win_df, y, groups):
        df_tr, df_va = win_df.iloc[tr_idx], win_df.iloc[va_idx]
        v0_fold = compute_fold_v0(df_tr)
        X_tr = build_feature_matrix(df_tr, v0_fold, mode="gas_15")
        X_va = build_feature_matrix(df_va, v0_fold, mode="gas_15")
        model, _ = fit_model_by_id(model_id, X_tr, y[tr_idx], groups[tr_idx], fast_c=modal_c)
        oof_proba[va_idx] = model.predict_proba(X_va)

    oof_pred = np.argmax(oof_proba, axis=1)
    s_true, s_pred, _ = aggregate_session_predictions(win_df, y, oof_proba)
    return {
        "loso_window_macro_f1": round(float(f1_score(y, oof_pred, average="macro")), 4),
        "loso_session_acc": round(float(np.mean(s_true == s_pred)), 4),
        "loso_session_correct": int(np.sum(s_true == s_pred)),
        "loso_session_total": int(len(s_true)),
    }


def compute_oof_ood_mahalanobis(
    win_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Fit LedoitWolf covariance on standardized 19 features inside CV folds to calibrate OOD threshold."""
    y = win_df["class_label"].map(CLASS_TO_IDX).to_numpy()
    oof_dists = np.zeros(len(win_df), dtype=float)

    for tr_idx, va_idx in splits:
        df_tr, df_va = win_df.iloc[tr_idx], win_df.iloc[va_idx]
        v0_fold = compute_fold_v0(df_tr)
        X_tr = build_feature_matrix(df_tr, v0_fold, mode="gas_15")
        X_va = build_feature_matrix(df_va, v0_fold, mode="gas_15")

        scaler = StandardScaler().fit(X_tr)
        Z_tr = scaler.transform(X_tr)
        Z_va = scaler.transform(X_va)

        lw = LedoitWolf().fit(Z_tr)
        cov_inv = lw.precision_
        centroids = np.array([Z_tr[y[tr_idx] == c].mean(axis=0) for c in range(len(CLASSES))])

        for idx_local, z in enumerate(Z_va):
            diffs = z[None, :] - centroids
            dists = np.sqrt(np.einsum("ij,jk,ik->i", diffs, cov_inv, diffs))
            oof_dists[va_idx[idx_local]] = float(dists.min())

    v0_prod = compute_fold_v0(win_df)
    X_all = build_feature_matrix(win_df, v0_prod, mode="gas_15")
    scaler_prod = StandardScaler().fit(X_all)
    Z_all = scaler_prod.transform(X_all)
    lw_prod = LedoitWolf().fit(Z_all)
    prod_centroids = {
        CLASSES[c]: [round(float(v), 5) for v in Z_all[y == c].mean(axis=0)]
        for c in range(len(CLASSES))
    }

    return {
        "threshold_p95": round(float(np.percentile(oof_dists, 95)), 4),
        "threshold_p97": round(float(np.percentile(oof_dists, 97)), 4),
        "oof_median_dist": round(float(np.median(oof_dists)), 4),
        "scaler_mean": [round(float(v), 6) for v in scaler_prod.mean_],
        "scaler_scale": [round(float(v), 6) for v in scaler_prod.scale_],
        "classes_centroids": prod_centroids,
        "cov_inv": [[round(float(x), 5) for x in row] for row in lw_prod.precision_],
    }


def benchmark_single_inference_ms(model, x_sample: np.ndarray, n_runs: int = 200) -> float:
    x1 = x_sample[:1]
    model.predict_proba(x1)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model.predict_proba(x1)
    return round(1000.0 * (time.perf_counter() - t0) / n_runs, 3)


def run_leakage_and_ablation(
    win_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Measure naive row-level random split leakage vs honest Group CV across feature sets."""
    y = win_df["class_label"].map(CLASS_TO_IDX).to_numpy()
    v0_all = compute_fold_v0(win_df)
    X_gas = build_feature_matrix(win_df, v0_all, mode="gas_15")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    naive_preds = np.zeros(len(win_df), dtype=int)
    for tr, va in skf.split(X_gas, y):
        pipe = Pipeline([("s", StandardScaler()), ("c", SVC(kernel="rbf", C=1.0, class_weight="balanced"))])
        pipe.fit(X_gas[tr], y[tr])
        naive_preds[va] = pipe.predict(X_gas[va])
    naive_f1 = round(float(f1_score(y, naive_preds, average="macro")), 4)

    res_raw4 = evaluate_5fold_group_cv(win_df, splits, "svm_rbf", feature_mode="raw_4")
    res_gas15 = evaluate_5fold_group_cv(win_df, splits, "svm_rbf", feature_mode="gas_15")
    res_dht = evaluate_5fold_group_cv(win_df, splits, "svm_rbf", feature_mode="gas_15_dht11")

    lda_gas = evaluate_5fold_group_cv(win_df, splits, "shrinkage_lda", feature_mode="gas_15")
    lda_dht = evaluate_5fold_group_cv(win_df, splits, "shrinkage_lda", feature_mode="gas_15_dht11")
    et_gas = evaluate_5fold_group_cv(win_df, splits, "extra_trees", feature_mode="gas_15")
    et_dht = evaluate_5fold_group_cv(win_df, splits, "extra_trees", feature_mode="gas_15_dht11")

    return {
        "naive_random_split_svm_f1": naive_f1,
        "raw_4mq_group_cv_svm_f1": res_raw4["window_macro_f1"],
        "raw_4mq_group_cv_svm_session_acc": res_raw4["session_acc"],
        "gas_only_f1": res_gas15["window_macro_f1"],
        "gas_only_session_acc": res_gas15["session_acc"],
        "with_dht11_f1": res_dht["window_macro_f1"],
        "with_dht11_session_acc": res_dht["session_acc"],
        "by_model_dht11": {
            "svm_rbf": {"gas_only_f1": res_gas15["window_macro_f1"], "with_dht11_f1": res_dht["window_macro_f1"]},
            "shrinkage_lda": {"gas_only_f1": lda_gas["window_macro_f1"], "with_dht11_f1": lda_dht["window_macro_f1"]},
            "extra_trees": {"gas_only_f1": et_gas["window_macro_f1"], "with_dht11_f1": et_dht["window_macro_f1"]},
        },
        "note": (
            "Random row-level splitting leaks adjacent 1-second samples across train and test. "
            "DHT11 is excluded from production features despite any apparent CV gain because Day 2 Kardus "
            "sessions occurred at 50-52 C, creating cross-day shortcut learning that fails in air-conditioned rooms."
        ),
    }


def generate_stage2_plots(
    models_out: list[dict],
    ablation: dict,
    projections: dict,
    win_df: pd.DataFrame,
    best_model: dict,
    svm_model: dict,
) -> None:
    """Render 4 Stage 2 presentation charts following Hallmark data-viz and antislop-ui discipline."""
    apply_chart_tokens()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Chart 5: Model comparison leaderboard (horizontal bars from 0%, focal accent on top model).
    sorted_m = sorted(models_out, key=lambda d: (d["window_macro_f1"], d["session_acc"]), reverse=True)
    names = [m["name"] for m in sorted_m]
    y_pos = np.arange(len(sorted_m))
    f1_vals = [100.0 * m["window_macro_f1"] for m in sorted_m]
    sess_vals = [100.0 * m["session_acc"] for m in sorted_m]
    loso_vals = [100.0 * m["loso_session_acc"] for m in sorted_m]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=180, sharey=True)
    fig.text(
        0.045, 0.94,
        f"{sorted_m[0]['name']} memimpin evaluasi 5-Fold Group CV pada 15 fitur gas murni",
        fontsize=13.5, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.045, 0.896,
        "Semua 6 model diuji pada partisi 25 sesi yang identik tanpa DHT11. Warna amber menandai model peringkat pertama.",
        fontsize=9.5, color=THEME["muted"],
    )

    colors_bar = [THEME["accent"] if i == 0 else ("#60A5FA" if m["is_baseline"] else "#475569") for i, m in enumerate(sorted_m)]
    ax1.barh(y_pos, f1_vals, height=0.54, color=colors_bar)
    for i, (v, m) in enumerate(zip(f1_vals, sorted_m)):
        tag = " (Baseline)" if m["is_baseline"] else ""
        ax1.text(v + 1.4, y_pos[i], f"{v:.1f}%{tag}", va="center", ha="left", fontsize=9.2, color=THEME["ink"])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, color=THEME["ink"], fontsize=9.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Persentase (mulai 0%)")
    ax1.set_title("Window Macro-F1 (5-Fold StratifiedGroupKFold)", pad=10)
    style_axes_hairline(ax1, grid_axis="x", n_ticks=5)

    bar_h = 0.34
    ax2.barh(y_pos - bar_h / 2, sess_vals, height=bar_h, color="#60A5FA", label="5-Fold Group CV (x/25 sesi)")
    ax2.barh(y_pos + bar_h / 2, loso_vals, height=bar_h, color=THEME["accent"], label="LOSO 25-Fold (x/25 sesi)")
    for i, (v5, vl, m) in enumerate(zip(sess_vals, loso_vals, sorted_m)):
        ax2.text(v5 + 1.4, y_pos[i] - bar_h / 2, f"{v5:.0f}% ({m['session_correct']}/25)", va="center", fontsize=8.6, color=THEME["ink"])
        ax2.text(vl + 1.4, y_pos[i] + bar_h / 2, f"{vl:.0f}% ({m['loso_session_correct']}/25)", va="center", fontsize=8.6, color=THEME["muted"])
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("Akurasi level sesi (mulai 0%)")
    ax2.set_title("Ketepatan tebak sesi utuh (5-Fold vs LOSO)", pad=10)
    style_axes_hairline(ax2, grid_axis="x", n_ticks=5)

    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper left", bbox_to_anchor=(0.56, 0.878), ncol=2, frameon=False, fontsize=9.0, labelcolor=THEME["muted"])
    fig.subplots_adjust(left=0.19, right=0.975, top=0.77, bottom=0.11, wspace=0.10)
    fig.savefig(PLOTS_DIR / "05_model_comparison_leaderboard.png", facecolor=THEME["bg"])
    plt.close(fig)

    # Chart 6: Dark-slate native confusion matrices (WCAG AA contrast on every cell).
    from matplotlib.colors import LinearSegmentedColormap
    dark_cmap = LinearSegmentedColormap.from_list("scentinel_cm", ["#162033", "#1E3A5F", "#2563EB", "#60A5FA"])

    challenger = best_model if not best_model["is_baseline"] else sorted_m[1]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.9), dpi=180)
    fig.text(
        0.055, 0.94,
        f"Matriks konfusi level sesi: {svm_model['name']} vs {challenger['name']}",
        fontsize=13.5, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.055, 0.896,
        "Evaluasi 5-Fold StratifiedGroupKFold (25 sesi). Diagonal menunjukkan jumlah sesi yang ditebak tepat pada uji tak terlihat.",
        fontsize=9.5, color=THEME["muted"],
    )

    disp_labels = [CLASS_LABELS_DISPLAY[c] for c in CLASSES]
    for ax, mod in zip(axes, [svm_model, challenger]):
        cm = np.array(mod["confusion_matrix_session"])
        ax.imshow(cm, cmap=dark_cmap, vmin=0, vmax=5)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(disp_labels, color=THEME["ink"], fontsize=9.6)
        ax.set_yticklabels(disp_labels, color=THEME["ink"], fontsize=9.6)
        ax.set_xlabel("Prediksi model")
        ax.set_ylabel("Kelas aktual")
        ax.set_title(
            f"{mod['name']} ({mod['session_correct']}/25 sesi, Window F1 {100*mod['window_macro_f1']:.1f}%)",
            pad=12,
        )
        for r in range(5):
            for c in range(5):
                val = int(cm[r, c])
                txt_col = "#0F172A" if val >= 4 else (THEME["ink"] if val > 0 else "#475569")
                ax.text(c, r, str(val), ha="center", va="center", fontsize=12.5, fontweight="bold" if val > 0 else "normal", color=txt_col)
        # Subtle cell gridlines for tabular clarity.
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which="minor", color=THEME["rule"], linestyle="-", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(THEME["rule"])
            spine.set_linewidth(0.8)

    fig.subplots_adjust(left=0.08, right=0.96, top=0.79, bottom=0.12, wspace=0.25)
    fig.savefig(PLOTS_DIR / "06_confusion_matrices_svm_vs_best.png", facecolor=THEME["bg"])
    plt.close(fig)

    # Chart 7: Unsupervised PCA vs Supervised Shrinkage LDA 2D cluster projection.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.0), dpi=180)
    fig.text(
        0.055, 0.94,
        "Proyeksi 2D membuktikan Shrinkage LDA memisahkan 5 kelas lebih tegas dibanding PCA",
        fontsize=13.5, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.055, 0.896,
        "PCA (tanpa label) didominasi variasi kepekatan asap di PC1, sedangkan LDA (terawasi) memisahkan sidik jari kimia antar kelas.",
        fontsize=9.4, color=THEME["muted"],
    )

    pca_df = pd.DataFrame(projections["pca"])
    lda_df = pd.DataFrame(projections["lda"])
    markers = ["o", "s", "^", "D", "v"]
    for c_idx, c in enumerate(CLASSES):
        p_sub = pca_df[pca_df["label"] == c]
        l_sub = lda_df[lda_df["label"] == c]
        ax1.scatter(p_sub["x"], p_sub["y"], s=22, alpha=0.75, color=CLASS_COLORS[c], marker=markers[c_idx], edgecolors="none", label=CLASS_LABELS_DISPLAY[c])
        ax2.scatter(l_sub["x"], l_sub["y"], s=22, alpha=0.75, color=CLASS_COLORS[c], marker=markers[c_idx], edgecolors="none", label=CLASS_LABELS_DISPLAY[c])

    ax1.set_title(f"PCA 2D (PC1 {projections['pca_var_pct'][0]:.1f}% + PC2 {projections['pca_var_pct'][1]:.1f}% variansi)", pad=10)
    ax1.set_xlabel("PC1 (gradien konsentrasi & amplitudo)")
    ax1.set_ylabel("PC2 (komposisi gas)")
    style_axes_hairline(ax1, grid_axis="both", n_ticks=4)

    ax2.set_title("Shrinkage LDA 2D (proyeksi diskriminan terawasi)", pad=10)
    ax2.set_xlabel("LD1 (sumbu pemisah utama)")
    ax2.set_ylabel("LD2 (sumbu pemisah kedua)")
    style_axes_hairline(ax2, grid_axis="both", n_ticks=4)

    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.052, 0.876), ncol=5, frameon=False, fontsize=9.2, labelcolor=THEME["muted"], markerscale=1.4)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.77, bottom=0.11, wspace=0.20)
    fig.savefig(PLOTS_DIR / "07_pca_vs_lda_2d_projection.png", facecolor=THEME["bg"])
    plt.close(fig)

    # Chart 8: Top 10 OOF Permutation Feature Importance + Leakage & Ablation Proof.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=180)
    fig.text(
        0.045, 0.94,
        "Fitur rasio dan normalisasi L2 mendominasi prediksi, split acak menggelembungkan akurasi",
        fontsize=13.2, fontweight="bold", color=THEME["ink"],
    )
    fig.text(
        0.045, 0.896,
        f"Kiri: 10 fitur paling berpengaruh pada {best_model['name']} (Permutation Importance OOF). Kanan: uji kebocoran split acak dan ablasi fitur pada SVM.",
        fontsize=9.3, color=THEME["muted"],
    )

    top10 = best_model["feature_importance"][:10]
    f_names = [d["feature"] for d in top10]
    f_scores = [max(0.0, d["score"]) for d in top10]
    y_f = np.arange(len(f_names))
    bar_c1 = [THEME["accent"] if i < 3 else "#60A5FA" for i in range(len(f_names))]
    ax1.barh(y_f, f_scores, height=0.58, color=bar_c1)
    for i, sc in enumerate(f_scores):
        ax1.text(sc + 0.004, y_f[i], f"{sc:.3f}", va="center", fontsize=8.8, color=THEME["ink"])
    ax1.set_yticks(y_f)
    ax1.set_yticklabels(f_names, color=THEME["ink"], fontsize=9.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(f_scores) * 1.25 + 0.02)
    ax1.set_xlabel("Penurunan Macro-F1 saat fitur diacak (mulai 0)")
    ax1.set_title(f"10 fitur paling penting ({best_model['name']})", pad=10)
    style_axes_hairline(ax1, grid_axis="x", n_ticks=4)

    ab_labels = [
        "Split acak baris\n(Bocor / tidak sah)",
        "Group CV:\n4 MQ mentah saja",
        "Group CV:\n15 fitur gas (final)",
        "Group CV:\n15 gas + DHT11",
    ]
    ab_vals = [
        100.0 * ablation["naive_random_split_svm_f1"],
        100.0 * ablation["raw_4mq_group_cv_svm_f1"],
        100.0 * ablation["gas_only_f1"],
        100.0 * ablation["with_dht11_f1"],
    ]
    ab_cols = [THEME["danger"], "#64748B", THEME["accent"], "#60A5FA"]
    y_a = np.arange(len(ab_labels))
    ax2.barh(y_a, ab_vals, height=0.52, color=ab_cols)
    for i, v in enumerate(ab_vals):
        ax2.text(v + 1.4, y_a[i], f"{v:.1f}%", va="center", fontsize=9.4, color=THEME["ink"])
    ax2.set_yticks(y_a)
    ax2.set_yticklabels(ab_labels, color=THEME["ink"], fontsize=9.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 115)
    ax2.set_xlabel("Window Macro-F1 SVM (mulai 0%)")
    ax2.set_title("Bukti kebocoran split acak dan ablasi fitur", pad=10)
    style_axes_hairline(ax2, grid_axis="x", n_ticks=5)

    fig.subplots_adjust(left=0.14, right=0.975, top=0.79, bottom=0.12, wspace=0.40)
    fig.savefig(PLOTS_DIR / "08_feature_importance_and_ablation.png", facecolor=THEME["bg"])
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    win_df = pd.read_csv(OUTPUT_DIR / "window_features.csv")
    y = win_df["class_label"].map(CLASS_TO_IDX).to_numpy()
    groups = win_df["session_id"].to_numpy()

    # Deterministic 5-fold StratifiedGroupKFold (5 sessions/class -> exactly 1 unseen session/class per fold).
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(win_df, y, groups))

    fold_map = {}
    for f_idx, (_, va_idx) in enumerate(splits):
        val_sids = sorted(int(s) for s in np.unique(groups[va_idx]))
        fold_map[f"fold_{f_idx + 1}"] = val_sids
    with open(OUTPUT_DIR / "cv_folds.json", "w", encoding="utf-8") as fp:
        json.dump(fold_map, fp, indent=2)

    model_specs = [
        ("svm_rbf", "SVM (RBF)", "Kernel Margin", True),
        ("shrinkage_lda", "Shrinkage LDA", "Linear Discriminant", False),
        ("extra_trees", "Extra Trees", "Bagging Ensemble", False),
        ("random_forest", "Random Forest", "Bagging Ensemble", False),
        ("xgboost", "XGBoost (Shallow)", "Gradient Boosting", False),
        ("soft_voting", "Soft Voting (SVM+LDA+ET)", "Hybrid Ensemble", False),
    ]

    v0_prod = compute_fold_v0(win_df)
    X_prod = build_feature_matrix(win_df, v0_prod, mode="gas_15")

    df_24 = win_df[win_df["session_id"] != 20].reset_index(drop=True)
    y_24 = df_24["class_label"].map(CLASS_TO_IDX).to_numpy()
    g_24 = df_24["session_id"].to_numpy()
    splits_24 = list(StratifiedGroupKFold(n_splits=4).split(df_24, y_24, g_24))

    models_out = []
    prod_models = {}

    for mid, mname, mfam, is_base in model_specs:
        print(f"Evaluating {mname}...")
        cv5 = evaluate_5fold_group_cv(win_df, splits, mid, feature_mode="gas_15", compute_perm=True)
        modal_c = max(set(cv5["chosen_C"]), key=cv5["chosen_C"].count) if cv5["chosen_C"] else None
        loso = evaluate_loso(win_df, mid, modal_c=modal_c)
        sens24 = evaluate_5fold_group_cv(df_24, splits_24, mid, feature_mode="gas_15", compute_perm=False)

        prod_m, prod_info = fit_model_by_id(mid, X_prod, y, groups)
        lat_ms = benchmark_single_inference_ms(prod_m, X_prod)
        prod_models[mid] = prod_m
        joblib.dump(
            {"model": prod_m, "v0_mv": v0_prod, "classes": CLASSES, "feature_names": FEATURE_NAMES},
            MODELS_DIR / f"{mid}.joblib",
        )

        entry = {
            "id": mid,
            "name": mname,
            "family": mfam,
            "is_baseline": is_base,
            "window_macro_f1": cv5["window_macro_f1"],
            "window_balanced_acc": cv5["window_balanced_acc"],
            "session_acc": cv5["session_acc"],
            "session_correct": cv5["session_correct"],
            "session_total": cv5["session_total"],
            "brier_score": cv5["brier_score"],
            "latency_ms": lat_ms,
            "loso_window_macro_f1": loso["loso_window_macro_f1"],
            "loso_session_acc": loso["loso_session_acc"],
            "loso_session_correct": loso["loso_session_correct"],
            "curated_24_window_macro_f1": sens24["window_macro_f1"],
            "curated_24_session_acc": sens24["session_acc"],
            "confusion_matrix_window": cv5["confusion_matrix_window"],
            "confusion_matrix_session": cv5["confusion_matrix_session"],
            "feature_importance": cv5["feature_importance"],
            "misclassified_sessions": [d for d in cv5["session_details"] if not d["correct"]],
            "nested_selected_C": cv5["chosen_C"] if cv5["chosen_C"] else None,
        }
        models_out.append(entry)

    print("Running leakage & DHT11 ablation study...")
    ablation = run_leakage_and_ablation(win_df, splits)

    print("Calibrating OOD Mahalanobis threshold & 2D PCA/LDA projections...")
    ood_cfg = compute_oof_ood_mahalanobis(win_df, splits)

    # Radar centroids (regularized L2 mean per class clipped to [0, 1]).
    radar_centroids = {}
    for c in CLASSES:
        sub = win_df[win_df["class_label"] == c][["l2_mq2", "l2_mq5", "l2_mq7", "l2_mq8"]].mean()
        radar_centroids[c] = {
            "mq2": round(float(np.clip(sub["l2_mq2"], 0.0, 1.0)), 4),
            "mq5": round(float(np.clip(sub["l2_mq5"], 0.0, 1.0)), 4),
            "mq7": round(float(np.clip(sub["l2_mq7"], 0.0, 1.0)), 4),
            "mq8": round(float(np.clip(sub["l2_mq8"], 0.0, 1.0)), 4),
        }

    # 2D PCA & 2D Shrinkage LDA projections + linear transform weights for live browser crosshair & inference.
    scaler_proj = StandardScaler().fit(X_prod)
    Z_prod = scaler_proj.transform(X_prod)
    pca_2d = PCA(n_components=2, random_state=42).fit(Z_prod)
    Z_pca = pca_2d.transform(Z_prod)

    lda_full = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z_prod, y)
    # solver='eigen' transform computes Z @ scalings_[:, :2]; Z_prod is already zero-centered by StandardScaler.
    lda_proj = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=2).fit(Z_prod, y)
    Z_lda = lda_proj.transform(Z_prod)
    lda_comp = np.real(lda_proj.scalings_[:, :2]).T

    proj_step = 2
    pca_pts = [
        {"x": round(float(Z_pca[i, 0]), 4), "y": round(float(Z_pca[i, 1]), 4), "label": str(win_df["class_label"].iloc[i]), "session_id": int(win_df["session_id"].iloc[i])}
        for i in range(0, len(win_df), proj_step)
    ]
    lda_pts = [
        {"x": round(float(Z_lda[i, 0]), 4), "y": round(float(Z_lda[i, 1]), 4), "label": str(win_df["class_label"].iloc[i]), "session_id": int(win_df["session_id"].iloc[i])}
        for i in range(0, len(win_df), proj_step)
    ]

    projections = {
        "pca": pca_pts,
        "lda": lda_pts,
        "pca_var_pct": [round(100.0 * float(v), 2) for v in pca_2d.explained_variance_ratio_],
        "lda_transform": {
            "v0_mv": [round(float(v), 3) for v in v0_prod],
            "mean": [round(float(v), 6) for v in scaler_proj.mean_],
            "scale": [round(float(v), 6) for v in scaler_proj.scale_],
            "components": [[round(float(v), 6) for v in row] for row in lda_comp],
            "xbar": [round(float(v), 6) for v in Z_prod.mean(axis=0)],
        },
    }

    # Export lightweight browser-runnable Shrinkage LDA linear classifier weights for zero-latency fallback.
    browser_lda = {
        "classes": CLASSES,
        "v0_mv": [round(float(v), 3) for v in v0_prod],
        "scaler_mean": [round(float(v), 6) for v in scaler_proj.mean_],
        "scaler_scale": [round(float(v), 6) for v in scaler_proj.scale_],
        "coef": [[round(float(v), 6) for v in row] for row in lda_full.coef_],
        "intercept": [round(float(v), 6) for v in lda_full.intercept_],
    }
    with open(MODELS_DIR / "shrinkage_lda_browser.json", "w", encoding="utf-8") as fp:
        json.dump(browser_lda, fp, indent=2)

    best_model = max(models_out, key=lambda d: (d["window_macro_f1"], d["session_acc"]))
    svm_model = next(m for m in models_out if m["id"] == "svm_rbf")

    eval_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cv_protocol": "5-Fold StratifiedGroupKFold (groups=session_id, 1 unseen session/class/fold) + 25-Fold LOSO + 4-Fold Inner Nested CV",
        "classes": CLASSES,
        "feature_names": FEATURE_NAMES,
        "v0_production_mv": {c: round(float(v), 2) for c, v in zip(["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv"], v0_prod)},
        "cv_folds": fold_map,
        "recommended_model_id": best_model["id"],
        "models": models_out,
        "ablation": ablation,
        "radar_centroids": radar_centroids,
        "projections": projections,
        "ood_config": ood_cfg,
        "demo_guard_config": {
            "activity_gate_mv": 350.0,
            "ema_alpha": 0.30,
            "hysteresis_delta_p": 0.15,
            "min_confidence": 0.55,
            "dwell_time_ticks": 3,
            "ambiguous_max_prob": 0.50,
            "ambiguous_norm_entropy": 0.75,
        },
    }

    with open(OUTPUT_DIR / "evaluation_report.json", "w", encoding="utf-8") as fp:
        json.dump(eval_report, fp, indent=2, ensure_ascii=False)

    print("Generating Stage 2 HD presentation plots...")
    generate_stage2_plots(models_out, ablation, projections, win_df, best_model, svm_model)

    print("\n=== STAGE 2 BENCHMARK SUMMARY (5-Fold Group CV / LOSO) ===")
    for m in sorted(models_out, key=lambda d: d["window_macro_f1"], reverse=True):
        print(
            f"  {m['name']:26s} | Win-F1={100*m['window_macro_f1']:5.1f}% | "
            f"BalAcc={100*m['window_balanced_acc']:5.1f}% | Sess5F={m['session_correct']:2d}/25 ({100*m['session_acc']:5.1f}%) | "
            f"LOSO={m['loso_session_correct']:2d}/25 ({100*m['loso_session_acc']:5.1f}%) | "
            f"Cur24={100*m['curated_24_window_macro_f1']:5.1f}% | Brier={m['brier_score']:.3f} | {m['latency_ms']:.2f}ms"
        )
        if m["misclassified_sessions"]:
            wrong = [(d["filename"], f"{d['true_label']}->{d['pred_label']}({d['confidence']:.2f})") for d in m["misclassified_sessions"]]
            print(f"     misclassified: {wrong}")
    print("\n=== ABLATION & LEAKAGE CHECK (SVM) ===")
    print(f"  Naive random row split F1 : {100*ablation['naive_random_split_svm_f1']:.1f}%")
    print(f"  Group CV 4 raw MQ only F1 : {100*ablation['raw_4mq_group_cv_svm_f1']:.1f}% (Sess {100*ablation['raw_4mq_group_cv_svm_session_acc']:.0f}%)")
    print(f"  Group CV 15 gas feat   F1 : {100*ablation['gas_only_f1']:.1f}% (Sess {100*ablation['gas_only_session_acc']:.0f}%)")
    print(f"  Group CV 15 gas+DHT11  F1 : {100*ablation['with_dht11_f1']:.1f}% (Sess {100*ablation['with_dht11_session_acc']:.0f}%)")
    print(f"  OOD Mahalanobis p95/p97   : {ood_cfg['threshold_p95']} / {ood_cfg['threshold_p97']} (median={ood_cfg['oof_median_dist']})")


if __name__ == "__main__":
    main()
