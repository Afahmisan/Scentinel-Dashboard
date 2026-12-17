"""Shared configuration for Scentinel E-Nose pipeline."""
from pathlib import Path

ROOT_DIR = Path(r"e:\study\notes\IOT")
DATA_DIR = ROOT_DIR / "data" / "Dataset Final"
OUTPUT_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = OUTPUT_DIR / "models"

CLASSES = ["netral", "dupa", "rokok", "tissue", "kardus"]
CLASS_LABELS_DISPLAY = {
    "netral": "Netral",
    "dupa": "Dupa",
    "rokok": "Rokok",
    "tissue": "Tissue",
    "kardus": "Kardus",
}

# Five latest files per class; skips exact MD5 duplicate Rokok/1.csv==2.csv.
SELECTED_FILES = {
    "netral": ("Netral", ["2.csv", "3.csv", "4.csv", "5.csv", "6.csv"]),
    "dupa": ("Dupa", ["dataset_session_19.csv", "dataset_session_20.csv", "dataset_session_22.csv", "4.csv", "5.csv"]),
    "rokok": ("Rokok", ["4.csv", "5.csv", "6.csv", "7.csv", "8.csv"]),
    "tissue": ("Tissue", ["1.csv", "2.csv", "3.csv", "4.csv", "5.csv"]),
    "kardus": ("Kardus", ["1.csv", "2.csv", "3.csv", "4.csv", "5.csv"]),
}

CORE_SENSORS = ["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv"]
SENSOR_SHORT = ["mq2", "mq5", "mq7", "mq8"]
STATUS_COLS = ["mq2_status", "mq5_status", "mq7_status", "mq8_status"]

# 5V rail used for MQ voltage-divider Rs conversion; 400 mV sits between Netral max (271) and smoke min (461).
VC_MV = 5000.0
MA_WINDOW = 3
EMA_FAST_ALPHA = 0.35
EMA_SLOW_ALPHA = 0.08
SIGMA0_L2 = 50.0
TAU_EXP_MV = 400.0
WIN_SIZE = 10
WIN_STRIDE_TRAIN = 5
GAP_WARN_SEC = 3.0
GAP_SPLIT_SEC = 15.0

# Dark slate tokens aligned with WCAG AA contrast and Scentinel dashboard theme.
THEME = {
    "bg": "#0F172A",
    "card": "#162033",
    "elevated": "#253248",
    "rule": "#334155",
    "ink": "#F0F0F0",
    "muted": "#94A3B8",
    "subtle": "#64748B",
    "accent": "#F59E0B",
    "ok": "#4ADE80",
    "warn": "#FB923C",
    "danger": "#F87171",
}

# Restrained dark-ground series tokens (lower chroma, lifted lightness).
CLASS_COLORS = {
    "netral": "#64748B",
    "dupa": "#F59E0B",
    "rokok": "#F87171",
    "tissue": "#38BDF8",
    "kardus": "#C084FC",
}

SENSOR_COLORS = {
    "mq2_mv": "#60A5FA",
    "mq5_mv": "#F59E0B",
    "mq7_mv": "#F87171",
    "mq8_mv": "#2DD4BF",
}

# 15 concentration-invariant features; kinetic EMA diffs dropped after CV ablation showed noise dilution.
FEATURE_NAMES = [
    "dv_frac_mq2", "dv_frac_mq5", "dv_frac_mq7", "dv_frac_mq8",
    "l2_mq2", "l2_mq5", "l2_mq7", "l2_mq8",
    "dv_l2_norm",
    "log_rs_mq2_mq7", "log_rs_mq8_mq5", "log_rs_mq2_mq8",
    "log_rs_mq7_mq5", "log_rs_mq2_mq5", "log_rs_mq7_mq8",
]

RS_PAIRS = [
    ("mq2", "mq7", 0, 2),
    ("mq8", "mq5", 3, 1),
    ("mq2", "mq8", 0, 3),
    ("mq7", "mq5", 2, 1),
    ("mq2", "mq5", 0, 1),
    ("mq7", "mq8", 2, 3),
]
