"""
Feature analysis and model-preparation audit for the
AI-Based Adaptive Sign Language Recognition Agent.

Loads the three extracted MediaPipe landmark feature CSV files:
  - outputs/features/landmarks_train.csv
  - outputs/features/landmarks_validation.csv
  - outputs/features/landmarks_test.csv

Performs comprehensive schema, class-balance, hand-detection, zero-padding,
coordinate-range, label-consistency, and data-quality checks. Saves reports
and charts under reports/feature_analysis/ without modifying any existing
scripts, manifests, feature CSVs, reports, or dataset images.

Run from the project root using the project's virtual environment:
    .\\.venv\\Scripts\\python.exe src/preprocessing/analyze_landmark_features.py
"""

from pathlib import Path
import string

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so charts save cleanly without a GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Resolve paths relative to the project root (src/preprocessing/analyze_landmark_features.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = PROJECT_ROOT / "outputs" / "features"
ANALYSIS_DIR = PROJECT_ROOT / "reports" / "feature_analysis"
PLOTS_DIR = ANALYSIS_DIR / "plots"

# Input feature CSVs paired with expected row counts from clean manifests
SPLIT_CONFIGS = [
    ("Training", FEATURES_DIR / "landmarks_train.csv", 18054),
    ("Validation", FEATURES_DIR / "landmarks_validation.csv", 2470),
    ("Testing", FEATURES_DIR / "landmarks_test.csv", 4561),
]

# Expected schema definition
META_COLUMNS = ["image_path", "label", "hand1_present", "hand2_present"]
HAND1_COLUMNS = [f"feature_{i:03d}" for i in range(1, 64)]
HAND2_COLUMNS = [f"feature_{i:03d}" for i in range(64, 127)]
FEATURE_COLUMNS = HAND1_COLUMNS + HAND2_COLUMNS
EXPECTED_COLUMNS = META_COLUMNS + FEATURE_COLUMNS
EXPECTED_LABELS = set(string.ascii_uppercase)

# Coordinate column groups for x, y, z inspection (21 landmarks per hand)
HAND1_X_COLS = [HAND1_COLUMNS[i] for i in range(0, 63, 3)]
HAND1_Y_COLS = [HAND1_COLUMNS[i] for i in range(1, 63, 3)]
HAND1_Z_COLS = [HAND1_COLUMNS[i] for i in range(2, 63, 3)]
HAND2_X_COLS = [HAND2_COLUMNS[i] for i in range(0, 63, 3)]
HAND2_Y_COLS = [HAND2_COLUMNS[i] for i in range(1, 63, 3)]
HAND2_Z_COLS = [HAND2_COLUMNS[i] for i in range(2, 63, 3)]

# Output report paths
SUMMARY_REPORT = ANALYSIS_DIR / "feature_analysis_summary.txt"
CLASS_DIST_CSV = ANALYSIS_DIR / "class_distribution.csv"
HAND_DIST_CSV = ANALYSIS_DIR / "hand_detection_distribution.csv"
FEATURE_STATS_CSV = ANALYSIS_DIR / "feature_statistics.csv"
QUALITY_REPORT = ANALYSIS_DIR / "data_quality_report.txt"


def classify_hand_state(df: pd.DataFrame) -> pd.Series:
    """Label each row as 'no_hand', 'one_hand', 'two_hands', or 'invalid_state'."""
    h1 = df["hand1_present"]
    h2 = df["hand2_present"]
    conditions = [
        (h1 == 0) & (h2 == 0),
        (h1 == 1) & (h2 == 0),
        (h1 == 1) & (h2 == 1),
    ]
    choices = ["no_hand", "one_hand", "two_hands"]
    return pd.Series(
        np.select(conditions, choices, default="invalid_state"),
        index=df.index,
    )


def load_and_validate_schema(
    split_name: str,
    csv_path: Path,
    expected_rows: int,
) -> tuple[pd.DataFrame, dict]:
    """Load one feature CSV and verify row count, column names, and data types."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    actual_cols = list(df.columns)
    cols_match = actual_cols == EXPECTED_COLUMNS
    rows_match = len(df) == expected_rows

    # Check data types
    meta_dtypes = {col: str(df[col].dtype) for col in META_COLUMNS if col in df.columns}
    feature_dtypes = {str(df[col].dtype) for col in FEATURE_COLUMNS if col in df.columns}
    all_features_numeric = all(
        pd.api.types.is_numeric_dtype(df[col]) for col in FEATURE_COLUMNS if col in df.columns
    )
    flags_valid_binary = True
    for flag_col in ["hand1_present", "hand2_present"]:
        if flag_col in df.columns:
            unique_vals = set(df[flag_col].dropna().unique().tolist())
            if not unique_vals.issubset({0, 1}):
                flags_valid_binary = False
        else:
            flags_valid_binary = False

    # Add helper column in memory only (does not modify the CSV on disk)
    df = pd.concat([df, classify_hand_state(df).rename("hand_state")], axis=1)

    info = {
        "split": split_name,
        "path": csv_path.relative_to(PROJECT_ROOT).as_posix(),
        "actual_rows": len(df),
        "expected_rows": expected_rows,
        "rows_match": rows_match,
        "actual_cols": len(actual_cols),
        "expected_cols": len(EXPECTED_COLUMNS),
        "cols_match": cols_match,
        "meta_dtypes": meta_dtypes,
        "feature_dtypes": sorted(feature_dtypes),
        "all_features_numeric": all_features_numeric,
        "flags_valid_binary": flags_valid_binary,
    }
    return df, info


def audit_values_and_padding(split_name: str, df: pd.DataFrame) -> dict:
    """Check missing/infinite values, zero-padding rules, hand ordering, and ranges."""
    feature_values = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    h1_values = df[HAND1_COLUMNS].to_numpy(dtype=np.float64)
    h2_values = df[HAND2_COLUMNS].to_numpy(dtype=np.float64)

    # Missing values across entire DataFrame and feature columns
    meta_missing = int(df[META_COLUMNS].isna().sum().sum())
    feature_nan = int(np.isnan(feature_values).sum())
    feature_pos_inf = int(np.isposinf(feature_values).sum())
    feature_neg_inf = int(np.isneginf(feature_values).sum())

    # Check hand presence & zero-padding invariants
    no_hand_mask = (df["hand1_present"] == 0) & (df["hand2_present"] == 0)
    one_hand_mask = (df["hand1_present"] == 1) & (df["hand2_present"] == 0)
    two_hand_mask = (df["hand1_present"] == 1) & (df["hand2_present"] == 1)
    invalid_state_mask = (df["hand1_present"] == 0) & (df["hand2_present"] == 1)

    no_hand_nonzero = int(np.any(feature_values[no_hand_mask] != 0.0, axis=1).sum())
    one_hand_h2_nonzero = int(np.any(h2_values[one_hand_mask] != 0.0, axis=1).sum())
    one_hand_h1_all_zero = int(np.all(h1_values[one_hand_mask] == 0.0, axis=1).sum())
    two_hand_h1_all_zero = int(np.all(h1_values[two_hand_mask] == 0.0, axis=1).sum())
    two_hand_h2_all_zero = int(np.all(h2_values[two_hand_mask] == 0.0, axis=1).sum())

    # Verify deterministic left-to-right wrist X ordering for 2-hand samples
    two_hand_wrist_x1 = df.loc[two_hand_mask, "feature_001"].to_numpy(dtype=np.float64)
    two_hand_wrist_x2 = df.loc[two_hand_mask, "feature_064"].to_numpy(dtype=np.float64)
    ordering_violations = int((two_hand_wrist_x1 > two_hand_wrist_x2).sum())

    # Check normalized X, Y ranges (MediaPipe typically returns ~[0, 1], slightly outside at borders)
    h1_xy_present = df.loc[df["hand1_present"] == 1, HAND1_X_COLS + HAND1_Y_COLS].to_numpy(dtype=np.float64)
    h2_xy_present = df.loc[df["hand2_present"] == 1, HAND2_X_COLS + HAND2_Y_COLS].to_numpy(dtype=np.float64)
    all_xy_present = np.concatenate([h1_xy_present.ravel(), h2_xy_present.ravel()])

    xy_outside_01 = int(((all_xy_present < 0.0) | (all_xy_present > 1.0)).sum())
    xy_extreme = int(((all_xy_present < -0.5) | (all_xy_present > 1.5)).sum())
    xy_total = int(all_xy_present.size)

    # Check Z ranges for present hands
    h1_z_present = df.loc[df["hand1_present"] == 1, HAND1_Z_COLS].to_numpy(dtype=np.float64)
    h2_z_present = df.loc[df["hand2_present"] == 1, HAND2_Z_COLS].to_numpy(dtype=np.float64)
    all_z_present = np.concatenate([h1_z_present.ravel(), h2_z_present.ravel()])

    # Check duplicate non-zero feature vectors within this split
    detected_df = df[df["hand1_present"] == 1]
    dup_feature_rows = int(detected_df.duplicated(subset=FEATURE_COLUMNS, keep=False).sum())

    return {
        "split": split_name,
        "meta_missing": meta_missing,
        "feature_nan": feature_nan,
        "feature_pos_inf": feature_pos_inf,
        "feature_neg_inf": feature_neg_inf,
        "invalid_hand_states": int(invalid_state_mask.sum()),
        "no_hand_count": int(no_hand_mask.sum()),
        "no_hand_nonzero_violations": no_hand_nonzero,
        "one_hand_h2_nonzero_violations": one_hand_h2_nonzero,
        "one_hand_h1_all_zero_violations": one_hand_h1_all_zero,
        "two_hand_h1_all_zero_violations": two_hand_h1_all_zero,
        "two_hand_h2_all_zero_violations": two_hand_h2_all_zero,
        "two_hand_ordering_violations": ordering_violations,
        "xy_total_values": xy_total,
        "xy_outside_0_1": xy_outside_01,
        "xy_outside_0_1_pct": (xy_outside_01 / xy_total * 100) if xy_total else 0.0,
        "xy_extreme_count": xy_extreme,
        "xy_min": float(np.min(all_xy_present)) if xy_total else 0.0,
        "xy_max": float(np.max(all_xy_present)) if xy_total else 0.0,
        "z_min": float(np.min(all_z_present)) if all_z_present.size else 0.0,
        "z_max": float(np.max(all_z_present)) if all_z_present.size else 0.0,
        "z_mean": float(np.mean(all_z_present)) if all_z_present.size else 0.0,
        "z_std": float(np.std(all_z_present)) if all_z_present.size else 0.0,
        "duplicate_detected_feature_rows": dup_feature_rows,
    }


def build_class_distribution_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build per-class distribution table covering all rows and detected-only rows."""
    all_labels = sorted({label for df in splits.values() for label in df["label"].astype(str).unique()})
    rows = []

    for label in all_labels:
        row = {"label": label}
        total_all = 0
        total_det = 0
        total_no_hand = 0

        for split_name, df in splits.items():
            sub = df[df["label"] == label]
            all_cnt = len(sub)
            det_cnt = int((sub["hand1_present"] == 1).sum())
            no_cnt = int((sub["hand_state"] == "no_hand").sum())
            det_pct = (det_cnt / all_cnt * 100) if all_cnt else 0.0

            row[f"{split_name}_total"] = all_cnt
            row[f"{split_name}_detected"] = det_cnt
            row[f"{split_name}_no_hand"] = no_cnt
            row[f"{split_name}_detect_pct"] = round(det_pct, 2)

            total_all += all_cnt
            total_det += det_cnt
            total_no_hand += no_cnt

        row["overall_total"] = total_all
        row["overall_detected"] = total_det
        row["overall_no_hand"] = total_no_hand
        row["overall_detect_pct"] = round((total_det / total_all * 100) if total_all else 0.0, 2)
        rows.append(row)

    return pd.DataFrame(rows)


def build_hand_detection_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build split-level and class-level hand-detection distribution table."""
    rows = []

    # Overall split rows
    for split_name, df in splits.items():
        total = len(df)
        no_hand = int((df["hand_state"] == "no_hand").sum())
        one_hand = int((df["hand_state"] == "one_hand").sum())
        two_hands = int((df["hand_state"] == "two_hands").sum())
        invalid = int((df["hand_state"] == "invalid_state").sum())

        rows.append(
            {
                "scope": "split",
                "split": split_name,
                "label": "ALL",
                "total": total,
                "one_hand": one_hand,
                "two_hands": two_hands,
                "no_hand": no_hand,
                "invalid_state": invalid,
                "one_hand_pct": round(one_hand / total * 100, 2) if total else 0.0,
                "two_hands_pct": round(two_hands / total * 100, 2) if total else 0.0,
                "no_hand_pct": round(no_hand / total * 100, 2) if total else 0.0,
                "detected_pct": round((one_hand + two_hands) / total * 100, 2) if total else 0.0,
            }
        )

    # Combined class-level rows (ALL splits)
    combined = pd.concat(list(splits.values()), ignore_index=True)
    for label in sorted(combined["label"].astype(str).unique()):
        sub = combined[combined["label"] == label]
        total = len(sub)
        no_hand = int((sub["hand_state"] == "no_hand").sum())
        one_hand = int((sub["hand_state"] == "one_hand").sum())
        two_hands = int((sub["hand_state"] == "two_hands").sum())
        invalid = int((sub["hand_state"] == "invalid_state").sum())

        rows.append(
            {
                "scope": "class_overall",
                "split": "ALL",
                "label": label,
                "total": total,
                "one_hand": one_hand,
                "two_hands": two_hands,
                "no_hand": no_hand,
                "invalid_state": invalid,
                "one_hand_pct": round(one_hand / total * 100, 2) if total else 0.0,
                "two_hands_pct": round(two_hands / total * 100, 2) if total else 0.0,
                "no_hand_pct": round(no_hand / total * 100, 2) if total else 0.0,
                "detected_pct": round((one_hand + two_hands) / total * 100, 2) if total else 0.0,
            }
        )

    # Per-split, per-class rows
    for split_name, df in splits.items():
        for label in sorted(df["label"].astype(str).unique()):
            sub = df[df["label"] == label]
            total = len(sub)
            no_hand = int((sub["hand_state"] == "no_hand").sum())
            one_hand = int((sub["hand_state"] == "one_hand").sum())
            two_hands = int((sub["hand_state"] == "two_hands").sum())
            invalid = int((sub["hand_state"] == "invalid_state").sum())

            rows.append(
                {
                    "scope": "class_by_split",
                    "split": split_name,
                    "label": label,
                    "total": total,
                    "one_hand": one_hand,
                    "two_hands": two_hands,
                    "no_hand": no_hand,
                    "invalid_state": invalid,
                    "one_hand_pct": round(one_hand / total * 100, 2) if total else 0.0,
                    "two_hands_pct": round(two_hands / total * 100, 2) if total else 0.0,
                    "no_hand_pct": round(no_hand / total * 100, 2) if total else 0.0,
                    "detected_pct": round((one_hand + two_hands) / total * 100, 2) if total else 0.0,
                }
            )

    return pd.DataFrame(rows)


def build_feature_statistics_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compute per-feature summary statistics across all combined rows AND on
    present-hand rows only (so zero-padding does not distort coordinate ranges).
    """
    combined = pd.concat(list(splits.values()), ignore_index=True)
    h1_present_mask = combined["hand1_present"] == 1
    h2_present_mask = combined["hand2_present"] == 1

    rows = []
    for idx, col in enumerate(FEATURE_COLUMNS):
        is_hand1 = idx < 63
        hand_name = "hand1" if is_hand1 else "hand2"
        local_idx = idx if is_hand1 else idx - 63
        landmark_id = local_idx // 3
        axis = ["x", "y", "z"][local_idx % 3]

        all_vals = combined[col].to_numpy(dtype=np.float64)
        present_mask = h1_present_mask if is_hand1 else h2_present_mask
        present_vals = combined.loc[present_mask, col].to_numpy(dtype=np.float64)

        pct_zeros_all = float((all_vals == 0.0).mean() * 100) if all_vals.size else 0.0
        rows.append(
            {
                "feature": col,
                "hand": hand_name,
                "landmark_id": landmark_id,
                "axis": axis,
                "all_min": float(np.min(all_vals)),
                "all_max": float(np.max(all_vals)),
                "all_mean": float(np.mean(all_vals)),
                "all_std": float(np.std(all_vals)),
                "all_median": float(np.median(all_vals)),
                "all_pct_zero": round(pct_zeros_all, 2),
                "present_count": int(present_vals.size),
                "present_min": float(np.min(present_vals)) if present_vals.size else np.nan,
                "present_max": float(np.max(present_vals)) if present_vals.size else np.nan,
                "present_mean": float(np.mean(present_vals)) if present_vals.size else np.nan,
                "present_std": float(np.std(present_vals)) if present_vals.size else np.nan,
                "present_q25": float(np.percentile(present_vals, 25)) if present_vals.size else np.nan,
                "present_median": float(np.median(present_vals)) if present_vals.size else np.nan,
                "present_q75": float(np.percentile(present_vals, 75)) if present_vals.size else np.nan,
            }
        )

    return pd.DataFrame(rows)


def analyze_imbalance(class_df: pd.DataFrame) -> dict:
    """Compute class imbalance metrics for all rows and detected-only rows."""
    metrics = {}
    for split_name in ["Training", "Validation", "Testing", "overall"]:
        for kind in ["total", "detected"]:
            col = f"{split_name}_{kind}"
            counts = class_df.set_index("label")[col]
            min_val = int(counts.min())
            max_val = int(counts.max())
            min_classes = sorted(counts[counts == min_val].index.tolist())
            max_classes = sorted(counts[counts == max_val].index.tolist())
            ratio = (max_val / min_val) if min_val > 0 else float("inf")
            metrics[f"{split_name}_{kind}"] = {
                "min": min_val,
                "max": max_val,
                "mean": float(counts.mean()),
                "std": float(counts.std()),
                "ratio": ratio,
                "min_classes": min_classes,
                "max_classes": max_classes,
            }
    return metrics


def check_label_consistency(splits: dict[str, pd.DataFrame]) -> dict:
    """Verify A-Z label sets match across splits and check whitespace/casing issues."""
    label_sets = {}
    anomalies = {}
    for split_name, df in splits.items():
        raw_labels = df["label"].astype(str)
        unique_set = set(raw_labels.unique().tolist())
        label_sets[split_name] = unique_set
        bad = sorted(lbl for lbl in unique_set if lbl not in EXPECTED_LABELS or lbl != lbl.strip())
        anomalies[split_name] = bad

    all_equal_az = all(label_sets[s] == EXPECTED_LABELS for s in splits)
    return {
        "label_sets_equal_az": all_equal_az,
        "anomalies": anomalies,
        "missing_by_split": {s: sorted(EXPECTED_LABELS - label_sets[s]) for s in splits},
        "extra_by_split": {s: sorted(label_sets[s] - EXPECTED_LABELS) for s in splits},
    }


def check_cross_split_feature_duplicates(splits: dict[str, pd.DataFrame]) -> int:
    """Count exact duplicate non-zero 126-D landmark vectors across different splits."""
    frames = []
    for split_name, df in splits.items():
        det = df.loc[df["hand1_present"] == 1, FEATURE_COLUMNS].copy()
        det["split"] = split_name
        frames.append(det)
    combined = pd.concat(frames, ignore_index=True)

    # Hash each row's raw float64 bytes to detect exact duplicate vectors quickly
    matrix = combined[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    keys = [row.tobytes() for row in matrix]
    grouped_splits = pd.Series(combined["split"].to_numpy()).groupby(keys).nunique()
    return int((grouped_splits > 1).sum())


def generate_plots(
    splits: dict[str, pd.DataFrame],
    class_df: pd.DataFrame,
    hand_df: pd.DataFrame,
) -> list[Path]:
    """Create and save analysis charts in reports/feature_analysis/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_plots: list[Path] = []
    labels = class_df["label"].tolist()
    x = np.arange(len(labels))

    # 1. Class distribution across splits (all samples vs detected-only)
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
    width = 0.27
    colors = {"Training": "#2b6cb0", "Validation": "#dd6b20", "Testing": "#2f855a"}

    for idx, split_name in enumerate(["Training", "Validation", "Testing"]):
        offset = (idx - 1) * width
        axes[0].bar(x + offset, class_df[f"{split_name}_total"], width, label=split_name, color=colors[split_name])
        axes[1].bar(x + offset, class_df[f"{split_name}_detected"], width, label=split_name, color=colors[split_name])

    axes[0].set_title("Class Distribution Across Splits (All Manifest Rows, Including No-Hand)")
    axes[0].set_ylabel("Image Count")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_title("Class Distribution Across Splits (Detected Hand Samples Only)")
    axes[1].set_xlabel("Alphabet Class")
    axes[1].set_ylabel("Sample Count")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    plot1 = PLOTS_DIR / "class_distribution_by_split.png"
    fig.savefig(plot1, dpi=150)
    plt.close(fig)
    saved_plots.append(plot1)

    # 2. Training detected-only class balance chart with mean line
    train_det = class_df["Training_detected"]
    mean_val = train_det.mean()
    fig, ax = plt.subplots(figsize=(14, 5))
    bar_colors = ["#c53030" if v < mean_val * 0.85 else "#2b6cb0" for v in train_det]
    ax.bar(labels, train_det, color=bar_colors)
    ax.axhline(mean_val, color="#1a202c", linestyle="--", linewidth=1.5, label=f"Mean ({mean_val:.1f})")
    ax.set_title("Training Set Class Balance (Detected-Hand Samples Only)")
    ax.set_xlabel("Alphabet Class")
    ax.set_ylabel("Number of Samples")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plot2 = PLOTS_DIR / "training_detected_class_balance.png"
    fig.savefig(plot2, dpi=150)
    plt.close(fig)
    saved_plots.append(plot2)

    # 3. Hand detection distribution by split (stacked counts and percentages)
    split_rows = hand_df[hand_df["scope"] == "split"].set_index("split").loc[["Training", "Validation", "Testing"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    split_names = split_rows.index.tolist()

    # Counts
    one_c = split_rows["one_hand"].to_numpy()
    two_c = split_rows["two_hands"].to_numpy()
    no_c = split_rows["no_hand"].to_numpy()
    axes[0].bar(split_names, one_c, label="1 Hand", color="#3182ce")
    axes[0].bar(split_names, two_c, bottom=one_c, label="2 Hands", color="#38a169")
    axes[0].bar(split_names, no_c, bottom=one_c + two_c, label="No Hand", color="#e53e3e")
    axes[0].set_title("Hand Detection Counts by Split")
    axes[0].set_ylabel("Number of Samples")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Percentages
    one_p = split_rows["one_hand_pct"].to_numpy()
    two_p = split_rows["two_hands_pct"].to_numpy()
    no_p = split_rows["no_hand_pct"].to_numpy()
    axes[1].bar(split_names, one_p, label="1 Hand", color="#3182ce")
    axes[1].bar(split_names, two_p, bottom=one_p, label="2 Hands", color="#38a169")
    axes[1].bar(split_names, no_p, bottom=one_p + two_p, label="No Hand", color="#e53e3e")
    axes[1].set_title("Hand Detection Percentages by Split")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 105)
    for i in range(len(split_names)):
        axes[1].text(i, one_p[i] / 2, f"{one_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        axes[1].text(i, one_p[i] + two_p[i] / 2, f"{two_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        axes[1].text(i, one_p[i] + two_p[i] + no_p[i] / 2, f"{no_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    plot3 = PLOTS_DIR / "hand_detection_by_split.png"
    fig.savefig(plot3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(plot3)

    # 4. Hand detection breakdown by alphabet class (overall percentages)
    cls_rows = hand_df[hand_df["scope"] == "class_overall"].sort_values("label")
    cls_labels = cls_rows["label"].tolist()
    c_one = cls_rows["one_hand_pct"].to_numpy()
    c_two = cls_rows["two_hands_pct"].to_numpy()
    c_no = cls_rows["no_hand_pct"].to_numpy()

    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(cls_labels, c_one, label="1 Hand", color="#3182ce")
    ax.bar(cls_labels, c_two, bottom=c_one, label="2 Hands", color="#38a169")
    ax.bar(cls_labels, c_no, bottom=c_one + c_two, label="No Hand", color="#e53e3e")
    ax.set_title("Hand Detection Distribution by Alphabet Class (All Splits Combined)")
    ax.set_xlabel("Alphabet Class")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=3, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plot4 = PLOTS_DIR / "hand_detection_by_class.png"
    fig.savefig(plot4, dpi=150)
    plt.close(fig)
    saved_plots.append(plot4)

    # 5. Coordinate value distributions for present hands (x, y, z)
    combined = pd.concat(list(splits.values()), ignore_index=True)
    h1_mask = combined["hand1_present"] == 1
    h2_mask = combined["hand2_present"] == 1

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    groups = [
        ("X Coordinates", HAND1_X_COLS, HAND2_X_COLS, (0.0, 1.0)),
        ("Y Coordinates", HAND1_Y_COLS, HAND2_Y_COLS, (0.0, 1.0)),
        ("Z Coordinates (Relative Depth)", HAND1_Z_COLS, HAND2_Z_COLS, None),
    ]
    for ax, (title, h1_cols, h2_cols, ref_bounds) in zip(axes, groups):
        v1 = combined.loc[h1_mask, h1_cols].to_numpy(dtype=np.float64).ravel()
        v2 = combined.loc[h2_mask, h2_cols].to_numpy(dtype=np.float64).ravel()
        ax.hist(v1, bins=60, alpha=0.6, label="Hand 1", color="#2b6cb0", density=True)
        ax.hist(v2, bins=60, alpha=0.6, label="Hand 2", color="#38a169", density=True)
        if ref_bounds is not None:
            ax.axvline(ref_bounds[0], color="#c53030", linestyle="--", linewidth=1)
            ax.axvline(ref_bounds[1], color="#c53030", linestyle="--", linewidth=1, label="[0, 1] bounds")
        ax.set_title(title)
        ax.set_xlabel("Coordinate Value")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Raw MediaPipe Landmark Coordinate Distributions (Present Hands Only)", fontweight="bold")
    fig.tight_layout()
    plot5 = PLOTS_DIR / "coordinate_distributions.png"
    fig.savefig(plot5, dpi=150)
    plt.close(fig)
    saved_plots.append(plot5)

    return saved_plots


def write_summary_and_quality_reports(
    schema_infos: list[dict],
    audits: list[dict],
    class_df: pd.DataFrame,
    hand_df: pd.DataFrame,
    imbalance: dict,
    label_check: dict,
    cross_split_feature_dups: int,
    saved_plots: list[Path],
) -> None:
    """Write human-readable feature_analysis_summary.txt and data_quality_report.txt."""
    # --- 1. Feature Analysis Summary ---
    total_rows = sum(info["actual_rows"] for info in schema_infos)
    split_hand = hand_df[hand_df["scope"] == "split"].set_index("split")
    total_one = int(split_hand["one_hand"].sum())
    total_two = int(split_hand["two_hands"].sum())
    total_no = int(split_hand["no_hand"].sum())
    total_det = total_one + total_two

    summary_lines = [
        "AI-Based Adaptive Sign Language Recognition Agent - Feature Analysis Summary",
        "===========================================================================",
        f"Total extracted samples : {total_rows}",
        f"Detected-hand samples   : {total_det} ({total_det / total_rows * 100:.2f}%)",
        f"  - One-hand samples    : {total_one} ({total_one / total_rows * 100:.2f}%)",
        f"  - Two-hand samples    : {total_two} ({total_two / total_rows * 100:.2f}%)",
        f"No-hand (zero-padded)   : {total_no} ({total_no / total_rows * 100:.2f}%)",
        "",
        "=== 1. File & Schema Verification ===",
    ]
    for info in schema_infos:
        summary_lines.append(
            f"  {info['split']:<10}: rows={info['actual_rows']} (expected {info['expected_rows']}, match={info['rows_match']}) | "
            f"cols={info['actual_cols']} (expected {info['expected_cols']}, match={info['cols_match']}) | "
            f"feature_dtypes={info['feature_dtypes']} | flags_binary={info['flags_valid_binary']}"
        )
        summary_lines.append(f"              meta_dtypes={info['meta_dtypes']}")

    summary_lines.extend(["", "=== 2. Hand Detection Distribution by Split ==="])
    for split_name in ["Training", "Validation", "Testing"]:
        row = split_hand.loc[split_name]
        summary_lines.append(
            f"  {split_name:<10}: total={int(row['total'])}, "
            f"1-hand={int(row['one_hand'])} ({row['one_hand_pct']:.2f}%), "
            f"2-hand={int(row['two_hands'])} ({row['two_hands_pct']:.2f}%), "
            f"no-hand={int(row['no_hand'])} ({row['no_hand_pct']:.2f}%), "
            f"detected={row['detected_pct']:.2f}%"
        )

    summary_lines.extend(["", "=== 3. Label Consistency ==="])
    summary_lines.append(f"  All splits contain exact A-Z labels : {label_check['label_sets_equal_az']}")
    for split_name in ["Training", "Validation", "Testing"]:
        summary_lines.append(
            f"  {split_name:<10}: missing={label_check['missing_by_split'][split_name]}, "
            f"extra={label_check['extra_by_split'][split_name]}, "
            f"anomalies={label_check['anomalies'][split_name]}"
        )

    summary_lines.extend(["", "=== 4. Class Imbalance Analysis (max / min ratio) ==="])
    for key in ["Training_total", "Training_detected", "Validation_total", "Validation_detected", "Testing_total", "Testing_detected"]:
        m = imbalance[key]
        summary_lines.append(
            f"  {key:<20}: min={m['min']} ({','.join(m['min_classes'])}), "
            f"max={m['max']} ({','.join(m['max_classes'])}), "
            f"mean={m['mean']:.1f}, std={m['std']:.1f}, ratio={m['ratio']:.2f}x"
        )

    summary_lines.extend(["", "=== 5. Generated Reports & Plots ==="])
    for out_path in [SUMMARY_REPORT, CLASS_DIST_CSV, HAND_DIST_CSV, FEATURE_STATS_CSV, QUALITY_REPORT, *saved_plots]:
        summary_lines.append(f"  - {out_path.relative_to(PROJECT_ROOT).as_posix()}")

    SUMMARY_REPORT.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    # --- 2. Data Quality Report ---
    # Identify classes with mixed 1-hand and 2-hand detections (where minority >= 10% of detected)
    cls_overall = hand_df[hand_df["scope"] == "class_overall"].sort_values("label")
    mixed_hand_classes = []
    low_detect_classes = []
    for _, r in cls_overall.iterrows():
        det_total = r["one_hand"] + r["two_hands"]
        if det_total > 0:
            minority_pct = min(r["one_hand"], r["two_hands"]) / det_total * 100
            if minority_pct >= 10.0:
                mixed_hand_classes.append(
                    f"    - Class {r['label']}: 1-hand={int(r['one_hand'])} ({r['one_hand_pct']:.1f}%), "
                    f"2-hand={int(r['two_hands'])} ({r['two_hands_pct']:.1f}%), "
                    f"no-hand={int(r['no_hand'])} ({r['no_hand_pct']:.1f}%)"
                )
        if r["detected_pct"] < 80.0:
            low_detect_classes.append(
                f"    - Class {r['label']}: detected={r['detected_pct']:.2f}% (no-hand={int(r['no_hand'])}/{int(r['total'])})"
            )

    # Identify classes with large train vs val/test detection rate gaps (>= 15 percentage points)
    split_gap_notes = []
    for _, r in class_df.iterrows():
        t_pct = r["Training_detect_pct"]
        v_pct = r["Validation_detect_pct"]
        te_pct = r["Testing_detect_pct"]
        max_gap = max(abs(t_pct - v_pct), abs(t_pct - te_pct), abs(v_pct - te_pct))
        if max_gap >= 15.0:
            split_gap_notes.append(
                f"    - Class {r['label']}: Training={t_pct:.1f}%, Validation={v_pct:.1f}%, Testing={te_pct:.1f}% (gap={max_gap:.1f} pp)"
            )

    quality_lines = [
        "AI-Based Adaptive Sign Language Recognition Agent - Data Quality Report",
        "=====================================================================",
        "",
        "=== 1. Missing, Infinite & Invalid Values ===",
    ]
    for a in audits:
        quality_lines.append(
            f"  {a['split']:<10}: meta_missing={a['meta_missing']}, feature_nan={a['feature_nan']}, "
            f"+inf={a['feature_pos_inf']}, -inf={a['feature_neg_inf']}, invalid_hand_states={a['invalid_hand_states']}"
        )

    quality_lines.extend(["", "=== 2. Zero-Padding & Hand-Ordering Integrity ==="])
    for a in audits:
        quality_lines.append(
            f"  {a['split']:<10}: no_hand_nonzero={a['no_hand_nonzero_violations']}, "
            f"one_hand_h2_nonzero={a['one_hand_h2_nonzero_violations']}, "
            f"one_hand_h1_all_zero={a['one_hand_h1_all_zero_violations']}, "
            f"two_hand_h1_zero={a['two_hand_h1_all_zero_violations']}, "
            f"two_hand_h2_zero={a['two_hand_h2_all_zero_violations']}, "
            f"wrist_x_order_violations={a['two_hand_ordering_violations']}"
        )

    quality_lines.extend(["", "=== 3. Coordinate Ranges (Present Hands Only) ==="])
    for a in audits:
        quality_lines.append(
            f"  {a['split']:<10}: XY=[{a['xy_min']:.4f}, {a['xy_max']:.4f}], "
            f"outside [0,1]={a['xy_outside_0_1']}/{a['xy_total_values']} ({a['xy_outside_0_1_pct']:.2f}%), "
            f"extreme(<-0.5 or >1.5)={a['xy_extreme_count']} | "
            f"Z=[{a['z_min']:.4f}, {a['z_max']:.4f}] (mean={a['z_mean']:.4f}, std={a['z_std']:.4f})"
        )

    quality_lines.extend([
        "",
        "=== 4. Duplicate Feature Vectors (Detected-Hand Rows) ===",
        f"  Exact cross-split duplicate 126-D feature vectors : {cross_split_feature_dups}",
    ])
    for a in audits:
        quality_lines.append(
            f"  {a['split']:<10}: rows sharing identical 126-D vector within split = {a['duplicate_detected_feature_rows']}"
        )

    quality_lines.extend(["", "=== 5. Low Detection Rate Classes (< 80% Overall) ==="])
    quality_lines.extend(low_detect_classes if low_detect_classes else ["    None found."])

    quality_lines.extend(["", "=== 6. Mixed 1-Hand vs 2-Hand Classes (Minority >= 10% of Detected) ==="])
    quality_lines.extend(mixed_hand_classes if mixed_hand_classes else ["    None found."])

    quality_lines.extend(["", "=== 7. Split Detection-Rate Gaps (>= 15 percentage points) ==="])
    quality_lines.extend(split_gap_notes if split_gap_notes else ["    None found."])

    quality_lines.extend([
        "",
        "=== 8. Recommendations Before Model Training ===",
        "  1. Exclude no-hand (all-zero) rows from supervised training and primary evaluation;",
        "     otherwise the classifier learns a meaningless all-zero pattern tied to classes with",
        "     high miss rates (e.g., O, Z, V, B, D). Handle no-hand frames at webcam inference",
        "     by simply skipping prediction when MediaPipe detects 0 hands.",
        "  2. Track both 'detected-only accuracy' and 'end-to-end coverage' (detection rate)",
        "     during evaluation so low-detection classes are reported transparently.",
        "  3. Address moderate class imbalance in detected Training samples using class_weight='balanced'",
        "     (for Logistic Regression / SVM / Random Forest) rather than duplicating rows.",
        "  4. Apply identical wrist-relative translation and scale normalization during both",
        "     training and real-time webcam inference, because raw image-normalized (x, y) values",
        "     depend heavily on hand position and distance from the camera.",
        "  5. Investigate mixed 1-hand vs 2-hand classes — a two-handed ISL sign where MediaPipe",
        "     occasionally misses one hand becomes a 1-hand vector, which can confuse classification.",
        "     Keeping hand1_present / hand2_present flags or training with augmentation can help.",
    ])

    QUALITY_REPORT.write_text("\n".join(quality_lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run complete landmark feature analysis and generate reports & plots."""
    print("AI-Based Adaptive Sign Language Recognition Agent - Feature Analysis")
    print(f"Input dir  : {FEATURES_DIR}")
    print(f"Output dir : {ANALYSIS_DIR}\n")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    splits: dict[str, pd.DataFrame] = {}
    schema_infos: list[dict] = []
    audits: list[dict] = []

    for split_name, csv_path, expected_rows in SPLIT_CONFIGS:
        print(f"Loading and auditing {split_name} ({csv_path.name})...")
        df, info = load_and_validate_schema(split_name, csv_path, expected_rows)
        splits[split_name] = df
        schema_infos.append(info)
        audits.append(audit_values_and_padding(split_name, df))

    class_df = build_class_distribution_table(splits)
    hand_df = build_hand_detection_table(splits)
    feature_stats_df = build_feature_statistics_table(splits)
    imbalance = analyze_imbalance(class_df)
    label_check = check_label_consistency(splits)
    cross_split_feature_dups = check_cross_split_feature_duplicates(splits)

    # Save tabular CSV reports
    class_df.to_csv(CLASS_DIST_CSV, index=False)
    hand_df.to_csv(HAND_DIST_CSV, index=False)
    feature_stats_df.to_csv(FEATURE_STATS_CSV, index=False)

    # Generate plots and text reports
    saved_plots = generate_plots(splits, class_df, hand_df)
    write_summary_and_quality_reports(
        schema_infos,
        audits,
        class_df,
        hand_df,
        imbalance,
        label_check,
        cross_split_feature_dups,
        saved_plots,
    )

    # Print both generated text reports cleanly to the terminal
    print("\n" + SUMMARY_REPORT.read_text(encoding="utf-8"))
    print(QUALITY_REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
