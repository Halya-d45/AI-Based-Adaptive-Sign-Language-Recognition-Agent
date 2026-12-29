"""
Complete MediaPipe hand landmark extraction pipeline for the
AI-Based Adaptive Sign Language Recognition Agent.

Reads images exclusively from the clean dataset manifests:
  - reports/clean_training_manifest.csv
  - reports/clean_validation_manifest.csv
  - reports/clean_testing_manifest.csv

Extracts up to 2 hands per image (21 landmarks x 3 coordinates = 63 values each,
126 total features) using MediaPipe Tasks HandLandmarker in IMAGE mode.
Raw MediaPipe normalized coordinates are preserved without wrist-relative or
hand-size normalization so normalization can be applied consistently later for
both training and webcam inference.

Deterministic hand ordering:
  - 2 hands detected: sorted by wrist landmark (index 0) X-coordinate,
    from image-left to image-right (tie-broken by wrist Y-coordinate).
  - 1 hand detected: placed in Hand 1, Hand 2 zero-padded.
  - 0 hands or processing error: both hands zero-padded and recorded in the
    extraction report (never silently skipped).

Outputs under outputs/features/:
  - landmarks_train.csv
  - landmarks_validation.csv
  - landmarks_test.csv
  - landmark_extraction_report.csv

Run from the project root using the project's virtual environment:
    .\\.venv\\Scripts\\python.exe src/preprocessing/extract_hand_landmarks.py
"""

from collections import defaultdict
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

# Resolve paths relative to the project root (src/preprocessing/extract_hand_landmarks.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_FILE = PROJECT_ROOT / "models" / "hand_landmarker.task"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "features"

# Manifest inputs paired with their output feature CSV files
SPLIT_CONFIGS = [
    {
        "split": "Training",
        "manifest": REPORTS_DIR / "clean_training_manifest.csv",
        "output": OUTPUT_DIR / "landmarks_train.csv",
    },
    {
        "split": "Validation",
        "manifest": REPORTS_DIR / "clean_validation_manifest.csv",
        "output": OUTPUT_DIR / "landmarks_validation.csv",
    },
    {
        "split": "Testing",
        "manifest": REPORTS_DIR / "clean_testing_manifest.csv",
        "output": OUTPUT_DIR / "landmarks_test.csv",
    },
]

EXTRACTION_REPORT_FILE = OUTPUT_DIR / "landmark_extraction_report.csv"

# MediaPipe & feature dimensions
MAX_NUM_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3  # x, y, z
FEATURES_PER_HAND = LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
TOTAL_FEATURES = MAX_NUM_HANDS * FEATURES_PER_HAND  # 126

FEATURE_COLUMNS = [f"feature_{i:03d}" for i in range(1, TOTAL_FEATURES + 1)]
PROGRESS_INTERVAL = 1000

# Processing status labels
STATUS_SUCCESS = "success"
STATUS_NO_HAND = "no_hand_detected"
STATUS_ERROR = "processing_error"


def create_landmarker(model_path: Path) -> mp.tasks.vision.HandLandmarker:
    """Create a MediaPipe HandLandmarker instance configured for IMAGE mode."""
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Valid model file not found: {model_path}")

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=MAX_NUM_HANDS,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def validate_and_extract_hand(hand_landmarks: list) -> tuple[np.ndarray | None, str]:
    """
    Validate one detected hand and extract 63 raw (x, y, z) coordinates.

    Returns:
        (coords_array_of_shape_63, "") on success
        (None, error_reason) if landmark count != 21 or any value is non-finite
    """
    if len(hand_landmarks) != LANDMARKS_PER_HAND:
        return None, f"Expected {LANDMARKS_PER_HAND} landmarks, got {len(hand_landmarks)}"

    coords = np.empty(FEATURES_PER_HAND, dtype=np.float64)
    for idx, landmark in enumerate(hand_landmarks):
        base = idx * COORDS_PER_LANDMARK
        coords[base] = float(landmark.x)
        coords[base + 1] = float(landmark.y)
        coords[base + 2] = float(landmark.z)

    if not np.all(np.isfinite(coords)):
        return None, "Non-finite coordinate detected (NaN or infinity)"

    return coords, ""


def extract_features_from_image(
    landmarker: mp.tasks.vision.HandLandmarker,
    image_path: Path,
) -> tuple[np.ndarray, int, int, int, str, str]:
    """
    Load an image with OpenCV, run HandLandmarker, and return a 126-value vector.

    Returns:
        (features_126, hand1_present, hand2_present, detected_hands, status, failure_reason)
    """
    features = np.zeros(TOTAL_FEATURES, dtype=np.float64)

    if not image_path.is_file():
        return features, 0, 0, 0, STATUS_ERROR, "Image file not found on disk"

    try:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None or image_bgr.size == 0:
            return features, 0, 0, 0, STATUS_ERROR, "OpenCV could not read or decode image"

        # Convert BGR (OpenCV) to RGB (MediaPipe)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        detection_result = landmarker.detect(mp_image)
        raw_hands = detection_result.hand_landmarks or []
    except Exception as exc:
        return features, 0, 0, 0, STATUS_ERROR, f"Exception during detection: {exc}"

    detected_count = len(raw_hands)
    if detected_count == 0:
        return features, 0, 0, 0, STATUS_NO_HAND, "No hand detected by MediaPipe"

    # Validate every detected hand before ordering/packing
    validated_hands: list[tuple[float, float, np.ndarray]] = []
    for hand_idx, hand_landmarks in enumerate(raw_hands, start=1):
        coords, error_reason = validate_and_extract_hand(hand_landmarks)
        if coords is None:
            return (
                features,
                0,
                0,
                detected_count,
                STATUS_ERROR,
                f"Hand {hand_idx} validation failed: {error_reason}",
            )
        wrist_x = float(coords[0])
        wrist_y = float(coords[1])
        if not (np.isfinite(wrist_x) and np.isfinite(wrist_y)):
            return (
                features,
                0,
                0,
                detected_count,
                STATUS_ERROR,
                f"Hand {hand_idx} wrist coordinates are non-finite",
            )
        validated_hands.append((wrist_x, wrist_y, coords))

    # Deterministic ordering: sort by wrist X (image-left to image-right), tie-break by wrist Y
    if len(validated_hands) >= 2:
        validated_hands.sort(key=lambda item: (item[0], item[1]))
        validated_hands = validated_hands[:MAX_NUM_HANDS]

    # Place Hand 1 (always present when at least 1 hand is valid)
    features[:FEATURES_PER_HAND] = validated_hands[0][2]
    hand1_present = 1
    hand2_present = 0

    # Place Hand 2 if a second hand was detected
    if len(validated_hands) == 2:
        features[FEATURES_PER_HAND:TOTAL_FEATURES] = validated_hands[1][2]
        hand2_present = 1

    return features, hand1_present, hand2_present, len(validated_hands), STATUS_SUCCESS, ""


def process_split(
    landmarker: mp.tasks.vision.HandLandmarker,
    split_name: str,
    manifest_path: Path,
    output_path: Path,
) -> tuple[list[dict], dict]:
    """
    Process every entry listed in one clean manifest CSV and save its landmark CSV.

    Returns:
        (report_rows_for_split, summary_stats_dict)
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Clean manifest not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path, dtype=str).fillna("")
    required_cols = {"Image Path", "Alphabet Class", "Dataset Split"}
    missing_cols = required_cols - set(manifest_df.columns)
    if missing_cols:
        raise ValueError(f"Manifest {manifest_path} is missing columns: {sorted(missing_cols)}")

    num_rows = len(manifest_df)
    print(f"\n=== Processing {split_name} ({num_rows} manifest entries) ===", flush=True)
    start_time = time.time()

    # Pre-allocate numeric arrays for clean memory usage and speed
    feature_matrix = np.zeros((num_rows, TOTAL_FEATURES), dtype=np.float64)
    image_paths: list[str] = []
    labels: list[str] = []
    hand1_flags = np.zeros(num_rows, dtype=np.int8)
    hand2_flags = np.zeros(num_rows, dtype=np.int8)
    report_rows: list[dict] = []

    success_count = 0
    one_hand_count = 0
    two_hand_count = 0
    no_hand_count = 0
    error_count = 0
    class_totals: dict[str, int] = defaultdict(int)
    class_success: dict[str, int] = defaultdict(int)

    for row_idx, row in manifest_df.iterrows():
        rel_path = row["Image Path"].strip()
        alphabet_class = row["Alphabet Class"].strip()
        dataset_split = row["Dataset Split"].strip() or split_name
        abs_path = PROJECT_ROOT / rel_path

        features, h1, h2, detected_hands, status, failure_reason = extract_features_from_image(
            landmarker,
            abs_path,
        )

        feature_matrix[row_idx] = features
        image_paths.append(rel_path)
        labels.append(alphabet_class)
        hand1_flags[row_idx] = h1
        hand2_flags[row_idx] = h2

        class_totals[alphabet_class] += 1
        if status == STATUS_SUCCESS:
            success_count += 1
            class_success[alphabet_class] += 1
            if detected_hands == 1:
                one_hand_count += 1
            elif detected_hands == 2:
                two_hand_count += 1
        elif status == STATUS_NO_HAND:
            no_hand_count += 1
        else:
            error_count += 1

        report_rows.append(
            {
                "Image Path": rel_path,
                "Alphabet Class": alphabet_class,
                "Dataset Split": dataset_split,
                "Detected Hands": detected_hands,
                "Processing Status": status,
                "Failure Reason": failure_reason,
            }
        )

        processed = row_idx + 1
        if processed % PROGRESS_INTERVAL == 0 or processed == num_rows:
            elapsed = time.time() - start_time
            rate = processed / elapsed if elapsed > 0 else 0.0
            print(
                f"  {split_name}: {processed}/{num_rows} images "
                f"(success={success_count}, no_hand={no_hand_count}, errors={error_count}) "
                f"[{rate:.1f} img/s, {elapsed:.1f}s elapsed]",
                flush=True,
            )

    # Assemble DataFrame and save to outputs/features/
    output_df = pd.DataFrame(feature_matrix, columns=FEATURE_COLUMNS)
    output_df.insert(0, "hand2_present", hand2_flags)
    output_df.insert(0, "hand1_present", hand1_flags)
    output_df.insert(0, "label", labels)
    output_df.insert(0, "image_path", image_paths)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    elapsed_total = time.time() - start_time
    print(f"  Saved {output_path.relative_to(PROJECT_ROOT).as_posix()} ({len(output_df)} rows) in {elapsed_total:.1f}s", flush=True)

    stats = {
        "split": split_name,
        "total": num_rows,
        "success": success_count,
        "one_hand": one_hand_count,
        "two_hand": two_hand_count,
        "no_hand": no_hand_count,
        "errors": error_count,
        "class_totals": dict(class_totals),
        "class_success": dict(class_success),
        "elapsed_seconds": elapsed_total,
    }
    return report_rows, stats


def verify_outputs(split_configs: list[dict]) -> bool:
    """
    Independently read generated feature CSVs and clean manifests back from disk
    and verify row counts, feature counts, finite values, and label alignment.
    """
    print("\n=== Output Verification ===")
    expected_columns = ["image_path", "label", "hand1_present", "hand2_present", *FEATURE_COLUMNS]
    all_passed = True

    for cfg in split_configs:
        split_name = cfg["split"]
        manifest_df = pd.read_csv(cfg["manifest"], dtype=str).fillna("")
        feature_df = pd.read_csv(cfg["output"])

        row_count_ok = len(feature_df) == len(manifest_df)
        cols_ok = list(feature_df.columns) == expected_columns
        feature_values = feature_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        all_finite = bool(np.all(np.isfinite(feature_values)))
        paths_match = (feature_df["image_path"].astype(str).tolist() == manifest_df["Image Path"].str.strip().tolist())
        labels_match = (feature_df["label"].astype(str).tolist() == manifest_df["Alphabet Class"].str.strip().tolist())
        feature_count_ok = len(FEATURE_COLUMNS) == TOTAL_FEATURES

        checks = [
            (f"{split_name}: row count matches manifest", row_count_ok, f"{len(feature_df)} vs {len(manifest_df)}"),
            (f"{split_name}: exact column schema (126 features)", cols_ok and feature_count_ok, f"{len(feature_df.columns)} cols"),
            (f"{split_name}: no NaN or infinity values", all_finite, "all finite" if all_finite else "invalid values found"),
            (f"{split_name}: image_path & label match manifest", paths_match and labels_match, "exact match" if (paths_match and labels_match) else "mismatch"),
        ]

        for description, passed, detail in checks:
            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False
            print(f"  [{status}] {description} ({detail})")

    return all_passed


def print_final_summary(all_stats: list[dict], total_report_rows: int) -> None:
    """Print overall split summaries and per-alphabet detection percentages."""
    print("\n=== Extraction Summary by Split ===")
    header = (
        f"  {'Split':<12} {'Total':>7} {'Success':>9} {'1-Hand':>8} "
        f"{'2-Hand':>8} {'No Hand':>9} {'Errors':>8} {'Detect %':>9}"
    )
    separator = "  " + "-" * (len(header) - 2)
    print(header)
    print(separator)

    grand_total = 0
    grand_success = 0
    grand_one = 0
    grand_two = 0
    grand_no_hand = 0
    grand_errors = 0

    combined_class_totals: dict[str, int] = defaultdict(int)
    combined_class_success: dict[str, int] = defaultdict(int)

    for st in all_stats:
        pct = (st["success"] / st["total"] * 100) if st["total"] > 0 else 0.0
        print(
            f"  {st['split']:<12} {st['total']:>7} {st['success']:>9} {st['one_hand']:>8} "
            f"{st['two_hand']:>8} {st['no_hand']:>9} {st['errors']:>8} {pct:>8.2f}%"
        )
        grand_total += st["total"]
        grand_success += st["success"]
        grand_one += st["one_hand"]
        grand_two += st["two_hand"]
        grand_no_hand += st["no_hand"]
        grand_errors += st["errors"]

        for label, count in st["class_totals"].items():
            combined_class_totals[label] += count
        for label, count in st["class_success"].items():
            combined_class_success[label] += count

    print(separator)
    grand_pct = (grand_success / grand_total * 100) if grand_total > 0 else 0.0
    print(
        f"  {'TOTAL':<12} {grand_total:>7} {grand_success:>9} {grand_one:>8} "
        f"{grand_two:>8} {grand_no_hand:>9} {grand_errors:>8} {grand_pct:>8.2f}%"
    )
    print(f"\n  Total feature rows generated  : {grand_total}")
    print(f"  Total extraction report rows  : {total_report_rows}")

    # Per-alphabet detection percentage table
    all_classes = sorted(combined_class_totals.keys())
    print("\n=== Detection Percentage per Alphabet Class ===")
    cls_header = f"  {'Class':<6} {'Training':>10} {'Validation':>12} {'Testing':>10} {'Overall':>10}"
    cls_sep = "  " + "-" * (len(cls_header) - 2)
    print(cls_header)
    print(cls_sep)

    stats_by_split = {st["split"]: st for st in all_stats}
    for label in all_classes:
        split_pcts = []
        for split_name in ["Training", "Validation", "Testing"]:
            st = stats_by_split.get(split_name)
            tot = st["class_totals"].get(label, 0) if st else 0
            suc = st["class_success"].get(label, 0) if st else 0
            pct_str = f"{(suc / tot * 100):.1f}%" if tot > 0 else "N/A"
            split_pcts.append(pct_str)

        overall_tot = combined_class_totals[label]
        overall_suc = combined_class_success[label]
        overall_str = f"{(overall_suc / overall_tot * 100):.1f}%" if overall_tot > 0 else "N/A"

        print(
            f"  {label:<6} {split_pcts[0]:>10} {split_pcts[1]:>12} "
            f"{split_pcts[2]:>10} {overall_str:>10}"
        )


def main() -> None:
    """Run the complete hand landmark extraction pipeline for all clean splits."""
    print("AI-Based Adaptive Sign Language Recognition Agent - Hand Landmark Extraction")
    print(f"Model      : {MODEL_FILE}")
    print(f"Output dir : {OUTPUT_DIR}\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    landmarker = create_landmarker(MODEL_FILE)
    all_report_rows: list[dict] = []
    all_stats: list[dict] = []

    try:
        for cfg in SPLIT_CONFIGS:
            report_rows, stats = process_split(
                landmarker=landmarker,
                split_name=cfg["split"],
                manifest_path=cfg["manifest"],
                output_path=cfg["output"],
            )
            all_report_rows.extend(report_rows)
            all_stats.append(stats)
    finally:
        # Always release MediaPipe native resources cleanly
        landmarker.close()
        print("\nHandLandmarker closed cleanly.", flush=True)

    # Save combined extraction report
    report_df = pd.DataFrame(
        all_report_rows,
        columns=[
            "Image Path",
            "Alphabet Class",
            "Dataset Split",
            "Detected Hands",
            "Processing Status",
            "Failure Reason",
        ],
    )
    report_df.to_csv(EXTRACTION_REPORT_FILE, index=False)
    print(f"Saved extraction report to: {EXTRACTION_REPORT_FILE.relative_to(PROJECT_ROOT).as_posix()}")

    print_final_summary(all_stats, len(report_df))
    all_passed = verify_outputs(SPLIT_CONFIGS)
    print("\nOverall verification:", "ALL CHECKS PASSED" if all_passed else "ATTENTION REQUIRED")


if __name__ == "__main__":
    main()
