"""
Clean dataset manifest generator for the AI-Based Adaptive Sign Language Recognition Agent.

Reads the existing reports:
  - reports/data_leakage_report.csv
  - reports/image_validation_report.txt

Scans dataset/Training, dataset/Validation, and dataset/Testing (read-only),
computes SHA-256 hashes for all .jpg images, removes exact duplicates according
to a deterministic priority rule, excludes corrupted/unreadable images and
cross-class label conflicts, verifies every retained image with OpenCV, and
writes reproducible CSV manifests:
  - reports/clean_training_manifest.csv
  - reports/clean_validation_manifest.csv
  - reports/clean_testing_manifest.csv
  - reports/excluded_images_report.csv  (full audit log of exclusion reasons)

Never deletes, moves, renames, or modifies any dataset images or original reports.

Run from the project root:
    python src/preprocessing/create_clean_manifest.py
"""

from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import string

import cv2

# Resolve paths relative to the project root (src/preprocessing/create_clean_manifest.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Existing input reports (read-only; never overwritten)
LEAKAGE_REPORT_FILE = REPORTS_DIR / "data_leakage_report.csv"
VALIDATION_REPORT_FILE = REPORTS_DIR / "image_validation_report.txt"

# Output clean manifests
MANIFEST_FILES = {
    "Training": REPORTS_DIR / "clean_training_manifest.csv",
    "Validation": REPORTS_DIR / "clean_validation_manifest.csv",
    "Testing": REPORTS_DIR / "clean_testing_manifest.csv",
}

# Output audit log so no image is ever silently discarded
EXCLUSION_LOG_FILE = REPORTS_DIR / "excluded_images_report.csv"

# Retention priority: lower number = higher priority
SPLITS = ["Training", "Validation", "Testing"]
SPLIT_PRIORITY = {split_name: idx for idx, split_name in enumerate(SPLITS)}

ALPHABET_CLASSES = list(string.ascii_uppercase)
EXPECTED_EXTENSION = ".jpg"

# Exact required columns for clean split manifests
MANIFEST_COLUMNS = [
    "Image Path",
    "Alphabet Class",
    "Dataset Split",
    "SHA-256 Hash",
]

# Columns for the exclusion audit log
EXCLUSION_COLUMNS = [
    "Image Path",
    "Alphabet Class",
    "Dataset Split",
    "SHA-256 Hash",
    "Exclusion Reason",
    "Retained Image Path",
]


def format_relative_path(file_path: Path) -> str:
    """Return a normalized POSIX-style path relative to the project root."""
    try:
        return file_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(file_path)


def compute_sha256(file_path: Path, chunk_size: int = 8192) -> str | None:
    """Compute the SHA-256 hash of a file by reading in binary chunks."""
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as file_handle:
            while chunk := file_handle.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return None


def is_image_readable(image_path: Path) -> bool:
    """Independently verify that OpenCV can open and decode an image."""
    try:
        image = cv2.imread(str(image_path))
        return image is not None and image.size > 0
    except Exception:
        return False


def load_cross_class_conflict_hashes(report_path: Path) -> set[str]:
    """Read SHA-256 hashes marked with Cross-Class Conflict = 'Yes' from CSV."""
    conflict_hashes: set[str] = set()
    if not report_path.exists():
        print(f"[WARNING] Leakage report not found at: {report_path}")
        print("          Conflicts will still be detected directly from SHA-256 scan.")
        return conflict_hashes

    with report_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            conflict_value = (row.get("Cross-Class Conflict") or "").strip().lower()
            file_hash = (row.get("SHA-256 Hash") or "").strip()
            if conflict_value == "yes" and file_hash:
                conflict_hashes.add(file_hash)

    print(f"Loaded {len(conflict_hashes)} cross-class conflict hash(es) from {format_relative_path(report_path)}")
    return conflict_hashes


def load_corrupted_paths(report_path: Path) -> set[str]:
    """Parse corrupted/unreadable image paths from image_validation_report.txt."""
    corrupted_paths: set[str] = set()
    if not report_path.exists():
        print(f"[WARNING] Validation report not found at: {report_path}")
        print("          Image readability will still be verified directly with OpenCV.")
        return corrupted_paths

    in_corrupted_section = False
    for raw_line in report_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("=== Corrupted / Unreadable Images"):
            in_corrupted_section = True
            continue
        if in_corrupted_section and line.startswith("==="):
            break
        if in_corrupted_section and line.startswith("- "):
            entry_text = line[2:].strip()
            # Entries are formatted as "<relative_path> - <reason>"
            rel_path = entry_text.split(" - ", 1)[0].strip()
            if rel_path and rel_path.lower() != "none found.":
                corrupted_paths.add(rel_path.replace("\\", "/"))

    print(f"Loaded {len(corrupted_paths)} corrupted image path(s) from {format_relative_path(report_path)}")
    return corrupted_paths


def scan_dataset_images() -> tuple[list[dict], dict[str, int]]:
    """
    Scan Training, Validation, and Testing folders and hash all .jpg images.

    Returns:
        (records, original_counts_by_split)
    """
    records: list[dict] = []
    original_counts: dict[str, int] = {split: 0 for split in SPLITS}

    for split_name in SPLITS:
        split_dir = DATASET_DIR / split_name
        if not split_dir.exists() or not split_dir.is_dir():
            print(f"[ERROR] Missing split folder: {split_dir}")
            continue

        jpg_files = sorted(
            item
            for item in split_dir.rglob("*")
            if item.is_file() and item.suffix.lower() == EXPECTED_EXTENSION
        )
        original_counts[split_name] = len(jpg_files)
        print(f"Hashing {split_name} ({len(jpg_files)} JPG files)...", flush=True)

        for idx, file_path in enumerate(jpg_files, start=1):
            if idx % 5000 == 0 or idx == len(jpg_files):
                print(f"  {split_name}: hashed {idx}/{len(jpg_files)} files...", flush=True)

            rel_to_split = file_path.relative_to(split_dir)
            alphabet_class = rel_to_split.parts[0] if len(rel_to_split.parts) > 1 else "(root)"

            records.append(
                {
                    "path": format_relative_path(file_path),
                    "abs_path": file_path,
                    "label": alphabet_class,
                    "split": split_name,
                    "hash": compute_sha256(file_path),
                }
            )

    return records, original_counts


def select_clean_records(
    records: list[dict],
    report_conflict_hashes: set[str],
    report_corrupted_paths: set[str],
) -> tuple[dict[str, list[dict]], list[dict]]:
    """
    Apply cleaning rules deterministically to produce retained split manifests
    and a complete exclusion audit list.
    """
    retained_by_split: dict[str, list[dict]] = {split: [] for split in SPLITS}
    excluded: list[dict] = []
    hash_groups: dict[str, list[dict]] = defaultdict(list)

    # First separate any files that could not even be hashed
    for record in records:
        if record["hash"] is None:
            excluded.append(
                {
                    "Image Path": record["path"],
                    "Alphabet Class": record["label"],
                    "Dataset Split": record["split"],
                    "SHA-256 Hash": "",
                    "Exclusion Reason": "Unreadable file (failed SHA-256 read)",
                    "Retained Image Path": "",
                }
            )
            continue
        hash_groups[record["hash"]].append(record)

    total_groups = len(hash_groups)
    print(f"\nFiltering and verifying {total_groups} unique SHA-256 group(s) with OpenCV...", flush=True)

    # Sort groups by hash for 100% reproducible processing order
    for group_idx, file_hash in enumerate(sorted(hash_groups.keys()), start=1):
        if group_idx % 5000 == 0 or group_idx == total_groups:
            print(f"  Verified {group_idx}/{total_groups} unique groups...", flush=True)

        group = hash_groups[file_hash]
        # Sort copies deterministically: Training > Validation > Testing, then path
        group.sort(key=lambda r: (SPLIT_PRIORITY.get(r["split"], 99), r["path"]))

        unique_labels = {r["label"] for r in group}
        is_conflict = (file_hash in report_conflict_hashes) or (len(unique_labels) > 1)

        # Rule 7: Exclude ALL images involved in cross-class label conflicts
        if is_conflict:
            conflict_labels = ", ".join(sorted(unique_labels))
            for record in group:
                reasons = [f"Cross-class label conflict ({conflict_labels})"]
                if record["path"] in report_corrupted_paths or not is_image_readable(record["abs_path"]):
                    reasons.append("Corrupted/unreadable image")
                excluded.append(
                    {
                        "Image Path": record["path"],
                        "Alphabet Class": record["label"],
                        "Dataset Split": record["split"],
                        "SHA-256 Hash": file_hash,
                        "Exclusion Reason": "; ".join(reasons),
                        "Retained Image Path": "",
                    }
                )
            continue

        # Rule 5 & 6: Pick the single highest-priority readable copy
        chosen_record: dict | None = None
        for record in group:
            if record["path"] in report_corrupted_paths:
                excluded.append(
                    {
                        "Image Path": record["path"],
                        "Alphabet Class": record["label"],
                        "Dataset Split": record["split"],
                        "SHA-256 Hash": file_hash,
                        "Exclusion Reason": "Corrupted/unreadable image (from validation report)",
                        "Retained Image Path": "",
                    }
                )
                continue

            if chosen_record is None:
                if not is_image_readable(record["abs_path"]):
                    excluded.append(
                        {
                            "Image Path": record["path"],
                            "Alphabet Class": record["label"],
                            "Dataset Split": record["split"],
                            "SHA-256 Hash": file_hash,
                            "Exclusion Reason": "Corrupted/unreadable image (OpenCV decode failed)",
                            "Retained Image Path": "",
                        }
                    )
                    continue

                # Retain this single highest-priority readable copy
                chosen_record = record
                retained_by_split[record["split"]].append(record)
            else:
                if record["split"] == chosen_record["split"]:
                    reason = "Duplicate within same split"
                else:
                    reason = (
                        f"Duplicate across splits "
                        f"(retained in {chosen_record['split']})"
                    )
                excluded.append(
                    {
                        "Image Path": record["path"],
                        "Alphabet Class": record["label"],
                        "Dataset Split": record["split"],
                        "SHA-256 Hash": file_hash,
                        "Exclusion Reason": reason,
                        "Retained Image Path": chosen_record["path"],
                    }
                )

    # Sort outputs deterministically by class then path
    for split_name in SPLITS:
        retained_by_split[split_name].sort(key=lambda r: (r["label"], r["path"]))
    excluded.sort(key=lambda row: (SPLIT_PRIORITY.get(row["Dataset Split"], 99), row["Alphabet Class"], row["Image Path"]))

    return retained_by_split, excluded


def write_manifests_and_log(
    retained_by_split: dict[str, list[dict]],
    excluded: list[dict],
) -> None:
    """Create reports/ if needed and write clean manifests plus the exclusion log."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, output_path in MANIFEST_FILES.items():
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            for record in retained_by_split[split_name]:
                writer.writerow(
                    {
                        "Image Path": record["path"],
                        "Alphabet Class": record["label"],
                        "Dataset Split": record["split"],
                        "SHA-256 Hash": record["hash"],
                    }
                )

    with EXCLUSION_LOG_FILE.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EXCLUSION_COLUMNS)
        writer.writeheader()
        writer.writerows(excluded)


def verify_generated_manifests(
    original_counts: dict[str, int],
    excluded_count: int,
) -> bool:
    """
    Read the generated manifest CSVs back from disk and verify all invariants:
      - No SHA-256 hash appears in more than one split.
      - No duplicate SHA-256 hash appears within any split.
      - No cross-class label conflict remains.
      - All retained image paths exist on disk.
      - Original count equals retained count plus excluded count.
    """
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_to_labels: dict[str, set[str]] = defaultdict(set)
    seen_hashes: set[str] = set()
    within_split_dups = 0
    missing_files = 0
    total_retained = 0

    for split_name, manifest_path in MANIFEST_FILES.items():
        with manifest_path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                total_retained += 1
                file_hash = row["SHA-256 Hash"]
                label = row["Alphabet Class"]
                rel_path = row["Image Path"]

                if file_hash in seen_hashes:
                    within_split_dups += 1
                seen_hashes.add(file_hash)

                hash_to_splits[file_hash].add(split_name)
                hash_to_labels[file_hash].add(label)

                if not (PROJECT_ROOT / rel_path).is_file():
                    missing_files += 1

    cross_split_overlaps = sum(1 for splits in hash_to_splits.values() if len(splits) > 1)
    cross_class_conflicts = sum(1 for labels in hash_to_labels.values() if len(labels) > 1)
    total_original = sum(original_counts.values())
    accounting_ok = (total_retained + excluded_count) == total_original

    checks = [
        ("No SHA-256 hash in multiple splits", cross_split_overlaps == 0, f"{cross_split_overlaps} overlaps"),
        ("No duplicate SHA-256 hash within splits", within_split_dups == 0, f"{within_split_dups} duplicates"),
        ("No cross-class label conflicts remain", cross_class_conflicts == 0, f"{cross_class_conflicts} conflicts"),
        ("All retained images exist & passed OpenCV decode", missing_files == 0, f"{missing_files} missing"),
        ("Exact count accounting (retained + excluded == original)", accounting_ok, f"{total_retained} + {excluded_count} vs {total_original}"),
    ]

    print("\n=== Final Verification Checks ===")
    all_passed = True
    for description, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  [{status}] {description} ({detail})")

    return all_passed


def print_summary(
    original_counts: dict[str, int],
    retained_by_split: dict[str, list[dict]],
    excluded: list[dict],
) -> None:
    """Display original, retained, and excluded counts per split and by reason."""
    excluded_by_split = Counter(row["Dataset Split"] for row in excluded)
    reasons_by_split: dict[str, Counter] = {split: Counter() for split in SPLITS}
    for row in excluded:
        # Group exclusion reasons cleanly by their leading category
        reason_category = row["Exclusion Reason"].split(" (", 1)[0].split(";", 1)[0]
        reasons_by_split[row["Dataset Split"]][reason_category] += 1

    print("\n=== Clean Manifest Summary ===")
    header = f"  {'Split':<12} {'Original':>10} {'Retained':>10} {'Excluded':>10} {'Classes':>9}"
    separator = "  " + "-" * (len(header) - 2)
    print(header)
    print(separator)

    total_orig = 0
    total_ret = 0
    total_excl = 0

    for split_name in SPLITS:
        orig = original_counts[split_name]
        ret = len(retained_by_split[split_name])
        excl = excluded_by_split.get(split_name, 0)
        class_count = len({r["label"] for r in retained_by_split[split_name]})

        total_orig += orig
        total_ret += ret
        total_excl += excl

        print(f"  {split_name:<12} {orig:>10} {ret:>10} {excl:>10} {class_count:>9}")

    print(separator)
    print(f"  {'TOTAL':<12} {total_orig:>10} {total_ret:>10} {total_excl:>10}")

    print("\n=== Exclusion Breakdown by Reason ===")
    overall_reasons = Counter()
    for split_name in SPLITS:
        overall_reasons.update(reasons_by_split[split_name])
        if reasons_by_split[split_name]:
            print(f"  {split_name}:")
            for reason, count in reasons_by_split[split_name].most_common():
                print(f"    - {reason}: {count}")
    if overall_reasons:
        print("  Overall:")
        for reason, count in overall_reasons.most_common():
            print(f"    - {reason}: {count}")
    else:
        print("  No images excluded.")

    print("\n=== Generated Files ===")
    for split_name, path in MANIFEST_FILES.items():
        print(f"  - {format_relative_path(path)} ({len(retained_by_split[split_name])} rows)")
    print(f"  - {format_relative_path(EXCLUSION_LOG_FILE)} ({len(excluded)} rows)")


def main() -> None:
    """Run the clean dataset manifest generation and verification pipeline."""
    print("AI-Based Adaptive Sign Language Recognition Agent - Clean Manifest Builder")
    print(f"Dataset path: {DATASET_DIR}\n")

    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        print(
            f"[ERROR] Dataset folder not found at: {DATASET_DIR}\n"
            "Please make sure 'dataset/' exists in the project root."
        )
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing reports (read-only)
    conflict_hashes = load_cross_class_conflict_hashes(LEAKAGE_REPORT_FILE)
    corrupted_paths = load_corrupted_paths(VALIDATION_REPORT_FILE)

    # Scan and hash every JPG image in Training, Validation, and Testing
    records, original_counts = scan_dataset_images()

    # Build clean retained sets and complete exclusion log
    retained_by_split, excluded = select_clean_records(
        records,
        conflict_hashes,
        corrupted_paths,
    )

    # Save manifests and exclusion audit log
    write_manifests_and_log(retained_by_split, excluded)

    # Print summary and verify output CSVs
    print_summary(original_counts, retained_by_split, excluded)
    all_passed = verify_generated_manifests(original_counts, len(excluded))

    print("\nOverall status:", "ALL CHECKS PASSED" if all_passed else "ATTENTION REQUIRED (check failed items above)")


if __name__ == "__main__":
    main()
