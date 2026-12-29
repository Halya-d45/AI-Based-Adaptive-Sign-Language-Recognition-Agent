"""
Data leakage analysis script for the AI-Based Adaptive Sign Language Recognition Agent.

Scans dataset/Training, dataset/Validation, and dataset/Testing, computes SHA-256
hashes for all .jpg images, identifies exact duplicates appearing across different
dataset splits and/or under conflicting alphabet class labels, displays every
duplicate group with full file paths, and exports a detailed CSV report to:
    reports/data_leakage_report.csv

This script is strictly read-only on the dataset and does not modify or delete any images.

Run from the project root:
    python src/preprocessing/analyze_data_leakage.py
"""

from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import string

# Resolve paths relative to the project root (src/preprocessing/analyze_data_leakage.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_FILE = REPORTS_DIR / "data_leakage_report.csv"

# Dataset splits to scan (in order)
SPLITS = ["Training", "Validation", "Testing"]

# Expected 26 alphabet subfolders (A through Z)
ALPHABET_CLASSES = list(string.ascii_uppercase)

# Expected image file extension
EXPECTED_EXTENSION = ".jpg"

# Exact column headers required in reports/data_leakage_report.csv
CSV_COLUMNS = [
    "Duplicate Group ID",
    "SHA-256 Hash",
    "Image Path",
    "Dataset Split",
    "Alphabet Class",
    "Duplicate Split Count",
    "Cross-Class Conflict",
]


def format_relative_path(file_path: Path) -> str:
    """Return a clean POSIX-style path relative to the project root."""
    try:
        return file_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(file_path)


def compute_sha256(file_path: Path, chunk_size: int = 8192) -> str | None:
    """
    Compute the SHA-256 hash of a file by reading it in binary chunks.

    Returns None if the file cannot be opened or read.
    """
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as file_handle:
            while chunk := file_handle.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return None


def scan_split(
    split_name: str,
    split_dir: Path,
    hash_index: dict[str, list[dict[str, str]]],
) -> tuple[int, int]:
    """
    Recursively hash all .jpg images inside one split folder.

    Updates `hash_index` in place with {sha256_hash: [image_metadata, ...]}.
    Returns (jpg_scanned_count, unreadable_count).
    """
    if not split_dir.exists() or not split_dir.is_dir():
        print(f"[ERROR] Missing split folder: {split_dir}")
        return 0, 0

    # Warn if any standard A-Z class folder is missing
    missing_classes = [
        letter
        for letter in ALPHABET_CLASSES
        if not (split_dir / letter).exists() or not (split_dir / letter).is_dir()
    ]
    if missing_classes:
        print(f"[WARNING] Missing class folders in {split_name}: {', '.join(missing_classes)}")

    # Recursively gather all .jpg files
    jpg_files = sorted(
        item
        for item in split_dir.rglob("*")
        if item.is_file() and item.suffix.lower() == EXPECTED_EXTENSION
    )
    total_files = len(jpg_files)
    print(f"Scanning {split_name} ({total_files} JPG files found)...", flush=True)

    unreadable_count = 0
    for index, file_path in enumerate(jpg_files, start=1):
        if index % 4000 == 0 or index == total_files:
            print(f"  {split_name}: hashed {index}/{total_files} files...", flush=True)

        file_hash = compute_sha256(file_path)
        if file_hash is None:
            unreadable_count += 1
            print(f"  [WARNING] Could not read file for hashing: {format_relative_path(file_path)}")
            continue

        rel_to_split = file_path.relative_to(split_dir)
        alphabet_class = rel_to_split.parts[0] if len(rel_to_split.parts) > 1 else "(root)"

        hash_index[file_hash].append(
            {
                "path": format_relative_path(file_path),
                "split": split_name,
                "label": alphabet_class,
            }
        )

    return total_files, unreadable_count


def find_leakage_and_conflict_groups(
    hash_index: dict[str, list[dict[str, str]]],
) -> list[dict]:
    """
    Find every duplicate group that either:
      - appears across more than one dataset split (cross-split data leakage), OR
      - appears under more than one alphabet class label (cross-class conflict).

    Assigns a sequential Duplicate Group ID (e.g., DUP_0001) to each matching group.
    """
    raw_groups = []

    for file_hash, entries in hash_index.items():
        if len(entries) < 2:
            continue

        # Sort entries in Training -> Validation -> Testing order, then class and path
        split_order = {name: idx for idx, name in enumerate(SPLITS)}
        sorted_entries = sorted(
            entries,
            key=lambda e: (split_order.get(e["split"], 99), e["label"], e["path"]),
        )

        unique_splits = sorted(
            {entry["split"] for entry in sorted_entries},
            key=lambda name: split_order.get(name, 99),
        )
        unique_labels = sorted({entry["label"] for entry in sorted_entries})

        is_cross_split = len(unique_splits) > 1
        is_cross_class = len(unique_labels) > 1

        if not is_cross_split and not is_cross_class:
            continue

        raw_groups.append(
            {
                "hash": file_hash,
                "entries": sorted_entries,
                "splits": unique_splits,
                "labels": unique_labels,
                "split_count": len(unique_splits),
                "is_cross_split": is_cross_split,
                "is_cross_class": is_cross_class,
            }
        )

    # Sort so cross-class conflicts appear first, then by split combination and hash
    raw_groups.sort(
        key=lambda g: (
            not g["is_cross_class"],
            -g["split_count"],
            " <-> ".join(g["splits"]),
            g["labels"],
            g["hash"],
        )
    )

    for group_number, group in enumerate(raw_groups, start=1):
        group["group_id"] = f"DUP_{group_number:04d}"

    return raw_groups


def write_csv_report(groups: list[dict], output_path: Path) -> int:
    """
    Write all flagged duplicate group entries to a detailed CSV report.

    Returns the total number of image rows written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for group in groups:
            conflict_flag = "Yes" if group["is_cross_class"] else "No"
            for entry in group["entries"]:
                writer.writerow(
                    {
                        "Duplicate Group ID": group["group_id"],
                        "SHA-256 Hash": group["hash"],
                        "Image Path": entry["path"],
                        "Dataset Split": entry["split"],
                        "Alphabet Class": entry["label"],
                        "Duplicate Split Count": group["split_count"],
                        "Cross-Class Conflict": conflict_flag,
                    }
                )
                rows_written += 1

    return rows_written


def print_duplicate_groups(groups: list[dict]) -> None:
    """Display every duplicate group with complete file paths."""
    print(f"\n=== Detailed Duplicate Groups ({len(groups)}) ===")
    if not groups:
        print("  No cross-split duplicates or cross-class conflicts found.")
        return

    for group in groups:
        split_combo = " <-> ".join(group["splits"])
        labels_str = ", ".join(group["labels"])
        tags = []
        if group["is_cross_split"]:
            tags.append("CROSS-SPLIT")
        else:
            tags.append("WITHIN-SPLIT")
        if group["is_cross_class"]:
            tags.append("CROSS-CLASS CONFLICT")

        print(
            f"\n[{group['group_id']}] {' | '.join(tags)} | "
            f"splits=({split_combo}) | classes=[{labels_str}] | "
            f"sha256={group['hash']}"
        )
        for entry in group["entries"]:
            print(f"    - {entry['path']} (split={entry['split']}, class={entry['label']})")


def print_summary(
    total_scanned: int,
    unreadable_count: int,
    groups: list[dict],
    total_rows: int,
) -> None:
    """Display a clear summary of duplicate groups, split combinations, and affected images."""
    cross_split_groups = [g for g in groups if g["is_cross_split"]]
    cross_class_groups = [g for g in groups if g["is_cross_class"]]
    within_split_conflict_groups = [
        g for g in groups if g["is_cross_class"] and not g["is_cross_split"]
    ]

    split_combo_counts = Counter(
        " <-> ".join(g["splits"]) for g in cross_split_groups
    )
    affected_per_split = Counter(
        entry["split"]
        for group in groups
        for entry in group["entries"]
    )
    affected_per_class = Counter(
        entry["label"]
        for group in groups
        for entry in group["entries"]
    )

    print("\n=== Data Leakage & Label Conflict Summary ===")
    print(f"  Total JPG images scanned         : {total_scanned}")
    print(f"  Unreadable files (skipped)       : {unreadable_count}")
    print(f"  Total flagged duplicate groups   : {len(groups)}")
    print(f"    - Cross-split duplicate groups : {len(cross_split_groups)}")
    print(f"    - Within-split class conflicts : {len(within_split_conflict_groups)}")
    print(f"  Total cross-class conflict groups: {len(cross_class_groups)}")
    print(f"  Total affected image entries     : {total_rows}")

    print("\n  Split Combinations Containing Duplicates:")
    if split_combo_counts:
        for combo, count in split_combo_counts.most_common():
            print(f"    - {combo}: {count} groups")
    else:
        print("    - None found.")

    print("\n  Affected Images per Split:")
    for split_name in SPLITS:
        print(f"    - {split_name:<10}: {affected_per_split.get(split_name, 0)} images")

    if affected_per_class:
        print("\n  Affected Images by Alphabet Class:")
        class_summary = ", ".join(
            f"{label}: {count}" for label, count in sorted(affected_per_class.items())
        )
        print(f"    {class_summary}")


def main() -> None:
    """Run cross-split duplicate and cross-class conflict analysis."""
    print("AI-Based Adaptive Sign Language Recognition Agent - Data Leakage Analysis")
    print(f"Dataset path: {DATASET_DIR}\n")

    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        print(
            f"[ERROR] Dataset folder not found at: {DATASET_DIR}\n"
            "Please make sure 'dataset/' exists in the project root with "
            "Training/, Validation/, and Testing/ subfolders."
        )
        return

    hash_index: dict[str, list[dict[str, str]]] = defaultdict(list)
    total_scanned = 0
    total_unreadable = 0

    for split_name in SPLITS:
        split_dir = DATASET_DIR / split_name
        scanned, unreadable = scan_split(split_name, split_dir, hash_index)
        total_scanned += scanned
        total_unreadable += unreadable

    flagged_groups = find_leakage_and_conflict_groups(hash_index)
    rows_written = write_csv_report(flagged_groups, REPORT_FILE)

    print_duplicate_groups(flagged_groups)
    print_summary(total_scanned, total_unreadable, flagged_groups, rows_written)
    print(f"\nDetailed CSV report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
