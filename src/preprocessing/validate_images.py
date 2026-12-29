"""
Image validation script for the AI-Based Adaptive Sign Language Recognition Agent.

Recursively validates all .jpg images across Training, Validation, and Testing:
  - Decodes each image with OpenCV to detect corrupted or unreadable files.
  - Collects image dimension and channel statistics.
  - Computes SHA-256 hashes to find exact duplicates within and across splits.
  - Counts valid, invalid, and unexpected files per split and alphabet class.
  - Saves a detailed report to reports/image_validation_report.txt.

Run from the project root:
    python src/preprocessing/validate_images.py
"""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import string

import cv2

# Resolve paths relative to the project root (src/preprocessing/validate_images.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_FILE = REPORTS_DIR / "image_validation_report.txt"

# Dataset splits to inspect (in order)
SPLITS = ["Training", "Validation", "Testing"]

# Expected 26 alphabet subfolders (A through Z)
ALPHABET_CLASSES = list(string.ascii_uppercase)

# Expected image file extension (dataset contains .jpg images)
EXPECTED_EXTENSION = ".jpg"

# Limit detailed duplicate groups printed in the terminal to keep output readable
MAX_CONSOLE_DUPLICATE_GROUPS = 20
MAX_CONSOLE_LIST_ITEMS = 20


def format_relative_path(file_path: Path) -> str:
    """Return a clean POSIX-style path relative to the project root."""
    try:
        return file_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(file_path)


def compute_sha256(file_path: Path, chunk_size: int = 8192) -> str | None:
    """
    Compute the SHA-256 hash of a file by reading it in binary chunks.

    Reading in chunks keeps memory usage low even for large files.
    Returns None if the file cannot be read.
    """
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as file_handle:
            while chunk := file_handle.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return None


def validate_image(image_path: Path) -> tuple[bool, tuple[int, int, int] | None, str]:
    """
    Try to open and decode an image using OpenCV.

    Returns:
        (is_valid, (width, height, channels) or None, error_reason)
    """
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return False, None, "OpenCV could not decode image (returned None)"
        if image.size == 0:
            return False, None, "Decoded image array is empty"

        # OpenCV stores images as (height, width) or (height, width, channels)
        if len(image.shape) == 2:
            height, width = image.shape
            channels = 1
        else:
            height, width, channels = image.shape[:3]

        return True, (width, height, channels), ""
    except Exception as exc:
        return False, None, f"Error while decoding image: {exc}"


def validate_split(
    split_name: str,
    split_dir: Path,
    hash_index: dict[str, list[dict[str, str]]],
) -> dict:
    """
    Recursively validate all files inside one dataset split folder.

    Updates `hash_index` in place with SHA-256 hashes of every readable .jpg file
    so duplicates can be detected both within and across splits.
    """
    result = {
        "exists": False,
        "missing_classes": [],
        "class_stats": {
            letter: {"valid": 0, "invalid": 0, "unexpected": 0}
            for letter in ALPHABET_CLASSES
        },
        "total_jpg": 0,
        "total_valid": 0,
        "total_invalid": 0,
        "total_unexpected": 0,
        "corrupted_files": [],
        "unexpected_files": [],
        "dimensions": Counter(),
    }

    if not split_dir.exists() or not split_dir.is_dir():
        print(f"[ERROR] Missing split folder: {split_dir}")
        return result

    result["exists"] = True

    # Track missing standard alphabet folders (A-Z)
    for letter in ALPHABET_CLASSES:
        class_dir = split_dir / letter
        if not class_dir.exists() or not class_dir.is_dir():
            result["missing_classes"].append(letter)

    if result["missing_classes"]:
        missing_str = ", ".join(result["missing_classes"])
        print(f"[WARNING] Missing class folders in {split_name}: {missing_str}")

    # Recursively gather all files inside this split folder
    all_files = sorted(item for item in split_dir.rglob("*") if item.is_file())
    total_files = len(all_files)
    print(f"Validating {split_name} ({total_files} files found)...", flush=True)

    for index, file_path in enumerate(all_files, start=1):
        if index % 2000 == 0 or index == total_files:
            print(f"  {split_name}: processed {index}/{total_files} files...", flush=True)
        rel_to_split = file_path.relative_to(split_dir)
        # First subfolder name is treated as the class label (e.g., "A")
        label = rel_to_split.parts[0] if len(rel_to_split.parts) > 1 else "(root)"
        rel_project_path = format_relative_path(file_path)

        # Ensure unexpected class folders are also recorded cleanly
        if label not in result["class_stats"]:
            result["class_stats"][label] = {"valid": 0, "invalid": 0, "unexpected": 0}

        # Flag non-.jpg files without crashing
        if file_path.suffix.lower() != EXPECTED_EXTENSION:
            ext = file_path.suffix if file_path.suffix else "(no extension)"
            result["class_stats"][label]["unexpected"] += 1
            result["total_unexpected"] += 1
            result["unexpected_files"].append(f"{rel_project_path} [extension: {ext}]")
            continue

        result["total_jpg"] += 1

        # Compute SHA-256 hash to detect exact duplicate files
        file_hash = compute_sha256(file_path)
        if file_hash is not None:
            hash_index[file_hash].append(
                {
                    "split": split_name,
                    "label": label,
                    "path": rel_project_path,
                }
            )

        # Verify OpenCV can open and decode the image
        is_valid, dims, reason = validate_image(file_path)
        if is_valid and dims is not None:
            result["class_stats"][label]["valid"] += 1
            result["total_valid"] += 1
            result["dimensions"][dims] += 1
        else:
            result["class_stats"][label]["invalid"] += 1
            result["total_invalid"] += 1
            result["corrupted_files"].append(f"{rel_project_path} - {reason}")

    return result


def analyze_duplicates(hash_index: dict[str, list[dict[str, str]]]) -> dict:
    """
    Classify SHA-256 duplicate groups as within-split or cross-split duplicates.
    """
    within_split_groups = defaultdict(list)
    cross_split_groups = []
    cross_split_pairs = Counter()
    cross_class_group_count = 0
    total_extra_copies = 0

    for file_hash, entries in hash_index.items():
        if len(entries) < 2:
            continue

        total_extra_copies += len(entries) - 1
        unique_splits = sorted({entry["split"] for entry in entries})
        unique_labels = sorted({entry["label"] for entry in entries})

        if len(unique_labels) > 1:
            cross_class_group_count += 1

        group = {
            "hash": file_hash,
            "splits": unique_splits,
            "labels": unique_labels,
            "entries": entries,
        }

        if len(unique_splits) == 1:
            within_split_groups[unique_splits[0]].append(group)
        else:
            cross_split_groups.append(group)
            split_combo = " <-> ".join(unique_splits)
            cross_split_pairs[split_combo] += 1

    total_groups = sum(len(groups) for groups in within_split_groups.values()) + len(
        cross_split_groups
    )

    return {
        "total_groups": total_groups,
        "total_extra_copies": total_extra_copies,
        "within_split_groups": dict(within_split_groups),
        "cross_split_groups": cross_split_groups,
        "cross_split_pairs": cross_split_pairs,
        "cross_class_group_count": cross_class_group_count,
    }


def format_split_section(split_name: str, result: dict) -> list[str]:
    """Build report lines for one dataset split's validation summary."""
    lines = [f"\n=== {split_name} Summary ==="]

    if not result["exists"]:
        lines.append(f"[ERROR] Split folder not found: {DATASET_DIR / split_name}")
        return lines

    if result["missing_classes"]:
        lines.append(
            f"[WARNING] Missing alphabet folders: {', '.join(result['missing_classes'])}"
        )

    lines.append(f"  JPG images inspected : {result['total_jpg']}")
    lines.append(f"  Valid images         : {result['total_valid']}")
    lines.append(f"  Corrupted/unreadable : {result['total_invalid']}")
    lines.append(f"  Unexpected files     : {result['total_unexpected']}")

    # Per-class validation table
    header = f"  {'Class':<8} {'Valid':>8} {'Invalid':>9} {'Unexpected':>12} {'JPG Total':>11}"
    separator = "  " + "-" * (len(header) - 2)
    lines.append("\n" + header)
    lines.append(separator)

    sorted_labels = sorted(
        result["class_stats"].keys(),
        key=lambda lbl: (lbl not in ALPHABET_CLASSES, lbl),
    )
    for label in sorted_labels:
        stats = result["class_stats"][label]
        # Skip empty "(root)" unless files actually exist there
        if label == "(root)" and stats["valid"] == 0 and stats["invalid"] == 0 and stats["unexpected"] == 0:
            continue
        jpg_total = stats["valid"] + stats["invalid"]
        lines.append(
            f"  {label:<8} {stats['valid']:>8} {stats['invalid']:>9} "
            f"{stats['unexpected']:>12} {jpg_total:>11}"
        )

    lines.append(separator)
    lines.append(
        f"  {'TOTAL':<8} {result['total_valid']:>8} {result['total_invalid']:>9} "
        f"{result['total_unexpected']:>12} {result['total_jpg']:>11}"
    )

    return lines


def format_dimension_stats(
    overall_dimensions: Counter,
    include_all_details: bool = True,
) -> list[str]:
    """Build report lines summarizing image dimensions and channel counts."""
    lines = ["\n=== Image Dimension Statistics ==="]
    total_valid = sum(overall_dimensions.values())

    if total_valid == 0:
        lines.append("  No valid images available to compute dimension statistics.")
        return lines

    widths = [dims[0] for dims in overall_dimensions]
    heights = [dims[1] for dims in overall_dimensions]
    channels = sorted({dims[2] for dims in overall_dimensions})

    lines.append(f"  Unique dimension profiles : {len(overall_dimensions)}")
    lines.append(f"  Width range (px)          : min={min(widths)}, max={max(widths)}")
    lines.append(f"  Height range (px)         : min={min(heights)}, max={max(heights)}")
    lines.append(f"  Color channels found      : {channels}")

    if len(overall_dimensions) == 1:
        (w, h, c), count = overall_dimensions.most_common(1)[0]
        lines.append(f"  Consistency               : All {count} valid images are {w}x{h} ({c} channels)")
    else:
        lines.append("  Consistency               : Multiple image dimensions detected")

    lines.append("\n  Dimension breakdown (width x height x channels):")
    dim_items = overall_dimensions.most_common()
    limit = len(dim_items) if include_all_details else MAX_CONSOLE_LIST_ITEMS
    for (width, height, channel_count), count in dim_items[:limit]:
        pct = (count / total_valid) * 100
        lines.append(f"    - {width}x{height} ({channel_count}ch): {count} images ({pct:.2f}%)")
    if len(dim_items) > limit:
        lines.append(
            f"    ... {len(dim_items) - limit} more dimension profiles saved in {format_relative_path(REPORT_FILE)}"
        )

    return lines


def format_duplicate_summary(
    duplicate_info: dict,
    include_all_details: bool,
) -> list[str]:
    """
    Build report lines for SHA-256 duplicate image findings.

    When `include_all_details` is False, detailed group listings are capped so
    console output stays concise while the saved report contains everything.
    """
    lines = ["\n=== Duplicate Image Analysis (SHA-256) ==="]
    lines.append(f"  Total duplicate groups       : {duplicate_info['total_groups']}")
    lines.append(f"  Total extra duplicate copies : {duplicate_info['total_extra_copies']}")
    lines.append(
        f"  Groups spanning >1 class     : {duplicate_info['cross_class_group_count']}"
    )

    within_total = sum(len(groups) for groups in duplicate_info["within_split_groups"].values())
    cross_total = len(duplicate_info["cross_split_groups"])
    lines.append(f"  Within-split duplicate groups: {within_total}")
    for split_name in SPLITS:
        count = len(duplicate_info["within_split_groups"].get(split_name, []))
        lines.append(f"    - {split_name:<10}: {count} groups")

    lines.append(f"  Cross-split duplicate groups : {cross_total}")
    if duplicate_info["cross_split_pairs"]:
        for pair, count in duplicate_info["cross_split_pairs"].most_common():
            lines.append(f"    - {pair}: {count} groups")

    if duplicate_info["total_groups"] == 0:
        lines.append("  No exact duplicate images found.")
        return lines

    # Detailed listing of within-split duplicates
    within_all = []
    for split_name in SPLITS:
        for group in duplicate_info["within_split_groups"].get(split_name, []):
            within_all.append((split_name, group))

    if within_all:
        limit = len(within_all) if include_all_details else MAX_CONSOLE_DUPLICATE_GROUPS
        lines.append(f"\n  Within-split duplicate groups (showing {min(limit, len(within_all))} of {len(within_all)}):")
        for idx, (split_name, group) in enumerate(within_all[:limit], start=1):
            label_note = ", ".join(group["labels"])
            lines.append(
                f"    [{idx}] {split_name} | classes=[{label_note}] | sha256={group['hash'][:12]}..."
            )
            for entry in group["entries"]:
                lines.append(f"        - {entry['path']}")
        if len(within_all) > limit:
            lines.append(
                f"    ... {len(within_all) - limit} more within-split groups saved in {format_relative_path(REPORT_FILE)}"
            )

    # Detailed listing of cross-split duplicates (important for data leakage checks)
    cross_all = duplicate_info["cross_split_groups"]
    if cross_all:
        limit = len(cross_all) if include_all_details else MAX_CONSOLE_DUPLICATE_GROUPS
        lines.append(f"\n  Cross-split duplicate groups (showing {min(limit, len(cross_all))} of {len(cross_all)}):")
        for idx, group in enumerate(cross_all[:limit], start=1):
            split_note = " <-> ".join(group["splits"])
            label_note = ", ".join(group["labels"])
            lines.append(
                f"    [{idx}] {split_note} | classes=[{label_note}] | sha256={group['hash'][:12]}..."
            )
            for entry in group["entries"]:
                lines.append(f"        - {entry['path']}")
        if len(cross_all) > limit:
            lines.append(
                f"    ... {len(cross_all) - limit} more cross-split groups saved in {format_relative_path(REPORT_FILE)}"
            )

    return lines


def format_file_list_section(
    title: str,
    items: list[str],
    include_all_details: bool,
) -> list[str]:
    """Format a section listing corrupted or unexpected files."""
    lines = [f"\n=== {title} ({len(items)}) ==="]
    if not items:
        lines.append("  None found.")
        return lines

    limit = len(items) if include_all_details else MAX_CONSOLE_LIST_ITEMS
    for item in items[:limit]:
        lines.append(f"  - {item}")
    if len(items) > limit:
        lines.append(
            f"  ... {len(items) - limit} more saved in {format_relative_path(REPORT_FILE)}"
        )
    return lines


def build_report_lines(
    split_results: dict[str, dict],
    overall_dimensions: Counter,
    duplicate_info: dict,
    all_corrupted: list[str],
    all_unexpected: list[str],
    include_all_details: bool,
) -> list[str]:
    """Assemble the complete validation report as a list of text lines."""
    total_jpg = sum(result["total_jpg"] for result in split_results.values())
    total_valid = sum(result["total_valid"] for result in split_results.values())
    total_invalid = sum(result["total_invalid"] for result in split_results.values())
    total_unexpected = sum(result["total_unexpected"] for result in split_results.values())

    lines = [
        "AI-Based Adaptive Sign Language Recognition Agent - Image Validation Report",
        "=========================================================================",
        f"Dataset path : {DATASET_DIR}",
        f"Report path  : {REPORT_FILE}",
    ]

    # Per-split tables and summaries
    for split_name in SPLITS:
        lines.extend(format_split_section(split_name, split_results[split_name]))

    # Overall validation summary
    lines.extend(
        [
            "\n=== Overall Validation Summary ===",
            f"  Total JPG images inspected : {total_jpg}",
            f"  Valid images               : {total_valid}",
            f"  Corrupted/unreadable       : {total_invalid}",
            f"  Unexpected file formats    : {total_unexpected}",
            f"  Total duplicate groups     : {duplicate_info['total_groups']}",
            f"  Extra duplicate copies     : {duplicate_info['total_extra_copies']}",
        ]
    )

    lines.extend(format_dimension_stats(overall_dimensions, include_all_details))
    lines.extend(format_file_list_section("Corrupted / Unreadable Images", all_corrupted, include_all_details))
    lines.extend(format_file_list_section("Unexpected File Formats", all_unexpected, include_all_details))
    lines.extend(format_duplicate_summary(duplicate_info, include_all_details))

    return lines


def save_report(lines: list[str], report_path: Path) -> None:
    """Create the reports directory if needed and save the validation report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run image validation across Training, Validation, and Testing splits."""
    print("AI-Based Adaptive Sign Language Recognition Agent - Image Validation")
    print(f"Dataset path: {DATASET_DIR}\n")

    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        error_lines = [
            "AI-Based Adaptive Sign Language Recognition Agent - Image Validation Report",
            "=========================================================================",
            f"[ERROR] Dataset folder not found at: {DATASET_DIR}",
            "Please make sure 'dataset/' exists in the project root with Training/, Validation/, and Testing/ subfolders.",
        ]
        print("\n".join(error_lines))
        save_report(error_lines, REPORT_FILE)
        print(f"\nReport saved to: {REPORT_FILE}")
        return

    hash_index: dict[str, list[dict[str, str]]] = defaultdict(list)
    split_results: dict[str, dict] = {}
    overall_dimensions: Counter = Counter()
    all_corrupted: list[str] = []
    all_unexpected: list[str] = []

    for split_name in SPLITS:
        split_dir = DATASET_DIR / split_name
        result = validate_split(split_name, split_dir, hash_index)
        split_results[split_name] = result
        overall_dimensions.update(result["dimensions"])
        all_corrupted.extend(result["corrupted_files"])
        all_unexpected.extend(result["unexpected_files"])

    duplicate_info = analyze_duplicates(hash_index)

    # Print concise summary to terminal
    console_lines = build_report_lines(
        split_results,
        overall_dimensions,
        duplicate_info,
        all_corrupted,
        all_unexpected,
        include_all_details=False,
    )
    print("\n" + "\n".join(console_lines))

    # Save complete detailed report to reports/image_validation_report.txt
    full_lines = build_report_lines(
        split_results,
        overall_dimensions,
        duplicate_info,
        all_corrupted,
        all_unexpected,
        include_all_details=True,
    )
    save_report(full_lines, REPORT_FILE)
    print(f"\nDetailed report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
