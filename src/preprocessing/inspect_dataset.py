"""
Dataset image counter for the AI-Based Adaptive Sign Language Recognition Agent.

Uses Python's built-in pathlib module to count .jpg images across all 26
alphabet folders (A-Z) in Training, Validation, and Testing.

Run from the project root:
    python src/preprocessing/inspect_dataset.py
"""

from pathlib import Path
import string

# Resolve the project root relative to this file (src/preprocessing/inspect_dataset.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"

# Dataset splits to inspect (in the requested order)
SPLITS = ["Training", "Validation", "Testing"]

# Expected 26 alphabet subfolders (A through Z)
ALPHABET_CLASSES = list(string.ascii_uppercase)


def count_jpg_images(folder: Path) -> int:
    """Count all .jpg image files directly inside the given folder."""
    return sum(
        1
        for item in folder.iterdir()
        if item.is_file() and item.suffix.lower() == ".jpg"
    )


def inspect_split(split_name: str, split_dir: Path) -> tuple[dict[str, int], int]:
    """
    Inspect one split folder (Training, Validation, or Testing).

    Returns:
        A tuple of (counts_per_class, split_total).
    """
    counts = {letter: 0 for letter in ALPHABET_CLASSES}

    if not split_dir.exists() or not split_dir.is_dir():
        print(f"[ERROR] Missing split folder: {split_dir}")
        return counts, 0

    print(f"\n=== {split_name} ===")
    missing_classes = []
    split_total = 0

    for letter in ALPHABET_CLASSES:
        class_dir = split_dir / letter
        if not class_dir.exists() or not class_dir.is_dir():
            missing_classes.append(letter)
            print(f"  {letter}: 0  [WARNING: folder not found]")
            continue

        image_count = count_jpg_images(class_dir)
        counts[letter] = image_count
        split_total += image_count
        print(f"  {letter}: {image_count}")

    if missing_classes:
        print(f"  [WARNING] Missing class folders in {split_name}: {', '.join(missing_classes)}")

    print(f"  Total in {split_name}: {split_total}")
    return counts, split_total


def print_summary_table(
    all_counts: dict[str, dict[str, int]],
    split_totals: dict[str, int],
) -> None:
    """Print a combined table comparing counts for A-Z across all splits."""
    header = f"{'Class':<6} {'Training':>10} {'Validation':>12} {'Testing':>10} {'Total':>10}"
    separator = "-" * len(header)

    print("\n=== Summary Table (A-Z) ===")
    print(header)
    print(separator)

    overall_total = 0
    for letter in ALPHABET_CLASSES:
        train_count = all_counts["Training"][letter]
        val_count = all_counts["Validation"][letter]
        test_count = all_counts["Testing"][letter]
        row_total = train_count + val_count + test_count
        overall_total += row_total

        print(
            f"{letter:<6} {train_count:>10} {val_count:>12} {test_count:>10} {row_total:>10}"
        )

    print(separator)
    print(
        f"{'TOTAL':<6} "
        f"{split_totals['Training']:>10} "
        f"{split_totals['Validation']:>12} "
        f"{split_totals['Testing']:>10} "
        f"{overall_total:>10}"
    )

    print("\n=== Folder Totals ===")
    for split_name in SPLITS:
        print(f"  {split_name:<10}: {split_totals[split_name]} images")
    print(f"  {'Overall':<10}: {overall_total} images")


def main() -> None:
    """Run the dataset inspection and print the full report."""
    print("AI-Based Adaptive Sign Language Recognition Agent - Dataset Inspection")
    print(f"Dataset path: {DATASET_DIR}")

    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        print(
            f"\n[ERROR] Dataset folder not found at: {DATASET_DIR}\n"
            "Please make sure the 'dataset/' folder exists in the project root "
            "and contains Training/, Validation/, and Testing/ subfolders."
        )
        return

    all_counts = {}
    split_totals = {}

    for split_name in SPLITS:
        split_dir = DATASET_DIR / split_name
        counts, total = inspect_split(split_name, split_dir)
        all_counts[split_name] = counts
        split_totals[split_name] = total

    print_summary_table(all_counts, split_totals)


if __name__ == "__main__":
    main()
