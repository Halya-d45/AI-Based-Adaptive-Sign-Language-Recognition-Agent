"""
Dataset inspection script for the AI-Based Adaptive Sign Language Recognition Agent.

Reads images from dataset/Training, dataset/Testing, and dataset/Validation,
counts images per alphabet class, checks for corrupted/unreadable files,
displays sample images with their dimensions and color channels, and saves
class-distribution reports to outputs/reports/.

Run from the project root:
    python src/data/inspect_dataset.py
"""

from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import pandas as pd

# Relative paths so the script works on any team member's computer
DATASET_DIR = Path("dataset")
REPORTS_DIR = Path("outputs") / "reports"
SPLITS = ["Training", "Testing", "Validation"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_SAMPLES_TO_SHOW = 9


def get_class_folders(split_dir: Path) -> list[Path]:
    """Return all class subfolders inside a split directory, sorted by name."""
    return sorted(
        folder for folder in split_dir.iterdir()
        if folder.is_dir()
    )


def check_image(image_path: Path) -> tuple[bool, tuple[int, ...] | None]:
    """
    Attempt to load an image with OpenCV.

    Returns:
        (True, image.shape) if the image is readable and non-empty.
        (False, None) if the image is corrupted or unreadable.
    """
    try:
        image = cv2.imread(str(image_path))
        if image is None or image.size == 0:
            return False, None
        return True, image.shape
    except Exception:
        return False, None


def get_image_dimensions(shape: tuple[int, ...]) -> tuple[int, int, int]:
    """Extract (height, width, channels) from an OpenCV image shape."""
    if len(shape) == 2:
        height, width = shape
        channels = 1  # Grayscale image
    else:
        height, width, channels = shape[:3]
    return height, width, channels


def inspect_split(split_name: str, split_dir: Path) -> dict:
    """
    Inspect one dataset split (Training, Testing, or Validation).

    Counts valid and corrupted images per class and collects one sample image
    per class (used later for display and dimension reporting).
    """
    result = {
        "exists": False,
        "counts": {},
        "total_valid": 0,
        "corrupted": [],
        "samples": {},
    }

    if not split_dir.exists() or not split_dir.is_dir():
        print(f"[WARNING] Split folder not found: {split_dir}")
        return result

    result["exists"] = True
    class_folders = get_class_folders(split_dir)

    if not class_folders:
        print(f"[WARNING] No alphabet class folders found in: {split_dir}")
        return result

    print(f"\nScanning {split_name} ({len(class_folders)} classes)...")

    for class_folder in class_folders:
        label = class_folder.name
        valid_count = 0

        # Collect image files inside this class folder
        image_files = sorted(
            file_path for file_path in class_folder.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in image_files:
            is_valid, shape = check_image(image_path)
            if is_valid and shape is not None:
                valid_count += 1
                # Save the first valid image from this class as a sample
                if label not in result["samples"]:
                    result["samples"][label] = {
                        "label": label,
                        "split": split_name,
                        "path": image_path,
                        "shape": shape,
                    }
            else:
                result["corrupted"].append(str(image_path))

        result["counts"][label] = valid_count
        result["total_valid"] += valid_count

    return result


def build_distribution_dataframe(
    split_results: dict[str, dict],
    split_names: list[str],
) -> pd.DataFrame:
    """Create a Pandas DataFrame summarizing image counts per label and split."""
    # Automatically gather all unique alphabet labels found across splits
    all_labels = sorted(
        {
            label
            for result in split_results.values()
            for label in result["counts"].keys()
        }
    )

    rows = []
    for label in all_labels:
        row = {"Label": label}
        total = 0
        for split_name in split_names:
            count = split_results[split_name]["counts"].get(label, 0)
            row[split_name] = count
            total += count
        row["Total"] = total
        rows.append(row)

    columns = ["Label", *split_names, "Total"]
    return pd.DataFrame(rows, columns=columns)


def pick_sample_images(
    split_results: dict[str, dict],
    max_samples: int = MAX_SAMPLES_TO_SHOW,
) -> list[dict]:
    """
    Pick sample images from different alphabet classes, spread evenly across A-Z.
    Prefers the Training split and falls back to other splits if needed.
    """
    samples_by_label = {}
    for split_name in SPLITS:
        for label, sample in split_results[split_name]["samples"].items():
            if label not in samples_by_label:
                samples_by_label[label] = sample

    labels = sorted(samples_by_label.keys())
    if not labels:
        return []

    if len(labels) <= max_samples:
        chosen_labels = labels
    else:
        # Select evenly spaced indices across the available alphabet labels
        step = (len(labels) - 1) / (max_samples - 1)
        chosen_labels = [labels[round(i * step)] for i in range(max_samples)]

    return [samples_by_label[label] for label in chosen_labels]


def print_sample_metadata(samples: list[dict]) -> list[str]:
    """Print dimensions and color channels for each sample image."""
    lines = []
    print("\n--- Sample Image Details ---")
    if not samples:
        msg = "No valid sample images available to display."
        print(msg)
        lines.append(msg)
        return lines

    for sample in samples:
        height, width, channels = get_image_dimensions(sample["shape"])
        line = (
            f"Label '{sample['label']}' ({sample['split']}): "
            f"width={width}px, height={height}px, channels={channels} | {sample['path']}"
        )
        print(line)
        lines.append(line)

    return lines


def display_sample_images(samples: list[dict], reports_dir: Path) -> None:
    """Display sample images in a Matplotlib grid and save a copy to reports/."""
    if not samples:
        return

    cols = 3
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.5 * rows))
    axes_list = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, sample in zip(axes_list, samples):
        image_bgr = cv2.imread(str(sample["path"]))
        if image_bgr is None:
            ax.set_title(f"{sample['label']} (unreadable)")
            ax.axis("off")
            continue

        # OpenCV loads images in BGR format; convert to RGB for Matplotlib
        if len(image_bgr.shape) == 2:
            ax.imshow(image_bgr, cmap="gray")
        elif image_bgr.shape[2] == 4:
            image_rgba = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGBA)
            ax.imshow(image_rgba)
        else:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(image_rgb)

        height, width, channels = get_image_dimensions(image_bgr.shape)
        ax.set_title(f"Class: {sample['label']} ({width}x{height}, {channels}ch)")
        ax.axis("off")

    # Hide any unused subplot slots
    for ax in axes_list[len(samples):]:
        ax.axis("off")

    fig.suptitle("Sample ISL Alphabet Images", fontsize=14, fontweight="bold")
    fig.tight_layout()

    output_path = reports_dir / "sample_images.png"
    fig.savefig(output_path, dpi=150)
    print(f"Saved sample image grid to: {output_path}")

    plt.show()
    plt.close(fig)


def save_distribution_chart(
    df: pd.DataFrame,
    split_names: list[str],
    reports_dir: Path,
) -> None:
    """Save a grouped bar chart showing class counts across splits."""
    if df.empty:
        return

    ax = df.set_index("Label")[split_names].plot(
        kind="bar",
        figsize=(14, 6),
        width=0.8,
    )
    ax.set_title("ISL Dataset Class Distribution by Split")
    ax.set_xlabel("Alphabet Class")
    ax.set_ylabel("Number of Valid Images")
    ax.legend(title="Split")
    plt.xticks(rotation=0)
    plt.tight_layout()

    chart_path = reports_dir / "class_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved class distribution chart to: {chart_path}")


def save_reports(
    df: pd.DataFrame,
    split_results: dict[str, dict],
    corrupted_files: list[str],
    sample_lines: list[str],
    reports_dir: Path,
) -> None:
    """Save CSV distribution table, chart, and text summary in outputs/reports/."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    csv_path = reports_dir / "class_distribution.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved class distribution CSV to: {csv_path}")

    save_distribution_chart(df, SPLITS, reports_dir)

    summary_path = reports_dir / "dataset_summary.txt"
    total_valid = sum(result["total_valid"] for result in split_results.values())

    with summary_path.open("w", encoding="utf-8") as report_file:
        report_file.write("ISL Dataset Inspection Report\n")
        report_file.write("=============================\n\n")

        report_file.write("Split Totals (Valid Images)\n")
        report_file.write("---------------------------\n")
        for split_name in SPLITS:
            count = split_results[split_name]["total_valid"]
            status = "" if split_results[split_name]["exists"] else " (folder missing)"
            report_file.write(f"{split_name}: {count}{status}\n")
        report_file.write(f"Grand Total: {total_valid}\n\n")

        report_file.write("Class Distribution\n")
        report_file.write("------------------\n")
        if df.empty:
            report_file.write("No classes found.\n\n")
        else:
            report_file.write(df.to_string(index=False) + "\n\n")

        report_file.write("Sample Image Details\n")
        report_file.write("--------------------\n")
        for line in sample_lines:
            report_file.write(line + "\n")
        report_file.write("\n")

        report_file.write(f"Corrupted or Unreadable Images ({len(corrupted_files)})\n")
        report_file.write("-------------------------------------\n")
        if corrupted_files:
            for file_path in corrupted_files:
                report_file.write(f"- {file_path}\n")
        else:
            report_file.write("None found.\n")

    print(f"Saved inspection summary to: {summary_path}")


def main() -> None:
    """Run the full dataset inspection workflow."""
    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        print(
            f"[ERROR] Dataset folder '{DATASET_DIR}' was not found.\n"
            "Please run this script from the project root directory:\n"
            "    python src/data/inspect_dataset.py"
        )
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Inspect each split folder
    split_results = {}
    all_corrupted = []
    for split_name in SPLITS:
        split_dir = DATASET_DIR / split_name
        result = inspect_split(split_name, split_dir)
        split_results[split_name] = result
        all_corrupted.extend(result["corrupted"])

    # Build and print class distribution table
    df = build_distribution_dataframe(split_results, SPLITS)

    print("\n--- Class Distribution (Valid Images) ---")
    if df.empty:
        print("No valid classes/images found in the dataset splits.")
    else:
        print(df.to_string(index=False))

    # Print total images per split and grand total
    print("\n--- Total Valid Images per Split ---")
    grand_total = 0
    for split_name in SPLITS:
        count = split_results[split_name]["total_valid"]
        grand_total += count
        print(f"{split_name}: {count}")
    print(f"Grand Total: {grand_total}")

    # Report any corrupted or unreadable images
    print(f"\n--- Corrupted / Unreadable Images: {len(all_corrupted)} ---")
    for file_path in all_corrupted[:20]:
        print(f"  - {file_path}")
    if len(all_corrupted) > 20:
        print(f"  ... and {len(all_corrupted) - 20} more (see outputs/reports/dataset_summary.txt)")

    # Select samples, display dimensions/channels, save reports, and show images
    samples = pick_sample_images(split_results, MAX_SAMPLES_TO_SHOW)
    sample_lines = print_sample_metadata(samples)
    save_reports(df, split_results, all_corrupted, sample_lines, REPORTS_DIR)
    display_sample_images(samples, REPORTS_DIR)


if __name__ == "__main__":
    main()
