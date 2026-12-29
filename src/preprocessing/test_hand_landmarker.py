"""
Small smoke-test script for MediaPipe HandLandmarker (Tasks API).

Loads models/hand_landmarker.task in IMAGE mode, reads five sample images
from reports/clean_training_manifest.csv (spread across different alphabet
classes), runs hand landmark detection, prints detection details, closes the
landmarker cleanly, and prints a final summary.

Run from the project root using the project's virtual environment:
    .\\.venv\\Scripts\\python.exe src/preprocessing/test_hand_landmarker.py
"""

import csv
from pathlib import Path

import cv2
import mediapipe as mp

# Resolve paths relative to the project root (src/preprocessing/test_hand_landmarker.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_FILE = PROJECT_ROOT / "reports" / "clean_training_manifest.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "hand_landmarker.task"

NUM_SAMPLE_IMAGES = 5
MAX_NUM_HANDS = 2  # Many ISL alphabet signs use two hands


def load_sample_rows(manifest_path: Path, count: int = NUM_SAMPLE_IMAGES) -> list[dict[str, str]]:
    """
    Read sample rows from the clean training manifest.

    Selects one image per class spread evenly across the available alphabet
    classes so the test checks varied hand shapes.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Clean training manifest not found: {manifest_path}")

    first_row_by_class: dict[str, dict[str, str]] = {}
    all_rows: list[dict[str, str]] = []

    with manifest_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            all_rows.append(row)
            label = (row.get("Alphabet Class") or "").strip()
            if label and label not in first_row_by_class:
                first_row_by_class[label] = row

    if not all_rows:
        return []

    classes = sorted(first_row_by_class.keys())
    if len(classes) >= count:
        step = (len(classes) - 1) / (count - 1) if count > 1 else 0
        chosen_classes = [classes[round(i * step)] for i in range(count)]
        return [first_row_by_class[label] for label in chosen_classes]

    return all_rows[:count]


def create_landmarker(model_path: Path) -> mp.tasks.vision.HandLandmarker:
    """Create a MediaPipe HandLandmarker instance configured for static IMAGE mode."""
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Valid model file not found: {model_path}")

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=MAX_NUM_HANDS,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def detect_hands_in_image(
    landmarker: mp.tasks.vision.HandLandmarker,
    image_path: Path,
) -> tuple[bool, int, list[int], str]:
    """
    Load an image with OpenCV, convert BGR to RGB, and detect hand landmarks.

    Returns:
        (loaded_ok, num_hands, landmarks_per_hand, error_message)
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None or image_bgr.size == 0:
        return False, 0, [], "OpenCV could not read or decode image"

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    result = landmarker.detect(mp_image)
    hand_landmarks_list = result.hand_landmarks or []
    landmark_counts = [len(hand_landmarks) for hand_landmarks in hand_landmarks_list]
    return True, len(hand_landmarks_list), landmark_counts, ""


def main() -> None:
    """Run the 5-image MediaPipe HandLandmarker test."""
    print("AI-Based Adaptive Sign Language Recognition Agent - HandLandmarker Test")
    print(f"Manifest : {MANIFEST_FILE}")
    print(f"Model    : {MODEL_FILE}\n")

    try:
        samples = load_sample_rows(MANIFEST_FILE, NUM_SAMPLE_IMAGES)
    except Exception as exc:
        print(f"[ERROR] Failed to read manifest: {exc}")
        return

    if not samples:
        print("[ERROR] No sample image entries found in the manifest.")
        return

    successful_detections = 0
    failed_detections = 0

    try:
        landmarker = create_landmarker(MODEL_FILE)
    except Exception as exc:
        print(f"[ERROR] Failed to initialize HandLandmarker: {exc}")
        return

    try:
        for index, row in enumerate(samples, start=1):
            rel_path = row["Image Path"]
            label = row["Alphabet Class"]
            image_path = PROJECT_ROOT / rel_path

            print(f"[{index}/{len(samples)}] Image: {rel_path} (class={label})")
            loaded_ok, num_hands, landmark_counts, error_msg = detect_hands_in_image(
                landmarker,
                image_path,
            )

            if not loaded_ok:
                failed_detections += 1
                print(f"  [ERROR] {error_msg}")
                continue

            print(f"  Detected hands: {num_hands}")
            if num_hands == 0:
                failed_detections += 1
                print("  Result: No hand detected.")
            else:
                successful_detections += 1
                for hand_idx, landmark_count in enumerate(landmark_counts, start=1):
                    print(f"  Hand {hand_idx}: {landmark_count} landmarks")
    finally:
        # Always close the landmarker to release native resources
        landmarker.close()
        print("\nHandLandmarker closed cleanly.")

    print("\n=== Detection Summary ===")
    print(f"  Total sample images tested : {len(samples)}")
    print(f"  Successful detections      : {successful_detections}")
    print(f"  Failed detections          : {failed_detections}")


if __name__ == "__main__":
    main()
