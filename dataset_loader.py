"""Phase 1: Dataset loading.

Automatically discovers histopathology images from a BreaKHis-style directory,
optionally flattens magnification sub-folders (40X/100X/200X/400X), verifies
images are readable, and produces stratified train/val/test splits (70/15/15).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split

from utils import get_logger

logger = get_logger(__name__)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
CLASSES = ["benign", "malignant"]
MAGNIFICATIONS = {"40x", "100x", "200x", "400x"}


@dataclass
class Sample:
    path: str
    label: int  # 0 = benign, 1 = malignant


def _is_readable_image(path: str) -> bool:
    """Return True if PIL can open and verify the image without error."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def discover_samples(data_dir: str) -> List[Sample]:
    """Walk ``data_dir`` and collect all valid (image_path, label) samples.

    Handles two layouts transparently:
        data_dir/benign/*.png
        data_dir/benign/40X/*.png  (magnification sub-folders get merged)

    Corrupted or unreadable images are skipped with a warning.
    """
    data_root = Path(data_dir)
    samples: List[Sample] = []
    skipped = 0

    for class_idx, class_name in enumerate(CLASSES):
        class_dir = data_root / class_name
        if not class_dir.exists():
            logger.warning("Class folder not found: %s", class_dir)
            continue

        # Recursively find every image file under this class folder, which
        # naturally merges any 40X/100X/200X/400X magnification sub-folders.
        for file_path in class_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                if _is_readable_image(str(file_path)):
                    samples.append(Sample(path=str(file_path), label=class_idx))
                else:
                    skipped += 1
                    logger.warning("Skipping corrupted/unreadable image: %s", file_path)

    logger.info(
        "Discovered %d valid images (%d skipped as corrupted/unreadable) across classes: %s",
        len(samples), skipped, CLASSES,
    )
    return samples


def split_dataset(
    samples: List[Sample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """Stratified split into train/val/test preserving class balance."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    labels = [s.label for s in samples]
    train, remaining = train_test_split(
        samples, train_size=train_ratio, stratify=labels, random_state=seed
    )
    remaining_labels = [s.label for s in remaining]
    val_size = val_ratio / (val_ratio + test_ratio)
    val, test = train_test_split(
        remaining, train_size=val_size, stratify=remaining_labels, random_state=seed
    )
    return train, val, test


def summarize(samples: List[Sample], name: str) -> None:
    """Print total count and per-class distribution for a split."""
    counts = {c: 0 for c in CLASSES}
    for s in samples:
        counts[CLASSES[s.label]] += 1
    logger.info("%s set: %d images | distribution: %s", name, len(samples), counts)


def load_and_split(data_dir: str, seed: int = 42):
    """End-to-end Phase 1 entry point: discover images and split them.

    Returns:
        (train_samples, val_samples, test_samples)
    """
    samples = discover_samples(data_dir)
    if not samples:
        raise FileNotFoundError(
            f"No images found under '{data_dir}'. Expected 'benign/' and 'malignant/' "
            "sub-folders (see README for the expected BreaKHis layout)."
        )

    train, val, test = split_dataset(samples, seed=seed)

    logger.info("Total images: %d", len(samples))
    summarize(train, "Training")
    summarize(val, "Validation")
    summarize(test, "Testing")

    return train, val, test


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect dataset split summary.")
    parser.add_argument("--data-dir", default="dataset")
    args = parser.parse_args()
    load_and_split(args.data_dir)
