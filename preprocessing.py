"""Phase 2: Image preprocessing.

Resizes images to 224x224, converts to RGB, and normalizes using ImageNet
statistics (matching the pretrained EfficientNet-B3 backbone). Also provides
a standalone routine to scan a folder and report/remove corrupted images.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from utils import get_logger

logger = get_logger(__name__)

IMAGE_SIZE: Tuple[int, int] = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_image_rgb(path: str) -> Image.Image:
    """Open an image file and force conversion to RGB."""
    with Image.open(path) as img:
        return img.convert("RGB")


def resize_image(img: Image.Image, size: Tuple[int, int] = IMAGE_SIZE) -> Image.Image:
    """Resize an image to the target (width, height) using high-quality resampling."""
    return img.resize(size, Image.BICUBIC)


def normalize_array(arr: np.ndarray) -> np.ndarray:
    """Scale a uint8 HWC array to [0, 1] and apply ImageNet mean/std normalization."""
    arr = arr.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    return (arr - mean) / std


def preprocess_image(path: str) -> np.ndarray:
    """Full single-image preprocessing pipeline: load -> RGB -> resize -> normalize.

    Returns:
        A normalized HWC float32 numpy array of shape (224, 224, 3).
    """
    img = load_image_rgb(path)
    img = resize_image(img)
    arr = np.array(img)
    return normalize_array(arr)


def scan_and_report_corrupted(data_dir: str, remove: bool = False) -> int:
    """Scan every image under data_dir; optionally delete unreadable files.

    Returns:
        Count of corrupted/unreadable images found.
    """
    root = Path(data_dir)
    corrupted = 0
    total = 0
    for file_path in root.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            continue
        total += 1
        try:
            with Image.open(file_path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError):
            corrupted += 1
            logger.warning("Corrupted image: %s", file_path)
            if remove:
                file_path.unlink(missing_ok=True)
                logger.info("Removed: %s", file_path)

    logger.info(
        "Preprocessing summary — scanned: %d, corrupted: %d, %s",
        total, corrupted, "removed" if remove else "kept (dry run)",
    )
    return corrupted


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scan dataset for corrupted images.")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--remove", action="store_true", help="Delete corrupted files.")
    args = parser.parse_args()
    scan_and_report_corrupted(args.data_dir, remove=args.remove)
