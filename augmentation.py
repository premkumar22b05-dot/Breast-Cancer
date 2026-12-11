"""Phase 3: Data augmentation.

Uses Albumentations to apply rotation, flips, brightness/contrast, zoom,
random crop, and random shift, improving model robustness to staining and
scanner variation typical of histopathology slides.
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2

from preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_train_transforms() -> A.Compose:
    """Augmentation pipeline applied only to the training split."""
    return A.Compose(
        [
            A.Resize(*IMAGE_SIZE),
            A.Rotate(limit=25, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.06, scale_limit=0.15, rotate_limit=0, p=0.5
            ),  # random shift + zoom
            A.RandomResizedCrop(
                size=IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.3
            ),  # random crop
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_eval_transforms() -> A.Compose:
    """Deterministic pipeline for validation/testing/inference (no augmentation)."""
    return A.Compose(
        [
            A.Resize(*IMAGE_SIZE),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
