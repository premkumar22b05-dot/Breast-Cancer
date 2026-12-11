"""torch.utils.data.Dataset wrapper that ties dataset_loader.Sample objects
to the augmentation pipelines."""
from typing import List

import cv2
import numpy as np
from torch.utils.data import Dataset

from dataset_loader import Sample


class HistopathologyDataset(Dataset):
    """Loads BreaKHis-style histopathology images with the given transform."""

    def __init__(self, samples: List[Sample], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = cv2.imread(sample.path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        augmented = self.transform(image=image)
        tensor = augmented["image"]
        return tensor, sample.label
