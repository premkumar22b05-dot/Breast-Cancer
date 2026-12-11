"""Reproducibility helpers."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Seed python, numpy, and torch (CPU + CUDA) RNGs for reproducibility.

    Args:
        seed: The random seed to apply everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms where possible (may slow things down slightly).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
