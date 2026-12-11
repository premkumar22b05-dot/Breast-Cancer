"""Automatic hardware detection: CUDA GPU, Apple MPS, or CPU fallback."""
import torch


def get_device(verbose: bool = True) -> torch.device:
    """Return the best available torch device.

    Priority: CUDA > Apple MPS > CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        if verbose:
            print(f"[device] Using CUDA GPU: {name}")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
        if verbose:
            print("[device] Using Apple MPS backend")
    else:
        device = torch.device("cpu")
        if verbose:
            print("[device] No GPU detected, falling back to CPU")
    return device
