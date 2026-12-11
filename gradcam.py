"""Phase 8: Explainable AI via Grad-CAM.

Hooks the final convolutional feature map fed into the classification head
(post CBAM/ASPP) to produce class-discriminative heatmaps highlighting
suspicious tissue regions, then overlays them on the original image.
"""
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from preprocessing import IMAGE_SIZE


class GradCAM:
    """Minimal, dependency-light Grad-CAM implementation targeting a chosen layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None) -> Tuple[np.ndarray, int]:
        """Run a forward+backward pass and produce a normalized [0,1] heatmap.

        Args:
            input_tensor: preprocessed image tensor, shape (1, 3, 224, 224).
            class_idx: class to explain; defaults to the predicted class.

        Returns:
            (heatmap in [0,1] at (H,W) of the target layer, class_idx used)
        """
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        score = output[:, class_idx].sum()
        score.backward()

        # Global-average-pool the gradients over spatial dims -> channel weights.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        weighted_activations = (weights * self.activations).sum(dim=1)  # (B, H, W)
        heatmap = F.relu(weighted_activations).squeeze(0).cpu().numpy()

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        return heatmap, class_idx


def overlay_heatmap(
    original_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    """Resize heatmap to the original image size and alpha-blend as a JET colormap."""
    h, w = original_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(colored_heatmap, alpha, original_bgr, 1 - alpha, 0)
    return overlay


def generate_gradcam_overlay(model, target_layer, image_path: str, input_tensor: torch.Tensor):
    """Convenience wrapper: returns (original_bgr, overlay_bgr, class_idx).

    ``input_tensor`` must already be preprocessed/normalized and batched (1,3,224,224),
    and must have requires_grad enabled upstream (handled automatically here).
    """
    input_tensor = input_tensor.clone().requires_grad_(True)
    cam = GradCAM(model, target_layer)
    heatmap, class_idx = cam.generate(input_tensor)

    original = cv2.imread(image_path)
    original = cv2.resize(original, IMAGE_SIZE)
    overlay = overlay_heatmap(original, heatmap)
    return original, overlay, class_idx
