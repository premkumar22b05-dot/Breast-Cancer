"""Phase 4: Feature extraction with EfficientNet-B3.

Wraps a timm EfficientNet-B3 backbone (ImageNet pretrained), exposing the
last convolutional feature map (before global pooling) so downstream
CBAM/ASPP/ViT stages can operate on spatial features rather than a pooled
vector. Supports freezing for warm-up and later fine-tuning.
"""
import timm
import torch
import torch.nn as nn


class EfficientNetB3Backbone(nn.Module):
    """EfficientNet-B3 feature extractor returning a (B, C, H, W) feature map."""

    def __init__(self, pretrained: bool = True, freeze: bool = True):
        super().__init__()
        # features_only=True exposes intermediate feature maps; we take the
        # deepest stage as the backbone output fed into CBAM/ASPP.
        self.backbone = timm.create_model(
            "efficientnet_b3", pretrained=pretrained, features_only=True, out_indices=(4,)
        )
        self.out_channels = self.backbone.feature_info.channels()[-1]  # 384 for effnet-b3
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int = 2) -> None:
        """Unfreeze only the last ``n`` blocks for fine-tuning, keeping early
        layers (generic edge/texture filters) frozen."""
        blocks = list(self.backbone.blocks)
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the last-stage feature map, shape (B, out_channels, H/32, W/32)."""
        features = self.backbone(x)
        return features[-1]


if __name__ == "__main__":
    model = EfficientNetB3Backbone()
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print("EfficientNet-B3 feature map shape:", out.shape)
