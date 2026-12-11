"""Full pipeline: EfficientNet-B3 -> CBAM -> ASPP -> Vision Transformer.

Also exposes ablation variants (backbone only / +CBAM / +CBAM+ASPP) so
evaluation.py can produce the requested comparison table.
"""
from typing import Literal

import torch
import torch.nn as nn

from aspp import ASPP
from cbam import CBAM
from efficientnet import EfficientNetB3Backbone
from vit import VisionTransformerHead

Variant = Literal["efficientnet", "efficientnet_cbam", "efficientnet_cbam_aspp", "full"]


class BreastCancerClassifier(nn.Module):
    """End-to-end classifier with a configurable ablation ``variant``.

    variant:
        "efficientnet"            -> EfficientNet-B3 + global-avg-pool + linear head
        "efficientnet_cbam"       -> + CBAM, then global-avg-pool + linear head
        "efficientnet_cbam_aspp"  -> + CBAM + ASPP, then global-avg-pool + linear head
        "full" (default)          -> + CBAM + ASPP + Vision Transformer head
    """

    def __init__(
        self,
        num_classes: int = 2,
        variant: Variant = "full",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        aspp_channels: int = 256,
        vit_embed_dim: int = 256,
        vit_depth: int = 4,
        vit_heads: int = 8,
    ):
        super().__init__()
        self.variant = variant
        self.backbone = EfficientNetB3Backbone(pretrained=pretrained, freeze=freeze_backbone)
        feat_channels = self.backbone.out_channels

        self.cbam = CBAM(feat_channels) if variant != "efficientnet" else None

        if variant in ("efficientnet_cbam_aspp", "full"):
            self.aspp = ASPP(feat_channels, out_channels=aspp_channels)
            head_in_channels = aspp_channels
        else:
            self.aspp = None
            head_in_channels = feat_channels

        if variant == "full":
            self.vit_head = VisionTransformerHead(
                in_channels=head_in_channels,
                num_classes=num_classes,
                embed_dim=vit_embed_dim,
                depth=vit_depth,
                num_heads=vit_heads,
            )
            self.gap_head = None
        else:
            self.vit_head = None
            self.gap_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(head_in_channels, num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)  # (B, C, H, W)

        if self.cbam is not None:
            feats = self.cbam(feats)

        if self.aspp is not None:
            feats = self.aspp(feats)

        if self.vit_head is not None:
            return self.vit_head(feats)
        return self.gap_head(feats)

    def get_last_conv_features(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience hook for Grad-CAM: returns the feature map fed into the
        classification head (post CBAM/ASPP if present)."""
        feats = self.backbone(x)
        if self.cbam is not None:
            feats = self.cbam(feats)
        if self.aspp is not None:
            feats = self.aspp(feats)
        return feats


if __name__ == "__main__":
    for variant in ("efficientnet", "efficientnet_cbam", "efficientnet_cbam_aspp", "full"):
        model = BreastCancerClassifier(variant=variant, pretrained=False)
        dummy = torch.randn(2, 3, 224, 224)
        out = model(dummy)
        print(f"variant={variant:25s} output shape={tuple(out.shape)}")
