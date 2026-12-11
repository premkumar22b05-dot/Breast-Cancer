"""Phase 6: ASPP (Atrous Spatial Pyramid Pooling).

Captures tissue structures at multiple receptive-field sizes using parallel
dilated convolutions (rates 1, 6, 12, 18) plus a global-context branch, then
merges all branches with a 1x1 projection.

Reference: Chen et al., "Rethinking Atrous Convolution for Semantic Image
Segmentation" (DeepLabv3), 2017.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPConvBranch(nn.Module):
    """A single dilated 3x3 conv branch (or 1x1 for rate=1)."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__()
        kernel_size = 1 if dilation == 1 else 3
        padding = 0 if dilation == 1 else dilation
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size,
                padding=padding, dilation=dilation, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ASPPGlobalPooling(nn.Module):
    """Global average pooling branch to inject image-level context."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        pooled = self.pool(x)
        pooled = self.conv(pooled)
        return F.interpolate(pooled, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling with dilation rates 1, 6, 12, 18."""

    def __init__(self, in_channels: int, out_channels: int = 256, rates=(1, 6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList(
            [ASPPConvBranch(in_channels, out_channels, dilation=r) for r in rates]
        )
        self.global_branch = ASPPGlobalPooling(in_channels, out_channels)
        num_branches = len(rates) + 1
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * num_branches, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outputs = [branch(x) for branch in self.branches]
        branch_outputs.append(self.global_branch(x))
        merged = torch.cat(branch_outputs, dim=1)
        return self.project(merged)


if __name__ == "__main__":
    aspp = ASPP(in_channels=384, out_channels=256)
    dummy = torch.randn(2, 384, 7, 7)
    out = aspp(dummy)
    print("ASPP output shape:", out.shape)
