"""Phase 5: CBAM (Convolutional Block Attention Module).

Applies channel attention followed by spatial attention to the EfficientNet
feature map, sharpening focus on suspicious tissue regions and suppressing
irrelevant background/staining artifacts.

Reference: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.
"""
import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Learns per-channel importance using pooled avg/max descriptors."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(nn.Module):
    """Learns a single-channel spatial attention map from channel-pooled features."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(pooled))
        return x * attention


class CBAM(nn.Module):
    """Sequentially applies channel attention then spatial attention."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


if __name__ == "__main__":
    cbam = CBAM(channels=384)
    dummy = torch.randn(2, 384, 7, 7)
    out = cbam(dummy)
    print("CBAM output shape:", out.shape)
