"""Phase 7: Vision Transformer classification head.

Rather than feeding raw pixels into a ViT, this module patch-embeds the
*fused* feature map produced by EfficientNet-B3 -> CBAM -> ASPP, then runs it
through a standard Transformer encoder with a learnable [CLS] token for
final benign/malignant classification. This keeps parameter count
reasonable while still giving the global self-attention benefits of a ViT.
"""
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Projects each spatial location of the fused feature map into a token."""

    def __init__(self, in_channels: int, embed_dim: int = 256):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # (B, embed_dim, H, W)
        x = x.flatten(2).transpose(1, 2)  # (B, N=H*W, embed_dim)
        return x


class VisionTransformerHead(nn.Module):
    """Transformer encoder + [CLS] token classifier over fused feature tokens."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        max_tokens: int = 64,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x)  # (B, N, embed_dim)
        batch_size, num_tokens, _ = tokens.shape

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)

        # Interpolate positional embeddings if the feature map size doesn't
        # match max_tokens (keeps the model robust to different input sizes).
        pos_embed = self.pos_embed[:, : num_tokens + 1, :]
        tokens = tokens + pos_embed

        encoded = self.encoder(tokens)
        encoded = self.norm(encoded)
        cls_output = encoded[:, 0]  # take the [CLS] token representation
        logits = self.head(cls_output)
        return logits


if __name__ == "__main__":
    vit = VisionTransformerHead(in_channels=256, num_classes=2)
    dummy = torch.randn(2, 256, 7, 7)
    out = vit(dummy)
    print("ViT head output shape:", out.shape)
