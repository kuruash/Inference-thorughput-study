"""Model definitions for controlled inference benchmarking."""

from __future__ import annotations

import torch
from torch import nn


class SmallConvNet(nn.Module):
    """A compact CNN with adaptive pooling so it supports multiple image sizes."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


class TinyTransformerLike(nn.Module):
    """A small attention block to emulate sequence-style inference workloads."""

    def __init__(
        self,
        input_dim: int = 128,
        model_dim: int = 128,
        num_heads: int = 4,
        ff_dim: int = 256,
        num_classes: int = 8,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, model_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, model_dim),
        )
        self.norm2 = nn.LayerNorm(model_dim)
        self.head = nn.Linear(model_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        attn_out, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        pooled = x.mean(dim=1)
        return self.head(pooled)


def build_models(device: torch.device) -> dict[str, nn.Module]:
    """Build benchmark models once so creation overhead is excluded from timing."""
    models: dict[str, nn.Module] = {
        "small_cnn": SmallConvNet(),
        "tiny_transformer": TinyTransformerLike(),
    }
    for model in models.values():
        model.to(device)
        model.eval()
    return models
