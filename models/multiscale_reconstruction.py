"""Lightweight per-level decoders for multi-frame DynamicImage reconstruction."""

from __future__ import annotations

from torch import nn


class MultiScaleDynamicImageDecoder(nn.Module):
    """Predict DynamicImage values and nonzero occupancy at every level."""

    def __init__(self, dim: int, frames: int, levels: int = 4):
        super().__init__()
        if frames <= 0:
            raise ValueError("frames must be positive")
        self.frames = int(frames)
        self.trunks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU())
            for _ in range(levels)
        ])
        self.value_heads = nn.ModuleList(
            [nn.Conv2d(dim, self.frames, 1) for _ in range(levels)]
        )
        self.occupancy_heads = nn.ModuleList(
            [nn.Conv2d(dim, self.frames, 1) for _ in range(levels)]
        )

    def forward(self, pyramid):
        if len(pyramid) != len(self.trunks):
            raise ValueError(
                f"expected {len(self.trunks)} pyramid levels, got {len(pyramid)}"
            )
        outputs = []
        for feature, trunk, value_head, occupancy_head in zip(
            pyramid, self.trunks, self.value_heads, self.occupancy_heads
        ):
            decoded = trunk(feature)
            outputs.append({
                "values": value_head(decoded),
                "occupancy_logits": occupancy_head(decoded),
            })
        return outputs
