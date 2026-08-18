"""Lightweight image decoder for TESPEC-style masked reconstruction."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as functional


class TESPECImageDecoder(nn.Module):
    """Fuse native P2/P4/P8/P16 maps and predict one current intensity image.

    The decoder intentionally remains much smaller than the encoder.  It never
    receives future stages; one prediction is produced after each causal stage.
    """

    def __init__(self, channels: int, hidden_channels: int | None = None):
        super().__init__()
        hidden = int(hidden_channels or channels)
        self.lateral = nn.ModuleList([nn.Conv2d(channels, hidden, 1) for _ in range(4)])
        self.refine = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
                nn.GroupNorm(32, hidden),
                nn.GELU(),
            )
            for _ in range(3)
        ])
        self.output = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, pyramid, output_size):
        if len(pyramid) != 4:
            raise ValueError(f"expected four pyramid levels, got {len(pyramid)}")
        path = self.lateral[3](pyramid[3])
        for level in (2, 1, 0):
            path = functional.interpolate(path, size=pyramid[level].shape[-2:], mode="bilinear", align_corners=False)
            path = self.refine[level](path + self.lateral[level](pyramid[level]))
        prediction = self.output(path)
        return functional.interpolate(prediction, size=output_size, mode="bilinear", align_corners=False)
