import math
import torch
from torch import nn


class EventEmbedding(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.register_buffer(
            "freq", torch.tensor([1, 2, 4, 8, 16, 32, 64, 128]) * math.pi
        )
        self.pol = nn.Embedding(2, 16)
        self.net = nn.Sequential(
            nn.Linear(64, dim), nn.GELU(), nn.LayerNorm(dim), nn.Linear(dim, dim)
        )
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, coords, polarity):
        a = coords[..., None] * self.freq
        pe = torch.cat((a.sin(), a.cos()), -1).flatten(1)
        return self.net(torch.cat((pe, self.pol((polarity[:, 0] > 0).long())), 1))
