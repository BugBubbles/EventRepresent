"""Transformer decoder for future event-voxel self-supervision."""

from __future__ import annotations

import math

import torch
from torch import nn


def position_encoding_3d(coordinates, dim):
    """Deterministic 3D sine/cosine encoding for coordinates in [-1,1]."""
    frequency_count = math.ceil(dim / 6)
    frequencies = torch.exp(
        torch.arange(
            frequency_count, device=coordinates.device, dtype=torch.float32
        )
        * (-math.log(10000.0) / max(1, frequency_count - 1))
    )
    phases = coordinates.float()[..., None] * math.pi / frequencies
    encoding = torch.cat((phases.sin(), phases.cos()), dim=-1).flatten(-2)
    return encoding[..., :dim]


class TemporalDecoderLayer(nn.Module):
    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.cross_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(3)])
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, query, memory):
        normalized = self.norm[0](query)
        query = query + self.self_attention(
            normalized, normalized, normalized, need_weights=False
        )[0]
        query = query + self.cross_attention(
            self.norm[1](query), memory, memory, need_weights=False
        )[0]
        return query + self.ffn(self.norm[2](query))


class TemporalSSLDecoder(nn.Module):
    def __init__(self, dim, heads, layers=2, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.query_content = nn.Parameter(torch.zeros(1, 1, dim))
        self.task_embedding = nn.Parameter(torch.zeros(1, 1, dim))
        self.memory_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            [TemporalDecoderLayer(dim, heads, dropout) for _ in range(layers)]
        )
        self.output_norm = nn.LayerNorm(dim)
        self.output = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, 14)
        )

    def forward(self, query_coordinates, memory):
        dtype = memory.dtype
        position = position_encoding_3d(query_coordinates, self.dim).to(dtype)
        query = (
            position
            + self.query_content.to(dtype)
            + self.task_embedding.to(dtype)
        )
        normalized_memory = self.memory_norm(memory)
        for layer in self.layers:
            query = layer(query, normalized_memory)
        return self.output(self.output_norm(query))
