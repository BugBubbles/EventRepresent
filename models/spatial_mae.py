"""Masked multi-scale deformable decoder for DynamicImage reconstruction."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional
from torch import nn


def sine_position_encoding(height, width, dim, device, dtype):
    if dim % 4:
        raise ValueError(f"position encoding dim must be divisible by 4, got {dim}")
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    frequencies = torch.exp(
        torch.arange(dim // 4, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, dim // 4 - 1))
    )
    x_phase = xx[..., None] * (2 * math.pi) / frequencies
    y_phase = yy[..., None] * (2 * math.pi) / frequencies
    encoding = torch.cat(
        (x_phase.sin(), x_phase.cos(), y_phase.sin(), y_phase.cos()), -1
    )
    return encoding.to(dtype=dtype)


class DeformableMAELayer(nn.Module):
    def __init__(self, dim, heads, levels=4, points=4, dropout=0.1):
        super().__init__()
        if dim % heads:
            raise ValueError("decoder dim must be divisible by num_heads")
        self.heads = heads
        self.levels = levels
        self.points = points
        self.head_dim = dim // heads
        self.self_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.value_projection = nn.ModuleList(
            [nn.Conv2d(dim, dim, 1) for _ in range(levels)]
        )
        self.offsets = nn.Linear(dim, heads * levels * points * 2)
        self.attention = nn.Linear(dim, heads * levels * points)
        self.output_projection = nn.Linear(dim, dim)
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(3)])
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        nn.init.zeros_(self.offsets.weight)
        initial_offsets = torch.zeros(heads, levels, points, 2)
        for point in range(points):
            angle = 2 * math.pi * point / points
            initial_offsets[:, :, point, 0] = math.cos(angle) * math.atanh(0.75)
            initial_offsets[:, :, point, 1] = math.sin(angle) * math.atanh(0.75)
        with torch.no_grad():
            self.offsets.bias.copy_(initial_offsets.flatten())

    def _sample_level(self, feature, valid_mask, grid, projection):
        batch_size, _, height, width = feature.shape
        query_count = grid.shape[1]
        projected = projection(feature) * valid_mask.to(feature.dtype)
        projected = projected.view(
            batch_size, self.heads, self.head_dim, height, width
        ).flatten(0, 1)
        sampling_grid = grid.permute(0, 2, 1, 3, 4).reshape(
            batch_size * self.heads, query_count * self.points, 1, 2
        )
        sampled = functional.grid_sample(
            projected,
            sampling_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled.view(
            batch_size,
            self.heads,
            self.head_dim,
            query_count,
            self.points,
        ).permute(0, 3, 1, 4, 2)
        validity = functional.grid_sample(
            valid_mask.expand(-1, self.heads, -1, -1).reshape(
                batch_size * self.heads, 1, height, width
            ),
            sampling_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        validity = validity.view(
            batch_size, self.heads, query_count, self.points
        ).permute(0, 2, 1, 3)
        return sampled, validity

    def forward(
        self, query, reference_points, reference_scale, features, valid_masks
    ):
        normalized_query = self.norm[0](query)
        query = query + self.self_attention(
            normalized_query,
            normalized_query,
            normalized_query,
            need_weights=False,
        )[0]
        normalized_query = self.norm[1](query)
        batch_size, query_count, _ = query.shape
        offsets = self.offsets(normalized_query).view(
            batch_size,
            query_count,
            self.heads,
            self.levels,
            self.points,
            2,
        )
        attention_logits = self.attention(normalized_query).view(
            batch_size,
            query_count,
            self.heads,
            self.levels * self.points,
        )
        sampled_levels = []
        validity_levels = []
        for level, (feature, valid_mask, projection) in enumerate(
            zip(features, valid_masks, self.value_projection)
        ):
            grid = (
                reference_points[:, :, None, None, :]
                + offsets[:, :, :, level].tanh()
                * reference_scale[:, None, None, None, :]
                * 2.0
            )
            sampled, validity = self._sample_level(
                feature, valid_mask.float(), grid, projection
            )
            sampled_levels.append(sampled)
            validity_levels.append(validity)
        sampled = torch.cat(sampled_levels, dim=3)
        validity = torch.cat(validity_levels, dim=3)
        attention_logits = attention_logits.masked_fill(validity < 1e-4, -1e4)
        attention_weights = attention_logits.softmax(-1) * validity
        attention_weights = attention_weights / (
            attention_weights.sum(-1, keepdim=True) + 1e-6
        )
        update = (attention_weights[..., None] * sampled).sum(3).reshape(
            batch_size, query_count, -1
        )
        query = query + self.output_projection(update)
        return query + self.ffn(self.norm[2](query))


class SpatialMAEDecoder(nn.Module):
    def __init__(
        self,
        dim,
        heads,
        patch_size=16,
        layers=4,
        levels=4,
        points=4,
        dropout=0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.level_embedding = nn.Parameter(torch.randn(levels, dim) * 0.02)
        self.layers = nn.ModuleList(
            [
                DeformableMAELayer(dim, heads, levels, points, dropout)
                for _ in range(layers)
            ]
        )
        self.output_norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, patch_size * patch_size)

    def forward(self, pyramid, pyramid_masks, patch_mask):
        batch_size, grid_height, grid_width = patch_mask.shape
        activation_dtype = pyramid[0].dtype
        flat_mask = patch_mask.flatten(1)
        masked_count = flat_mask.sum(1)
        if not torch.equal(masked_count, masked_count[:1].expand_as(masked_count)):
            raise ValueError("all samples in a batch must mask the same patch count")
        masked_indices = torch.stack(
            [mask.nonzero(as_tuple=False)[:, 0] for mask in flat_mask]
        )
        patch_positions = sine_position_encoding(
            grid_height,
            grid_width,
            self.mask_token.shape[-1],
            patch_mask.device,
            activation_dtype,
        ).view(1, -1, self.mask_token.shape[-1]).expand(batch_size, -1, -1)
        query_position = torch.gather(
            patch_positions,
            1,
            masked_indices[..., None].expand(-1, -1, patch_positions.shape[-1]),
        )
        query = self.mask_token.to(activation_dtype).expand(
            batch_size, masked_indices.shape[1], -1
        )
        query = query + query_position
        row = masked_indices // grid_width
        column = masked_indices % grid_width
        reference_points = torch.stack(
            (
                (column.float() + 0.5) * (2.0 / grid_width) - 1.0,
                (row.float() + 0.5) * (2.0 / grid_height) - 1.0,
            ),
            -1,
        )
        features = []
        valid_masks = []
        for level, (feature, mask) in enumerate(zip(pyramid, pyramid_masks)):
            position = sine_position_encoding(
                feature.shape[-2],
                feature.shape[-1],
                feature.shape[1],
                feature.device,
                feature.dtype,
            ).permute(2, 0, 1)[None]
            features.append(
                feature
                + position
                + self.level_embedding[level][None, :, None, None].to(
                    feature.dtype
                )
            )
            valid_masks.append((~mask)[:, None])
        reference_scale = reference_points.new_tensor(
            [[2.0 / grid_width, 2.0 / grid_height]]
        ).expand(batch_size, -1)
        for layer in self.layers:
            query = layer(
                query,
                reference_points,
                reference_scale,
                features,
                valid_masks,
            )
        return self.output(self.output_norm(query)), flat_mask
