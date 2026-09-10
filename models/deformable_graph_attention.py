"""Continuous raw-event deformable graph attention.

The depth-transfer DGA keeps the all-event KD-tree representation and adds three
geometry mechanisms directly on the continuous event stream:

1. every local layer learns an anisotropic x/y/t metric;
2. every deformable sample aggregates its real neighbors with learned
   neighbor-level relative-event attention;
3. attention heads are partitioned into sampling groups with independent
   deformable offsets.

No voxel, temporal-bin, recurrent, or historical-checkpoint compatibility path
is used here. The checked-in S/M/L configurations define the only supported DGA
shapes for new checkpoints.
"""

from __future__ import annotations

import torch
from torch import nn


class DGA(nn.Module):
    def __init__(
        self,
        dim,
        heads,
        d,
        l,
        base,
        delta,
        support,
        sigma,
        groups=1,
        query_chunk_size=1024,
        metric_scale_min=0.5,
        metric_scale_max=2.0,
    ):
        super().__init__()
        self.d = int(d)
        self.l = int(l)
        self.support = float(support)
        self.sigma = float(sigma)
        self.heads = int(heads)
        self.groups = int(groups)
        self.query_chunk_size = int(query_chunk_size)
        self.metric_scale_min = float(metric_scale_min)
        self.metric_scale_max = float(metric_scale_max)

        if self.d not in (4, 8):
            raise ValueError(f"d must be 4 or 8, got {self.d}")
        if not 1 <= self.l <= 16:
            raise ValueError(f"l must be in [1, 16] for the KD-tree kernel, got {self.l}")
        if self.groups < 1 or self.heads % self.groups:
            raise ValueError(
                f"sampling groups must divide attention heads: heads={self.heads}, groups={self.groups}"
            )
        if self.query_chunk_size <= 0:
            raise ValueError("query_chunk_size must be positive")
        if not 0.0 < self.metric_scale_min <= 1.0 <= self.metric_scale_max:
            raise ValueError("metric scale bounds must satisfy 0 < min <= 1 <= max")
        if dim % self.heads:
            raise ValueError(f"dim must be divisible by heads: dim={dim}, heads={heads}")

        self.head_dim = dim // self.heads
        self.heads_per_group = self.heads // self.groups
        self.scale = self.head_dim**-0.5

        corners = torch.tensor(
            [
                [-1, -1, -1],
                [-1, -1, 1],
                [-1, 1, -1],
                [-1, 1, 1],
                [1, -1, -1],
                [1, -1, 1],
                [1, 1, -1],
                [1, 1, 1],
            ],
            dtype=torch.float32,
        )
        if self.d == 4:
            corners = corners[torch.tensor([0, 3, 5, 6])]
        self.register_buffer("base", corners * float(base), persistent=False)
        self.delta = float(delta)

        # D06: every sampling group predicts its own d offsets. The final layer
        # starts at zero so the initial geometry is the configured base pattern.
        self.offset = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 3 * self.d * self.groups),
            nn.Tanh(),
        )
        nn.init.zeros_(self.offset[-2].weight)
        nn.init.zeros_(self.offset[-2].bias)

        # D01: a learnable anisotropic metric is owned by every DGA layer.
        # exp(0)=1 gives an isotropic starting point while keeping all scales
        # positive. Bounds prevent a degenerate collapsed metric.
        self.metric_log_scale = nn.Parameter(torch.zeros(3))

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

        # Across deformable sample points: encode sample-center geometry.
        self.sample_rel = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, dim),
        )
        self.sample_bias = nn.Linear(dim, self.heads)

        # D03/D04: retain each real neighbor until learned aggregation. rel6 is
        # [neighbor-sample, neighbor-center], so both local geometries are
        # explicitly available before any reduction over the l neighbors.
        self.neighbor_rel = nn.Sequential(nn.Linear(6, 64), nn.GELU())
        self.neighbor_bias = nn.Linear(64, self.heads)
        self.neighbor_value = nn.Linear(64, dim)
        self.neighbor_content_scale = nn.Parameter(torch.ones(self.heads))

        self.out = nn.Linear(dim, dim)
        self.empty = nn.Parameter(torch.zeros(dim))

    def metric_scale(self) -> torch.Tensor:
        """Return this layer's bounded learnable [sx, sy, st] metric scale."""
        return self.metric_log_scale.exp().clamp(
            min=self.metric_scale_min,
            max=self.metric_scale_max,
        )

    def _sampling_coordinates(self, features, coordinates):
        count = features.shape[0]
        offsets = (
            self.offset(features).view(count, self.groups, self.d, 3) * self.delta
        )
        sampling = (
            coordinates[:, None, None, :]
            + self.base[None, None, :, :]
            + offsets
        )
        return sampling, offsets

    @staticmethod
    def _chunk_query_ptr(event_ptr, start, end, samples_per_event):
        """Build a packed query pointer without synchronizing event_ptr to CPU."""
        lower = torch.maximum(event_ptr[:-1], event_ptr.new_tensor(start))
        upper = torch.minimum(event_ptr[1:], event_ptr.new_tensor(end))
        counts = (upper - lower).clamp_min(0) * int(samples_per_event)
        return torch.cat((event_ptr.new_zeros(1), counts.cumsum(0)))

    def forward(
        self,
        event_features,
        normalized_coordinates,
        event_ptr,
        kd_forest=None,
    ):
        if kd_forest is None:
            raise RuntimeError(
                "DGA requires a pre-built KD-tree; implicit neighbor-search fallback is disabled"
            )
        event_count, feature_dim = event_features.shape
        if event_count == 0:
            raise ValueError("DGA requires at least one event")

        metric_scale = self.metric_scale().to(
            device=normalized_coordinates.device,
            dtype=normalized_coordinates.dtype,
        )
        query_heads = self.q(event_features).view(
            event_count, self.heads, self.head_dim
        )
        key_heads = self.k(event_features).view(
            event_count, self.heads, self.head_dim
        )
        value_heads = self.v(event_features).view(
            event_count, self.heads, self.head_dim
        )
        empty_heads = self.empty.view(self.heads, self.head_dim)

        output_chunks = []
        offset_sum = event_features.new_zeros(())
        repulsion_sum = event_features.new_zeros(())
        empty_sum = event_features.new_zeros(())

        # The KD-tree is shared across local layers. Query a conservative radius
        # that covers the widest metric-space kernel allowed by the learned
        # anisotropic scale, then apply the exact learned metric below.
        query_radius = max(
            self.support,
            self.sigma / self.metric_scale_min,
        )

        for start in range(0, event_count, self.query_chunk_size):
            end = min(event_count, start + self.query_chunk_size)
            chunk_features = event_features[start:end]
            chunk_coordinates = normalized_coordinates[start:end]
            chunk_count = end - start
            sampling_coordinates, offsets = self._sampling_coordinates(
                chunk_features,
                chunk_coordinates,
            )

            sampling_ptr = self._chunk_query_ptr(
                event_ptr,
                start,
                end,
                self.groups * self.d,
            )
            neighbor_result = kd_forest.query_neighbors(
                sampling_coordinates.reshape(-1, 3),
                sampling_ptr,
                self.l,
                query_radius,
            )
            neighbor_indices = neighbor_result.index.view(
                chunk_count,
                self.groups,
                self.d,
                self.l,
            )
            valid_neighbors = neighbor_result.valid.view(
                chunk_count,
                self.groups,
                self.d,
                self.l,
            )
            neighbor_coordinates = normalized_coordinates[neighbor_indices]
            neighbor_to_sample = (
                neighbor_coordinates - sampling_coordinates[..., None, :]
            )
            neighbor_to_center = (
                neighbor_coordinates
                - chunk_coordinates[:, None, None, None, :]
            )

            metric_distance = (neighbor_to_sample * metric_scale).norm(dim=-1)
            kernel_weights = (
                1.0 - metric_distance / self.sigma
            ).clamp_min(0.0)
            kernel_weights = kernel_weights * valid_neighbors.to(
                kernel_weights.dtype
            )
            kernel_valid = kernel_weights > 0.0
            empty_sample_mask = ~kernel_valid.any(dim=-1)

            group_attended = []
            for group in range(self.groups):
                head_begin = group * self.heads_per_group
                head_end = head_begin + self.heads_per_group
                indices = neighbor_indices[:, group]

                rel6 = torch.cat(
                    (
                        neighbor_to_sample[:, group],
                        neighbor_to_center[:, group],
                    ),
                    dim=-1,
                )
                rel_hidden = self.neighbor_rel(rel6)
                rel_bias = self.neighbor_bias(rel_hidden)[
                    ..., head_begin:head_end
                ]
                rel_value = self.neighbor_value(rel_hidden).view(
                    chunk_count,
                    self.d,
                    self.l,
                    self.heads,
                    self.head_dim,
                )[..., head_begin:head_end, :]

                group_keys = key_heads[:, head_begin:head_end][indices]
                group_values = value_heads[:, head_begin:head_end][indices]
                group_query = query_heads[start:end, head_begin:head_end]

                content_score = (
                    group_query[:, None, None, :, :] * group_keys
                ).sum(dim=-1) * self.scale
                content_score = content_score * self.neighbor_content_scale[
                    head_begin:head_end
                ]

                prior = kernel_weights[:, group]
                valid = kernel_valid[:, group]
                scores = prior.clamp_min(1e-12).log()[..., None]
                scores = scores + rel_bias + content_score
                scores = scores.masked_fill(~valid[..., None], -1e4)
                weights = scores.softmax(dim=2)
                weights = weights * valid[..., None].to(scores.dtype)
                weights = weights / weights.sum(
                    dim=2,
                    keepdim=True,
                ).clamp_min(1e-6)

                sampled_keys = (
                    weights[..., None] * (group_keys + rel_value)
                ).sum(dim=2)
                sampled_values = (
                    weights[..., None] * (group_values + rel_value)
                ).sum(dim=2)

                group_empty = empty_sample_mask[:, group]
                empty_value = empty_heads[head_begin:head_end]
                sampled_keys = torch.where(
                    group_empty[..., None, None],
                    empty_value,
                    sampled_keys,
                )
                sampled_values = torch.where(
                    group_empty[..., None, None],
                    empty_value,
                    sampled_values,
                )

                sample_relative = (
                    sampling_coordinates[:, group]
                    - chunk_coordinates[:, None]
                )
                sample_relative_full = self.sample_rel(sample_relative)
                sample_relative_encoding = sample_relative_full.view(
                    chunk_count,
                    self.d,
                    self.heads,
                    self.head_dim,
                )[:, :, head_begin:head_end]
                sampled_keys = sampled_keys + sample_relative_encoding
                sampled_values = sampled_values + sample_relative_encoding
                sample_bias = self.sample_bias(sample_relative_full)[
                    ..., head_begin:head_end
                ]

                sample_scores = (
                    group_query[:, None, :, :] * sampled_keys
                ).sum(dim=-1) * self.scale + sample_bias
                sample_weights = sample_scores.transpose(1, 2).softmax(dim=-1)
                attended = (
                    sample_weights[..., None]
                    * sampled_values.transpose(1, 2)
                ).sum(dim=2)
                group_attended.append(attended)

            attended_features = torch.cat(group_attended, dim=1).reshape(
                chunk_count,
                feature_dim,
            )
            output_chunks.append(self.out(attended_features))

            offset_sum = (
                offset_sum
                + offsets.square().sum(-1).mean() * chunk_count
            )
            repulsion_sum = (
                repulsion_sum
                + self._repulse(
                    sampling_coordinates.reshape(
                        chunk_count * self.groups,
                        self.d,
                        3,
                    )
                )
                * chunk_count
            )
            empty_sum = (
                empty_sum
                + empty_sample_mask.float().mean() * chunk_count
            )

        normalizer = float(event_count)
        regularizers = {
            "offset_mag": offset_sum / normalizer,
            "kernel_repulsion": repulsion_sum / normalizer,
        }
        return (
            torch.cat(output_chunks, dim=0),
            regularizers,
            empty_sum / normalizer,
        )

    def _repulse(self, sampling_coordinates):
        if self.d < 2:
            return sampling_coordinates.new_zeros(())
        pairwise_distance = torch.cdist(
            sampling_coordinates,
            sampling_coordinates,
        )
        minimum_distance = self.base.abs().max().mul(0.5)
        penalty = (
            minimum_distance - pairwise_distance
        ).clamp_min(0).square()
        off_diagonal = ~torch.eye(
            self.d,
            dtype=torch.bool,
            device=sampling_coordinates.device,
        )
        return penalty[:, off_diagonal].mean()
