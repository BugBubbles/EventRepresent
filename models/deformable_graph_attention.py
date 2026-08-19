import torch
from torch import nn


class DGA(nn.Module):
    def __init__(self, dim, heads, d, l, base, delta, support, sigma, dropout=0.0):
        super().__init__()
        self.d, self.l, self.support, self.sigma = d, l, support, sigma
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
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
        if d == 4:
            # A regular tetrahedron keeps the reduced M configuration centered
            # in all three axes. Taking corners[:4] puts every point at x=-1.
            corners = corners[torch.tensor([0, 3, 5, 6])]
        elif d != 8:
            raise ValueError(f"d must be 4 or 8, got {d}")
        self.register_buffer("base", corners * base)
        self.delta = delta
        self.offset = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 3 * d),
            nn.Tanh(),
        )
        nn.init.zeros_(self.offset[-2].weight)
        nn.init.zeros_(self.offset[-2].bias)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.rel = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, dim))
        self.bias = nn.Linear(dim, heads)
        self.out = nn.Linear(dim, dim)
        self.empty = nn.Parameter(torch.zeros(dim))

    def forward(
        self, event_features, normalized_coordinates, event_ptr, kd_forest=None
    ):
        event_count, feature_dim = event_features.shape
        learned_offsets = (
            self.offset(event_features).view(event_count, self.d, 3) * self.delta
        )
        sampling_coordinates = (
            normalized_coordinates[:, None] + self.base + learned_offsets
        )
        sampling_ptr = event_ptr * self.d
        if kd_forest is None:
            raise RuntimeError("DGA requires a pre-built KD-tree; implicit neighbor-search fallback is disabled")
        neighbor_result = kd_forest.query_neighbors(
            sampling_coordinates.reshape(-1, 3),
            sampling_ptr,
            self.l,
            self.support,
        )
        neighbor_indices = neighbor_result.index
        valid_neighbors = neighbor_result.valid
        neighbor_coordinates = normalized_coordinates[neighbor_indices].view(
            event_count, self.d, self.l, 3
        )
        neighbor_distance = (
            neighbor_coordinates - sampling_coordinates[:, :, None]
        ).norm(dim=-1)
        kernel_weights = (1 - neighbor_distance / self.sigma).clamp_min(
            0
        ) * valid_neighbors.view(event_count, self.d, self.l)
        weight_sum = kernel_weights.sum(-1, keepdim=True)
        normalized_weights = kernel_weights / (weight_sum + 1e-6)
        projected_keys = self.k(event_features)[neighbor_indices].view(
            event_count, self.d, self.l, feature_dim
        )
        projected_values = self.v(event_features)[neighbor_indices].view(
            event_count, self.d, self.l, feature_dim
        )
        sampled_keys = (normalized_weights[..., None] * projected_keys).sum(2)
        sampled_values = (normalized_weights[..., None] * projected_values).sum(2)
        empty_sample_mask = weight_sum.squeeze(-1) < 1e-4
        sampled_keys = torch.where(
            empty_sample_mask[..., None], self.empty, sampled_keys
        )
        sampled_values = torch.where(
            empty_sample_mask[..., None], self.empty, sampled_values
        )
        relative_encoding = self.rel(
            sampling_coordinates - normalized_coordinates[:, None]
        )
        sampled_keys = sampled_keys + relative_encoding
        sampled_values = sampled_values + relative_encoding
        head_dim = feature_dim // self.heads
        attention_scores = (
            self.q(event_features).view(event_count, self.heads, head_dim)[:, None]
            * sampled_keys.view(event_count, self.d, self.heads, head_dim)
        ).sum(-1) * self.scale + self.bias(relative_encoding)
        attention_weights = attention_scores.transpose(1, 2).softmax(-1)
        attended_features = (
            (
                attention_weights[..., None]
                * sampled_values.view(
                    event_count, self.d, self.heads, head_dim
                ).transpose(1, 2)
            )
            .sum(2)
            .reshape(event_count, feature_dim)
        )
        regularizers = {
            "offset_mag": learned_offsets.square().sum(-1).mean(),
            "kernel_repulsion": self._repulse(sampling_coordinates),
        }
        return (
            self.out(attended_features),
            regularizers,
            empty_sample_mask.float().mean(),
        )

    def _repulse(self, sampling_coordinates):
        if self.d < 2:
            return sampling_coordinates.new_zeros(())
        pairwise_distance = torch.cdist(sampling_coordinates, sampling_coordinates)
        minimum_distance = self.base.abs().max().mul(0.5)
        penalty = (minimum_distance - pairwise_distance).clamp_min(0).square()
        off_diagonal = ~torch.eye(
            self.d, dtype=torch.bool, device=sampling_coordinates.device
        )
        return penalty[:, off_diagonal].mean()
