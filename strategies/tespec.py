"""TESPEC reconstruction-target updates for raw packed event stages.

The update follows Eq. (7) from TESPEC: every fixed temporal bin applies one
global decay factor based on the *number of received events* in that bin, then
adds the signed event accumulation.  State can be carried between optimizer
steps so consecutive samples from the same recording form a long pseudo-video.
"""
from __future__ import annotations

import torch


def reset_dynamic_image_state(state: torch.Tensor | None, sensor_shapes: torch.Tensor, reset_mask: torch.Tensor | None = None):
    height = int(sensor_shapes[:, 0].max())
    width = int(sensor_shapes[:, 1].max())
    batch_size = len(sensor_shapes)
    if state is None or state.shape != (batch_size, height, width):
        state = torch.zeros(batch_size, height, width, device=sensor_shapes.device, dtype=torch.float32)
    else:
        state = state.detach().clone()
    if reset_mask is not None:
        state[reset_mask.bool()] = 0
    return state


def update_dynamic_image_state(
    events: torch.Tensor,
    event_ptr: torch.Tensor,
    sensor_shapes: torch.Tensor,
    state: torch.Tensor | None,
    *,
    stage_duration_us: float,
    bin_size_ms: float = 5.0,
    cutoff_frequency: float = 5.0,
    normalization_factor: float = 5000.0,
    contrast_threshold: float = 1.0,
    state_clip: float | None = None,
):
    """Advance a TESPEC intensity state by one causal event stage.

    ``events[:,2]`` must be local stage time in microseconds.  The target for a
    stage is the returned state *after* all events in that stage are integrated.
    Empty bins are mathematically identity updates because ``n=0``.
    """
    if stage_duration_us <= 0 or bin_size_ms <= 0:
        raise ValueError("stage duration and bin size must be positive")
    if cutoff_frequency <= 0 or normalization_factor <= 0 or contrast_threshold <= 0:
        raise ValueError("TESPEC target parameters must be positive")
    bin_width_us = float(bin_size_ms) * 1000.0
    state = reset_dynamic_image_state(state, sensor_shapes)
    updated = state.clone()
    for batch_index in range(event_ptr.numel() - 1):
        start, end = int(event_ptr[batch_index]), int(event_ptr[batch_index + 1])
        sample = events[start:end]
        if not len(sample):
            continue
        if torch.any(sample[1:, 2] < sample[:-1, 2]):
            raise ValueError("TESPEC stage events must be sorted by timestamp")
        height, width = map(int, sensor_shapes[batch_index])
        if torch.any(sample[:, 0] < 0) or torch.any(sample[:, 0] >= width) or torch.any(sample[:, 1] < 0) or torch.any(sample[:, 1] >= height):
            raise ValueError("event coordinate outside sensor bounds")
        bin_index = torch.floor(sample[:, 2] / bin_width_us).long()
        max_bin = max(0, int((float(stage_duration_us) - 1e-6) // bin_width_us))
        bin_index = bin_index.clamp(0, max_bin)
        unique_bins, counts = torch.unique_consecutive(bin_index, return_counts=True)
        offset = 0
        flat = updated[batch_index, :height, :width].reshape(-1)
        for count in counts.tolist():
            in_bin = sample[offset : offset + count]
            offset += count
            # Eq. (7): n is the total number of events in the temporal bin,
            # not the absolute value of the signed per-pixel accumulation.
            n = float(count)
            delta_t_seconds = float(bin_size_ms) / 1000.0
            beta = torch.exp(flat.new_tensor(-cutoff_frequency * delta_t_seconds * n / normalization_factor))
            flat.mul_(beta)
            signed = flat.new_zeros(height * width)
            signed.index_add_(
                0,
                in_bin[:, 1].long() * width + in_bin[:, 0].long(),
                in_bin[:, 3].float() * float(contrast_threshold),
            )
            flat.add_(signed)
            if state_clip is not None:
                flat.clamp_(-float(state_clip), float(state_clip))
    return updated, updated.clone()


def dynamic_image_to_display(images, low_percentile=0.01, high_percentile=0.99):
    """Percentile-normalize raw DynamicImage states for visualization only."""
    if not 0 <= low_percentile < high_percentile <= 1:
        raise ValueError("display percentiles must satisfy 0 <= low < high <= 1")
    flat = images.float().flatten(1)
    low = torch.quantile(flat, low_percentile, dim=1, keepdim=True)
    high = torch.quantile(flat, high_percentile, dim=1, keepdim=True)
    normalized = (flat - low) / (high - low + 1.0e-5)
    return normalized.clamp(0, 1).view_as(images)
