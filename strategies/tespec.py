"""TESPEC reconstruction-target updates for raw packed event stages.

The update follows Eq. (7) from TESPEC: every fixed temporal bin applies one
global decay factor based on the *number of received events* in that bin, then
adds the signed event accumulation.  State can be carried between optimizer
steps so consecutive samples from the same recording form a long pseudo-video.
"""
from __future__ import annotations

import torch


def reset_dynamic_image_state(
    state: torch.Tensor | None,
    sensor_shapes: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    sensor_size: tuple[int, int] | None = None,
):
    if sensor_size is None:
        # CPU/reference callers may infer the shape from the tensor values. The
        # TESPEC training path passes Python metadata from the collate function
        # so CUDA execution never reads sensor-shape scalars back to the host.
        height = int(sensor_shapes[:, 0].max())
        width = int(sensor_shapes[:, 1].max())
    else:
        height, width = map(int, sensor_size)
    batch_size = sensor_shapes.shape[0]
    if state is None or state.shape != (batch_size, height, width):
        state = torch.zeros(
            batch_size, height, width,
            device=sensor_shapes.device, dtype=torch.float32,
        )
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
    sensor_size: tuple[int, int] | None = None,
):
    """Advance the TESPEC DynamicImage state on the input tensor's device.

    The sequential temporal-bin recurrence is preserved, but event counting and
    signed pixel accumulation are vectorized across the packed batch. No event
    counts or packed pointers are converted to Python values on CUDA.
    """
    if stage_duration_us <= 0 or bin_size_ms <= 0:
        raise ValueError("stage duration and bin size must be positive")
    if cutoff_frequency <= 0 or normalization_factor <= 0 or contrast_threshold <= 0:
        raise ValueError("TESPEC target parameters must be positive")

    bin_width_us = float(bin_size_ms) * 1000.0
    bin_count = max(1, int((float(stage_duration_us) - 1e-6) // bin_width_us) + 1)
    state = reset_dynamic_image_state(
        state, sensor_shapes, sensor_size=sensor_size
    )
    updated = state.clone()
    batch_size, height, width = updated.shape

    counts = event_ptr[1:] - event_ptr[:-1]
    sample_index = torch.repeat_interleave(
        torch.arange(batch_size, device=events.device),
        counts,
        output_size=events.shape[0],
    )

    if not events.is_cuda:
        # Preserve strict reference-path diagnostics without synchronizing CUDA.
        for b in range(batch_size):
            sample = events[sample_index == b]
            if len(sample) and bool(torch.any(sample[1:, 2] < sample[:-1, 2])):
                raise ValueError("TESPEC stage events must be sorted by timestamp")
            sample_hw = sensor_shapes[b]
            h, w = int(sample_hw[0]), int(sample_hw[1])
            if len(sample) and bool(
                torch.any(sample[:, 0] < 0)
                or torch.any(sample[:, 0] >= w)
                or torch.any(sample[:, 1] < 0)
                or torch.any(sample[:, 1] >= h)
            ):
                raise ValueError("event coordinate outside sensor bounds")

    bin_index = torch.floor(events[:, 2] / bin_width_us).long().clamp(0, bin_count - 1)
    pixel_index = (
        sample_index * (height * width)
        + events[:, 1].long() * width
        + events[:, 0].long()
    )
    flat = updated.reshape(-1)
    decay_scale = -float(cutoff_frequency) * (float(bin_size_ms) / 1000.0) / float(normalization_factor)

    for temporal_bin in range(bin_count):
        in_bin = bin_index == temporal_bin
        per_sample_count = torch.zeros(
            batch_size, dtype=torch.float32, device=events.device
        )
        per_sample_count.scatter_add_(
            0, sample_index, in_bin.to(torch.float32)
        )
        beta = torch.exp(per_sample_count * decay_scale)
        updated.mul_(beta[:, None, None])
        flat.index_add_(
            0,
            pixel_index[in_bin],
            events[in_bin, 3].float() * float(contrast_threshold),
        )
        if state_clip is not None:
            has_events = per_sample_count > 0
            clamped = updated.clamp(-float(state_clip), float(state_clip))
            updated.copy_(torch.where(has_events[:, None, None], clamped, updated))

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
