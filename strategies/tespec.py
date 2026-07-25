"""TESPEC DynamicImage target construction for packed raw events."""

from __future__ import annotations

import torch


def build_dynamic_image_targets(
    events,
    event_ptr,
    sensor_shapes,
    *,
    time_step=0.005,
    timestamp_scale=1.0e-6,
    cutoff_frequency=5.0,
    events_per_frame=1500.0,
    max_abs_value=10.0,
):
    """Apply TESPEC long-accumulated DynamicImage within each window.

    Raw timestamps are converted with ``timestamp_scale`` and assigned to fixed
    ``time_step`` bins. Empty bins are skipped because their update is exactly
    the identity. Batch items are independent: random dataset windows must not
    share recurrent target state.
    """
    if time_step <= 0 or timestamp_scale <= 0:
        raise ValueError("time_step and timestamp_scale must be positive")
    if events_per_frame <= 0 or max_abs_value <= 0:
        raise ValueError("events_per_frame and max_abs_value must be positive")

    images = []
    bin_width = time_step / timestamp_scale
    for batch_index in range(event_ptr.numel() - 1):
        start = int(event_ptr[batch_index])
        end = int(event_ptr[batch_index + 1])
        sample_events = events[start:end]
        if not len(sample_events):
            raise ValueError("DynamicImage target requires at least one event")
        height, width = map(int, sensor_shapes[batch_index])
        image_state = events.new_zeros(height * width, dtype=torch.float32)
        if len(sample_events) > 1 and torch.any(
            sample_events[1:, 2] < sample_events[:-1, 2]
        ):
            raise ValueError("DynamicImage events must be sorted by timestamp")
        bin_indices = torch.floor(
            (sample_events[:, 2] - sample_events[0, 2]) / bin_width
        ).long()
        _, bin_counts = torch.unique_consecutive(bin_indices, return_counts=True)
        offset = 0
        for bin_count in bin_counts.tolist():
            in_bin = sample_events[offset : offset + bin_count]
            offset += bin_count
            signed_events = image_state.new_zeros(height * width)
            signed_events.index_add_(
                0,
                in_bin[:, 1].long() * width + in_bin[:, 0].long(),
                in_bin[:, 3].float(),
            )
            current_event_count = signed_events.abs().sum()
            beta = torch.exp(
                -cutoff_frequency
                * (current_event_count / events_per_frame)
                * time_step
            )
            image_state = (beta * image_state + signed_events).clamp(
                -max_abs_value, max_abs_value
            )
        images.append(image_state.view(height, width))
    return torch.stack(images)


def dynamic_image_to_display(images, low_percentile=0.01, high_percentile=0.99):
    """Percentile-normalize raw DynamicImage states for visualization only."""
    if not 0 <= low_percentile < high_percentile <= 1:
        raise ValueError("display percentiles must satisfy 0 <= low < high <= 1")
    flat = images.float().flatten(1)
    low = torch.quantile(flat, low_percentile, dim=1, keepdim=True)
    high = torch.quantile(flat, high_percentile, dim=1, keepdim=True)
    normalized = (flat - low) / (high - low + 1.0e-5)
    return normalized.clamp(0, 1).view_as(images)
