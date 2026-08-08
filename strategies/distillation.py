"""Input masking and target weighting for teacher-student event distillation."""

from __future__ import annotations

from dataclasses import dataclass

import torch


MASK_SUFFIX = 0
MASK_MIDDLE = 1
MASK_PREFIX = 2


@dataclass
class TemporalMaskedEvents:
    events: torch.Tensor
    event_ptr: torch.Tensor
    deleted_events: torch.Tensor
    deleted_ptr: torch.Tensor
    temporal_mask: torch.Tensor
    mask_types: torch.Tensor


def _sample_integer(low, high, generator, device):
    return int(torch.randint(low, high + 1, (), generator=generator, device=device))


def mask_temporal_bins(
    batch,
    time_bins=16,
    min_deleted_bins=1,
    max_deleted_bins=4,
    suffix_probability=0.7,
    middle_probability=0.3,
    prefix_probability=0.0,
    min_student_events=256,
    generator=None,
):
    """Delete complete time bins without exposing any spatial deletion map."""
    if time_bins < 3:
        raise ValueError("time_bins must be at least three")
    probabilities = torch.tensor(
        [suffix_probability, middle_probability, prefix_probability],
        device=batch.events.device,
        dtype=torch.float,
    )
    if (probabilities < 0).any() or probabilities.sum() <= 0:
        raise ValueError("mask-type probabilities must be non-negative and non-zero")
    probabilities /= probabilities.sum()
    max_deleted_bins = min(max_deleted_bins, time_bins - 1)
    min_deleted_bins = min(min_deleted_bins, max_deleted_bins)
    if min_deleted_bins < 1:
        raise ValueError("at least one time bin must be deleted")

    kept, deleted = [], []
    kept_ptr, deleted_ptr = [0], [0]
    masks, mask_types = [], []
    for index in range(len(batch.window_t0)):
        start, end = int(batch.event_ptr[index]), int(batch.event_ptr[index + 1])
        sample = batch.events[start:end]
        duration = (batch.window_t1[index] - batch.window_t0[index]).clamp_min(1)
        bins = (
            (sample[:, 2] - batch.window_t0[index]) / duration * time_bins
        ).long().clamp(0, time_bins - 1)
        deletion_length = _sample_integer(
            min_deleted_bins, max_deleted_bins, generator, batch.events.device
        )
        mask_type = int(torch.multinomial(probabilities, 1, generator=generator))
        if mask_type == MASK_SUFFIX:
            first = time_bins - deletion_length
        elif mask_type == MASK_PREFIX:
            first = 0
        else:
            first = _sample_integer(1, time_bins - deletion_length - 1, generator, batch.events.device)
        temporal_mask = torch.zeros(time_bins, dtype=torch.bool, device=batch.events.device)
        temporal_mask[first : first + deletion_length] = True
        delete_event = temporal_mask[bins]
        # A pathological low-rate window may otherwise leave the student empty.
        while (~delete_event).sum() < min_student_events and deletion_length > 1:
            deletion_length -= 1
            if mask_type == MASK_SUFFIX:
                first = time_bins - deletion_length
            elif mask_type == MASK_MIDDLE:
                first = min(first, time_bins - deletion_length - 1)
            temporal_mask.zero_()
            temporal_mask[first : first + deletion_length] = True
            delete_event = temporal_mask[bins]
        if (~delete_event).sum() == 0:
            raise ValueError("temporal deletion removed every event from a sample")
        kept.append(sample[~delete_event])
        deleted.append(sample[delete_event])
        kept_ptr.append(kept_ptr[-1] + int((~delete_event).sum()))
        deleted_ptr.append(deleted_ptr[-1] + int(delete_event.sum()))
        masks.append(temporal_mask)
        mask_types.append(mask_type)
    return TemporalMaskedEvents(
        events=torch.cat(kept),
        event_ptr=torch.tensor(kept_ptr, device=batch.events.device, dtype=torch.long),
        deleted_events=torch.cat(deleted),
        deleted_ptr=torch.tensor(deleted_ptr, device=batch.events.device, dtype=torch.long),
        temporal_mask=torch.stack(masks),
        mask_types=torch.tensor(mask_types, device=batch.events.device, dtype=torch.long),
    )


def _spatial_indices(events, height, width, scale=1):
    scaled_coordinates = events[:, :2] / float(scale)
    x = scaled_coordinates[:, 0].floor().long().clamp(0, width - 1)
    y = scaled_coordinates[:, 1].floor().long().clamp(0, height - 1)
    return y * width + x


@torch.no_grad()
def spatial_deletion_weights(
    full_events,
    full_ptr,
    deleted_events,
    deleted_ptr,
    spatial_shapes,
    spatial_scales=None,
    alpha=1.0,
    beta=0.5,
):
    """Stop-gradient, event-derived spatial weights for the patch loss."""
    weights, active_masks = [], []
    batch_size = len(full_ptr) - 1
    if spatial_scales is None:
        spatial_scales = (1,) * len(spatial_shapes)
    if len(spatial_scales) != len(spatial_shapes):
        raise ValueError("spatial_scales must match spatial_shapes")
    for (height, width), scale in zip(spatial_shapes, spatial_scales):
        full_counts = full_events.new_zeros((batch_size, height * width))
        deleted_counts = full_events.new_zeros((batch_size, height * width))
        for index in range(batch_size):
            full = full_events[int(full_ptr[index]) : int(full_ptr[index + 1])]
            removed = deleted_events[
                int(deleted_ptr[index]) : int(deleted_ptr[index + 1])
            ]
            full_counts[index].index_add_(
                0,
                _spatial_indices(full, height, width, scale),
                torch.ones(len(full), device=full.device, dtype=full_counts.dtype),
            )
            if len(removed):
                deleted_counts[index].index_add_(
                    0,
                    _spatial_indices(removed, height, width, scale),
                    torch.ones(len(removed), device=removed.device, dtype=deleted_counts.dtype),
                )
        ratio = deleted_counts / full_counts.clamp_min(1)
        raw = (
            (deleted_counts > 0).to(full_counts.dtype)
            * ratio.pow(alpha)
            * deleted_counts.log1p().pow(beta)
        )
        weights.append(raw.view(batch_size, height, width))
        active_masks.append((deleted_counts > 0).view(batch_size, height, width))
    return weights, active_masks


@torch.no_grad()
def deleted_occupancy_targets(
    deleted_events,
    deleted_ptr,
    t0,
    t1,
    time_bins,
    height,
    width,
    spatial_scale=1,
):
    targets = deleted_events.new_zeros((len(t0), time_bins, height, width))
    for index in range(len(t0)):
        events = deleted_events[int(deleted_ptr[index]) : int(deleted_ptr[index + 1])]
        if not len(events):
            continue
        duration = (t1[index] - t0[index]).clamp_min(1)
        time_index = ((events[:, 2] - t0[index]) / duration * time_bins).long()
        time_index.clamp_(0, time_bins - 1)
        flat = time_index * (height * width) + _spatial_indices(events, height, width, spatial_scale)
        targets[index].view(-1).index_fill_(0, flat, 1)
    return targets
