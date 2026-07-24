"""Targets and losses specified by the event descriptor self-supervision plan."""

from __future__ import annotations
import torch
import torch.nn.functional as functional
from torch import nn


def build_future_voxel_targets(
    future_events,
    future_ptr,
    cut_times,
    window_end_times,
    sensor_shapes,
    voxel_size=16,
    time_bins=8,
):
    target_batches = []
    for batch_index in range(future_ptr.numel() - 1):
        start, end = future_ptr[batch_index].item(), future_ptr[batch_index + 1].item()
        events = future_events[start:end]
        height, width = map(int, sensor_shapes[batch_index])
        rows = (height + voxel_size - 1) // voxel_size
        columns = (width + voxel_size - 1) // voxel_size
        x_bin = (events[:, 0] // voxel_size).long().clamp(0, columns - 1)
        y_bin = (events[:, 1] // voxel_size).long().clamp(0, rows - 1)
        time_bin = (
            (
                (events[:, 2] - cut_times[batch_index])
                / (window_end_times[batch_index] - cut_times[batch_index]).clamp_min(1)
                * time_bins
            )
            .long()
            .clamp(0, time_bins - 1)
        )
        flat_index = (time_bin * rows + y_bin) * columns + x_bin
        polarity_index = (events[:, 3] > 0).long()
        voxel_count = time_bins * rows * columns
        counts = torch.zeros(voxel_count, 2, device=events.device)
        counts.index_put_(
            (flat_index, polarity_index),
            torch.ones_like(flat_index, dtype=torch.float),
            accumulate=True,
        )
        centers = torch.stack(
            (
                (x_bin.float() + 0.5) * voxel_size,
                (y_bin.float() + 0.5) * voxel_size,
                cut_times[batch_index]
                + (time_bin.float() + 0.5)
                * (window_end_times[batch_index] - cut_times[batch_index])
                / time_bins,
            ),
            1,
        )
        offsets = (events[:, :3] - centers) / torch.tensor(
            [
                voxel_size,
                voxel_size,
                float(
                    (window_end_times[batch_index] - cut_times[batch_index]).clamp_min(
                        1
                    )
                    / time_bins
                ),
            ],
            device=events.device,
        )
        offset_sums = torch.zeros(voxel_count, 2, 3, device=events.device)
        offset_sums.index_put_((flat_index, polarity_index), offsets, accumulate=True)
        target_batches.append(
            {
                "counts": counts,
                "density": counts,
                "centroids": offset_sums / counts[..., None].clamp_min(1),
                "valid_centroids": counts > 0,
                "rows": rows,
                "columns": columns,
            }
        )
    return target_batches


def build_pseudo_gray_targets(events, event_ptr, sensor_shapes, bins=16):
    images = []
    for batch_index in range(event_ptr.numel() - 1):
        start, end = event_ptr[batch_index].item(), event_ptr[batch_index + 1].item()
        sample_events = events[start:end]
        height, width = map(int, sensor_shapes[batch_index])
        image = torch.zeros(height * width, device=events.device)
        for bin_index in range(bins):
            lower = (
                sample_events[0, 2]
                + (sample_events[-1, 2] - sample_events[0, 2]) * bin_index / bins
            )
            upper = (
                sample_events[0, 2]
                + (sample_events[-1, 2] - sample_events[0, 2]) * (bin_index + 1) / bins
            )
            in_bin = sample_events[
                (sample_events[:, 2] >= lower) & (sample_events[:, 2] < upper)
            ]
            signed = torch.zeros_like(image)
            signed.index_add_(
                0, in_bin[:, 1].long() * width + in_bin[:, 0].long(), in_bin[:, 3]
            )
            image = (
                image
                * torch.exp(torch.tensor(-len(in_bin) / 5000.0, device=events.device))
                + signed
            )
        image = image.view(height, width)
        quantiles = torch.quantile(
            image, torch.tensor([0.005, 0.995], device=events.device)
        )
        dynamic_range = quantiles[1] - quantiles[0]
        if dynamic_range < 1e-3:
            images.append(torch.zeros_like(image))
        else:
            images.append(((image - quantiles[0]) / dynamic_range * 2 - 1).clamp(-1, 1))
    return torch.stack(images)


class SelfSupervisedCriterion(nn.Module):
    def forward(
        self,
        voxel_predictions,
        voxel_targets,
        image_prediction=None,
        image_target=None,
        image_mask=None,
    ):
        component_losses = {
            "time_occ": voxel_predictions.sum() * 0,
            "time_nb": voxel_predictions.sum() * 0,
            "time_density": voxel_predictions.sum() * 0,
            "time_centroid": voxel_predictions.sum() * 0,
        }
        for batch_index, target in enumerate(voxel_targets):
            prediction = voxel_predictions[batch_index, : target["counts"].shape[0]]
            counts = target["counts"]
            occupancy = counts.gt(0).float()
            positive_weight = (
                (1 - occupancy).sum(0) / occupancy.sum(0).clamp_min(1)
            ).clamp(1, 20)
            component_losses["time_occ"] += functional.binary_cross_entropy_with_logits(
                prediction[:, :2], occupancy, pos_weight=positive_weight
            )
            mean = functional.softplus(prediction[:, 2:4]).clamp_max(1e4) + 1e-4
            dispersion = functional.softplus(prediction[:, 4:6]).clamp_max(1e4) + 1e-4
            log_probability = (
                torch.lgamma(counts + dispersion)
                - torch.lgamma(dispersion)
                - torch.lgamma(counts + 1)
                + dispersion * torch.log(dispersion / (dispersion + mean))
                + counts * torch.log(mean / (dispersion + mean))
            )
            valid = counts > 0
            component_losses["time_nb"] += (
                -log_probability[valid].mean() if valid.any() else prediction.sum() * 0
            )
            component_losses["time_density"] += functional.smooth_l1_loss(
                torch.log1p(functional.softplus(prediction[:, 6:8])),
                torch.log1p(target["density"]),
            )
            centroid_valid = target["valid_centroids"]
            component_losses["time_centroid"] += (
                functional.mse_loss(
                    prediction[:, 8:11][centroid_valid[:, 0]],
                    target["centroids"][:, 0][centroid_valid[:, 0]],
                )
                if centroid_valid[:, 0].any()
                else prediction.sum() * 0
            )
        for name in component_losses:
            component_losses[name] = component_losses[name] / len(voxel_targets)
        time_loss = (
            component_losses["time_occ"]
            + component_losses["time_nb"]
            + 0.25 * component_losses["time_density"]
            + 2 * component_losses["time_centroid"]
        )
        image_loss = voxel_predictions.sum() * 0
        if image_prediction is not None and image_target is not None:
            resized_target = functional.interpolate(
                image_target[:, None],
                size=image_prediction.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            image_loss = functional.mse_loss(image_prediction, resized_target)
        total_loss = time_loss + image_loss
        component_losses["image_mse"] = image_loss
        component_losses["total"] = total_loss
        return total_loss, component_losses
