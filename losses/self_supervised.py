"""Targets and losses specified by the event descriptor self-supervision plan."""

from __future__ import annotations
import torch
import torch.nn.functional as functional
from torch import nn


from strategies.spatial_mae import normalized_image_patches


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
        # Channel contract is [positive, negative], matching the 14-D head.
        polarity_index = (events[:, 3] < 0).long()
        voxel_count = time_bins * rows * columns
        counts = torch.zeros(voxel_count, 2, device=events.device)
        counts.index_put_(
            (flat_index, polarity_index),
            torch.ones_like(flat_index, dtype=torch.float),
            accumulate=True,
        )
        density = torch.zeros_like(counts)
        continuous_coordinates = torch.stack(
            (
                (events[:, 0] / voxel_size).clamp(0, columns - 1),
                (events[:, 1] / voxel_size).clamp(0, rows - 1),
                (
                    (events[:, 2] - cut_times[batch_index])
                    / (window_end_times[batch_index] - cut_times[batch_index]).clamp_min(1)
                    * time_bins
                ).clamp(0, time_bins - 1),
            ),
            1,
        )
        lower_coordinates = continuous_coordinates.floor().long()
        fractions = continuous_coordinates - lower_coordinates
        limits = (columns - 1, rows - 1, time_bins - 1)
        for x_offset in (0, 1):
            for y_offset in (0, 1):
                for time_offset in (0, 1):
                    offsets_3d = (x_offset, y_offset, time_offset)
                    indices = [
                        (lower_coordinates[:, axis] + offset).clamp_max(limits[axis])
                        for axis, offset in enumerate(offsets_3d)
                    ]
                    weights = torch.ones(len(events), device=events.device)
                    for axis, offset in enumerate(offsets_3d):
                        weights = weights * (
                            fractions[:, axis] if offset else 1 - fractions[:, axis]
                        )
                    density_index = (
                        indices[2] * rows + indices[1]
                    ) * columns + indices[0]
                    density.index_put_(
                        (density_index, polarity_index), weights, accumulate=True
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
                "density": density,
                "centroids": offset_sums / counts[..., None].clamp_min(1),
                "valid_centroids": counts > 0,
                "rows": rows,
                "columns": columns,
            }
        )
    return target_batches


class SelfSupervisedCriterion(nn.Module):
    def forward(
        self,
        voxel_predictions,
        voxel_targets,
        image_prediction=None,
        image_target=None,
        image_mask=None,
        patch_size=16,
        image_weight=1.0,
        time_weight=1.0,
    ):
        loss_zero = voxel_predictions.float().sum() * 0
        component_losses = {
            "time_occ": loss_zero.clone(),
            "time_nb": loss_zero.clone(),
            "time_density": loss_zero.clone(),
            "time_centroid": loss_zero.clone(),
        }
        for batch_index, target in enumerate(voxel_targets):
            prediction = voxel_predictions[batch_index, : target["counts"].shape[0]]
            counts = target["counts"].to(prediction.dtype)
            occupancy = counts.gt(0).float()
            positive_weight = (
                (1 - occupancy).sum(0) / occupancy.sum(0).clamp_min(1)
            ).clamp(1, 20)
            component_losses["time_occ"] = component_losses["time_occ"] + torch.stack(
                [
                    functional.binary_cross_entropy_with_logits(
                        prediction[:, polarity],
                        occupancy[:, polarity],
                        pos_weight=positive_weight[polarity],
                    )
                    for polarity in range(2)
                ]
            ).sum()
            # lgamma/log remain FP32 even when the network runs in BF16.
            count_prediction = prediction[:, 2:6].float()
            counts_fp32 = counts.float()
            mean = (
                functional.softplus(count_prediction[:, :2]).clamp_max(1e4) + 1e-4
            )
            dispersion = (
                functional.softplus(count_prediction[:, 2:]).clamp_max(1e4) + 1e-4
            )
            log_denominator = torch.log(dispersion + mean)

            log_probability = (
                torch.lgamma(counts_fp32 + dispersion)
                - torch.lgamma(dispersion)
                - torch.lgamma(counts_fp32 + 1)
                + dispersion * (torch.log(dispersion) - log_denominator)
                + counts_fp32 * (torch.log(mean) - log_denominator)
            )

            count_valid = counts > 0
            centroid_valid = target.get("valid_centroids", count_valid).bool()
            predicted_centroids = prediction[:, 8:14].view(-1, 2, 3)
            nb_by_polarity = []
            density_by_polarity = []
            centroid_by_polarity = []
            for polarity in range(2):
                polarity_count_valid = count_valid[:, polarity]
                polarity_centroid_valid = centroid_valid[:, polarity]
                nb_by_polarity.append(
                    -log_probability[:, polarity][polarity_count_valid].mean()
                    if polarity_count_valid.any()
                    else prediction.sum() * 0
                )
                density_by_polarity.append(
                    functional.smooth_l1_loss(
                        torch.log1p(functional.softplus(prediction[:, 6 + polarity])),
                        torch.log1p(
                            target["density"][:, polarity].to(prediction.dtype)
                        ),
                    )
                )
                centroid_by_polarity.append(
                    functional.mse_loss(
                        predicted_centroids[:, polarity][polarity_centroid_valid],
                        target["centroids"][:, polarity][polarity_centroid_valid].to(
                            prediction.dtype
                        ),
                    )
                    if polarity_centroid_valid.any()
                    else prediction.sum() * 0
                )
            component_losses["time_nb"] = component_losses["time_nb"] + torch.stack(nb_by_polarity).mean()
            component_losses["time_density"] = component_losses["time_density"] + torch.stack(
                density_by_polarity
            ).sum()
            component_losses["time_centroid"] = component_losses["time_centroid"] + torch.stack(
                centroid_by_polarity
            ).sum()
        for name in component_losses:
            component_losses[name] = component_losses[name] / len(voxel_targets)
        time_loss = (
            component_losses["time_occ"]
            + component_losses["time_nb"]
            + 0.25 * component_losses["time_density"]
            + 2 * component_losses["time_centroid"]
        )
        image_loss = loss_zero
        if image_prediction is not None and image_target is not None:
            if image_mask is None:
                raise ValueError("image_mask is required for spatial MAE loss")
            target_patches, _ = normalized_image_patches(image_target, patch_size)
            selected_targets = torch.stack(
                [
                    patches[mask]
                    for patches, mask in zip(target_patches, image_mask)
                ]
            )
            if image_prediction.shape != selected_targets.shape:
                raise ValueError(
                    f"image prediction/target mismatch: {image_prediction.shape} vs "
                    f"{selected_targets.shape}"
                )
            image_loss = functional.mse_loss(
                image_prediction, selected_targets.to(image_prediction.dtype)
            )
        total_loss = time_weight * time_loss + image_weight * image_loss
        component_losses["time_total"] = time_loss
        component_losses["image_mse"] = image_loss
        component_losses["total"] = total_loss
        return total_loss, component_losses
