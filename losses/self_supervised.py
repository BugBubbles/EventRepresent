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


def _selected_l1(prediction, target, selection):
    if not selection.any():
        return prediction.sum() * 0
    return functional.l1_loss(prediction[selection], target[selection])


def _masked_focal_bce(logits, targets, mask, gamma=2.0):
    """Class-balanced focal BCE over all masked pixels."""
    selection = mask[:, None].expand_as(logits)
    if not selection.any():
        return logits.sum() * 0
    selected_logits = logits[selection]
    selected_targets = targets[selection].float()
    positive_rate = selected_targets.mean()
    positive_alpha = (1.0 - positive_rate).clamp(0.05, 0.95)
    alpha = torch.where(
        selected_targets.bool(), positive_alpha, 1.0 - positive_alpha
    )
    probability = selected_logits.sigmoid()
    probability_true = torch.where(
        selected_targets.bool(), probability, 1.0 - probability
    )
    bce = functional.binary_cross_entropy_with_logits(
        selected_logits, selected_targets, reduction="none"
    )
    return (alpha * (1.0 - probability_true).pow(gamma) * bce).mean()


def multi_scale_dynamic_image_loss(
    predictions,
    target_sequence,
    patch_mask,
    level_settings,
    max_abs_value=10.0,
    nonzero_threshold=1.0e-6,
    focal_gamma=2.0,
):
    """Nonzero-only reconstruction plus masked zero/nonzero focal supervision."""
    if len(predictions) != len(level_settings):
        raise ValueError("one spatial loss setting is required per pyramid level")
    batch_size, frames = target_sequence.shape[:2]
    normalized_target = target_sequence.float() / float(max_abs_value)
    first_values = predictions[0]["values"]
    total = first_values.float().sum() * 0
    terms = {}
    for level, (prediction, settings) in enumerate(zip(predictions, level_settings)):
        values = prediction["values"]
        occupancy_logits = prediction["occupancy_logits"]
        if values.shape[:2] != (batch_size, frames):
            raise ValueError(
                f"level {level} prediction has invalid shape {tuple(values.shape)}"
            )
        if occupancy_logits.shape != values.shape:
            raise ValueError("occupancy logits must match value prediction shape")
        target = functional.interpolate(
            normalized_target.flatten(0, 1)[:, None],
            size=values.shape[-2:],
            mode="area",
        )[:, 0].view(batch_size, frames, *values.shape[-2:])
        mask = functional.interpolate(
            patch_mask[:, None].float(),
            size=values.shape[-2:],
            mode="nearest",
        )[:, 0].bool()
        values_fp32 = values.float()
        logits_fp32 = occupancy_logits.float()
        target_nonzero = target.abs() > float(nonzero_threshold)
        pixel_selection = mask[:, None] & target_nonzero
        pixel_loss = _selected_l1(values_fp32, target, pixel_selection)

        pred_dx = values_fp32[..., :, 1:] - values_fp32[..., :, :-1]
        target_dx = target[..., :, 1:] - target[..., :, :-1]
        mask_dx = mask[..., :, 1:] & mask[..., :, :-1]
        select_dx = mask_dx[:, None] & (target_dx.abs() > nonzero_threshold)
        pred_dy = values_fp32[..., 1:, :] - values_fp32[..., :-1, :]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
        mask_dy = mask[..., 1:, :] & mask[..., :-1, :]
        select_dy = mask_dy[:, None] & (target_dy.abs() > nonzero_threshold)
        gradient_loss = 0.5 * (
            _selected_l1(pred_dx, target_dx, select_dx)
            + _selected_l1(pred_dy, target_dy, select_dy)
        )
        edge_prediction = torch.cat((pred_dx[select_dx], pred_dy[select_dy]))
        edge_target = torch.cat((target_dx[select_dx], target_dy[select_dy]))
        edge_cosine = functional.cosine_similarity(
            edge_prediction[None], edge_target[None], dim=1, eps=1e-6
        )[0] if edge_prediction.numel() else values_fp32.new_zeros(())
        focal_loss = _masked_focal_bce(
            logits_fp32, target_nonzero, mask, gamma=float(focal_gamma)
        )
        masked = mask[:, None].expand_as(target_nonzero)
        selected_logits = logits_fp32[masked]
        selected_target = target_nonzero[masked]
        predicted_nonzero = selected_logits.sigmoid() >= 0.5
        positive_rate = selected_target.float().mean()
        predicted_positive_rate = predicted_nonzero.float().mean()
        true_positive = (predicted_nonzero & selected_target).sum().float()
        precision = true_positive / predicted_nonzero.sum().clamp_min(1)
        recall = true_positive / selected_target.sum().clamp_min(1)

        level_loss = (
            float(settings["pixel_weight"]) * pixel_loss
            + float(settings["gradient_weight"]) * gradient_loss
            + float(settings.get("focal_weight", 1.0)) * focal_loss
        )
        total = total + float(settings["weight"]) * level_loss
        prefix = f"spatial_p{2 ** (level + 1)}"
        terms[f"{prefix}_nonzero_pixel_l1"] = pixel_loss.detach()
        terms[f"{prefix}_nonzero_gradient_l1"] = gradient_loss.detach()
        terms[f"{prefix}_occupancy_focal"] = focal_loss.detach()
        terms[f"{prefix}_edge_cosine"] = edge_cosine.detach()
        terms[f"{prefix}_target_nonzero_rate"] = positive_rate.detach()
        terms[f"{prefix}_predicted_nonzero_rate"] = predicted_positive_rate.detach()
        terms[f"{prefix}_occupancy_precision"] = precision.detach()
        terms[f"{prefix}_occupancy_recall"] = recall.detach()
        terms[f"{prefix}_total"] = level_loss.detach()
    terms["spatial_raw"] = total.detach()
    return total, terms


class SelfSupervisedCriterion(nn.Module):
    def forward(
        self,
        voxel_predictions,
        voxel_targets,
        image_prediction=None,
        image_target=None,
        image_mask=None,
        patch_size=16,
        time_weight=1.0,
        spatial_level_settings=None,
        max_abs_value=10.0,
        nonzero_threshold=1.0e-6,
        focal_gamma=2.0,
        spatial_to_time_ratio=1.0,
        spatial_balance_min=0.1,
        spatial_balance_max=100.0,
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
        spatial_terms = {}
        if image_prediction is not None and image_target is not None:
            if image_mask is None:
                raise ValueError("image_mask is required for spatial reconstruction")
            if spatial_level_settings is None:
                raise ValueError("spatial_level_settings are required")
            image_loss, spatial_terms = multi_scale_dynamic_image_loss(
                image_prediction,
                image_target,
                image_mask,
                spatial_level_settings,
                max_abs_value=max_abs_value,
                nonzero_threshold=nonzero_threshold,
                focal_gamma=focal_gamma,
            )
        weighted_time = time_weight * time_loss
        desired_spatial = weighted_time.detach() * float(spatial_to_time_ratio)
        spatial_balance = (
            desired_spatial / image_loss.detach().clamp_min(1.0e-8)
        ).clamp(float(spatial_balance_min), float(spatial_balance_max))
        balanced_spatial = image_loss * spatial_balance
        total_loss = weighted_time + balanced_spatial
        component_losses["time_total"] = time_loss
        component_losses.update(spatial_terms)
        component_losses["spatial_balance_weight"] = spatial_balance.detach()
        component_losses["spatial_balanced"] = balanced_spatial.detach()
        component_losses["spatial_to_time_ratio_actual"] = (
            balanced_spatial.detach() / weighted_time.detach().clamp_min(1.0e-8)
        )
        component_losses["total"] = total_loss
        return total_loss, component_losses
