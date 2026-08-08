"""Losses for spatiotemporal teacher-student event distillation."""

from __future__ import annotations

import torch
import torch.distributed as distributed
import torch.nn.functional as functional
from torch import nn
from torch.distributed._functional_collectives import all_reduce as differentiable_all_reduce

from strategies.distillation import deleted_occupancy_targets, spatial_deletion_weights


def _feature_distance(prediction, target):
    channels = prediction.shape[1]
    prediction = functional.layer_norm(
        prediction.float().movedim(1, -1), (channels,)
    ).movedim(-1, 1)
    target = functional.layer_norm(
        target.float().movedim(1, -1), (channels,)
    ).movedim(-1, 1)
    return functional.smooth_l1_loss(prediction, target, reduction="none").mean(1)


def _weighted_average(values, weights):
    numerator = (values * weights).flatten(1).sum(1)
    denominator = weights.flatten(1).sum(1)
    valid = denominator > 0
    return (numerator[valid] / denominator[valid]).mean() if valid.any() else values.sum() * 0


@torch.no_grad()
def distributed_sinkhorn(logits, epsilon=0.05, iterations=3):
    """Return globally balanced teacher assignments on every DDP rank."""
    if epsilon <= 0 or iterations < 1:
        raise ValueError("Sinkhorn epsilon and iterations must be positive")
    original_shape = logits.shape
    assignments = logits.detach().float().reshape(-1, original_shape[-1]) / epsilon
    assignments = (assignments - assignments.max(-1, keepdim=True).values).exp().t()
    total_mass = assignments.sum()
    sample_count = assignments.new_tensor(float(assignments.shape[1]))
    if distributed.is_initialized():
        distributed.all_reduce(total_mass)
        distributed.all_reduce(sample_count)
    assignments /= total_mass.clamp_min(1e-12)
    prototype_count = assignments.shape[0]
    for _ in range(iterations):
        prototype_mass = assignments.sum(1, keepdim=True)
        if distributed.is_initialized():
            distributed.all_reduce(prototype_mass)
        assignments /= prototype_mass.clamp_min(1e-12)
        assignments /= prototype_count
        assignments /= assignments.sum(0, keepdim=True).clamp_min(1e-12)
        assignments /= sample_count
    assignments *= sample_count
    return assignments.t().reshape(original_shape)


def _sample_variance_regularizer(student, student_temporal):
    """Force global sample diversity directly in temporal and pyramid features."""
    summaries = [student_temporal.float().mean(1)]
    summaries.extend(features.float().mean((2, 3)) for features in student.pyramid)
    normalized = torch.stack(
        [functional.layer_norm(summary, (summary.shape[-1],)) for summary in summaries]
    )
    sample_count = normalized.new_tensor(float(normalized.shape[1]))
    feature_sum = normalized.sum(1)
    if distributed.is_initialized():
        distributed.all_reduce(sample_count)
        feature_sum = differentiable_all_reduce(feature_sum, "sum", distributed.group.WORLD)
    feature_mean = feature_sum / sample_count.clamp_min(1)
    squared_deviation_sum = (normalized - feature_mean[:, None]).square().sum(1)
    if distributed.is_initialized():
        squared_deviation_sum = differentiable_all_reduce(
            squared_deviation_sum, "sum", distributed.group.WORLD
        )
    standard_deviation = (
        squared_deviation_sum / sample_count.clamp_min(1) + 1e-4
    ).sqrt()
    return functional.relu(1.0 - standard_deviation).mean()


def _projection_regularizers(projected, prototype_weight):
    """VICReg-style token statistics plus explicit prototype separation."""
    feature_dim = projected.shape[-1]
    features = projected.float().reshape(-1, feature_dim) * feature_dim ** 0.5
    centered = features - features.mean(0, keepdim=True)
    standard_deviation = (centered.var(0, unbiased=False) + 1e-4).sqrt()
    variance_loss = functional.relu(1.0 - standard_deviation).mean()
    standardized = centered / standard_deviation.clamp_min(1e-4)
    correlation = standardized.t().matmul(standardized) / max(1, features.shape[0] - 1)
    off_diagonal = ~torch.eye(feature_dim, dtype=torch.bool, device=features.device)
    covariance_loss = correlation[off_diagonal].square().mean()

    prototypes = functional.normalize(prototype_weight.float(), dim=-1)
    prototype_gram = prototypes.matmul(prototypes.t())
    prototype_off_diagonal = ~torch.eye(
        prototypes.shape[0], dtype=torch.bool, device=prototypes.device
    )
    prototype_repulsion = prototype_gram[prototype_off_diagonal].square().mean()
    return variance_loss, covariance_loss, prototype_repulsion


class DistillationCriterion(nn.Module):
    """MVP from plan.md: patch, temporal, visible, occupancy and prototypes."""

    def __init__(
        self,
        patch_weight=1.0,
        temporal_weight=1.0,
        visible_weight=0.1,
        occupancy_weight=0.05,
        prototype_weight=0.1,
        context_weight=0.0,
        teacher_temperature=0.04,
        student_temperature=0.1,
        teacher_target_mode="centered_softmax",
        sinkhorn_epsilon=0.05,
        sinkhorn_iterations=3,
        projection_variance_weight=0.0,
        projection_covariance_weight=0.0,
        representation_variance_weight=0.0,
        prototype_repulsion_weight=0.0,
        weight_alpha=1.0,
        weight_beta=0.5,
    ):
        super().__init__()
        self.patch_weight = patch_weight
        self.temporal_weight = temporal_weight
        self.visible_weight = visible_weight
        self.occupancy_weight = occupancy_weight
        self.prototype_weight = prototype_weight
        self.context_weight = context_weight
        self.teacher_temperature = teacher_temperature
        self.student_temperature = student_temperature
        if teacher_target_mode not in {"centered_softmax", "sinkhorn"}:
            raise ValueError(f"unsupported teacher target mode: {teacher_target_mode}")
        self.teacher_target_mode = teacher_target_mode
        self.sinkhorn_epsilon = sinkhorn_epsilon
        self.sinkhorn_iterations = sinkhorn_iterations
        self.projection_variance_weight = projection_variance_weight
        self.projection_covariance_weight = projection_covariance_weight
        self.representation_variance_weight = representation_variance_weight
        self.prototype_repulsion_weight = prototype_repulsion_weight
        self.weight_alpha = weight_alpha
        self.weight_beta = weight_beta

    def forward(self, output, full_batch, masked_events, teacher_center):
        prediction = output["prediction"]
        teacher = output["teacher"]
        student = output["student"]
        temporal_mask = output["temporal_mask"]
        spatial_shapes = [features.shape[-2:] for features in teacher.pyramid]
        weights, active_masks = spatial_deletion_weights(
            full_batch.events, full_batch.event_ptr, masked_events.deleted_events,
            masked_events.deleted_ptr, spatial_shapes,
            spatial_scales=teacher.scales,
            alpha=self.weight_alpha,
            beta=self.weight_beta,
        )
        zero = prediction["temporal"].float().sum() * 0
        patch_loss, visible_loss, context_loss = zero.clone(), zero.clone(), zero.clone()
        for predicted, student_features, teacher_features, weight, active in zip(
            prediction["spatial"], student.pyramid, teacher.pyramid, weights, active_masks
        ):
            patch_loss = patch_loss + _weighted_average(
                _feature_distance(predicted, teacher_features.detach()), weight
            )
            visible_loss = visible_loss + _weighted_average(
                _feature_distance(student_features, teacher_features.detach()),
                (~active).to(weight.dtype),
            )
            if self.context_weight:
                predicted_context = functional.avg_pool2d(predicted.float(), 4, 4, ceil_mode=True).movedim(1, -1)
                teacher_context = functional.avg_pool2d(teacher_features.float(), 4, 4, ceil_mode=True).movedim(1, -1)
                context_loss = context_loss + functional.smooth_l1_loss(
                    functional.layer_norm(predicted_context, (predicted_context.shape[-1],)),
                    functional.layer_norm(teacher_context.detach(), (teacher_context.shape[-1],)),
                )
        scale_count = max(1, len(prediction["spatial"]))
        patch_loss, visible_loss, context_loss = (
            patch_loss / scale_count, visible_loss / scale_count, context_loss / scale_count
        )
        temporal_distance = functional.smooth_l1_loss(
            functional.layer_norm(prediction["temporal"].float(), (prediction["temporal"].shape[-1],)),
            functional.layer_norm(output["teacher_temporal"].detach().float(), (output["teacher_temporal"].shape[-1],)),
            reduction="none",
        ).mean(-1)
        temporal_loss = _weighted_average(
            temporal_distance[:, :, None], temporal_mask[:, :, None].float()
        )
        occupancy_target = deleted_occupancy_targets(
            masked_events.deleted_events, masked_events.deleted_ptr,
            full_batch.window_t0, full_batch.window_t1, temporal_mask.shape[1],
            prediction["occupancy"].shape[-2], prediction["occupancy"].shape[-1],
            spatial_scale=teacher.scales[-1],
        )
        positives = occupancy_target.sum()
        negatives = occupancy_target.numel() - positives
        occupancy_loss = functional.binary_cross_entropy_with_logits(
            prediction["occupancy"].float(), occupancy_target.float(),
            pos_weight=(negatives / positives.clamp_min(1)).clamp(1, 20),
        )
        if self.teacher_target_mode == "sinkhorn":
            teacher_probabilities = distributed_sinkhorn(
                output["teacher_logits"], self.sinkhorn_epsilon, self.sinkhorn_iterations
            )
        else:
            teacher_probabilities = functional.softmax(
                (output["teacher_logits"].detach().float() - teacher_center[None, None])
                / self.teacher_temperature,
                dim=-1,
            )
        student_log_probabilities = functional.log_softmax(
            output["student_logits"].float() / self.student_temperature, dim=-1
        )
        prototype_per_bin = -(teacher_probabilities * student_log_probabilities).sum(-1)
        prototype_loss = _weighted_average(
            prototype_per_bin[:, :, None], temporal_mask[:, :, None].float()
        )
        variance_loss, covariance_loss, prototype_repulsion = _projection_regularizers(
            output["student_projected"], output["student_prototype_weight"]
        )
        representation_variance = _sample_variance_regularizer(
            student, output["student_temporal"]
        )
        dga_regularizers = student.backbone.regularizers
        total = (
            self.patch_weight * patch_loss + self.temporal_weight * temporal_loss
            + self.visible_weight * visible_loss + self.context_weight * context_loss
            + self.occupancy_weight * occupancy_loss + self.prototype_weight * prototype_loss
            + self.projection_variance_weight * variance_loss
            + self.projection_covariance_weight * covariance_loss
            + self.representation_variance_weight * representation_variance
            + self.prototype_repulsion_weight * prototype_repulsion
        )
        # Keep optional occupancy/prototype heads in the DDP graph when a user sets
        # either auxiliary weight to zero.
        total = total + (prediction["occupancy"].sum() + output["student_logits"].sum()) * 0
        terms = {
            "total": total.detach(), "patch": patch_loss.detach(),
            "temporal": temporal_loss.detach(), "visible": visible_loss.detach(),
            "context": context_loss.detach(), "occupancy": occupancy_loss.detach(),
            "prototype": prototype_loss.detach(),
            "projection_variance": variance_loss.detach(),
            "projection_covariance": covariance_loss.detach(),
            "representation_variance": representation_variance.detach(),
            "prototype_repulsion": prototype_repulsion.detach(),
            "teacher_entropy": (-(teacher_probabilities * teacher_probabilities.clamp_min(1e-8).log()).sum(-1)).mean().detach(),
            "teacher_logit_std": output["teacher_logits"].detach().float().std(),
            "teacher_max_probability": teacher_probabilities.max(-1).values.mean().detach(),
            "active_prototypes": (teacher_probabilities.mean((0, 1)) > 1 / teacher_probabilities.shape[-1]).float().sum().detach(),
            "prototype_perplexity": (-(teacher_probabilities.mean((0, 1)).clamp_min(1e-8) * teacher_probabilities.mean((0, 1)).clamp_min(1e-8).log()).sum()).exp().detach(),
            "teacher_center_norm": teacher_center.float().norm().detach(),
            "masked_bin_ratio": temporal_mask.float().mean().detach(),
            "student_event_ratio": (masked_events.event_ptr[-1].float() / full_batch.event_ptr[-1].clamp_min(1)).detach(),
            "occupancy_target_ratio": occupancy_target.float().mean().detach(),
            "offset_magnitude": dga_regularizers["offset_mag"].detach(),
            "kernel_repulsion": dga_regularizers["kernel_repulsion"].detach(),
        }
        return total, terms, weights[0], occupancy_target
