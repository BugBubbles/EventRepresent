"""Scale-aware depth regression losses and MVSEC metrics."""
from __future__ import annotations
import torch
import torch.nn.functional as functional

_DEPTH_METRIC_SUM_KEYS = (
    "count", "abs_rel_sum", "squared_error_sum", "log_error_sum",
    "log_error_squared_sum", "delta1_sum", "delta2_sum", "delta3_sum",
)

def _depth_loss_transform(value, loss_space, min_depth, max_depth):
    value = value.clamp(float(min_depth), float(max_depth))
    if loss_space == "linear":
        return value
    if loss_space == "log":
        return value.log()
    if loss_space == "inverse":
        return value.reciprocal()
    raise ValueError(
        f"unknown depth loss_space {loss_space!r}; expected linear, log, or inverse"
    )


def multiscale_depth_loss(
    prediction,
    target,
    valid,
    scales=(1, 2, 4, 8),
    gradient_weight=1.0,
    loss_space="linear",
    min_depth=0.1,
    max_depth=80.0,
):
    """Multi-scale depth loss in a configurable metric/log/inverse space.

    The network always emits metric depth.  ``loss_space`` changes only the
    regression/error parameterization, which keeps the native KITTI DPT output
    calibration intact while enabling the controlled O05 short-training study.
    Metrics are always computed later in meters.
    """
    loss_space = str(loss_space).strip().lower()
    l1_total = prediction.new_zeros(()); gradient_total = prediction.new_zeros(()); used = 0
    for scale in scales:
        size = (max(1, target.shape[-2] // scale), max(1, target.shape[-1] // scale))
        pred = functional.interpolate(prediction, size=size, mode="bilinear", align_corners=False)
        truth = functional.interpolate(target, size=size, mode="nearest")
        mask = functional.interpolate(valid.float(), size=size, mode="nearest").bool()
        if not mask.any(): continue
        pred_loss = _depth_loss_transform(
            pred, loss_space, min_depth=min_depth, max_depth=max_depth
        )
        truth_loss = _depth_loss_transform(
            truth, loss_space, min_depth=min_depth, max_depth=max_depth
        )
        l1_total = l1_total + (pred_loss - truth_loss).abs()[mask].mean()
        horizontal = mask[..., :, 1:] & mask[..., :, :-1]; vertical = mask[..., 1:, :] & mask[..., :-1, :]
        grad = prediction.new_zeros(())
        if horizontal.any(): grad = grad + ((pred_loss[..., :, 1:] - pred_loss[..., :, :-1]) - (truth_loss[..., :, 1:] - truth_loss[..., :, :-1])).abs()[horizontal].mean()
        if vertical.any(): grad = grad + ((pred_loss[..., 1:, :] - pred_loss[..., :-1, :]) - (truth_loss[..., 1:, :] - truth_loss[..., :-1, :])).abs()[vertical].mean()
        gradient_total = gradient_total + grad; used += 1
    if not used: raise RuntimeError("depth batch contains no valid pixels")
    l1_total, gradient_total = l1_total / used, gradient_total / used
    return l1_total + gradient_weight * gradient_total, {
        "depth_l1": l1_total.detach(),
        "depth_gradient_l1": gradient_total.detach(),
    }

@torch.no_grad()
def depth_metric_sums(prediction, target, valid, min_depth=0.1, max_depth=80.0):
    """Return additive float64 statistics for exact dataset-level metrics."""
    pred = prediction.float().clamp(min_depth, max_depth)[valid]
    truth = target.float().clamp(min_depth, max_depth)[valid]
    if not len(pred): raise RuntimeError("cannot calculate depth metrics without valid pixels")
    pred, truth = pred.double(), truth.double()
    error = pred - truth
    ratio = torch.maximum(pred / truth, truth / pred)
    log_error = torch.log(pred) - torch.log(truth)
    return {
        "count": torch.tensor(pred.numel(), dtype=torch.float64, device=pred.device),
        "abs_rel_sum": (error.abs() / truth).sum(),
        "squared_error_sum": error.square().sum(),
        "log_error_sum": log_error.sum(),
        "log_error_squared_sum": log_error.square().sum(),
        "delta1_sum": (ratio < 1.25).double().sum(),
        "delta2_sum": (ratio < 1.25**2).double().sum(),
        "delta3_sum": (ratio < 1.25**3).double().sum(),
    }


def merge_depth_metric_sums(total, batch):
    """Merge additive statistics on CPU without retaining a computation graph."""
    if set(batch) != set(_DEPTH_METRIC_SUM_KEYS):
        raise ValueError(f"unexpected depth metric statistics: {sorted(batch)}")
    for name, value in batch.items():
        total[name] = total.get(name, 0.0) + float(value.detach().cpu())
    return total


def finalize_depth_metrics(sums):
    """Calculate metrics once from statistics accumulated over the full dataset."""
    count = float(sums.get("count", 0.0))
    if count <= 0:
        raise RuntimeError("cannot finalize depth metrics without valid pixels")
    mean_log_error = sums["log_error_sum"] / count
    silog_variance = max(
        sums["log_error_squared_sum"] / count - mean_log_error**2, 0.0
    )
    return {
        "abs_rel": sums["abs_rel_sum"] / count,
        "rmse": (sums["squared_error_sum"] / count) ** 0.5,
        "silog": silog_variance**0.5 * 100.0,
        "delta1": sums["delta1_sum"] / count,
        "delta2": sums["delta2_sum"] / count,
        "delta3": sums["delta3_sum"] / count,
    }


@torch.no_grad()
def depth_metrics(prediction, target, valid, min_depth=0.1, max_depth=80.0):
    """Calculate metrics for one tensor; validation uses the additive API above."""
    sums = depth_metric_sums(prediction, target, valid, min_depth, max_depth)
    values = finalize_depth_metrics({k: float(v.detach().cpu()) for k, v in sums.items()})
    return {name: prediction.new_tensor(value) for name, value in values.items()}
