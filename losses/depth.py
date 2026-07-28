"""Scale-aware depth regression losses and MVSEC metrics."""
from __future__ import annotations
import torch
import torch.nn.functional as functional

def multiscale_depth_loss(prediction, target, valid, scales=(1, 2, 4, 8), gradient_weight=1.0):
    l1_total = prediction.new_zeros(()); gradient_total = prediction.new_zeros(()); used = 0
    for scale in scales:
        size = (max(1, target.shape[-2] // scale), max(1, target.shape[-1] // scale))
        pred = functional.interpolate(prediction, size=size, mode="bilinear", align_corners=False)
        truth = functional.interpolate(target, size=size, mode="nearest")
        mask = functional.interpolate(valid.float(), size=size, mode="nearest").bool()
        if not mask.any(): continue
        l1_total = l1_total + (pred - truth).abs()[mask].mean()
        horizontal = mask[..., :, 1:] & mask[..., :, :-1]; vertical = mask[..., 1:, :] & mask[..., :-1, :]
        grad = prediction.new_zeros(())
        if horizontal.any(): grad = grad + ((pred[..., :, 1:] - pred[..., :, :-1]) - (truth[..., :, 1:] - truth[..., :, :-1])).abs()[horizontal].mean()
        if vertical.any(): grad = grad + ((pred[..., 1:, :] - pred[..., :-1, :]) - (truth[..., 1:, :] - truth[..., :-1, :])).abs()[vertical].mean()
        gradient_total = gradient_total + grad; used += 1
    if not used: raise RuntimeError("depth batch contains no valid pixels")
    l1_total, gradient_total = l1_total / used, gradient_total / used
    return l1_total + gradient_weight * gradient_total, {"depth_l1": l1_total.detach(), "depth_gradient_l1": gradient_total.detach()}

@torch.no_grad()
def depth_metrics(prediction, target, valid, min_depth=0.1, max_depth=80.0):
    pred = prediction.float().clamp(min_depth, max_depth)[valid]
    truth = target.float().clamp(min_depth, max_depth)[valid]
    if not len(pred): raise RuntimeError("cannot calculate depth metrics without valid pixels")
    ratio = torch.maximum(pred / truth, truth / pred); log_difference = torch.log(pred) - torch.log(truth)
    return {"abs_rel": ((pred - truth).abs() / truth).mean(), "rmse": (pred.sub(truth).square().mean()).sqrt(),
            "silog": (log_difference.square().mean() - log_difference.mean().square()).clamp_min(0).sqrt() * 100,
            "delta1": (ratio < 1.25).float().mean(), "delta2": (ratio < 1.25**2).float().mean(), "delta3": (ratio < 1.25**3).float().mean()}
