"""TESPEC masked patch reconstruction loss."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as functional


class TESPECMAELoss(nn.Module):
    """Patch-normalized MSE evaluated only at tube-masked patches."""

    def __init__(self, patch_size: int = 32):
        super().__init__()
        self.patch_size = int(patch_size)
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive")

    def _patchify(self, image):
        if image.ndim == 3:
            image = image[:, None]
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("image must be [B,H,W] or [B,1,H,W]")
        height, width = image.shape[-2:]
        padded_h = math.ceil(height / self.patch_size) * self.patch_size
        padded_w = math.ceil(width / self.patch_size) * self.patch_size
        image = functional.pad(image, (0, padded_w - width, 0, padded_h - height), mode="replicate")
        patches = functional.unfold(image, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
        return patches, (padded_h, padded_w)

    def forward(self, prediction, target, patch_mask):
        prediction_patches, padded = self._patchify(prediction.float())
        target_patches, target_padded = self._patchify(target.float())
        if padded != target_padded:
            raise RuntimeError("prediction and target padded sizes do not match")
        mean = target_patches.mean(-1, keepdim=True)
        variance = target_patches.var(-1, keepdim=True, unbiased=False)
        normalized_target = (target_patches - mean) / (variance + 1e-6).sqrt()
        if patch_mask.shape[0] != prediction_patches.shape[0]:
            raise ValueError("patch mask batch dimension mismatch")
        flat_mask = patch_mask.flatten(1)
        if flat_mask.shape[1] != prediction_patches.shape[1]:
            raise ValueError(
                f"patch mask has {flat_mask.shape[1]} patches, prediction has {prediction_patches.shape[1]}"
            )
        difference = prediction_patches - normalized_target
        selected = difference.square()[flat_mask]
        if selected.numel() == 0:
            raise ValueError("TESPEC MAE requires at least one masked patch")
        loss = selected.mean()
        return loss, {
            "mae": loss.detach(),
            "target_patch_std": target_patches.std(unbiased=False).detach(),
            "prediction_rms": prediction_patches.square().mean().sqrt().detach(),
            "masked_patch_ratio": flat_mask.float().mean().detach(),
        }
