"""Spatial-MAE masking, target preparation, and visualization policies."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional


def random_patch_mask(
    batch_size, height, width, patch_size, ratio, device, generator=None
):
    """Sample the same exact number of masked patches for every batch item."""
    grid_height = math.ceil(height / patch_size)
    grid_width = math.ceil(width / patch_size)
    patch_count = grid_height * grid_width
    if patch_count < 2:
        raise ValueError("spatial MAE requires at least two image patches")
    masked_count = int(round(patch_count * ratio))
    masked_count = min(max(masked_count, 1), patch_count - 1)
    scores = torch.rand(
        batch_size, patch_count, device=device, generator=generator
    )
    masked_indices = scores.topk(masked_count, dim=1, largest=False).indices
    mask = torch.zeros(batch_size, patch_count, dtype=torch.bool, device=device)
    mask.scatter_(1, masked_indices, True)
    return mask.view(batch_size, grid_height, grid_width)


def normalized_image_patches(images, patch_size):
    """Patchify [B,H,W] targets and normalize every patch independently."""
    height, width = images.shape[-2:]
    padded_height = math.ceil(height / patch_size) * patch_size
    padded_width = math.ceil(width / patch_size) * patch_size
    images = functional.pad(
        images,
        (0, padded_width - width, 0, padded_height - height),
        mode="replicate",
    )
    patches = functional.unfold(
        images[:, None], kernel_size=patch_size, stride=patch_size
    ).transpose(1, 2)
    mean = patches.mean(-1, keepdim=True)
    variance = patches.var(-1, keepdim=True, unbiased=False)
    return (patches - mean) / (variance + 1e-6).sqrt(), (
        padded_height,
        padded_width,
    )


def mae_visualization(image_prediction, image_target, image_mask, patch_size):
    """Return loss-domain target and a visible-target/masked-prediction composite."""
    target_patches, padded_size = normalized_image_patches(image_target, patch_size)
    reconstructed = target_patches.clone()
    reconstructed[image_mask] = image_prediction.reshape(
        -1, patch_size * patch_size
    ).to(reconstructed.dtype)
    reconstructed = functional.fold(
        reconstructed.transpose(1, 2),
        output_size=padded_size,
        kernel_size=patch_size,
        stride=patch_size,
    )[:, 0, : image_target.shape[-2], : image_target.shape[-1]]
    normalized_target = functional.fold(
        target_patches.transpose(1, 2),
        output_size=padded_size,
        kernel_size=patch_size,
        stride=patch_size,
    )[:, 0, : image_target.shape[-2], : image_target.shape[-1]]
    return reconstructed, normalized_target


def standardized_image_to_display(image, clip=3.0):
    """Map standardized MAE values to TensorBoard required [0,1] range."""
    return (image.clamp(-clip, clip) + clip) / (2 * clip)
