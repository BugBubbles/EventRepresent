"""Frozen SSL event backbone plus the supplied KITTI DPT depth decoder."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as functional
from .event_backbone import EventBackbone
from .kitti_dpt import KittiDPTHead
from ops.reference import forward_splat_bilinear


class EventPyramidAdapter(nn.Module):
    def __init__(self, event_dim, scales=(2, 4, 8, 16), patch_size=16):
        super().__init__()
        self.scales, self.patch_size = tuple(scales), int(patch_size)
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(event_dim + 1, event_dim * 2, 3, padding=1),
                    nn.GroupNorm(8, event_dim * 2),
                    nn.GELU(),
                    nn.Conv2d(event_dim * 2, 1024, 1),
                )
                for _ in scales
            ]
        )

    def forward(self, features, xy, event_ptr, sensor_hw):
        patch_h = (int(sensor_hw[:, 0].max()) + self.patch_size - 1) // self.patch_size
        patch_w = (int(sensor_hw[:, 1].max()) + self.patch_size - 1) // self.patch_size
        tokens = []
        for feature, scale, adapter in zip(features, self.scales, self.adapters):
            height = max(1, (int(sensor_hw[:, 0].max()) + scale - 1) // scale)
            width = max(1, (int(sensor_hw[:, 1].max()) + scale - 1) // scale)
            sums, density, _ = forward_splat_bilinear(
                feature, xy / scale, event_ptr, (height, width)
            )
            spatial = functional.interpolate(
                torch.cat((sums / density.clamp_min(1e-6), density.log1p()), 1),
                (patch_h, patch_w),
                mode="bilinear",
                align_corners=False,
            )
            tokens.append(adapter(spatial).flatten(2).transpose(1, 2))
        return tokens, patch_h, patch_w


class EventDepthModel(nn.Module):
    def __init__(
        self, backbone, event_dim, patch_size=16, min_depth=0.1, max_depth=80.0
    ):
        super().__init__()
        self.backbone = backbone
        self.adapter = EventPyramidAdapter(event_dim, patch_size=patch_size)
        self.dpt_head = KittiDPTHead()
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, events, event_ptr, window_t0, window_t1, sensor_hw):
        encoded = self.backbone(events, event_ptr, window_t0, window_t1, sensor_hw)
        tokens, patch_h, patch_w = self.adapter(
            encoded.event_features,
            encoded.visible_coords_pixel[:, :2],
            encoded.event_ptr,
            sensor_hw,
        )
        depth = self.dpt_head(tokens, patch_h, patch_w)
        depth = functional.interpolate(
            depth,
            size=(int(sensor_hw[:, 0].max()), int(sensor_hw[:, 1].max())),
            mode="bilinear",
            align_corners=False,
        )
        return self.min_depth + functional.softplus(depth)


def build_backbone(backbone_config, ssl_checkpoint, frozen=True):
    model = backbone_config["model"]
    backbone = EventBackbone(
        dim=model["embed_dim"],
        heads=model["num_heads"],
        layers_per_stage=model["local_layers_per_stage"],
        sampling=backbone_config.get("sampling", {}),
        latent_tokens=backbone_config.get("latent", {}).get("tokens", 64),
        dropout=model.get("dropout", 0.0),
        stochastic_depth_max=model.get("stochastic_depth_max", 0.0),
    )
    checkpoint = torch.load(ssl_checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    weights = {
        name.removeprefix("backbone."): value
        for name, value in state.items()
        if name.startswith("backbone.")
    }
    missing, unexpected = backbone.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"SSL backbone checkpoint mismatch; missing={missing}, unexpected={unexpected}"
        )
    if frozen:
        backbone.requires_grad_(False)
        backbone.eval()
    return backbone


def load_kitti_dpt_head(head, path):
    """Strictly load the only supported DINOv2 ViT-L KITTI DPT head format."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"DPT head checkpoint does not exist: {checkpoint_path}"
        )
    safe = [np.core.multiarray.scalar, np.dtype]
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "Float32DType"):
        safe.append(np.dtypes.Float32DType)
    with torch.serialization.safe_globals(safe):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise RuntimeError("expected a checkpoint with a state_dict mapping")
    prefix = "decode_head."
    weights = {
        name[len(prefix) :]: value
        for name, value in state.items()
        if name.startswith(prefix)
    }
    if len(weights) != 56:
        raise RuntimeError(f"expected 56 decode_head tensors, found {len(weights)}")
    head.load_state_dict(weights, strict=True)
    return {"loaded": True, "tensors": len(weights), "source": str(checkpoint_path)}
