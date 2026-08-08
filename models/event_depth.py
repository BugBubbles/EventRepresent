"""Frozen SSL event backbone plus the supplied KITTI DPT depth decoder."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as functional
from .event_backbone import EventBackbone
from .kitti_dpt import KittiDPTHead
from .pyramid_neck import SpatialPyramidNeck


class DPTSpatialAdapter(nn.Module):
    """Map frozen spatial-neck maps to DPT's 1024-channel token interface."""

    def __init__(self, in_channels=128, out_channels=1024, hidden_channels=256):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
                    nn.GroupNorm(32, hidden_channels),
                    nn.GELU(),
                    nn.Conv2d(hidden_channels, out_channels, 1),
                )
                for _ in range(4)
            ]
        )

    def forward(self, pyramid, sensor_hw, patch_size):
        patch_h = (int(sensor_hw[:, 0].max()) + patch_size - 1) // patch_size
        patch_w = (int(sensor_hw[:, 1].max()) + patch_size - 1) // patch_size
        tokens = []
        for features, adapter in zip(pyramid, self.layers):
            features = functional.interpolate(
                features, (patch_h, patch_w), mode="bilinear", align_corners=False
            )
            tokens.append(adapter(features).flatten(2).transpose(1, 2))
        return tokens, patch_h, patch_w


class EventDepthModel(nn.Module):
    def __init__(
        self,
        backbone: EventBackbone,
        neck: SpatialPyramidNeck,
        patch_size=16,
        min_depth=0.1,
        max_depth=80.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.spatial_adapter = DPTSpatialAdapter(
            in_channels=backbone.dim,
            out_channels=1024,
        )
        self.dpt_head = KittiDPTHead()
        self.patch_size = int(patch_size)
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.neck.eval()
        return self

    def forward(self, events, event_ptr, window_t0, window_t1, sensor_hw):
        encoded = self.backbone(events, event_ptr, window_t0, window_t1, sensor_hw)
        pyramid, _, _ = self.neck(
            encoded.event_features,
            sensor_hw,
            encoded.visible_coords_pixel[:, :2],
            encoded.event_ptr,
        )
        tokens, patch_h, patch_w = self.spatial_adapter(
            pyramid, sensor_hw, self.patch_size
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

    neck = SpatialPyramidNeck(model["embed_dim"])
    checkpoint = torch.load(ssl_checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("model")
    if state is None and isinstance(checkpoint.get("student"), dict):
        state = {
            name.removeprefix("student_encoder."): value
            for name, value in checkpoint["student"].items()
            if name.startswith("student_encoder.")
        }
    if not isinstance(state, dict):
        raise RuntimeError(
            "SSL checkpoint must contain model or student_encoder weights"
        )
    backbone_weights = {
        name.removeprefix("backbone."): value
        for name, value in state.items()
        if name.startswith("backbone.")
    }
    neck_weights = {
        name.removeprefix("neck."): value
        for name, value in state.items()
        if name.startswith("neck.")
    }
    missing, unexpected = backbone.load_state_dict(backbone_weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"SSL backbone checkpoint mismatch; missing={missing}, unexpected={unexpected}"
        )
    missing, unexpected = neck.load_state_dict(neck_weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"SSL adapter checkpoint mismatch; missing={missing}, unexpected={unexpected}"
        )
    if frozen:
        backbone.requires_grad_(False)
        backbone.eval()
        neck.requires_grad_(False)
        neck.eval()
    return backbone, neck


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
