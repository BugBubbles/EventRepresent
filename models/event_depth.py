"""Frozen SSL event backbone plus the supplied KITTI DPT depth decoder."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as functional
from .event_backbone import EventBackbone
from .kitti_dpt import KittiDPTHead, resolve_kitti_dpt_spec
from .pyramid_neck import SpatialPyramidNeck


@contextmanager
def _seeded_cpu_initialization(seed):
    """Isolate module initialization from all other model construction RNG."""
    if seed is None:
        yield
        return
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        yield


class DPTSpatialAdapter(nn.Module):
    """Map native P2/P4/P8/P16 maps to a configured DPT token interface.

    Spatial resolution is preserved. Each level emits one learned global
    readout token with the same width as the selected DINOv2 DPT checkpoint
    (1024 for ViT-L/14, 384 for ViT-S/14). The readout transform is shared
    across all four pyramid levels and uses a low-dimensional bottleneck.
    """

    def __init__(
        self,
        in_channels=128,
        out_channels=1024,
        hidden_channels=256,
        readout_bottleneck_channels=128,
    ):
        super().__init__()
        hidden_channels = int(hidden_channels)
        readout_bottleneck_channels = int(readout_bottleneck_channels)
        if hidden_channels <= 0 or hidden_channels % 32:
            raise ValueError("hidden_channels must be a positive multiple of 32")
        if readout_bottleneck_channels <= 0:
            raise ValueError("readout_bottleneck_channels must be positive")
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
        # One shared readout mapper is reused for P2/P4/P8/P16. Pooling is
        # parameter-free; the only readout parameters are the two bottleneck
        # projections below (feature_dim->bottleneck->feature_dim).
        self.readout_bottleneck = nn.Sequential(
            nn.Linear(out_channels, readout_bottleneck_channels),
            nn.GELU(),
            nn.Linear(readout_bottleneck_channels, out_channels),
            nn.GELU(),
        )

    def forward(self, pyramid, sensor_hw=None, patch_size=None):
        if len(pyramid) != 4:
            raise ValueError(f"expected P2/P4/P8/P16, got {len(pyramid)} levels")
        tokens, readout_tokens, spatial_shapes = [], [], []
        for features, adapter in zip(pyramid, self.layers):
            adapted = adapter(features)
            spatial_shapes.append(tuple(map(int, adapted.shape[-2:])))
            tokens.append(adapted.flatten(2).transpose(1, 2))
            pooled = adapted.mean(dim=(-2, -1))
            readout_tokens.append(self.readout_bottleneck(pooled))
        return tokens, readout_tokens, spatial_shapes


class LegacyDPTSpatialAdapter(nn.Module):
    """Historical native-pyramid adapter with four independent readouts.

    This class exists only for exact evaluation of checkpoints created before
    the shared readout bottleneck migration. New training must use
    :class:`DPTSpatialAdapter`.
    """

    def __init__(self, in_channels=128, out_channels=1024, hidden_channels=256):
        super().__init__()
        hidden_channels = int(hidden_channels)
        if hidden_channels <= 0 or hidden_channels % 32:
            raise ValueError("hidden_channels must be a positive multiple of 32")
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
        # Historical key layout is readout.{0..3}.2.{weight,bias}.
        self.readout = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(1),
                    nn.Linear(out_channels, out_channels),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )

    def forward(self, pyramid, sensor_hw=None, patch_size=None):
        if len(pyramid) != 4:
            raise ValueError(f"expected P2/P4/P8/P16, got {len(pyramid)} levels")
        tokens, readout_tokens, spatial_shapes = [], [], []
        for features, adapter, readout in zip(pyramid, self.layers, self.readout):
            adapted = adapter(features)
            spatial_shapes.append(tuple(map(int, adapted.shape[-2:])))
            tokens.append(adapted.flatten(2).transpose(1, 2))
            readout_tokens.append(readout(adapted))
        return tokens, readout_tokens, spatial_shapes


class EventDepthModel(nn.Module):
    def __init__(
        self,
        backbone: EventBackbone,
        neck: SpatialPyramidNeck,
        patch_size=16,
        freeze_dpt=False,
        dpt_trainable_tail=0,
        dpt_variant="vitl14",
        adapter_hidden_channels=256,
        adapter_readout_bottleneck_channels=128,
        adapter_initialization_seed=None,
        dpt_initialization_seed=None,
        min_depth=0.1,
        max_depth=80.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        dpt_spec = resolve_kitti_dpt_spec(dpt_variant)
        self.dpt_variant = dpt_spec.variant
        self.dpt_feature_dim = dpt_spec.feature_dim
        with _seeded_cpu_initialization(adapter_initialization_seed):
            self.spatial_adapter = DPTSpatialAdapter(
                in_channels=backbone.dim,
                out_channels=self.dpt_feature_dim,
                hidden_channels=int(adapter_hidden_channels),
                readout_bottleneck_channels=int(
                    adapter_readout_bottleneck_channels
                ),
            )
        with _seeded_cpu_initialization(dpt_initialization_seed):
            self.dpt_head = KittiDPTHead(self.dpt_variant)
        self.patch_size = int(patch_size)
        self.freeze_dpt = bool(freeze_dpt)
        self.dpt_trainable_tail = int(dpt_trainable_tail)
        if self.freeze_dpt or self.dpt_trainable_tail:
            if self.dpt_trainable_tail < 0 or self.dpt_trainable_tail > 5:
                raise ValueError("dpt_trainable_tail must be in [0, 5]")
            self.dpt_head.requires_grad_(False)
            if self.dpt_trainable_tail:
                # Five parameterized stages ordered from coarse to output. Do
                # not slice conv_depth.head directly: its ReLUs have no
                # parameters and made different tail values equivalent.
                tail_stages = (
                    self.dpt_head.fusion_blocks[-1],
                    self.dpt_head.project,
                    self.dpt_head.conv_depth.head[0],
                    self.dpt_head.conv_depth.head[2],
                    self.dpt_head.conv_depth.head[4],
                )
                for stage in tail_stages[-self.dpt_trainable_tail:]:
                    stage.requires_grad_(True)
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)

    def train(self, mode=True):
        super().train(mode)
        if not any(parameter.requires_grad for parameter in self.backbone.parameters()):
            self.backbone.eval()
        if not any(parameter.requires_grad for parameter in self.neck.parameters()):
            self.neck.eval()
        if self.freeze_dpt:
            self.dpt_head.eval()
        return self

    def forward(self, events, event_ptr, window_t0, window_t1, sensor_hw):
        encoded = self.backbone(events, event_ptr, window_t0, window_t1, sensor_hw)
        pyramid, _, _ = self.neck(
            encoded.event_features,
            sensor_hw,
            encoded.visible_coords_pixel[:, :2],
            encoded.event_ptr,
        )
        tokens, readout_tokens, spatial_shapes = self.spatial_adapter(
            pyramid, sensor_hw, self.patch_size
        )
        depth = self.dpt_head(
            tokens,
            spatial_shapes=spatial_shapes,
            readout_tokens=readout_tokens,
        )
        depth = functional.interpolate(
            depth,
            size=(int(sensor_hw[:, 0].max()), int(sensor_hw[:, 1].max())),
            mode="bilinear",
            align_corners=False,
        )
        return self.min_depth + functional.softplus(depth)


def build_backbone(
    backbone_config,
    ssl_checkpoint,
    frozen=True,
    pretrained_components=("backbone", "neck"),
    initialization_seed=None,
):
    pretrained_components = set(pretrained_components or ())
    invalid_components = pretrained_components - {"backbone", "neck"}
    if invalid_components:
        raise ValueError(
            f"unsupported pretrained components: {sorted(invalid_components)}"
        )
    model = backbone_config["model"]
    with _seeded_cpu_initialization(initialization_seed):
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
    if ssl_checkpoint is None:
        if pretrained_components:
            raise ValueError(
                "pretrained_components must be empty when ssl_checkpoint is null"
            )
        state = None
    else:
        safe = [
            np.core.multiarray.scalar,
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
        ]
        if hasattr(np, "dtypes"):
            safe.extend(
                getattr(np.dtypes, name)
                for name in dir(np.dtypes)
                if name.endswith("DType")
            )
        with torch.serialization.safe_globals(safe):
            checkpoint = torch.load(
                ssl_checkpoint, map_location="cpu", weights_only=True
            )
        state = checkpoint.get("model")
        if not isinstance(state, dict):
            raise RuntimeError("SSL checkpoint must contain model weights")
    if "backbone" in pretrained_components:
        backbone_weights = {
            name.removeprefix("backbone."): value
            for name, value in state.items()
            if name.startswith("backbone.")
        }
        missing, unexpected = backbone.load_state_dict(backbone_weights, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "SSL backbone checkpoint mismatch; "
                f"missing={missing}, unexpected={unexpected}"
            )
    if "neck" in pretrained_components:
        neck_weights = {
            name.removeprefix("neck."): value
            for name, value in state.items()
            if name.startswith("neck.")
        }
        legacy_neck = any(name.startswith("stem.0.a.") for name in neck_weights)
        if legacy_neck:
            # The historical neck used the same stem tensors under ``a`` and
            # contained a motion branch that was later removed.  RMSNorm is a
            # new identity-initialized output stage, so it has no legacy tensor.
            neck_weights = {
                name.replace(".a.", ".residual."): value
                for name, value in neck_weights.items()
                if not name.startswith("motion.")
            }
        missing, unexpected = neck.load_state_dict(neck_weights, strict=False)
        allowed_missing = (
            {f"output_norm.{index}.scale" for index in range(len(neck.output_norm))}
            if legacy_neck else set()
        )
        if set(missing) != allowed_missing or unexpected:
            raise RuntimeError(
                "SSL neck checkpoint mismatch; "
                f"missing={missing}, unexpected={unexpected}"
            )
        if legacy_neck:
            print(
                "migrated legacy SSL neck: stem.a -> stem.residual; "
                "discarded removed motion branch; initialized output RMSNorm to identity"
            )
    if frozen:
        backbone.requires_grad_(False)
        backbone.eval()
        neck.requires_grad_(False)
        neck.eval()
    return backbone, neck

def load_kitti_dpt_head(head, path):
    """Strict-load a supported DINOv2 ViT-S/14 or ViT-L/14 KITTI DPT head."""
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

    project_key = "reassemble_blocks.projects.0.conv.weight"
    if project_key not in weights:
        raise RuntimeError(f"DPT checkpoint is missing required tensor: {project_key}")
    checkpoint_feature_dim = int(weights[project_key].shape[1])
    checkpoint_channels = tuple(
        int(weights[f"reassemble_blocks.projects.{index}.conv.weight"].shape[0])
        for index in range(4)
    )
    expected_feature_dim = int(head.feature_dim)
    expected_channels = tuple(map(int, head.reassemble_channels))
    if checkpoint_feature_dim != expected_feature_dim or checkpoint_channels != expected_channels:
        raise RuntimeError(
            "DPT checkpoint/model variant mismatch: "
            f"checkpoint feature_dim={checkpoint_feature_dim}, "
            f"reassemble_channels={checkpoint_channels}; "
            f"model variant={head.variant!r}, feature_dim={expected_feature_dim}, "
            f"reassemble_channels={expected_channels}"
        )

    head.load_state_dict(weights, strict=True)
    return {
        "loaded": True,
        "variant": head.variant,
        "feature_dim": expected_feature_dim,
        "reassemble_channels": list(expected_channels),
        "tensors": len(weights),
        "source": str(checkpoint_path),
    }
