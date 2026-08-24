"""DINOv2 KITTI DPT decoders with native-pyramid event adaptation.

The original project used the ViT-L/14 decoder only. The decoder topology is
shared by the official ViT-S/14 and ViT-L/14 KITTI heads; their DINO feature
width and reassembly channels differ. Keeping those dimensions explicit lets
both checkpoints strict-load without changing the native P2/P4/P8/P16 path.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as functional


@dataclass(frozen=True)
class KittiDPTSpec:
    variant: str
    feature_dim: int
    reassemble_channels: tuple[int, int, int, int]


_KITTI_DPT_SPECS = {
    "vitl14": KittiDPTSpec(
        variant="vitl14",
        feature_dim=1024,
        reassemble_channels=(128, 256, 512, 1024),
    ),
    "vits14": KittiDPTSpec(
        variant="vits14",
        feature_dim=384,
        reassemble_channels=(48, 96, 192, 384),
    ),
}
_KITTI_DPT_ALIASES = {
    "vitl14": "vitl14",
    "vit-l14": "vitl14",
    "vit-l/14": "vitl14",
    "dinov2-vitl14": "vitl14",
    "vits14": "vits14",
    "vit-s14": "vits14",
    "vit-s/14": "vits14",
    "dinov2-vits14": "vits14",
}


def resolve_kitti_dpt_spec(variant="vitl14"):
    """Return the strict decoder dimensions for a supported DINOv2 variant."""
    normalized = str(variant).strip().lower().replace("_", "-")
    normalized = _KITTI_DPT_ALIASES.get(normalized, normalized)
    if normalized not in _KITTI_DPT_SPECS:
        supported = ", ".join(sorted(_KITTI_DPT_SPECS))
        raise ValueError(
            f"unsupported KITTI DPT variant {variant!r}; supported variants: {supported}"
        )
    return _KITTI_DPT_SPECS[normalized]


class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)

    def forward(self, value):
        return self.conv(value)


class ResidualConvUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = Conv(channels, channels, 3, padding=1)
        self.conv2 = Conv(channels, channels, 3, padding=1)

    def forward(self, value):
        residual = functional.relu(value, inplace=False)
        residual = self.conv1(residual)
        residual = functional.relu(residual, inplace=False)
        return value + self.conv2(residual)


class FusionBlock(nn.Module):
    def __init__(self, channels=256, with_residual=True):
        super().__init__()
        self.res_conv_unit1 = ResidualConvUnit(channels) if with_residual else None
        self.res_conv_unit2 = ResidualConvUnit(channels)
        self.project = Conv(channels, channels, 1, bias=True)

    def forward(self, value, residual=None, size=None):
        if residual is not None:
            if self.res_conv_unit1 is None:
                raise RuntimeError("deepest fusion block cannot receive a residual")
            value = value + self.res_conv_unit1(residual)
        value = self.res_conv_unit2(value)
        value = functional.interpolate(
            value,
            size=size,
            scale_factor=None if size else 2,
            mode="bilinear",
            align_corners=True,
        )
        return self.project(value)


class Reassemble(nn.Module):
    def __init__(self, feature_dim=1024, channels=(128, 256, 512, 1024)):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.channels = tuple(map(int, channels))
        if len(self.channels) != 4:
            raise ValueError("DPT reassembly requires exactly four channel widths")
        self.projects = nn.ModuleList(
            [Conv(self.feature_dim, channel, 1, bias=True) for channel in self.channels]
        )
        # Kept with the exact pretrained parameter layout. They are used only
        # for the original equal-grid ViT interface, not for a native pyramid.
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(self.channels[0], self.channels[0], 4, 4),
            nn.ConvTranspose2d(self.channels[1], self.channels[1], 2, 2),
            nn.Identity(),
            nn.Conv2d(self.channels[3], self.channels[3], 3, 2, 1),
        ])
        self.readout_projects = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * self.feature_dim, self.feature_dim), nn.GELU())
            for _ in self.channels
        ])

    def forward(
        self,
        tokens,
        patch_h=None,
        patch_w=None,
        *,
        spatial_shapes=None,
        readout_tokens=None,
    ):
        if len(tokens) != 4:
            raise ValueError(f"expected four DPT token levels, got {len(tokens)}")
        if spatial_shapes is not None and len(spatial_shapes) != len(tokens):
            raise ValueError("spatial_shapes must contain one (H,W) pair per token level")
        if readout_tokens is not None and len(readout_tokens) != len(tokens):
            raise ValueError("readout_tokens must contain one token per feature level")
        outputs = []
        for level, (token, project, resize, readout) in enumerate(
            zip(tokens, self.projects, self.resize_layers, self.readout_projects)
        ):
            if token.ndim != 3 or token.shape[-1] != self.feature_dim:
                raise ValueError(
                    f"level {level} expected [B,N,{self.feature_dim}] tokens, "
                    f"got {tuple(token.shape)}"
                )
            if spatial_shapes is None:
                if patch_h is None or patch_w is None:
                    raise ValueError("patch_h/patch_w are required for the legacy equal-grid DPT interface")
                height, width = int(patch_h), int(patch_w)
            else:
                height, width = map(int, spatial_shapes[level])
            if token.shape[1] != height * width:
                raise ValueError(
                    f"level {level} token count {token.shape[1]} does not match {height}x{width}"
                )
            cls = token.mean(1) if readout_tokens is None else readout_tokens[level]
            if cls.ndim != 2 or cls.shape[-1] != self.feature_dim:
                raise ValueError(
                    f"level {level} expected [B,{self.feature_dim}] readout token, "
                    f"got {tuple(cls.shape)}"
                )
            cls = cls[:, None].expand_as(token)
            feature = (
                readout(torch.cat((token, cls), dim=-1))
                .transpose(1, 2)
                .reshape(token.shape[0], self.feature_dim, height, width)
            )
            feature = project(feature)
            # Native event pyramid already has P2/P4/P8/P16 resolution. Applying
            # DPT's ViT reassembly strides here would destroy that information.
            if spatial_shapes is None:
                feature = resize(feature)
            outputs.append(feature)
        return outputs


class KittiDPTHead(nn.Module):
    """Official KITTI DPT parameter layout with an optional native-pyramid path.

    ``variant`` defaults to ``vitl14`` so historical callers/checkpoints retain
    exactly the previous architecture. ``vits14`` selects the 384-wide DINO
    interface and 48/96/192/384 reassembly channels used by the ViT-S/14 KITTI
    DPT checkpoint; the 256-channel fusion and regression tail are unchanged.
    """

    def __init__(self, variant="vitl14"):
        super().__init__()
        spec = resolve_kitti_dpt_spec(variant)
        self.variant = spec.variant
        self.feature_dim = spec.feature_dim
        self.reassemble_channels = spec.reassemble_channels
        self.reassemble_blocks = Reassemble(
            feature_dim=self.feature_dim,
            channels=self.reassemble_channels,
        )
        self.convs = nn.ModuleList(
            [Conv(channels, 256, 3, padding=1) for channels in self.reassemble_channels]
        )
        self.fusion_blocks = nn.ModuleList([
            FusionBlock(with_residual=False),
            FusionBlock(),
            FusionBlock(),
            FusionBlock(),
        ])
        self.project = Conv(256, 256, 3, padding=1, bias=True)
        self.conv_depth = nn.Module()
        self.conv_depth.head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(128, 32, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(
        self,
        tokens,
        patch_h=None,
        patch_w=None,
        *,
        spatial_shapes=None,
        readout_tokens=None,
    ):
        reassembled = self.reassemble_blocks(
            tokens,
            patch_h,
            patch_w,
            spatial_shapes=spatial_shapes,
            readout_tokens=readout_tokens,
        )
        features = [conv(value) for conv, value in zip(self.convs, reassembled)]
        # Both the legacy path and the native P2/P4/P8/P16 path are ordered from
        # fine to coarse. Explicit sizes make odd sensor dimensions safe.
        path = self.fusion_blocks[0](features[3], size=features[2].shape[-2:])
        path = self.fusion_blocks[1](path, features[2], size=features[1].shape[-2:])
        path = self.fusion_blocks[2](path, features[1], size=features[0].shape[-2:])
        path = self.fusion_blocks[3](path, features[0])
        return self.conv_depth.head(self.project(path))
