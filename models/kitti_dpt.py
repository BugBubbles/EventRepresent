"""DINOv2 ViT-L KITTI DPT decoder with native-pyramid event adaptation."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as functional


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
    def __init__(self):
        super().__init__()
        channels = (128, 256, 512, 1024)
        self.projects = nn.ModuleList([Conv(1024, channel, 1, bias=True) for channel in channels])
        # Kept with the exact pretrained parameter layout. They are used only
        # for the original equal-grid ViT interface, not for a native pyramid.
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(128, 128, 4, 4),
            nn.ConvTranspose2d(256, 256, 2, 2),
            nn.Identity(),
            nn.Conv2d(1024, 1024, 3, 2, 1),
        ])
        self.readout_projects = nn.ModuleList([
            nn.Sequential(nn.Linear(2048, 1024), nn.GELU()) for _ in channels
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
        if spatial_shapes is not None and len(spatial_shapes) != len(tokens):
            raise ValueError("spatial_shapes must contain one (H,W) pair per token level")
        if readout_tokens is not None and len(readout_tokens) != len(tokens):
            raise ValueError("readout_tokens must contain one token per feature level")
        outputs = []
        for level, (token, project, resize, readout) in enumerate(
            zip(tokens, self.projects, self.resize_layers, self.readout_projects)
        ):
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
            cls = (
                token.mean(1) if readout_tokens is None else readout_tokens[level]
            )
            cls = cls[:, None].expand_as(token)
            feature = (
                readout(torch.cat((token, cls), dim=-1))
                .transpose(1, 2)
                .reshape(token.shape[0], 1024, height, width)
            )
            feature = project(feature)
            # Native event pyramid already has P2/P4/P8/P16 resolution. Applying
            # DPT's ViT reassembly strides here would destroy that information.
            if spatial_shapes is None:
                feature = resize(feature)
            outputs.append(feature)
        return outputs


class KittiDPTHead(nn.Module):
    """Exact pretrained parameter layout with an optional native-pyramid path."""

    def __init__(self):
        super().__init__()
        self.reassemble_blocks = Reassemble()
        self.convs = nn.ModuleList(
            [Conv(channels, 256, 3, padding=1) for channels in (128, 256, 512, 1024)]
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
