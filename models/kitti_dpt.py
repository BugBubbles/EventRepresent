"""DINOv2 ViT-L KITTI DPT decoder matching pretrained/dinov2_vitl14_kitti_dpt_head.pth."""

from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as functional


class Conv(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, bias=bias
        )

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
        self.projects = nn.ModuleList(
            [Conv(1024, channel, 1, bias=True) for channel in channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(128, 128, 4, 4),
                nn.ConvTranspose2d(256, 256, 2, 2),
                nn.Identity(),
                nn.Conv2d(1024, 1024, 3, 2, 1),
            ]
        )
        self.readout_projects = nn.ModuleList(
            [nn.Sequential(nn.Linear(2048, 1024), nn.GELU()) for _ in channels]
        )

    def forward(self, tokens, patch_h, patch_w):
        outputs = []
        for token, project, resize, readout in zip(
            tokens, self.projects, self.resize_layers, self.readout_projects
        ):
            cls = token.mean(1, keepdim=True).expand_as(token)
            feature = (
                readout(torch.cat((token, cls), dim=-1))
                .transpose(1, 2)
                .reshape(token.shape[0], 1024, patch_h, patch_w)
            )
            outputs.append(resize(project(feature)))
        return outputs


class KittiDPTHead(nn.Module):
    """Exact parameter layout of the supplied mmdepth DPT decode_head."""

    def __init__(self):
        super().__init__()
        self.reassemble_blocks = Reassemble()
        self.convs = nn.ModuleList(
            [Conv(channels, 256, 3, padding=1) for channels in (128, 256, 512, 1024)]
        )
        self.fusion_blocks = nn.ModuleList(
            [
                FusionBlock(with_residual=False),
                FusionBlock(),
                FusionBlock(),
                FusionBlock(),
            ]
        )
        self.project = Conv(256, 256, 3, padding=1, bias=True)
        self.conv_depth = nn.Module()
        self.conv_depth.head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(128, 32, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, tokens, patch_h, patch_w):
        features = [
            conv(value)
            for conv, value in zip(
                self.convs, self.reassemble_blocks(tokens, patch_h, patch_w)
            )
        ]
        path = self.fusion_blocks[0](features[3], size=features[2].shape[-2:])
        path = self.fusion_blocks[1](path, features[2], size=features[1].shape[-2:])
        path = self.fusion_blocks[2](path, features[1], size=features[0].shape[-2:])
        path = self.fusion_blocks[3](path, features[0])
        return self.conv_depth.head(self.project(path))
