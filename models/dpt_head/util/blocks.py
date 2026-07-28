from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_scratch(in_shape, out_shape, groups: int = 1, expand: bool = False) -> nn.Module:
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape * 2 if expand else out_shape
    out_shape3 = out_shape * 4 if expand else out_shape
    out_shape4 = out_shape * 8 if expand else out_shape

    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module, bn: bool = False):
        super().__init__()
        self.activation = activation
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=not bn)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=not bn)
        self.bn1 = nn.BatchNorm2d(features) if bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(features) if bn else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.bn1(self.conv1(out))
        out = self.activation(out)
        out = self.bn2(self.conv2(out))
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(
        self,
        features: int,
        activation: nn.Module,
        deconv: bool = False,
        bn: bool = False,
        expand: bool = False,
        align_corners: bool = True,
        size=None,
    ):
        super().__init__()
        self.align_corners = align_corners
        self.size = size
        self.res_conf_unit1 = ResidualConvUnit(features, activation, bn)
        self.res_conf_unit2 = ResidualConvUnit(features, activation, bn)
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0)

    def forward(self, *xs: torch.Tensor, size=None) -> torch.Tensor:
        output = xs[0]
        if len(xs) == 2:
            output = output + self.res_conf_unit1(xs[1])
        output = self.res_conf_unit2(output)
        target_size = size if size is not None else self.size
        if target_size is not None:
            output = F.interpolate(output, size=target_size, mode="bilinear", align_corners=self.align_corners)
        else:
            output = F.interpolate(output, scale_factor=2, mode="bilinear", align_corners=self.align_corners)
        return self.out_conv(output)
