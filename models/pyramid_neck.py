import torch
from torch import nn

from ops.reference import forward_splat_bilinear


class BasicStem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.GroupNorm(32, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.GroupNorm(32, channels),
        )
        self.activation = nn.GELU()

    def forward(self, features):
        return self.activation(features + self.residual(features))


class SpatialPyramidNeck(nn.Module):
    """Splat event features at their observed coordinates into an FPN pyramid."""

    def __init__(self, dim=128, scales=(2, 4, 8, 16)):
        super().__init__()
        self.scales = scales
        self.proj = nn.ModuleList([nn.Linear(dim, dim) for _ in scales])
        self.empty = nn.Parameter(torch.zeros(len(scales), dim))
        self.scale = nn.Parameter(torch.randn(len(scales), dim) * 0.02)
        self.mask_embedding = nn.Parameter(torch.zeros(len(scales), dim))
        self.density = nn.ModuleList([nn.Conv2d(dim + 1, dim, 1) for _ in scales])
        self.stem = nn.ModuleList([BasicStem(dim) for _ in scales])
        self.fuse = nn.ModuleList([nn.Conv2d(dim, dim, 3, 1, 1) for _ in scales[:-1]])

    def forward(self, out, hw, patch_mask=None):
        coordinates = out.visible_coords_pixel[:, :2]
        raw_features, densities, pyramid_masks = [], [], []
        for level, (scale, projection) in enumerate(zip(self.scales, self.proj)):
            height = max(1, int(torch.ceil(hw[:, 0].float().max() / scale)))
            width = max(1, int(torch.ceil(hw[:, 1].float().max() / scale)))
            accumulated, density, _ = forward_splat_bilinear(
                projection(out.event_features[level]), coordinates / scale,
                out.event_ptr, (height, width),
            )
            normalized = accumulated / (density + 1e-6)
            confidence = density / (density + 0.25)
            empty_features = self.empty[level][None, :, None, None] + self.scale[level][None, :, None, None]
            features = confidence * normalized + (1 - confidence) * empty_features
            if patch_mask is not None:
                level_mask = nn.functional.interpolate(patch_mask[:, None].float(), size=(height, width), mode="nearest")
                level_mask = nn.functional.max_pool2d(level_mask, kernel_size=3, stride=1, padding=1).bool()
                features = torch.where(level_mask, self.mask_embedding[level][None, :, None, None], features)
                density = density.masked_fill(level_mask, 0)
                pyramid_masks.append(level_mask[:, 0])
            else:
                pyramid_masks.append(torch.zeros(len(hw), height, width, dtype=torch.bool, device=features.device))
            raw_features.append(self.density[level](torch.cat((features, density.log1p()), 1)))
            densities.append(density)

        pyramid = [None] * len(self.scales)
        top = None
        for level in range(len(self.scales) - 1, -1, -1):
            features = self.stem[level](raw_features[level])
            if top is not None:
                features = self.fuse[level](features + nn.functional.interpolate(top, size=features.shape[-2:], mode="bilinear", align_corners=False))
            pyramid[level] = features
            top = features
        return pyramid, densities, pyramid_masks
