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

class SpatialMapRMSNorm(nn.Module):
    """Parameter-free RMSNorm over C×H×W for NCHW spatial features."""

    def __init__(self, eps: float | None = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D NCHW tensor, got shape={tuple(x.shape)}"
            )

        return nn.functional.rms_norm(x, normalized_shape=list(x.shape[1:]), weight=None, eps=self.eps) * self.scale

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
        self.output_norm = nn.ModuleList([SpatialMapRMSNorm() for _ in scales])
    
    def forward(
        self, event_features, hw, coordinates, event_ptr, patch_mask=None, output_hw=None
    ):
        raw_features, densities, pyramid_masks = [], [], []
        if output_hw is None:
            # CPU/reference compatibility path. TESPEC pretraining passes the
            # collate-time Python sensor size to avoid CUDA scalar reads.
            output_hw = (int(hw[:, 0].max()), int(hw[:, 1].max()))
        output_height, output_width = map(int, output_hw)
        for level, (scale, projection) in enumerate(zip(self.scales, self.proj)):
            height = max(1, (output_height + scale - 1) // scale)
            width = max(1, (output_width + scale - 1) // scale)
            accumulated, density, _ = forward_splat_bilinear(
                projection(event_features[level]), coordinates / scale,
                event_ptr, (height, width),
            )
            normalized = accumulated / (density + 1e-6)
            confidence = density / (density + 0.25)
            empty_features = self.empty[level][None, :, None, None] + self.scale[level][None, :, None, None]
            features = confidence * normalized + (1 - confidence) * empty_features
            pyramid_masks.append(torch.zeros(len(hw), height, width, dtype=torch.bool, device=features.device))
            raw = self.density[level](torch.cat((features, density.log1p()), 1))
            if patch_mask is not None:
                if patch_mask.ndim != 3 or patch_mask.dtype != torch.bool:
                    raise ValueError("patch_mask must be a [B,Hg,Wg] bool tensor")
                level_mask = nn.functional.interpolate(
                    patch_mask[:, None].float(),
                    size=(height, width),
                    mode="nearest",
                )[:, 0].bool()
                mask_value = self.mask_embedding[level][None, :, None, None].to(raw.dtype)
                raw = torch.where(level_mask[:, None], mask_value, raw)
                pyramid_masks[-1] = level_mask
            raw_features.append(raw)
            densities.append(density)
        pyramid = [None] * len(self.scales)
        top = None
        for level in range(len(self.scales) - 1, -1, -1):
            features = self.stem[level](raw_features[level])

            if top is not None:
                top_up = nn.functional.interpolate(
                    top,
                    size=features.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                features = self.fuse[level](features + top_up)

            features = self.output_norm[level](features)

            pyramid[level] = features
            top = features
        return pyramid, densities, pyramid_masks