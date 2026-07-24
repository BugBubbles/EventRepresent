import torch
from torch import nn
from ops.reference import forward_splat_bilinear


class BasicStem(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.GroupNorm(32, c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1),
            nn.GroupNorm(32, c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.a(x))


class MotionPyramidNeck(nn.Module):
    def __init__(self, dim=128, scales=(2, 4, 8, 16), radius=32.0):
        super().__init__()
        self.scales = scales
        self.radius = radius
        self.motion = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        nn.init.zeros_(self.motion[-2].weight)
        nn.init.zeros_(self.motion[-2].bias)
        self.proj = nn.ModuleList([nn.Linear(dim, dim) for _ in scales])
        self.empty = nn.Parameter(torch.zeros(4, dim))
        self.scale = nn.Parameter(torch.randn(4, dim) * 0.02)
        self.density = nn.ModuleList([nn.Conv2d(dim + 1, dim, 1) for _ in scales])
        self.stem = nn.ModuleList([BasicStem(dim) for _ in scales])
        self.fuse = nn.ModuleList([nn.Conv2d(dim, dim, 3, 1, 1) for _ in scales[:-1]])

    def forward(self, out, t0, t1, hw, training_step=0, freeze_steps=133333):
        f = out.event_features[-1]
        # Keep the frozen head in the autograd graph so DDP can reduce its
        # zero gradients; the output remains exactly zero before unfreezing.
        predicted_velocity = self.motion(f) * self.radius
        vel = predicted_velocity if training_step >= freeze_steps else predicted_velocity * 0.0
        dt = []
        for b in range(len(t0)):
            s, e = int(out.event_ptr[b]), int(out.event_ptr[b + 1])
            dt.append(
                (
                    (t1[b] - out.visible_coords_pixel[s:e, 2])
                    / (t1[b] - t0[b]).clamp_min(1)
                ).clamp(0, 1.5)
            )
        xy = out.visible_coords_pixel[:, :2] + vel * torch.cat(dt)[:, None]
        raw = []
        density = []
        for level, (scale, proj) in enumerate(zip(self.scales, self.proj)):
            H = max(1, int(torch.ceil(hw[:, 0].float().max() / scale)))
            W = max(1, int(torch.ceil(hw[:, 1].float().max() / scale)))
            a, d, _ = forward_splat_bilinear(
                proj(out.event_features[level]), xy / scale, out.event_ptr, (H, W)
            )
            norm = a / (d + 1e-6)
            g = d / (d + 0.25)
            base = (
                self.empty[level][None, :, None, None]
                + self.scale[level][None, :, None, None]
            )
            p = g * norm + (1 - g) * base
            raw.append(self.density[level](torch.cat((p, d.log1p()), 1)))
            density.append(d)
        pyr = [None] * 4
        top = None
        for i in range(3, -1, -1):
            z = self.stem[i](raw[i])
            if top is not None:
                z = self.fuse[i](
                    z
                    + nn.functional.interpolate(
                        top, size=z.shape[-2:], mode="bilinear", align_corners=False
                    )
                )
            pyr[i] = z
            top = z
        return pyr, xy, vel, density
