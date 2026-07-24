import torch
from torch import nn
from .event_backbone import EventBackbone
from .motion_neck import MotionPyramidNeck


class EventSSLModel(nn.Module):
    """Pretraining wrapper; encoder receives only the visible prefix supplied by trainer."""

    def __init__(self, backbone=None):
        super().__init__()
        self.backbone = backbone or EventBackbone()
        self.neck = MotionPyramidNeck()
        self.time_head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 14)
        )

    def forward(self, events, ptr, t0, t1, hw, epoch=0):
        out = self.backbone(events, ptr, t0, t1, hw)
        pyramid, xy, velocity, density = self.neck(out, t0, t1, hw, epoch)
        return {
            "backbone": out,
            "pyramid": pyramid,
            "warped_xy": xy,
            "velocity": velocity,
            "density": density,
            "temporal": self.time_head(out.latent_features[-1]),
        }
