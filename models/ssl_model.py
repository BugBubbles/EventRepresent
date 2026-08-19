"""Causal TESPEC-style pretraining wrapper for the raw-event backbone."""
from __future__ import annotations

import torch
from torch import nn

from .event_backbone import EventBackbone
from .pyramid_neck import SpatialPyramidNeck
from .tespec_decoder import TESPECImageDecoder
from ops.profiling import PerformanceProfile


class EventSSLModel(nn.Module):
    """Process exactly one event stage and reconstruct the current intensity state.

    Recurrence is carried by the backbone's global latent tokens.  The trainer
    feeds stages sequentially and detaches the returned state at TBPTT boundaries.
    """

    def __init__(
        self,
        backbone=None,
        embed_dim=128,
        num_heads=8,
        layers_per_stage=3,
        sampling=None,
        latent_tokens=64,
        dropout=0.1,
        stochastic_depth_max=0.0,
        decoder_hidden_channels=None,
    ):
        super().__init__()
        self.backbone = backbone or EventBackbone(
            dim=embed_dim,
            heads=num_heads,
            layers_per_stage=layers_per_stage,
            sampling=sampling,
            latent_tokens=latent_tokens,
            dropout=dropout,
            stochastic_depth_max=stochastic_depth_max,
        )
        self.neck = SpatialPyramidNeck(dim=embed_dim)
        self.spatial_decoder = TESPECImageDecoder(
            embed_dim, hidden_channels=decoder_hidden_channels
        )

    def forward_stage(
        self,
        events,
        ptr,
        t0,
        t1,
        hw,
        *,
        patch_mask,
        recurrent_state=None,
        recurrent_reset=None,
        profile=False,
        output_hw=None,
    ):
        if patch_mask is None:
            raise ValueError("patch_mask is required for TESPEC pretraining")
        profiler = PerformanceProfile(profile)
        with profiler.scope("backbone/total", events.device):
            encoded = self.backbone(
                events,
                ptr,
                t0,
                t1,
                hw,
                profiler,
                recurrent_state=recurrent_state,
                recurrent_reset=recurrent_reset,
            )
        with profiler.scope("neck/total", events.device):
            pyramid, density, pyramid_masks = self.neck(
                encoded.event_features,
                hw,
                encoded.visible_coords_pixel[:, :2],
                encoded.event_ptr,
                patch_mask=patch_mask,
                output_hw=output_hw,
            )
        if output_hw is None:
            output_size = (int(hw[:, 0].max()), int(hw[:, 1].max()))
        else:
            output_size = tuple(map(int, output_hw))
        with profiler.scope("tespec_decoder/total", events.device):
            prediction = self.spatial_decoder(pyramid, output_size)
        return {
            "backbone": encoded,
            "pyramid": pyramid,
            "density": density,
            "pyramid_masks": pyramid_masks,
            "image_prediction": prediction,
            "recurrent_state": encoded.recurrent_state,
            "performance_ms": profiler.milliseconds,
        }

    def forward(self, *args, **kwargs):
        return self.forward_stage(*args, **kwargs)
