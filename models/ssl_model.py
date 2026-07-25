import torch
from torch import nn
from .event_backbone import EventBackbone
from .motion_neck import MotionPyramidNeck
from .spatial_mae import SpatialMAEDecoder
from .temporal_ssl import TemporalSSLDecoder
from ops.profiling import PerformanceProfile



def normalized_bin_centers(count, device):
    return (torch.arange(count, device=device, dtype=torch.float32) + 0.5) * (
        2.0 / count
    ) - 1.0


class EventSSLModel(nn.Module):
    """Pretraining wrapper; encoder receives only the visible prefix supplied by trainer."""

    def __init__(
        self,
        backbone=None,
        embed_dim=128,
        num_heads=8,
        layers_per_stage=3,
        sampling=None,
        latent_tokens=64,
        dropout=0.1,
        voxel_size=16,
        future_bins=8,
        patch_size=16,
        spatial_decoder_layers=4,
        spatial_sampling_points=4,
        temporal_decoder_layers=2,
        stochastic_depth_max=0.0,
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
        self.neck = MotionPyramidNeck(dim=embed_dim)
        self.temporal_decoder = TemporalSSLDecoder(
            embed_dim,
            num_heads,
            layers=temporal_decoder_layers,
            dropout=dropout,
        )
        self.spatial_decoder = SpatialMAEDecoder(
            embed_dim,
            num_heads,
            patch_size=patch_size,
            layers=spatial_decoder_layers,
            points=spatial_sampling_points,
            dropout=dropout,
        )
        self.voxel_size = voxel_size
        self.future_bins = future_bins
        self.patch_size = patch_size

    def forward(
        self,
        events,
        ptr,
        t0,
        t1,
        hw,
        training_step=0,
        profile=False,
        run_neck=True,
        motion_freeze_steps=133333,
        patch_mask=None,
    ):
        profiler = PerformanceProfile(profile)
        with profiler.scope("backbone/total", events.device):
            out = self.backbone(events, ptr, t0, t1, hw, profiler)
        if run_neck:
            if patch_mask is None:
                raise ValueError("patch_mask is required when the spatial MAE neck runs")
            with profiler.scope("neck/total", events.device):
                pyramid, xy, velocity, density, pyramid_masks = self.neck(
                    out,
                    t0,
                    t1,
                    hw,
                    training_step,
                    motion_freeze_steps,
                    patch_mask,
                )
            with profiler.scope("spatial_mae/total", events.device):
                image_predictions, image_mask = self.spatial_decoder(
                    pyramid, pyramid_masks, patch_mask
                )
        else:
            pyramid, pyramid_masks = [], []
            xy = events.new_empty((len(events), 2))
            velocity = events.new_empty((len(events), 2))
            density = []
            image_predictions = None
            image_mask = None
        voxel_predictions = []
        memory = torch.cat(
            (out.latent_features[-1], out.temporal_features[-1]), dim=1
        )
        for batch_index, sensor_shape in enumerate(hw):
            sensor_height, sensor_width = map(int, sensor_shape)
            voxel_rows = (
                sensor_height + self.voxel_size - 1
            ) // self.voxel_size
            voxel_columns = (
                sensor_width + self.voxel_size - 1
            ) // self.voxel_size
            coordinates = torch.stack(
                torch.meshgrid(
                    normalized_bin_centers(self.future_bins, events.device),
                    normalized_bin_centers(voxel_rows, events.device),
                    normalized_bin_centers(voxel_columns, events.device),
                    indexing="ij",
                ),
                -1,
            ).reshape(1, -1, 3)
            voxel_predictions.append(
                self.temporal_decoder(
                    coordinates,
                    memory[batch_index : batch_index + 1],
                )[0]
            )
        return {
            "backbone": out,
            "pyramid": pyramid,
            "warped_xy": xy,
            "velocity": velocity,
            "density": density,
            "pyramid_masks": pyramid_masks,
            "voxel_predictions": torch.stack(voxel_predictions),
            "image_predictions": image_predictions,
            "image_mask": image_mask,
            "performance_ms": profiler.milliseconds,
        }
