import torch
from torch import nn
from .event_backbone import EventBackbone
from .motion_neck import MotionPyramidNeck
from ops.profiling import PerformanceProfile


class EventSSLModel(nn.Module):
    """Pretraining wrapper; encoder receives only the visible prefix supplied by trainer."""

    def __init__(self, backbone=None, embed_dim=128, num_heads=8, layers_per_stage=3, sampling=None, latent_tokens=64, dropout=0.1):
        super().__init__()
        self.backbone = backbone or EventBackbone(dim=embed_dim, heads=num_heads, layers_per_stage=layers_per_stage, sampling=sampling, latent_tokens=latent_tokens, dropout=dropout)
        self.neck = MotionPyramidNeck(dim=embed_dim)
        self.time_head = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim * 2), nn.GELU(), nn.Linear(embed_dim * 2, 14)
        )
        self.voxel_query = nn.Sequential(nn.Linear(3, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        self.voxel_cross_attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.pseudo_gray_head = nn.Conv2d(embed_dim, 1, 1)

    def forward(self, events, ptr, t0, t1, hw, training_step=0, profile=False, run_neck=True, motion_freeze_steps=133333):
        profiler = PerformanceProfile(profile)
        with profiler.scope("backbone/total", events.device): out = self.backbone(events, ptr, t0, t1, hw, profiler)
        if run_neck:
            with profiler.scope("neck/total", events.device): pyramid, xy, velocity, density = self.neck(out, t0, t1, hw, training_step, motion_freeze_steps)
        else: pyramid, xy, velocity, density = [], events.new_empty((len(events),2)), events.new_empty((len(events),2)), []
        voxel_predictions=[]
        for batch_index, sensor_shape in enumerate(hw):
            sensor_height,sensor_width=map(int,sensor_shape); voxel_rows=(sensor_height+15)//16; voxel_columns=(sensor_width+15)//16
            time_coordinate=torch.linspace(-1,1,8,device=events.device); row_coordinate=torch.linspace(-1,1,voxel_rows,device=events.device); column_coordinate=torch.linspace(-1,1,voxel_columns,device=events.device)
            query_coordinates=torch.stack(torch.meshgrid(time_coordinate,row_coordinate,column_coordinate,indexing="ij"),-1).reshape(1,-1,3); queries=self.voxel_query(query_coordinates); decoded,_=self.voxel_cross_attention(queries,out.latent_features[-1][batch_index:batch_index+1],out.latent_features[-1][batch_index:batch_index+1],need_weights=False); voxel_predictions.append(self.time_head(decoded)[0])
        return {
            "backbone": out,
            "pyramid": pyramid,
            "warped_xy": xy,
            "velocity": velocity,
            "density": density,
            "voxel_predictions": torch.stack(voxel_predictions) + out.temporal_features[-1].sum() * 0.0,
            "pseudo_gray": self.pseudo_gray_head(pyramid[0]) if pyramid else None,
            "performance_ms": profiler.milliseconds,
        }
