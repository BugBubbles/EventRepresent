"""Teacher-student event representation distillation modules."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import nn

from .event_backbone import EventBackbone
from .pyramid_neck import SpatialPyramidNeck


@dataclass
class EncoderFeatures:
    backbone: object
    pyramid: list[torch.Tensor]
    density: list[torch.Tensor]
    scales: tuple[int, ...]


class EventRepresentationEncoder(nn.Module):
    """Reusable event backbone plus original-coordinate spatial pyramid."""

    def __init__(
        self,
        embed_dim=128,
        num_heads=8,
        layers_per_stage=3,
        sampling=None,
        latent_tokens=64,
        dropout=0.1,
        stochastic_depth_max=0.0,
    ):
        super().__init__()
        self.backbone = EventBackbone(
            dim=embed_dim,
            heads=num_heads,
            layers_per_stage=layers_per_stage,
            sampling=sampling,
            latent_tokens=latent_tokens,
            dropout=dropout,
            stochastic_depth_max=stochastic_depth_max,
        )
        self.neck = SpatialPyramidNeck(dim=embed_dim)
        # Distillation never injects an MAE patch mask, so this legacy embedding
        # has no gradient path and must not be registered with DDP/AdamW.
        self.neck.mask_embedding.requires_grad_(False)

    def forward(self, events, event_ptr, t0, t1, sensor_hw):
        backbone = self.backbone(events, event_ptr, t0, t1, sensor_hw)
        pyramid, density, _ = self.neck(
            backbone.event_features,
            sensor_hw,
            backbone.visible_coords_pixel[:, :2],
            backbone.event_ptr,
        )
        return EncoderFeatures(
            backbone=backbone,
            pyramid=pyramid,
            density=density,
            scales=tuple(self.neck.scales),
        )


class TemporalSpatialPredictor(nn.Module):
    """Version-B predictor: temporal-token FiLM modulates spatial pyramids."""

    def __init__(self, dim, scales=4, time_bins=16, mask_types=3):
        super().__init__()
        self.time_embedding = nn.Parameter(torch.randn(time_bins, dim) * 0.02)
        self.mask_type_embedding = nn.Embedding(mask_types, dim)
        self.context = nn.Sequential(
            nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU()
        )
        self.temporal = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.spatial_residual = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(dim, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 1))
             for _ in range(scales)]
        )
        self.occupancy_base = nn.Conv2d(dim, 1, 1)
        self.occupancy_time = nn.Linear(dim, 1)

    def forward(self, encoder_features: EncoderFeatures, mask_types):
        temporal = encoder_features.backbone.temporal_features[-1]
        latent = encoder_features.backbone.latent_features[-1]
        batch_size, time_bins, dim = temporal.shape
        if time_bins != self.time_embedding.shape[0]:
            raise ValueError("predictor time-bin count must match EventBackbone pooling")
        global_context = self.context(
            torch.cat((latent.mean(1), temporal.mean(1)), dim=-1)
        )
        query = self.time_embedding[None] + self.mask_type_embedding(mask_types)[:, None]
        prediction_input = torch.cat(
            (temporal, global_context[:, None].expand(-1, time_bins, -1), query),
            dim=-1,
        )
        temporal_prediction = self.temporal(prediction_input)
        spatial_prediction = []
        for features, residual in zip(
            encoder_features.pyramid, self.spatial_residual
        ):
            spatial_prediction.append(features + residual(features))
        base = self.occupancy_base(spatial_prediction[-1])
        occupancy = base[:, None] + self.occupancy_time(temporal_prediction)[:, :, :, None, None]
        return {
            "temporal": temporal_prediction,
            "spatial": spatial_prediction,
            "occupancy": occupancy[:, :, 0],
        }


class ProjectionHead(nn.Module):
    def __init__(self, dim, prototypes):
        super().__init__()
        self.projector = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.prototypes = nn.Linear(dim, prototypes, bias=False)

    def forward(self, features):
        # Bound cosine logits so teacher temperature/centering can preserve
        # prototype diversity instead of following an unbounded logit scale.
        projected = functional.normalize(self.projector(features), dim=-1, eps=1e-6)
        prototype_weight = functional.normalize(
            self.prototypes.weight, dim=-1, eps=1e-6
        )
        return projected, functional.linear(projected, prototype_weight)


class EventTeacherStudentModel(nn.Module):
    """Student encoder/predictor with an EMA, stop-gradient teacher."""

    def __init__(
        self,
        embed_dim=128,
        num_heads=8,
        layers_per_stage=3,
        sampling=None,
        latent_tokens=64,
        dropout=0.1,
        stochastic_depth_max=0.0,
        time_bins=16,
        prototypes=256,
    ):
        super().__init__()
        self.student_encoder = EventRepresentationEncoder(
            embed_dim, num_heads, layers_per_stage, sampling, latent_tokens,
            dropout, stochastic_depth_max,
        )
        self.teacher_encoder = copy.deepcopy(self.student_encoder)
        self.predictor = TemporalSpatialPredictor(embed_dim, 4, time_bins)
        self.student_head = ProjectionHead(embed_dim, prototypes)
        self.teacher_head = copy.deepcopy(self.student_head)
        self.register_buffer("teacher_center", torch.zeros(prototypes))
        self._freeze_teacher()

    def _freeze_teacher(self):
        self.teacher_encoder.requires_grad_(False)
        self.teacher_head.requires_grad_(False)
        self.teacher_encoder.eval()
        self.teacher_head.eval()

    @torch.no_grad()
    def copy_student_to_teacher(self):
        self.teacher_encoder.load_state_dict(self.student_encoder.state_dict())
        self.teacher_head.load_state_dict(self.student_head.state_dict())
        self._freeze_teacher()

    @torch.no_grad()
    def update_teacher(self, momentum):
        if not 0.0 <= momentum < 1.0:
            raise ValueError("EMA momentum must be in [0, 1)")
        for student, teacher in (
            (self.student_encoder, self.teacher_encoder),
            (self.student_head, self.teacher_head),
        ):
            for student_parameter, teacher_parameter in zip(
                student.parameters(), teacher.parameters()
            ):
                teacher_parameter.lerp_(student_parameter, 1.0 - momentum)
            for student_buffer, teacher_buffer in zip(student.buffers(), teacher.buffers()):
                teacher_buffer.copy_(student_buffer)
        self._freeze_teacher()

    @torch.no_grad()
    def update_teacher_center(self, teacher_logits, momentum=0.9):
        batch_center = teacher_logits.float().mean((0, 1))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(batch_center)
            batch_center /= torch.distributed.get_world_size()
        self.teacher_center.lerp_(batch_center, 1.0 - momentum)

    def student_state_dict(self):
        state = {}
        for prefix, module in (
            ("student_encoder", self.student_encoder),
            ("predictor", self.predictor),
            ("student_head", self.student_head),
        ):
            state.update({f"{prefix}.{key}": value for key, value in module.state_dict().items()})
        return state

    def teacher_state_dict(self):
        state = {}
        for prefix, module in (
            ("teacher_encoder", self.teacher_encoder),
            ("teacher_head", self.teacher_head),
        ):
            state.update({f"{prefix}.{key}": value for key, value in module.state_dict().items()})
        state["teacher_center"] = self.teacher_center.detach().clone()
        return state

    def load_student_state_dict(self, state_dict, strict=False):
        normalized = {
            key.removeprefix("module."): value for key, value in state_dict.items()
        }
        if any(key.startswith("student_encoder.") for key in normalized):
            self.load_state_dict(normalized, strict=strict)
            return
        encoder_state = {}
        for key, value in normalized.items():
            if key.startswith(("backbone.", "neck.")):
                encoder_state[key] = value
        if not encoder_state:
            raise ValueError("weights do not contain compatible backbone/neck tensors")
        result = self.student_encoder.load_state_dict(encoder_state, strict=False)
        loaded = len(encoder_state) - len(result.unexpected_keys)
        if loaded <= 0:
            raise ValueError("no compatible encoder weights were loaded")
        self.copy_student_to_teacher()

    def forward(
        self,
        student_events,
        student_ptr,
        full_events,
        full_ptr,
        t0,
        t1,
        sensor_hw,
        temporal_mask,
        mask_types,
    ):
        self.teacher_encoder.eval()
        self.teacher_head.eval()
        with torch.no_grad():
            teacher = self.teacher_encoder(full_events, full_ptr, t0, t1, sensor_hw)
            teacher_projected, teacher_logits = self.teacher_head(
                teacher.backbone.temporal_features[-1]
            )
        student = self.student_encoder(student_events, student_ptr, t0, t1, sensor_hw)
        prediction = self.predictor(student, mask_types)
        student_projected, student_logits = self.student_head(prediction["temporal"])
        return {
            "teacher": teacher,
            "student": student,
            "prediction": prediction,
            "teacher_temporal": teacher.backbone.temporal_features[-1],
            "student_temporal": student.backbone.temporal_features[-1],
            "teacher_projected": teacher_projected,
            "student_projected": student_projected,
            "teacher_logits": teacher_logits,
            "student_logits": student_logits,
            "student_prototype_weight": self.student_head.prototypes.weight,
            "temporal_mask": temporal_mask,
        }
