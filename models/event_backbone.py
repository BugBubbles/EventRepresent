from dataclasses import dataclass
import torch
from torch import nn
from .event_embedding import EventEmbedding
from .deformable_graph_attention import DGA
from .latent_global_attention import GlobalLatentBlock
from ops.reference import build_kd_forest


class DropPath(nn.Module):
    def __init__(self, probability=0.0):
        super().__init__()
        self.probability = float(probability)

    def forward(self, value):
        if not self.training or self.probability == 0:
            return value
        keep = 1.0 - self.probability
        shape = (value.shape[0],) + (1,) * (value.ndim - 1)
        mask = value.new_empty(shape).bernoulli_(keep)
        return value * mask / keep


@dataclass
class BackboneOutput:
    event_features: list
    latent_features: list
    visible_coords_pixel: torch.Tensor
    visible_coords_norm: torch.Tensor
    event_ptr: torch.Tensor
    regularizers: dict
    recurrent_state: torch.Tensor


class LocalLayer(nn.Module):
    def __init__(self, dim, heads, cfg, drop, drop_path=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = DGA(dim, heads, **cfg)
        self.n2 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, event_features, normalized_coordinates, event_ptr, kd_forest=None):
        attention_update, layer_regularizers, empty_sample_ratio = self.attn(self.n1(event_features), normalized_coordinates, event_ptr, kd_forest)
        updated_features = event_features + self.drop_path(attention_update)
        return (
            updated_features + self.drop_path(self.ff(self.n2(updated_features))),
            layer_regularizers,
            empty_sample_ratio,
        )


class EventBackbone(nn.Module):
    def __init__(
        self,
        dim=128,
        heads=8,
        layers_per_stage=3,
        sampling=None,
        latent_tokens=64,
        dropout=0.1,
        stochastic_depth_max=0.0,
    ):
        super().__init__()
        self.embed = EventEmbedding(dim)
        sampling = sampling or {}
        sampling_parameters = {
            parameter_name: sampling.get(parameter_name, default_value)
            for parameter_name, default_value in dict(
                d=8,
                l=8,
                groups=1,
                query_chunk_size=1024,
                metric_scale_min=0.5,
                metric_scale_max=2.0,
                base_radius=[0.02, 0.04, 0.08, 0.12],
                delta_radius=[0.03, 0.06, 0.12, 0.2],
                support_radius=[0.06, 0.12, 0.24, 0.4],
                sigma=[0.045, 0.09, 0.18, 0.3],
            ).items()
        }
        self.layers = nn.ModuleList()
        self.global_blocks = nn.ModuleList(
            [GlobalLatentBlock(dim, heads, dropout) for _ in range(4)]
        )
        for stage in range(4):
            cfg = dict(
                d=sampling_parameters["d"],
                l=sampling_parameters["l"],
                groups=sampling_parameters["groups"],
                query_chunk_size=sampling_parameters["query_chunk_size"],
                metric_scale_min=sampling_parameters["metric_scale_min"],
                metric_scale_max=sampling_parameters["metric_scale_max"],
                base=sampling_parameters["base_radius"][stage],
                delta=sampling_parameters["delta_radius"][stage],
                support=sampling_parameters["support_radius"][stage],
                sigma=sampling_parameters["sigma"][stage],
            )
            for layer_in_stage in range(layers_per_stage):
                layer_index = stage * layers_per_stage + layer_in_stage
                total_layers = 4 * layers_per_stage
                drop_path = stochastic_depth_max * layer_index / max(1, total_layers - 1)
                self.layers.append(
                    LocalLayer(dim, heads, cfg, dropout, drop_path)
                )
        self.latents = nn.Parameter(torch.randn(latent_tokens, dim) * 0.02)
        self.dim = dim
        self.layers_per_stage = layers_per_stage

    @staticmethod
    def normalize(events, event_ptr, window_start_times, window_end_times, sensor_shapes):
        """Normalize packed coordinates without reading CUDA pointers on the host."""
        batch_size = window_start_times.shape[0]
        counts = event_ptr[1:] - event_ptr[:-1]
        sample_index = torch.repeat_interleave(
            torch.arange(batch_size, device=events.device),
            counts,
            output_size=events.shape[0],
        )
        normalized_coordinates = events[:, :3].clone()
        shape = sensor_shapes[sample_index].to(normalized_coordinates.dtype)
        starts = window_start_times[sample_index].to(normalized_coordinates.dtype)
        ends = window_end_times[sample_index].to(normalized_coordinates.dtype)
        normalized_coordinates[:, 0] = (
            2 * normalized_coordinates[:, 0] / (shape[:, 1] - 1).clamp_min(1) - 1
        )
        normalized_coordinates[:, 1] = (
            2 * normalized_coordinates[:, 1] / (shape[:, 0] - 1).clamp_min(1) - 1
        )
        normalized_coordinates[:, 2] = (
            2 * (normalized_coordinates[:, 2] - starts) / (ends - starts).clamp_min(1) - 1
        )
        return normalized_coordinates

    def forward(self, events, event_ptr, window_start_times, window_end_times, sensor_shapes, profiler=None, recurrent_state=None, recurrent_reset=None):
        coords = self.normalize(events, event_ptr, window_start_times, window_end_times, sensor_shapes).float()
        with (profiler.scope("backbone/kd_build", events.device) if profiler else __import__('contextlib').nullcontext()): tree = build_kd_forest(coords, event_ptr)
        x = self.embed(coords, events[:, 3:4])
        base_latents = self.latents.to(x.dtype)[None].expand(
            len(window_start_times), -1, -1
        )
        if recurrent_state is None:
            z = base_latents
        else:
            if recurrent_state.shape != base_latents.shape:
                raise ValueError(
                    f"recurrent_state shape {tuple(recurrent_state.shape)} does not match "
                    f"expected {tuple(base_latents.shape)}"
                )
            carried_latents = recurrent_state.to(device=x.device, dtype=x.dtype)
            if recurrent_reset is not None:
                reset = recurrent_reset.to(device=x.device, dtype=torch.bool).view(-1, 1, 1)
                z = torch.where(reset, base_latents, carried_latents)
            else:
                # DDP executes one forward/backward per causal stage. On carried
                # stages the learned initializer is numerically inactive, but it must
                # remain in the autograd graph so DDP does not classify it as unused.
                z = carried_latents + base_latents * 0.0
        fs = []
        zs = []
        regs = {
            "offset_mag": x.new_zeros(()),
            "kernel_repulsion": x.new_zeros(()),
            "empty_sample_ratio": x.new_zeros(()),
        }
        for stage in range(4):
            for layer in self.layers[
                stage * self.layers_per_stage : (stage + 1) * self.layers_per_stage
            ]:
                with (profiler.scope("backbone/local_dga", events.device) if profiler else __import__('contextlib').nullcontext()): x, r, empty = layer(x, coords, event_ptr, tree)
                regs["offset_mag"] = regs["offset_mag"] + r["offset_mag"]
                regs["kernel_repulsion"] = (
                    regs["kernel_repulsion"] + r["kernel_repulsion"]
                )
                regs["empty_sample_ratio"] = regs["empty_sample_ratio"] + empty
            with (profiler.scope("backbone/global_latent", events.device) if profiler else __import__('contextlib').nullcontext()): x, z = self.global_blocks[stage](x, z, event_ptr)
            fs.append(x)
            zs.append(z)
        regs = {k: v / (4 * self.layers_per_stage) for k, v in regs.items()}
        return BackboneOutput(
            event_features=fs,
            latent_features=zs,
            visible_coords_pixel=events[:, :3],
            visible_coords_norm=coords,
            event_ptr=event_ptr,
            regularizers=regs,
            recurrent_state=zs[-1],
        )
