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
    temporal_features: list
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
                d=8, l=8,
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
                d=sampling_parameters["d"], l=sampling_parameters["l"], base=sampling_parameters["base_radius"][stage], delta=sampling_parameters["delta_radius"][stage], support=sampling_parameters["support_radius"][stage], sigma=sampling_parameters["sigma"][stage],
                dropout=dropout,
            )
            for layer_in_stage in range(layers_per_stage):
                layer_index = stage * layers_per_stage + layer_in_stage
                total_layers = 4 * layers_per_stage
                drop_path = stochastic_depth_max * layer_index / max(1, total_layers - 1)
                self.layers.append(
                    LocalLayer(dim, heads, cfg, dropout, drop_path)
                )
        self.latents = nn.Parameter(torch.randn(latent_tokens, dim) * 0.02)
        self.pool_proj = nn.Linear(dim * 2 + 1, dim)
        self.dim = dim
        self.layers_per_stage = layers_per_stage

    @staticmethod
    def normalize(events, event_ptr, window_start_times, window_end_times, sensor_shapes):
        normalized_samples = []
        for sample_index in range(len(window_start_times)):
            event_start, event_end = int(event_ptr[sample_index]), int(event_ptr[sample_index + 1]); normalized_coordinates = events[event_start:event_end, :3].clone(); sensor_height, sensor_width = sensor_shapes[sample_index]
            normalized_coordinates[:, 0] = 2 * normalized_coordinates[:, 0] / (sensor_width - 1) - 1; normalized_coordinates[:, 1] = 2 * normalized_coordinates[:, 1] / (sensor_height - 1) - 1; normalized_coordinates[:, 2] = 2 * (normalized_coordinates[:, 2] - window_start_times[sample_index]) / (window_end_times[sample_index] - window_start_times[sample_index]).clamp_min(1) - 1
            normalized_samples.append(normalized_coordinates)
        return torch.cat(normalized_samples)

    def _pool(self, x, coords, ptr, t0, t1):
        result = []
        for b in range(len(t0)):
            s, e = int(ptr[b]), int(ptr[b + 1])
            bins = ((coords[s:e, 2] + 1) * 0.5 * 16).long().clamp(0, 15)
            z = []
            for i in range(16):
                a = x[s:e][bins == i]
                z.append(torch.cat((a.mean(0) if len(a) else x.new_zeros(self.dim), a.max(0).values if len(a) else x.new_zeros(self.dim), x.new_tensor([float(len(a))]).log1p())))
            result.append(self.pool_proj(torch.stack(z)))
        return torch.stack(result)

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
            z = recurrent_state.to(device=x.device, dtype=x.dtype)
            if recurrent_reset is not None:
                reset = recurrent_reset.to(device=x.device, dtype=torch.bool).view(-1, 1, 1)
                z = torch.where(reset, base_latents, z)
        fs = []
        zs = []
        ts = []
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
            ts.append(self._pool(x, coords, event_ptr, window_start_times, window_end_times))
        regs = {k: v / (4 * self.layers_per_stage) for k, v in regs.items()}
        return BackboneOutput(fs, zs, events[:, :3], coords, event_ptr, ts, regs, zs[-1])
