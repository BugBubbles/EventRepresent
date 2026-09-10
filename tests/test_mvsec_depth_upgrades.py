from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch import nn
import yaml

from data.mvsec_depth import MVSECDepthDataset
from losses.depth import multiscale_depth_loss
from models.deformable_graph_attention import DGA
from models.event_depth import DPTSpatialAdapter, EventDepthModel, build_backbone
from ops.reference import build_kd_forest
from scripts.run_mvsec_loss_space_ablation import LOSS_SPACES, patch_config, parse_args


def _write_mvsec_pair(root, sequence="outdoor_day2"):
    group = root / "outdoor_day"
    group.mkdir(parents=True)
    data_path = group / f"{sequence}_data.hdf5"
    gt_path = group / f"{sequence}_gt.hdf5"
    events = np.zeros((20, 4), dtype=np.float64)
    events[:, 0] = np.arange(20) % 8
    events[:, 1] = np.arange(20) % 6
    events[:, 2] = np.linspace(0.951, 1.0, 20)
    events[:, 3] = np.where(np.arange(20) % 2, 1, 0)
    with h5py.File(data_path, "w") as data:
        data.create_dataset("davis/left/events", data=events)
        data.create_dataset("davis/left/image_raw_ts", data=np.array([1.0]))
        data.create_dataset("davis/left/image_raw", data=np.zeros((1, 6, 8), dtype=np.uint8))
    with h5py.File(gt_path, "w") as gt:
        gt.create_dataset("davis/left/depth_image_raw_ts", data=np.array([1.0]))
        gt.create_dataset("davis/left/depth_image_raw", data=np.ones((1, 6, 8), dtype=np.float32))
    return data_path, gt_path


def test_mvsec_raw_loader_preserves_every_event(tmp_path):
    _write_mvsec_pair(tmp_path)
    dataset = MVSECDepthDataset(
        tmp_path,
        ["outdoor_day2"],
        event_window_ms=50.0,
        min_events=1,
        sensor_hw=(6, 8),
    )
    sample = dataset[0]
    assert sample["events"].shape[0] == 20
    assert sample["events"][:, 2].min() >= 0
    assert sample["events"][:, 2].max() < 50_000.0


def test_mvsec_loader_has_no_event_cap_or_geometry_mode(tmp_path):
    _write_mvsec_pair(tmp_path)
    with pytest.raises(TypeError):
        MVSECDepthDataset(tmp_path, ["outdoor_day2"], max_events=16_000)
    with pytest.raises(TypeError):
        MVSECDepthDataset(tmp_path, ["outdoor_day2"], geometry="rectified")


def test_dga_geometry_branches_receive_gradients():
    torch.manual_seed(7)
    coords = torch.rand(48, 3) * 1.6 - 0.8
    features = torch.randn(48, 32, requires_grad=True)
    event_ptr = torch.tensor([0, 48], dtype=torch.long)
    tree = build_kd_forest(coords.float(), event_ptr)
    dga = DGA(
        dim=32,
        heads=8,
        d=4,
        l=4,
        base=0.03,
        delta=0.04,
        support=2.0,
        sigma=2.0,
        groups=2,
        query_chunk_size=16,
    )
    output, regularizers, empty = dga(features, coords, event_ptr, tree)
    assert output.shape == features.shape
    assert empty.item() < 1.0
    assert torch.allclose(dga.metric_scale().detach(), torch.ones(3))
    loss = output.square().mean() + 0.01 * sum(regularizers.values())
    loss.backward()
    assert dga.metric_log_scale.grad is not None
    assert dga.offset[-2].weight.grad is not None
    assert dga.neighbor_bias.weight.grad is not None
    assert dga.neighbor_value.weight.grad is not None
    assert dga.neighbor_content_scale.grad is not None


def test_backbone_configs_scale_sampling_capacity():
    configs = {}
    for name in ("s", "m", "l"):
        with open(f"configs/backbone_{name}.yaml") as handle:
            configs[name] = yaml.safe_load(handle)
    assert (configs["s"]["sampling"]["d"], configs["s"]["sampling"]["l"], configs["s"]["sampling"]["groups"]) == (4, 4, 1)
    assert (configs["m"]["sampling"]["d"], configs["m"]["sampling"]["l"], configs["m"]["sampling"]["groups"]) == (8, 12, 2)
    assert (configs["l"]["sampling"]["d"], configs["l"]["sampling"]["l"], configs["l"]["sampling"]["groups"]) == (8, 16, 4)


def test_old_dga_checkpoint_is_rejected_instead_of_migrated(tmp_path):
    old_cfg = yaml.safe_load(open("configs/backbone_m.yaml"))
    old_cfg["sampling"]["d"] = 4
    old_cfg["sampling"]["l"] = 8
    old_cfg["sampling"]["groups"] = 1
    old, _ = build_backbone(old_cfg, None, frozen=False, pretrained_components=())
    checkpoint = tmp_path / "old.ckpt"
    torch.save({"model": {f"backbone.{k}": v for k, v in old.state_dict().items()}}, checkpoint)
    latest_cfg = yaml.safe_load(open("configs/backbone_m.yaml"))
    with pytest.raises(RuntimeError):
        build_backbone(
            latest_cfg,
            checkpoint,
            frozen=False,
            pretrained_components=("backbone",),
        )


def _adapter(out_channels=64):
    return DPTSpatialAdapter(
        in_channels=32,
        out_channels=out_channels,
        hidden_channels=32,
        readout_bottleneck_channels=16,
        latent_channels=32,
    )


def test_latent_readout_uses_backbone_latents_and_backpropagates():
    adapter = _adapter()
    pyramid = [torch.randn(1, 32, max(2, 16 // (2**i)), max(2, 20 // (2**i))) for i in range(4)]
    latents = [torch.randn(1, 6, 32, requires_grad=True) for _ in range(4)]
    _, readout, _ = adapter(pyramid, latent_pyramid=latents)
    loss = sum(value.square().mean() for value in readout)
    loss.backward()
    assert all(value.grad is not None for value in latents)
    assert adapter.latent_query.grad is not None
    assert adapter.latent_pool.in_proj_weight.grad is not None


class _DummyBackbone(nn.Module):
    dim = 32

    def forward(self, events, event_ptr, window_t0, window_t1, sensor_hw):
        batch = window_t0.shape[0]
        return SimpleNamespace(
            event_features=[torch.zeros(events.shape[0], 32) for _ in range(4)],
            latent_features=[torch.zeros(batch, 2, 32) for _ in range(4)],
            visible_coords_pixel=events[:, :3],
            event_ptr=event_ptr,
        )


class _DummyNeck(nn.Module):
    def forward(self, features, sensor_hw, xy, ptr):
        batch = sensor_hw.shape[0]
        return [torch.zeros(batch, 32, 2, 2) for _ in range(4)], None, None


class _DummyAdapter(nn.Module):
    def forward(self, pyramid, sensor_hw=None, patch_size=None, latent_pyramid=None):
        batch = pyramid[0].shape[0]
        return [torch.zeros(batch, 4, 1024) for _ in range(4)], [torch.zeros(batch, 1024) for _ in range(4)], [(2, 2)] * 4


class _NegativeHead(nn.Module):
    def forward(self, tokens, patch_h=None, patch_w=None, *, spatial_shapes=None, readout_tokens=None):
        return torch.full((tokens[0].shape[0], 1, 2, 2), -2.0)


def test_event_depth_uses_native_relu_plus_min_depth():
    model = EventDepthModel(
        _DummyBackbone(),
        _DummyNeck(),
        adapter_hidden_channels=32,
        adapter_readout_bottleneck_channels=16,
        min_depth=0.1,
        max_depth=80.0,
    )
    model.spatial_adapter = _DummyAdapter()
    model.dpt_head = _NegativeHead()
    output = model(
        torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
        torch.tensor([0, 1]),
        torch.tensor([0.0]),
        torch.tensor([1.0]),
        torch.tensor([[2, 2]]),
    )
    assert torch.allclose(output, torch.full_like(output, 0.1))


def test_depth_loss_spaces_are_finite_and_distinct():
    prediction = torch.tensor([[[[1.0, 2.0], [4.0, 8.0]]]], requires_grad=True)
    target = torch.tensor([[[[1.5, 2.5], [5.0, 7.0]]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    values = {}
    for loss_space in LOSS_SPACES:
        loss, terms = multiscale_depth_loss(
            prediction,
            target,
            valid,
            scales=(1,),
            gradient_weight=0.1,
            loss_space=loss_space,
            min_depth=0.1,
            max_depth=80.0,
        )
        assert torch.isfinite(loss)
        assert torch.isfinite(terms["depth_l1"])
        values[loss_space] = float(loss.detach())
    assert len(set(round(value, 6) for value in values.values())) == 3


def test_loss_space_runner_changes_only_objective_and_run_metadata():
    args = parse_args(["--dry-run", "--gpus", "0,1,2"])
    base = {
        "pretrained_backbone": "x.ckpt",
        "backbone_config": "configs/backbone_m.yaml",
        "run": {"root": "runs", "task": "depth", "name": "base"},
        "depth": {"gradient_weight": 0.1},
        "dataset": {"root": "/tmp/MVSEC"},
        "training": {"epochs": 20},
    }
    variants = [patch_config(base, args, loss_space) for loss_space in LOSS_SPACES]
    assert [cfg["depth"]["loss_space"] for cfg in variants] == list(LOSS_SPACES)
    assert all(cfg["depth"]["gradient_weight"] == 0.1 for cfg in variants)
    assert all(cfg["training"]["epochs"] == 3 for cfg in variants)
    assert all("max_events" not in cfg["depth"] for cfg in variants)
    assert all("geometry" not in cfg["dataset"] for cfg in variants)
