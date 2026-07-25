import numpy as np
import torch
from torch import nn

import train_pretrain
from data.event_dataset import _relative_timestamps
from data.packed_batch import PackedBatch
from train_pretrain import (
    build_optimizer,
    clear_frozen_motion_gradients,
    maximum_future_ratio,
    split_visible_future,
    validate,
    validate_configuration,
)
from models.ssl_model import normalized_bin_centers


def make_batch(event_count):
    events = torch.cat(
        (
            torch.zeros(event_count, 2),
            torch.arange(event_count, dtype=torch.float32)[:, None],
            torch.ones(event_count, 1),
        ),
        1,
    )
    return PackedBatch(
        events=events,
        event_ptr=torch.tensor([0, event_count]),
        window_t0=torch.tensor([0.0]),
        window_t1=torch.tensor([float(event_count - 1)]),
        sensor_hw=torch.tensor([[240, 304]]),
    )


def test_relative_timestamps_preserve_precision_and_unwrap_uint32():
    raw = np.array([2**32 - 6, 2**32 - 1, 3, 9], dtype=np.uint64).astype(
        np.uint32
    )
    relative = _relative_timestamps(raw)
    assert relative.dtype == np.float32
    assert relative.tolist() == [0.0, 5.0, 9.0, 15.0]


def test_split_reserves_minimum_future_events():
    batch = make_batch(4608)
    visible, visible_ptr, future, future_ptr, cut_times = split_visible_future(batch)
    assert len(visible) == 4096
    assert len(future) == 512
    assert visible_ptr.tolist() == [0, 4096]
    assert future_ptr.tolist() == [0, 512]
    assert cut_times.item() == 4095.5


def test_future_ratio_curriculum_and_time_based_cut():
    assert maximum_future_ratio(0) == 0.20
    assert maximum_future_ratio(13333) == 0.20
    assert maximum_future_ratio(200000) == 0.50
    batch = make_batch(10000)
    _, visible_ptr, _, future_ptr, cut_times = split_visible_future(
        batch, training_step=0, randomize=False
    )
    assert visible_ptr.tolist() == [0, 8500]
    assert future_ptr.tolist() == [0, 1500]
    assert torch.allclose(cut_times, torch.tensor([8499.15]), atol=1e-3)


def test_split_rejects_window_that_cannot_meet_constraints():
    try:
        split_visible_future(make_batch(4607))
    except ValueError as error:
        assert "at least 4608" in str(error)
    else:
        raise AssertionError("invalid short window was accepted")


def test_optimizer_excludes_structural_parameters_from_weight_decay():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.latents = nn.Parameter(torch.ones(2, 2))
            self.linear = nn.Linear(2, 2)
            self.norm = nn.LayerNorm(2)

    model = TinyModel()
    optimizer = build_optimizer(
        model, {"lr": 1e-3, "betas": [0.9, 0.95], "weight_decay": 0.1}
    )
    decay_ids = {
        id(parameter)
        for group in optimizer.param_groups
        if group["weight_decay"] > 0
        for parameter in group["params"]
    }
    assert id(model.linear.weight) in decay_ids
    assert id(model.linear.bias) not in decay_ids
    assert id(model.norm.weight) not in decay_ids
    assert id(model.norm.bias) not in decay_ids
    assert id(model.latents) not in decay_ids


def test_pretrain_configurations_are_internally_consistent():
    import yaml

    for config_path in ("configs/pretrain_m.yaml", "configs/pretrain_l.yaml"):
        with open(config_path) as handle:
            configuration = yaml.safe_load(handle)
        with open(configuration["defaults"]["backbone"]) as handle:
            backbone = yaml.safe_load(handle)
        validate_configuration(configuration, backbone)


def test_motion_freeze_skips_adamw_parameter_updates():
    class TinyNeckModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.neck = nn.Module()
            self.neck.motion = nn.Linear(2, 2)
            self.other = nn.Linear(2, 2)

    model = TinyNeckModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
    motion_before = model.neck.motion.weight.detach().clone()
    other_before = model.other.weight.detach().clone()
    loss = model.neck.motion.weight.sum() + model.other.weight.sum()
    loss.backward()
    clear_frozen_motion_gradients(model)
    optimizer.step()
    assert torch.equal(model.neck.motion.weight, motion_before)
    assert not torch.equal(model.other.weight, other_before)


def test_voxel_queries_use_cell_centers():
    centers = normalized_bin_centers(4, torch.device("cpu"))
    assert torch.allclose(centers, torch.tensor([-0.75, -0.25, 0.25, 0.75]))
    assert centers.min() > -1
    assert centers.max() < 1


def test_validation_statistics_are_weighted_by_sample_count(monkeypatch):
    def validation_batch(batch_size, marker):
        return PackedBatch(
            events=torch.zeros(batch_size, 4),
            event_ptr=torch.arange(batch_size + 1),
            window_t0=torch.full((batch_size,), float(marker)),
            window_t1=torch.full((batch_size,), float(marker + 1)),
            sensor_hw=torch.tensor([[32, 32]]).repeat(batch_size, 1),
        )

    batches = [validation_batch(2, 2), validation_batch(1, 4)]
    monkeypatch.setattr(
        train_pretrain,
        "split_visible_future",
        lambda batch, **_: (
            batch.events,
            batch.event_ptr,
            batch.events,
            batch.event_ptr,
            batch.window_t0,
        ),
    )
    monkeypatch.setattr(
        train_pretrain,
        "loss_for_batch",
        lambda output, batch, *args, **kwargs: (
            batch.window_t0[0],
            {"metric": batch.window_t0[0]},
        ),
    )

    class Model:
        def eval(self):
            return self

        def train(self):
            return self

        def __call__(self, *args, **kwargs):
            return {}

    loss, terms, _ = validate(
        Model(),
        batches,
        iter(batches),
        torch.device("cpu"),
        criterion=None,
        global_step=1,
        writer=None,
        batches=2,
        freeze_steps=0,
        ssl_config={"patch_size": 8, "mask_ratio": 0.5},
    )
    expected = torch.tensor(8.0 / 3.0)
    assert torch.allclose(loss, expected)
    assert torch.allclose(terms["metric"], expected)

