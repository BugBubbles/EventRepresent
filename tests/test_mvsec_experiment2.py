from pathlib import Path

import pytest
import torch
from torch import nn
import yaml

from scripts.run_mvsec_experiment2_discriminative_lr import (
    CONFIGS,
    validate_best_checkpoint,
)
from scripts.run_mvsec_10k_vs_random import assert_pair_is_controlled
from train_mvsec_depth import build_depth_optimizer


class _ToyDepthModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.neck = nn.Linear(4, 4)
        self.spatial_adapter = nn.Linear(4, 4)
        self.dpt_head = nn.Linear(4, 1)


def _training():
    return {
        "epochs": 6,
        "lr": 1.0e-4,
        "min_lr": 1.0e-6,
        "lr_multipliers": {
            "backbone": 0.10,
            "neck": 0.25,
            "adapter": 1.00,
            "dpt": 0.25,
        },
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
    }


def test_discriminative_optimizer_groups_cover_model_and_preserve_lr_ratios():
    model = _ToyDepthModel()
    optimizer, scheduler = build_depth_optimizer(model, _training())
    rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
    assert rates == pytest.approx(
        {
            "backbone": 1.0e-5,
            "neck": 2.5e-5,
            "adapter": 1.0e-4,
            "dpt": 2.5e-5,
        }
    )
    before_ratio = rates["adapter"] / rates["backbone"]
    optimizer.zero_grad(set_to_none=True)
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    scheduler.step()
    after = {group["name"]: group["lr"] for group in optimizer.param_groups}
    assert after["adapter"] / after["backbone"] == pytest.approx(before_ratio)


def test_experiment2_pairs_are_controlled():
    for pretrained_path, random_path in CONFIGS.values():
        pretrained = yaml.safe_load(Path(pretrained_path).read_text())
        random_cfg = yaml.safe_load(Path(random_path).read_text())
        assert_pair_is_controlled(pretrained, random_cfg)
        assert pretrained["training"]["lr_multipliers"] == random_cfg["training"]["lr_multipliers"]
        assert pretrained["depth"]["adapter_readout_bottleneck_channels"] == 128
        assert random_cfg["depth"]["adapter_readout_bottleneck_channels"] == 128


def _save_checkpoint(path: Path, *, run_name: str, legacy: bool):
    if legacy:
        model_state = {"spatial_adapter.readout.0.2.weight": torch.zeros(1)}
        architecture = "legacy_independent_readout"
    else:
        model_state = {"spatial_adapter.readout_bottleneck.0.weight": torch.zeros(1)}
        architecture = "shared_readout_bottleneck"
    checkpoint = {
        "epoch": 1,
        "model": model_state,
        "configuration": {
            "run": {"name": run_name},
            "depth": {"adapter_readout_bottleneck_channels": 128},
        },
        "adapter_architecture": architecture,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def test_checkpoint_guard_accepts_new_shared_adapter(tmp_path):
    path = tmp_path / "checkpoints" / "best.ckpt"
    _save_checkpoint(path, run_name="expected", legacy=False)
    report = validate_best_checkpoint(
        path, expected_run_name="expected", allow_legacy=False
    )
    assert report["adapter_kind"] == "shared_readout_bottleneck"


def test_checkpoint_guard_rejects_stale_legacy_adapter(tmp_path):
    path = tmp_path / "checkpoints" / "best.ckpt"
    _save_checkpoint(path, run_name="expected", legacy=True)
    with pytest.raises(RuntimeError, match="requires a newly trained shared-bottleneck"):
        validate_best_checkpoint(path, expected_run_name="expected", allow_legacy=False)
