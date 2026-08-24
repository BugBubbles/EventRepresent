from pathlib import Path

import pytest
import torch
import yaml

from scripts.run_mvsec_10k_vs_random import assert_pair_is_controlled
from scripts.run_mvsec_experiment3_vits14 import (
    CONFIGS,
    apply_seed,
    assert_vits14_config,
    parse_seeds,
    validate_vits14_best_checkpoint,
)


def test_experiment3_pair_is_controlled_and_vits14():
    pretrained = yaml.safe_load(Path(CONFIGS[0]).read_text())
    random_cfg = yaml.safe_load(Path(CONFIGS[1]).read_text())
    assert_pair_is_controlled(pretrained, random_cfg)
    assert_vits14_config(pretrained)
    assert_vits14_config(random_cfg)
    assert pretrained["depth"]["dpt_variant"] == "vits14"
    assert pretrained["training"]["lr_multipliers"] == {
        "backbone": 0.50,
        "neck": 0.75,
        "adapter": 1.00,
        "dpt": 1.00,
    }


def test_explicit_seeds_create_controlled_unique_pairs():
    assert parse_seeds(None) == [None]
    assert parse_seeds("3407,3417") == [3407, 3417]
    with pytest.raises(ValueError, match="unique"):
        parse_seeds("3407,3407")

    pretrained = apply_seed(yaml.safe_load(Path(CONFIGS[0]).read_text()), 3417)
    random_cfg = apply_seed(yaml.safe_load(Path(CONFIGS[1]).read_text()), 3417)
    assert_pair_is_controlled(pretrained, random_cfg)
    assert pretrained["training"]["seed"] == 3417
    assert pretrained["depth"]["encoder_initialization_seed"] == 3417
    assert pretrained["depth"]["adapter_initialization_seed"] == 3418
    assert pretrained["depth"]["dpt_initialization_seed"] == 3419
    assert pretrained["run"]["name"].endswith("_seed3417")
    assert random_cfg["run"]["name"].endswith("_seed3417")


def _save_vits14_checkpoint(path: Path, *, run_name: str, feature_dim: int = 384):
    checkpoint = {
        "epoch": 1,
        "model": {
            "spatial_adapter.readout_bottleneck.0.weight": torch.zeros(128, feature_dim),
            "spatial_adapter.layers.0.3.weight": torch.zeros(feature_dim, 192, 1, 1),
            "dpt_head.reassemble_blocks.readout_projects.0.0.weight": torch.zeros(
                feature_dim, 2 * feature_dim
            ),
            "dpt_head.reassemble_blocks.projects.0.conv.weight": torch.zeros(
                48 if feature_dim == 384 else 128, feature_dim, 1, 1
            ),
        },
        "configuration": {
            "run": {"name": run_name},
            "depth": {
                "dpt_variant": "vits14" if feature_dim == 384 else "vitl14",
                "adapter_readout_bottleneck_channels": 128,
            },
        },
        "adapter_architecture": "shared_readout_bottleneck",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def test_experiment3_checkpoint_guard_accepts_vits14(tmp_path):
    path = tmp_path / "checkpoints" / "best.ckpt"
    _save_vits14_checkpoint(path, run_name="expected")
    report = validate_vits14_best_checkpoint(path, expected_run_name="expected")
    assert report["dpt_variant"] == "vits14"
    assert report["dpt_feature_dim"] == 384
    assert report["adapter_output_channels"] == 384


def test_experiment3_checkpoint_guard_rejects_vitl14(tmp_path):
    path = tmp_path / "checkpoints" / "best.ckpt"
    _save_vits14_checkpoint(path, run_name="expected", feature_dim=1024)
    with pytest.raises(RuntimeError, match="DPT variant mismatch"):
        validate_vits14_best_checkpoint(path, expected_run_name="expected")
