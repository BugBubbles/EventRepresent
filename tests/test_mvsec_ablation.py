from pathlib import Path

import yaml

from models.event_depth import build_backbone
from scripts.run_mvsec_10k_vs_random import (
    CONFIGS,
    assert_pair_is_controlled,
    checkpoint_step,
    compare_metrics,
)


def _read(path):
    return yaml.safe_load(Path(path).read_text())


def test_ablation_pairs_change_only_encoder_source():
    for pretrained_path, random_path in CONFIGS.values():
        pretrained = _read(pretrained_path)
        random_cfg = _read(random_path)
        assert_pair_is_controlled(pretrained, random_cfg)
        assert pretrained["training"]["seed"] == random_cfg["training"]["seed"] == 3407
        for key in (
            "encoder_initialization_seed",
            "adapter_initialization_seed",
            "dpt_initialization_seed",
        ):
            assert pretrained["depth"][key] == random_cfg["depth"][key]


def test_included_10k_checkpoint_matches_current_m_backbone():
    checkpoint = Path("pretrained/tespec_m_10k_best.ckpt")
    assert checkpoint_step(checkpoint) == 10_000
    backbone_cfg = _read("configs/backbone_m.yaml")
    backbone, neck = build_backbone(
        backbone_cfg,
        str(checkpoint),
        frozen=False,
        pretrained_components=("backbone", "neck"),
        initialization_seed=3407,
    )
    assert sum(parameter.numel() for parameter in backbone.parameters()) > 0
    assert sum(parameter.numel() for parameter in neck.parameters()) > 0


def test_metric_comparison_uses_correct_direction():
    rows = compare_metrics(
        {"rmse": 4.0, "abs_rel": 0.2, "delta1": 0.7},
        {"rmse": 5.0, "abs_rel": 0.25, "delta1": 0.6},
    )
    by_name = {row["metric"]: row for row in rows}
    assert by_name["rmse"]["winner"] == "pretrained_10k"
    assert by_name["abs_rel"]["winner"] == "pretrained_10k"
    assert by_name["delta1"]["winner"] == "pretrained_10k"
    assert by_name["rmse"]["relative_improvement_percent"] == 20.0
