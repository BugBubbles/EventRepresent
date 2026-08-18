import torch
from models.event_backbone import EventBackbone
from models.event_depth import EventDepthModel
from models.pyramid_neck import SpatialPyramidNeck


def build_model(tail):
    return EventDepthModel(
        EventBackbone(dim=32, heads=4, layers_per_stage=1),
        SpatialPyramidNeck(dim=32),
        freeze_dpt=True,
        dpt_trainable_tail=tail,
        adapter_hidden_channels=32,
        adapter_initialization_seed=11,
        dpt_initialization_seed=12,
    )


def test_dpt_tail_values_open_strictly_increasing_parameterized_stages():
    counts = []
    names = []
    for tail in range(2, 6):
        model = build_model(tail)
        trainable_dpt = [
            name for name, parameter in model.dpt_head.named_parameters()
            if parameter.requires_grad
        ]
        counts.append(sum(
            parameter.numel() for parameter in model.dpt_head.parameters()
            if parameter.requires_grad
        ))
        names.append(set(trainable_dpt))
        assert all(not parameter.requires_grad for parameter in model.backbone.parameters()) is False
    assert counts == sorted(counts) and len(set(counts)) == 4
    assert all(names[index] < names[index + 1] for index in range(3))
    assert names[0] == {
        "conv_depth.head.2.weight", "conv_depth.head.2.bias",
        "conv_depth.head.4.weight", "conv_depth.head.4.bias",
    }
    assert any(name.startswith("fusion_blocks.3.") for name in names[-1])


def test_freeze_dpt_keeps_non_tail_modules_in_eval_mode():
    model = build_model(3).train()
    assert not model.dpt_head.training
    assert model.spatial_adapter.training
