import torch

from evaluate_mvsec_depth import build_model
from models.event_depth import LegacyDPTSpatialAdapter


def _fake_configuration():
    return {
        "backbone_config": "configs/backbone_s.yaml",
        "depth": {
            "frozen_backbone": False,
            "patch_size": 16,
            "freeze_dpt": False,
            "dpt_trainable_tail": 0,
            "adapter_hidden_channels": 128,
            "adapter_readout_bottleneck_channels": 128,
            "adapter_initialization_seed": 3,
            "dpt_initialization_seed": 4,
            "encoder_initialization_seed": 5,
            "min_depth": 0.1,
            "max_depth": 80.0,
        },
    }


def test_build_model_auto_detects_legacy_readout_checkpoint():
    configuration = _fake_configuration()
    # Build a normal model first to obtain all non-adapter tensors/configured shapes.
    from evaluate_mvsec_depth import read_yaml
    from models import EventDepthModel, build_backbone

    depth = configuration["depth"]
    backbone, neck = build_backbone(
        read_yaml(configuration["backbone_config"]),
        None,
        depth["frozen_backbone"],
        pretrained_components=(),
        initialization_seed=depth["encoder_initialization_seed"],
    )
    model = EventDepthModel(
        backbone,
        neck,
        adapter_hidden_channels=depth["adapter_hidden_channels"],
        adapter_readout_bottleneck_channels=depth["adapter_readout_bottleneck_channels"],
        min_depth=depth["min_depth"],
        max_depth=depth["max_depth"],
    )
    model.spatial_adapter = LegacyDPTSpatialAdapter(
        in_channels=backbone.dim,
        hidden_channels=depth["adapter_hidden_channels"],
    )
    checkpoint = {"configuration": configuration, "model": model.state_dict()}

    loaded, returned_configuration = build_model(checkpoint, torch.device("cpu"))
    assert returned_configuration is configuration
    assert isinstance(loaded.spatial_adapter, LegacyDPTSpatialAdapter)
    assert "spatial_adapter.readout.0.2.weight" in loaded.state_dict()


def test_build_model_reconstructs_vits14_depth_checkpoint():
    configuration = _fake_configuration()
    configuration["depth"]["dpt_variant"] = "vits14"

    from evaluate_mvsec_depth import read_yaml
    from models import EventDepthModel, build_backbone

    depth = configuration["depth"]
    backbone, neck = build_backbone(
        read_yaml(configuration["backbone_config"]),
        None,
        depth["frozen_backbone"],
        pretrained_components=(),
        initialization_seed=depth["encoder_initialization_seed"],
    )
    model = EventDepthModel(
        backbone,
        neck,
        dpt_variant="vits14",
        adapter_hidden_channels=depth["adapter_hidden_channels"],
        adapter_readout_bottleneck_channels=depth["adapter_readout_bottleneck_channels"],
        min_depth=depth["min_depth"],
        max_depth=depth["max_depth"],
    )
    checkpoint = {"configuration": configuration, "model": model.state_dict()}

    loaded, _ = build_model(checkpoint, torch.device("cpu"))
    assert loaded.dpt_variant == "vits14"
    assert loaded.dpt_feature_dim == 384
    assert loaded.dpt_head.reassemble_channels == (48, 96, 192, 384)
    assert loaded.spatial_adapter.layers[0][-1].out_channels == 384
