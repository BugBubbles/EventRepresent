import torch
from torch import nn

from models.event_depth import DPTSpatialAdapter
from models.kitti_dpt import KittiDPTHead


def _pyramid(channels=32):
    return [
        torch.randn(1, channels, 16, 20),
        torch.randn(1, channels, 8, 10),
        torch.randn(1, channels, 4, 5),
        torch.randn(1, channels, 2, 3),
    ]


def test_dpt_adapter_preserves_native_pyramid_shapes():
    adapter = DPTSpatialAdapter(
        in_channels=32,
        hidden_channels=32,
        readout_bottleneck_channels=64,
    )
    tokens, cls_tokens, shapes = adapter(_pyramid())
    assert shapes == [(16, 20), (8, 10), (4, 5), (2, 3)]
    assert [token.shape[1] for token in tokens] == [320, 80, 20, 6]
    assert all(token.shape[-1] == 1024 for token in tokens)
    assert all(cls.shape == (1, 1024) for cls in cls_tokens)


def test_adapter_uses_one_shared_readout_bottleneck_instead_of_four_full_linears():
    adapter = DPTSpatialAdapter(
        in_channels=96,
        hidden_channels=192,
        readout_bottleneck_channels=128,
    )
    linear_layers = [module for module in adapter.modules() if isinstance(module, nn.Linear)]
    assert len(linear_layers) == 2
    assert linear_layers[0].in_features == 1024
    assert linear_layers[0].out_features == 128
    assert linear_layers[1].in_features == 128
    assert linear_layers[1].out_features == 1024
    assert not hasattr(adapter, "readout")

    readout_parameters = sum(
        parameter.numel() for parameter in adapter.readout_bottleneck.parameters()
    )
    total_parameters = sum(parameter.numel() for parameter in adapter.parameters())
    assert readout_parameters == 263_296
    # M adapter: 0.866M spatial projection + 0.263M shared readout bottleneck.
    assert total_parameters == 1_129_088
    assert total_parameters < 1_200_000


def test_shared_readout_bottleneck_receives_gradients_from_all_levels():
    adapter = DPTSpatialAdapter(
        in_channels=32,
        hidden_channels=32,
        readout_bottleneck_channels=64,
    )
    pyramid = [value.requires_grad_() for value in _pyramid()]
    tokens, readout_tokens, _ = adapter(pyramid)
    loss = sum(token.square().mean() for token in tokens)
    loss = loss + sum(token.square().mean() for token in readout_tokens)
    loss.backward()
    assert all(value.grad is not None for value in pyramid)
    assert all(
        parameter.grad is not None
        for parameter in adapter.readout_bottleneck.parameters()
    )


def test_dpt_native_reassembly_does_not_recreate_scales():
    adapter = DPTSpatialAdapter(
        in_channels=32,
        hidden_channels=32,
        readout_bottleneck_channels=64,
    )
    tokens, cls_tokens, shapes = adapter(_pyramid())
    head = KittiDPTHead()
    with torch.no_grad():
        reassembled = head.reassemble_blocks(
            tokens, spatial_shapes=shapes, readout_tokens=cls_tokens
        )
    assert [tuple(value.shape[-2:]) for value in reassembled] == shapes
    assert [value.shape[1] for value in reassembled] == [128, 256, 512, 1024]


def test_dpt_native_full_forward_keeps_coarse_to_fine_geometry():
    adapter = DPTSpatialAdapter(
        in_channels=32,
        hidden_channels=32,
        readout_bottleneck_channels=64,
    )
    tokens, cls_tokens, shapes = adapter(_pyramid())
    head = KittiDPTHead()
    with torch.no_grad():
        output = head(tokens, spatial_shapes=shapes, readout_tokens=cls_tokens)
    # The final DPT fusion block upsamples native P2 once, yielding full-scale
    # 32x40 for the synthetic P2=16x20 pyramid.
    assert output.shape == (1, 1, 32, 40)


def test_kitti_dpt_parameter_layout_is_unchanged_and_strictly_reloadable():
    head = KittiDPTHead()
    state = head.state_dict()
    assert len(state) == 56
    clone = KittiDPTHead()
    clone.load_state_dict(state, strict=True)
    assert list(clone.state_dict()) == list(state)


def test_legacy_adapter_preserves_historical_readout_key_layout():
    from models.event_depth import LegacyDPTSpatialAdapter

    adapter = LegacyDPTSpatialAdapter(
        in_channels=32,
        hidden_channels=32,
    )
    state = adapter.state_dict()
    assert "readout.0.2.weight" in state
    assert "readout.3.2.bias" in state
    assert not any(name.startswith("readout_bottleneck.") for name in state)
    tokens, readout_tokens, shapes = adapter(_pyramid())
    assert shapes == [(16, 20), (8, 10), (4, 5), (2, 3)]
    assert all(token.shape[-1] == 1024 for token in tokens)
    assert all(token.shape == (1, 1024) for token in readout_tokens)


def test_vits14_dpt_uses_384_wide_native_interface_and_exact_parameter_layout():
    adapter = DPTSpatialAdapter(
        in_channels=32,
        out_channels=384,
        hidden_channels=32,
        readout_bottleneck_channels=64,
    )
    tokens, cls_tokens, shapes = adapter(_pyramid())
    assert all(token.shape[-1] == 384 for token in tokens)
    assert all(cls.shape == (1, 384) for cls in cls_tokens)

    head = KittiDPTHead("vits14")
    assert head.feature_dim == 384
    assert head.reassemble_channels == (48, 96, 192, 384)
    assert len(head.state_dict()) == 56
    assert sum(parameter.numel() for parameter in head.parameters()) == 13_961_377

    with torch.no_grad():
        reassembled = head.reassemble_blocks(
            tokens, spatial_shapes=shapes, readout_tokens=cls_tokens
        )
        output = head(tokens, spatial_shapes=shapes, readout_tokens=cls_tokens)
    assert [value.shape[1] for value in reassembled] == [48, 96, 192, 384]
    assert [tuple(value.shape[-2:]) for value in reassembled] == shapes
    assert output.shape == (1, 1, 32, 40)


def test_default_kitti_dpt_remains_vitl14_with_original_parameter_count():
    head = KittiDPTHead()
    assert head.variant == "vitl14"
    assert head.feature_dim == 1024
    assert head.reassemble_channels == (128, 256, 512, 1024)
    assert len(head.state_dict()) == 56
    assert sum(parameter.numel() for parameter in head.parameters()) == 34_190_017


def test_kitti_dpt_loader_strictly_accepts_vits14_and_rejects_variant_mismatch(tmp_path):
    import pytest
    from models.event_depth import load_kitti_dpt_head

    source = KittiDPTHead("vits14")
    checkpoint = tmp_path / "vits14.pth"
    torch.save(
        {
            "state_dict": {
                f"decode_head.{name}": value
                for name, value in source.state_dict().items()
            }
        },
        checkpoint,
    )

    target = KittiDPTHead("vits14")
    report = load_kitti_dpt_head(target, checkpoint)
    assert report["variant"] == "vits14"
    assert report["feature_dim"] == 384
    assert report["reassemble_channels"] == [48, 96, 192, 384]

    with pytest.raises(RuntimeError, match="variant mismatch"):
        load_kitti_dpt_head(KittiDPTHead("vitl14"), checkpoint)
