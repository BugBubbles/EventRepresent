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


def _latents(channels=32):
    return [torch.randn(1, 6, channels) for _ in range(4)]


def _adapter(out_channels=1024, bottleneck=64):
    return DPTSpatialAdapter(
        in_channels=32,
        out_channels=out_channels,
        hidden_channels=32,
        readout_bottleneck_channels=bottleneck,
        latent_channels=32,
    )


def test_dpt_adapter_preserves_native_pyramid_shapes():
    adapter = _adapter()
    tokens, cls_tokens, shapes = adapter(_pyramid(), latent_pyramid=_latents())
    assert shapes == [(16, 20), (8, 10), (4, 5), (2, 3)]
    assert [token.shape[1] for token in tokens] == [320, 80, 20, 6]
    assert all(token.shape[-1] == 1024 for token in tokens)
    assert all(cls.shape == (1, 1024) for cls in cls_tokens)


def test_adapter_has_one_shared_readout_bottleneck_and_latent_pool():
    adapter = DPTSpatialAdapter(
        in_channels=96,
        hidden_channels=192,
        readout_bottleneck_channels=128,
        latent_channels=96,
    )
    assert not hasattr(adapter, "readout")
    assert isinstance(adapter.latent_pool, nn.MultiheadAttention)
    assert adapter.latent_query.shape == (1, 1, 96)
    assert adapter.readout_bottleneck[0].in_features == 1024
    assert adapter.readout_bottleneck[0].out_features == 128


def test_latent_readout_and_spatial_projection_receive_gradients():
    adapter = _adapter()
    pyramid = [value.requires_grad_() for value in _pyramid()]
    latents = [value.requires_grad_() for value in _latents()]
    tokens, readout_tokens, _ = adapter(pyramid, latent_pyramid=latents)
    loss = sum(token.square().mean() for token in tokens + readout_tokens)
    loss.backward()
    assert all(value.grad is not None for value in pyramid)
    assert all(value.grad is not None for value in latents)
    assert adapter.latent_query.grad is not None


def test_dpt_native_reassembly_does_not_recreate_scales():
    adapter = _adapter()
    tokens, cls_tokens, shapes = adapter(_pyramid(), latent_pyramid=_latents())
    head = KittiDPTHead()
    with torch.no_grad():
        reassembled = head.reassemble_blocks(tokens, spatial_shapes=shapes, readout_tokens=cls_tokens)
    assert [tuple(value.shape[-2:]) for value in reassembled] == shapes
    assert [value.shape[1] for value in reassembled] == [128, 256, 512, 1024]


def test_dpt_native_full_forward_keeps_coarse_to_fine_geometry():
    adapter = _adapter()
    tokens, cls_tokens, shapes = adapter(_pyramid(), latent_pyramid=_latents())
    head = KittiDPTHead()
    with torch.no_grad():
        output = head(tokens, spatial_shapes=shapes, readout_tokens=cls_tokens)
    assert output.shape == (1, 1, 32, 40)


def test_kitti_dpt_parameter_layout_is_unchanged_and_strictly_reloadable():
    head = KittiDPTHead()
    state = head.state_dict()
    assert len(state) == 56
    clone = KittiDPTHead()
    clone.load_state_dict(state, strict=True)


def test_vits14_dpt_uses_384_wide_native_interface_and_exact_parameter_layout():
    adapter = _adapter(out_channels=384)
    tokens, cls_tokens, shapes = adapter(_pyramid(), latent_pyramid=_latents())
    assert all(token.shape[-1] == 384 for token in tokens)
    assert all(cls.shape == (1, 384) for cls in cls_tokens)
    head = KittiDPTHead("vits14")
    assert head.feature_dim == 384
    assert head.reassemble_channels == (48, 96, 192, 384)
    assert len(head.state_dict()) == 56
    assert sum(parameter.numel() for parameter in head.parameters()) == 13_961_377
    with torch.no_grad():
        output = head(tokens, spatial_shapes=shapes, readout_tokens=cls_tokens)
    assert output.shape == (1, 1, 32, 40)


def test_default_kitti_dpt_is_vitl14_with_original_parameter_count():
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
    torch.save({"state_dict": {f"decode_head.{name}": value for name, value in source.state_dict().items()}}, checkpoint)
    report = load_kitti_dpt_head(KittiDPTHead("vits14"), checkpoint)
    assert report["variant"] == "vits14"
    with pytest.raises(RuntimeError, match="variant mismatch"):
        load_kitti_dpt_head(KittiDPTHead("vitl14"), checkpoint)
