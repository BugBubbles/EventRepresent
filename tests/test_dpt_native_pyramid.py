import torch

from models.event_depth import DPTSpatialAdapter
from models.kitti_dpt import KittiDPTHead


def test_dpt_adapter_preserves_native_pyramid_shapes():
    adapter = DPTSpatialAdapter(in_channels=32, hidden_channels=32)
    pyramid = [
        torch.randn(1, 32, 16, 20),
        torch.randn(1, 32, 8, 10),
        torch.randn(1, 32, 4, 5),
        torch.randn(1, 32, 2, 3),
    ]
    tokens, cls_tokens, shapes = adapter(pyramid)
    assert shapes == [(16, 20), (8, 10), (4, 5), (2, 3)]
    assert [token.shape[1] for token in tokens] == [320, 80, 20, 6]
    assert all(token.shape[-1] == 1024 for token in tokens)
    assert all(cls.shape == (1, 1024) for cls in cls_tokens)


def test_dpt_native_reassembly_does_not_recreate_scales():
    adapter = DPTSpatialAdapter(in_channels=32, hidden_channels=32)
    pyramid = [
        torch.randn(1, 32, 16, 20),
        torch.randn(1, 32, 8, 10),
        torch.randn(1, 32, 4, 5),
        torch.randn(1, 32, 2, 3),
    ]
    tokens, cls_tokens, shapes = adapter(pyramid)
    head = KittiDPTHead()
    with torch.no_grad():
        reassembled = head.reassemble_blocks(
            tokens, spatial_shapes=shapes, readout_tokens=cls_tokens
        )
    assert [tuple(value.shape[-2:]) for value in reassembled] == shapes
    assert [value.shape[1] for value in reassembled] == [128, 256, 512, 1024]


def test_dpt_native_full_forward_keeps_coarse_to_fine_geometry():
    adapter = DPTSpatialAdapter(in_channels=32, hidden_channels=32)
    pyramid = [
        torch.randn(1, 32, 16, 20),
        torch.randn(1, 32, 8, 10),
        torch.randn(1, 32, 4, 5),
        torch.randn(1, 32, 2, 3),
    ]
    tokens, cls_tokens, shapes = adapter(pyramid)
    head = KittiDPTHead()
    with torch.no_grad():
        output = head(tokens, spatial_shapes=shapes, readout_tokens=cls_tokens)
    # The final DPT fusion block upsamples native P2 once, yielding full-scale
    # 32x40 for the synthetic P2=16x20 pyramid.
    assert output.shape == (1, 1, 32, 40)
