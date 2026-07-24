import torch
from data.packed_batch import PackedBatch
from models.event_backbone import EventBackbone
from ops.reference import forward_splat_bilinear


def test_splat_mass():
    f = torch.ones(4, 2)
    xy = torch.tensor([[2.2, 2.2], [3.1, 3.3], [4.5, 4.5], [1.2, 6.2]])
    p = torch.tensor([0, 4])
    _, d, _ = forward_splat_bilinear(f, xy, p, (10, 10))
    assert torch.allclose(d.sum(), torch.tensor(4.0))


def test_backbone_small():
    e = torch.cat(
        (
            torch.rand(64, 2) * 20,
            torch.linspace(0, 100, 64)[:, None],
            torch.where(torch.rand(64, 1) > 0.5, 1.0, -1.0),
        ),
        1,
    )
    m = EventBackbone(dim=128, heads=8, layers_per_stage=1)
    o = m(
        e,
        torch.tensor([0, 64]),
        torch.tensor([0.0]),
        torch.tensor([100.0]),
        torch.tensor([[24, 32]]),
    )
    assert len(o.event_features) == 4
    o.event_features[-1].sum().backward()
