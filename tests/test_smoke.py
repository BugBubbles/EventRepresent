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


def test_cuda_kd_binding_does_not_stage_tree_through_cpu():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    bindings = (root / "ops" / "kd_forest" / "bindings.cpp").read_text()
    cuda_source = (root / "ops" / "kd_forest" / "kd_forest_cuda.cu").read_text()
    assert "return kd_build_cuda" in bindings
    assert ".to(torch::kCPU)" not in bindings
    assert 'm.def("query", &kd_query_cuda' in bindings
    assert "kd_build_kernel<<<" in cuda_source
    assert "kd_query_kernel<<<" in cuda_source
    assert "kd_knn" not in cuda_source



def test_cpu_kd_tree_returns_expected_neighbors():
    from ops.reference import KDTree

    points = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    tree = KDTree(points, torch.tensor([0, 4], dtype=torch.long))
    result = tree.query_neighbors(
        torch.tensor([[0.2, 0.0, 0.0]], dtype=torch.float32),
        torch.tensor([0, 1], dtype=torch.long),
        count=2,
        radius=5.0,
    )
    assert torch.equal(result.index, torch.tensor([[0, 1]]))
    assert torch.equal(result.valid, torch.tensor([[True, True]]))
    assert torch.allclose(result.distance_squared, torch.tensor([[0.04, 0.64]]), atol=1e-6)

def test_runtime_neighbor_search_is_kd_tree_only():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    reference = (root / "ops" / "reference.py").read_text()
    dga = (root / "models" / "deformable_graph_attention.py").read_text()
    cuda_source = (root / "ops" / "kd_forest" / "kd_forest_cuda.cu").read_text()
    assert "def knn_query" not in reference
    assert "_brute_knn" not in reference
    assert ".query_neighbors(" in dga
    assert "near_child" in cuda_source and "far_child" in cuda_source
    assert "delta * delta <= current_limit" in cuda_source
