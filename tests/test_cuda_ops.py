"""Run directly: PYTHONPATH=. python tests/test_cuda_ops.py."""

import sys, time
import pytest, torch

from ops.reference import KDTree, forward_splat_bilinear

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


def elapsed(fn, cuda=False):
    if cuda:
        torch.cuda.synchronize()
    t = time.perf_counter()
    z = fn()
    if cuda:
        torch.cuda.synchronize()
    return z, (time.perf_counter() - t) * 1e3


def test_cuda_kd_tree_matches_cpu_kd_tree():
    torch.manual_seed(7)
    pc = torch.randn(80, 3)
    qc = torch.randn(32, 3)
    pp = torch.tensor([0, 40, 80])
    qp = torch.tensor([0, 16, 32])
    reference = KDTree(pc, pp).query_neighbors(qc, qp, 8, 1.7)
    tree = KDTree(pc.cuda(), pp.cuda())
    assert tree._tree is not None
    assert all(tensor.is_cuda for tensor in tree._tree)
    native = tree.query_neighbors(qc.cuda(), qp.cuda(), 8, 1.7)
    assert torch.equal(native.valid.cpu(), reference.valid)
    assert torch.equal(native.index.cpu()[reference.valid], reference.index[reference.valid])
    assert torch.allclose(
        native.distance_squared.cpu()[reference.valid],
        reference.distance_squared[reference.valid],
        atol=2e-6,
    )


def test_splat_cuda_matches_cpu_and_gradients():
    torch.manual_seed(11)
    ptr = torch.tensor([0, 5, 9])
    fc = torch.randn(9, 3, requires_grad=True)
    xc = (torch.rand(9, 2) * 4.2 + 0.3).requires_grad_()
    rs, rd, rh = forward_splat_bilinear(fc, xc, ptr, (6, 7))
    rg = torch.autograd.grad(rs.square().mean() + rd.square().mean(), (fc, xc))
    f = fc.detach().cuda().requires_grad_()
    x = xc.detach().cuda().requires_grad_()
    s, d, h = forward_splat_bilinear(f, x, ptr.cuda(), (6, 7))
    g = torch.autograd.grad(s.square().mean() + d.square().mean(), (f, x))
    assert (
        torch.allclose(s.cpu(), rs, atol=3e-5, rtol=3e-5)
        and torch.allclose(d.cpu(), rd, atol=3e-6)
        and torch.equal(h.cpu(), rh)
    )
    assert torch.allclose(g[0].cpu(), rg[0], atol=4e-5, rtol=4e-5) and torch.allclose(
        g[1].cpu(), rg[1], atol=6e-5, rtol=6e-5
    )


def run_report():
    torch.manual_seed(17)
    pc = torch.randn(384, 3)
    qc = torch.randn(128, 3)
    pp = torch.tensor([0, 192, 384])
    qp = torch.tensor([0, 64, 128])
    cpu_tree = KDTree(pc, pp)
    reference, cpu_kd = elapsed(lambda: cpu_tree.query_neighbors(qc, qp, 8, 1.5))
    _, build = elapsed(lambda: KDTree(pc.cuda(), pp.cuda()), True)
    tree = KDTree(pc.cuda(), pp.cuda())
    native, gpu_kd = elapsed(lambda: tree.query_neighbors(qc.cuda(), qp.cuda(), 8, 1.5), True)
    kd_ok = torch.equal(native.valid.cpu(), reference.valid) and torch.equal(
        native.index.cpu()[reference.valid], reference.index[reference.valid]
    )
    f = torch.randn(256, 8)
    x = torch.rand(256, 2) * 28 + 0.25
    ptr = torch.tensor([0, 128, 256])
    a, cpu_sp = elapsed(lambda: forward_splat_bilinear(f, x, ptr, (32, 32)))
    b, gpu_sp = elapsed(
        lambda: forward_splat_bilinear(f.cuda(), x.cuda(), ptr.cuda(), (32, 32)), True
    )
    sp_ok = all(
        torch.allclose(u, v.cpu(), atol=3e-5, rtol=3e-5) for u, v in zip(a[:2], b[:2])
    ) and torch.equal(a[2], b[2].cpu())
    print(
        f"KD-tree CPU traversal {cpu_kd:.3f} ms | CUDA build {build:.3f} ms, query {gpu_kd:.3f} ms | match={kd_ok}"
    )
    print(f"Splat CPU reference {cpu_sp:.3f} ms | CUDA {gpu_sp:.3f} ms | match={sp_ok}")
    assert kd_ok and sp_ok


if __name__ == "__main__":
    test_cuda_kd_tree_matches_cpu_kd_tree()
    test_splat_cuda_matches_cpu_and_gradients()
    run_report()
    print("PASS")
