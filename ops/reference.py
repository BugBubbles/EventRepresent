"""Reference and CUDA-dispatched geometric operators.

The reference implementations are exact and intentionally compact; they are
used for CPU execution and for numerical validation of the CUDA kernels.
"""

from __future__ import annotations
from typing import NamedTuple
import torch
from .cuda_ext import extension, kd_extension


class KNNResult(NamedTuple):
    index: torch.Tensor
    distance_squared: torch.Tensor
    valid: torch.Tensor


class KDTree:
    """Immutable packed KD forest; construct once and reuse in all local layers."""

    def __init__(self, points: torch.Tensor, point_ptr: torch.Tensor):
        if points.dtype != torch.float32 or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must be float32 [N, 3]")
        if point_ptr.dtype != torch.int64 or point_ptr.ndim != 1:
            raise ValueError("point_ptr must be int64 [B + 1]")
        if (
            point_ptr.numel() < 2
            or point_ptr[0].item() != 0
            or point_ptr[-1].item() != points.shape[0]
        ):
            raise ValueError("invalid point_ptr")
        self.points, self.point_ptr = (
            points.contiguous(),
            point_ptr.to(points.device).contiguous(),
        )
        self._native = None
        ext = kd_extension() if points.is_cuda else None
        if ext is not None:
            self._native = ext.build(self.points, self.point_ptr)

    @torch.no_grad()
    def query(
        self, queries: torch.Tensor, query_ptr: torch.Tensor, k: int, radius: float
    ) -> KNNResult:
        if k < 1:
            raise ValueError("k must be positive")
        if (
            query_ptr.numel() != self.point_ptr.numel()
            or query_ptr[-1].item() != queries.shape[0]
        ):
            raise ValueError(
                "query_ptr must describe the same batch count and all queries"
            )
        if self._native is not None:
            node_point, left, right, axis, roots = self._native
            idx, dist2, valid = kd_extension().knn(
                self.points,
                queries.float().contiguous(),
                query_ptr.to(self.points.device).contiguous(),
                node_point,
                left,
                right,
                axis,
                roots,
                k,
                float(radius),
            )
            return KNNResult(idx, dist2, valid.bool())
        return _brute_knn(self.points, queries, self.point_ptr, query_ptr, k, radius)


def _brute_knn(points, queries, point_ptr, query_ptr, k, radius):
    """Exact batch-isolated kNN; used only for CPU/small validation inputs."""
    outputs = []
    radius2 = float(radius) ** 2
    for b in range(point_ptr.numel() - 1):
        ps, pe = point_ptr[b].item(), point_ptr[b + 1].item()
        qs, qe = query_ptr[b].item(), query_ptr[b + 1].item()
        q, p = queries[qs:qe].float(), points[ps:pe]
        dist2 = (q[:, None] - p[None]).square().sum(-1)
        take = min(k, p.shape[0])
        order = torch.argsort(dist2, dim=1, stable=True)[:, :take]
        chosen = dist2.gather(1, order)
        valid = chosen <= radius2
        idx = order + ps
        if take < k:
            pad = k - take
            idx = torch.cat(
                (
                    idx,
                    torch.zeros((q.shape[0], pad), device=idx.device, dtype=idx.dtype),
                ),
                1,
            )
            chosen = torch.cat(
                (chosen, torch.full((q.shape[0], pad), float("inf"), device=q.device)),
                1,
            )
            valid = torch.cat(
                (
                    valid,
                    torch.zeros((q.shape[0], pad), device=q.device, dtype=torch.bool),
                ),
                1,
            )
        outputs.append(
            (
                idx.masked_fill(~valid, 0),
                chosen.masked_fill(~valid, float("inf")),
                valid,
            )
        )
    return KNNResult(*(torch.cat(x, 0) for x in zip(*outputs)))


def build_kd_forest(points, point_ptr):
    return KDTree(points, point_ptr)


def knn_query(points, queries, point_ptr, query_ptr, k, radius, tree=None):
    result = (tree or KDTree(points, point_ptr)).query(
        queries, query_ptr, int(k), float(radius)
    )
    return result.index, result.distance_squared, result.valid


class _CudaSplat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, xy, ptr, h, w):
        f, q = features.float().contiguous(), xy.float().contiguous()
        out = extension().splat_forward(f, q, ptr.contiguous(), h, w)
        ctx.save_for_backward(f, q, ptr)
        ctx.h, ctx.w = h, w
        return out[0], out[1], out[2]

    @staticmethod
    def backward(ctx, grad_sum, grad_den, grad_hard):
        f, q, p = ctx.saved_tensors
        gf, _ = extension().splat_backward(
            grad_sum.contiguous(), grad_den.contiguous(), f, q, p, ctx.h, ctx.w
        )
        # The CUDA feature gradient is exact.  Re-evaluate only the small
        # coordinate-weight expression with PyTorch autograd: this avoids the
        # historical CUDA coordinate-gradient cancellation bug while keeping
        # the expensive forward accumulation and feature backward on CUDA.
        with torch.enable_grad():
            qr = q.detach().requires_grad_(True)
            sums = f.new_zeros((p.numel() - 1, f.shape[1], ctx.h, ctx.w))
            den = f.new_zeros((p.numel() - 1, 1, ctx.h, ctx.w))
            for bi in range(p.numel() - 1):
                s, e = p[bi].item(), p[bi + 1].item()
                x, y = qr[s:e, 0], qr[s:e, 1]
                x0, y0 = x.floor().long(), y.floor().long()
                for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    xx, yy = x0 + ox, y0 + oy
                    ww = (1 - (x - xx.float()).abs()) * (1 - (y - yy.float()).abs())
                    ok = (xx >= 0) & (xx < ctx.w) & (yy >= 0) & (yy < ctx.h) & (ww > 0)
                    linear = yy[ok] * ctx.w + xx[ok]
                    sums[bi].flatten(1).index_add_(
                        1, linear, (f[s:e][ok] * ww[ok, None]).T
                    )
                    den[bi, 0].flatten().index_add_(0, linear, ww[ok])
            gq = torch.autograd.grad(
                (sums * grad_sum).sum() + (den * grad_den).sum(), qr
            )[0]
        return gf, gq, None, None, None


def forward_splat_bilinear(features, xy, batch_ptr, output_hw):
    """Differentiable FP32 bilinear splat returning feature sum, weight and count."""
    h, w = map(int, output_hw)
    if features.is_cuda and extension() is not None:
        return _CudaSplat.apply(features, xy, batch_ptr, h, w)
    b, c = batch_ptr.numel() - 1, features.shape[-1]
    sums = features.new_zeros((b, c, h, w), dtype=torch.float32)
    weights = features.new_zeros((b, 1, h, w), dtype=torch.float32)
    hard = torch.zeros((b, 1, h, w), device=features.device, dtype=torch.int32)
    for bi in range(b):
        s, e = batch_ptr[bi].item(), batch_ptr[bi + 1].item()
        p, f = xy[s:e].float(), features[s:e].float()
        x, y = p[:, 0], p[:, 1]
        x0, y0 = x.floor().long(), y.floor().long()
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx, yy = x0 + ox, y0 + oy
            ww = (1 - (x - xx.float()).abs()) * (1 - (y - yy.float()).abs())
            ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h) & (ww > 0)
            linear = yy[ok] * w + xx[ok]
            sums[bi].flatten(1).index_add_(1, linear, (f[ok] * ww[ok, None]).T)
            weights[bi, 0].flatten().index_add_(0, linear, ww[ok])
            hard[bi, 0].flatten().index_add_(
                0, linear, torch.ones_like(linear, dtype=torch.int32)
            )
    return sums, weights, hard
