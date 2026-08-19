"""Reference and CUDA-dispatched geometric operators.

CUDA training uses an explicit KD-tree build followed by KD-tree traversal.
There is no brute-force nearest-neighbor fallback in the runtime path.
"""

from __future__ import annotations
from typing import NamedTuple
import math
import torch
from .cuda_ext import extension, kd_extension


class KDQueryResult(NamedTuple):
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
        if point_ptr.numel() < 2:
            raise ValueError("invalid point_ptr")
        if point_ptr.device != points.device:
            raise ValueError("points and point_ptr must be on the same device")
        if not point_ptr.is_cuda and (
            point_ptr[0].item() != 0 or point_ptr[-1].item() != points.shape[0]
        ):
            raise ValueError("invalid point_ptr")

        self.points = points.contiguous()
        self.point_ptr = point_ptr.contiguous()
        self._native_ext = None

        if points.is_cuda:
            ext = kd_extension()
            if ext is None:
                raise RuntimeError(
                    "CUDA KD-tree inputs require the native kd_forest extension; "
                    "no brute-force fallback is permitted in CUDA training"
                )
            self._native_ext = ext
            self._tree = ext.build(self.points, self.point_ptr)
        else:
            self._tree = _build_cpu_kd_forest(self.points, self.point_ptr)

    @torch.no_grad()
    def query_neighbors(
        self, queries: torch.Tensor, query_ptr: torch.Tensor, count: int, radius: float
    ) -> KDQueryResult:
        """Query up to ``count`` closest radius-bounded neighbors by KD-tree traversal."""
        if count < 1:
            raise ValueError("count must be positive")
        if query_ptr.numel() != self.point_ptr.numel():
            raise ValueError("query_ptr must describe the same batch count")
        if query_ptr.device != self.points.device or queries.device != self.points.device:
            raise ValueError("queries, query_ptr, and KD-tree points must share a device")
        if not query_ptr.is_cuda and query_ptr[-1].item() != queries.shape[0]:
            raise ValueError("query_ptr must describe all queries")

        node_point, left, right, axis, roots = self._tree
        if self.points.is_cuda:
            idx, dist2, valid = self._native_ext.query(
                self.points,
                queries.float().contiguous(),
                query_ptr.contiguous(),
                node_point,
                left,
                right,
                axis,
                roots,
                int(count),
                float(radius),
            )
            return KDQueryResult(idx, dist2, valid.bool())

        return _query_cpu_kd_forest(
            self.points,
            queries.float().contiguous(),
            query_ptr,
            node_point,
            left,
            right,
            axis,
            roots,
            int(count),
            float(radius),
        )


def _build_cpu_kd_forest(points: torch.Tensor, point_ptr: torch.Tensor):
    """Small CPU reference KD-tree builder used by backend-independent tests."""
    point_count = points.shape[0]
    batch_count = point_ptr.numel() - 1
    node_point = torch.empty(point_count, dtype=torch.int64)
    left = torch.full((point_count,), -1, dtype=torch.int64)
    right = torch.full((point_count,), -1, dtype=torch.int64)
    axis = torch.empty(point_count, dtype=torch.int8)
    roots = torch.full((batch_count,), -1, dtype=torch.int64)
    values = points.detach().cpu().tolist()

    def choose_axis(order, depth):
        if len(order) <= 1:
            return depth % 3
        spans = []
        for dim in range(3):
            coordinate = [values[index][dim] for index in order]
            spans.append(max(coordinate) - min(coordinate))
        if spans[1] > spans[0] and spans[1] >= spans[2]:
            return 1
        if spans[2] > spans[0] and spans[2] > spans[1]:
            return 2
        return 0

    def build(order, depth):
        if not order:
            return -1
        split_axis = choose_axis(order, depth)
        order.sort(key=lambda index: (values[index][split_axis], index))
        middle = len(order) // 2
        point_index = order[middle]
        # CPU reference nodes use point indices as stable node slots. The tree
        # arrays are independent of the original event ordering through node_point.
        node = point_index
        node_point[node] = point_index
        axis[node] = split_axis
        left[node] = build(order[:middle], depth + 1)
        right[node] = build(order[middle + 1 :], depth + 1)
        return node

    for batch in range(batch_count):
        begin = int(point_ptr[batch])
        end = int(point_ptr[batch + 1])
        roots[batch] = build(list(range(begin, end)), 0)

    return node_point, left, right, axis, roots


def _query_cpu_kd_forest(
    points,
    queries,
    query_ptr,
    node_point,
    left,
    right,
    axis,
    roots,
    count,
    radius,
):
    """Exact CPU KD-tree traversal used only by reference/smoke execution."""
    if count > 16:
        raise ValueError("count must be <= 16")
    radius_squared = float(radius) ** 2
    out_index = torch.zeros((queries.shape[0], count), dtype=torch.int64)
    out_distance = torch.full((queries.shape[0], count), float("inf"), dtype=torch.float32)
    out_valid = torch.zeros((queries.shape[0], count), dtype=torch.bool)

    point_values = points.detach().cpu().tolist()
    query_values = queries.detach().cpu().tolist()
    batch_count = roots.numel()

    for batch in range(batch_count):
        q_begin = int(query_ptr[batch])
        q_end = int(query_ptr[batch + 1])
        root = int(roots[batch])
        for qi in range(q_begin, q_end):
            query = query_values[qi]
            best = []
            stack = []
            node = root
            while node >= 0:
                point_index = int(node_point[node])
                point = point_values[point_index]
                dx = point[0] - query[0]
                dy = point[1] - query[1]
                dz = point[2] - query[2]
                distance = dx * dx + dy * dy + dz * dz
                if math.isfinite(distance) and distance <= radius_squared:
                    candidate = (distance, point_index)
                    insertion = 0
                    while insertion < len(best) and best[insertion] <= candidate:
                        insertion += 1
                    best.insert(insertion, candidate)
                    if len(best) > count:
                        best.pop()

                split_axis = int(axis[node])
                delta = query[split_axis] - point[split_axis]
                near_child = int(left[node] if delta <= 0.0 else right[node])
                far_child = int(right[node] if delta <= 0.0 else left[node])
                worst = best[-1][0] if len(best) == count else float("inf")
                current_limit = min(radius_squared, worst)
                if far_child >= 0 and delta * delta <= current_limit:
                    stack.append(far_child)
                if near_child >= 0:
                    node = near_child
                elif stack:
                    node = stack.pop()
                else:
                    node = -1

            for offset, (distance, point_index) in enumerate(best):
                out_index[qi, offset] = point_index
                out_distance[qi, offset] = distance
                out_valid[qi, offset] = True

    return KDQueryResult(out_index, out_distance, out_valid)


def build_kd_forest(points, point_ptr):
    return KDTree(points, point_ptr)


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
        gq = None
        if ctx.needs_input_grad[1]:
            # Coordinate gradients are only needed by explicit geometry-learning
            # callers. TESPEC splats observed event coordinates, which never
            # require grad, so the training hot path avoids this Python/device
            # synchronization-heavy reference derivative entirely.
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
    if features.is_cuda:
        ext = extension()
        if ext is None:
            raise RuntimeError(
                "CUDA splat inputs require the native forward_splat extension; "
                "reference fallback is disabled for CUDA training"
            )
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
