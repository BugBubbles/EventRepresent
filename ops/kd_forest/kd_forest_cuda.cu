#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int kMaxK = 16;
constexpr int kMaxStack = 96;

__device__ __forceinline__ bool candidate_is_better(float distance,
                                                    int64_t point_index,
                                                    float current_distance,
                                                    int64_t current_index) {
  return distance < current_distance ||
         (distance == current_distance && point_index < current_index);
}

__device__ __forceinline__ int
find_batch(int64_t query_index, const int64_t *query_ptr, int batch_count) {
  int lo = 0;
  int hi = batch_count;
  while (lo + 1 < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (query_index >= query_ptr[mid]) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}



constexpr int kMaxBuildStack = 64;

__device__ __forceinline__ bool point_less(const float *points, int64_t a,
                                            int64_t b, int axis) {
  const float va = points[3 * a + axis];
  const float vb = points[3 * b + axis];
  return va < vb || (va == vb && a < b);
}

__device__ int choose_split_axis(const float *points, const int64_t *order,
                                 int64_t begin, int64_t end, int depth) {
  if (end - begin <= 1) {
    return depth % 3;
  }
  float lo[3] = {INFINITY, INFINITY, INFINITY};
  float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (int64_t i = begin; i < end; ++i) {
    const int64_t p = order[i];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const float v = points[3 * p + d];
      lo[d] = fminf(lo[d], v);
      hi[d] = fmaxf(hi[d], v);
    }
  }
  const float sx = hi[0] - lo[0];
  const float sy = hi[1] - lo[1];
  const float sz = hi[2] - lo[2];
  if (sy > sx && sy >= sz) {
    return 1;
  }
  if (sz > sx && sz > sy) {
    return 2;
  }
  return 0;
}

__device__ int64_t median_of_three_position(const float *points,
                                             const int64_t *order,
                                             int64_t a, int64_t b, int64_t c,
                                             int axis) {
  const int64_t pa = order[a];
  const int64_t pb = order[b];
  const int64_t pc = order[c];
  if (point_less(points, pa, pb, axis)) {
    if (point_less(points, pb, pc, axis)) return b;
    return point_less(points, pa, pc, axis) ? c : a;
  }
  if (point_less(points, pa, pc, axis)) return a;
  return point_less(points, pb, pc, axis) ? c : b;
}

__device__ int64_t partition_order(const float *points, int64_t *order,
                                   int64_t begin, int64_t end,
                                   int64_t pivot_position, int axis) {
  const int64_t pivot_point = order[pivot_position];
  const int64_t last = end - 1;
  const int64_t temporary = order[pivot_position];
  order[pivot_position] = order[last];
  order[last] = temporary;

  int64_t store = begin;
  for (int64_t i = begin; i < last; ++i) {
    if (point_less(points, order[i], pivot_point, axis)) {
      const int64_t value = order[store];
      order[store] = order[i];
      order[i] = value;
      ++store;
    }
  }
  order[last] = order[store];
  order[store] = pivot_point;
  return store;
}

__device__ void select_median(const float *points, int64_t *order,
                              int64_t begin, int64_t end, int64_t target,
                              int axis) {
  int64_t lo = begin;
  int64_t hi = end;
  while (hi - lo > 1) {
    const int64_t middle = lo + (hi - lo) / 2;
    const int64_t pivot = median_of_three_position(
        points, order, lo, middle, hi - 1, axis);
    const int64_t placed = partition_order(points, order, lo, hi, pivot, axis);
    if (placed == target) {
      return;
    }
    if (target < placed) {
      hi = placed;
    } else {
      lo = placed + 1;
    }
  }
}

__global__ void kd_build_kernel(
    const float *__restrict__ points, const int64_t *__restrict__ point_ptr,
    int batch_count, int64_t *__restrict__ order,
    int64_t *__restrict__ node_point, int64_t *__restrict__ left,
    int64_t *__restrict__ right, int8_t *__restrict__ axis,
    int64_t *__restrict__ roots) {
  const int batch = blockIdx.x * blockDim.x + threadIdx.x;
  if (batch >= batch_count) {
    return;
  }

  int64_t begin = point_ptr[batch];
  int64_t end = point_ptr[batch + 1];
  if (begin >= end) {
    roots[batch] = -1;
    return;
  }

  int64_t stack_begin[kMaxBuildStack];
  int64_t stack_end[kMaxBuildStack];
  int64_t stack_parent[kMaxBuildStack];
  int stack_depth[kMaxBuildStack];
  int8_t stack_side[kMaxBuildStack];
  int stack_size = 0;

  int64_t parent = -1;
  int depth = 0;
  int8_t side = 0; // -1 left, +1 right, 0 root

  while (true) {
    if (begin < end) {
      const int split_axis = choose_split_axis(points, order, begin, end, depth);
      const int64_t middle = begin + (end - begin) / 2;
      select_median(points, order, begin, end, middle, split_axis);

      node_point[middle] = order[middle];
      axis[middle] = static_cast<int8_t>(split_axis);
      if (parent < 0) {
        roots[batch] = middle;
      } else if (side < 0) {
        left[parent] = middle;
      } else {
        right[parent] = middle;
      }

      // Balanced median splits keep the DFS stack logarithmic in point count.
      if (middle + 1 < end) {
        if (stack_size < kMaxBuildStack) {
          stack_begin[stack_size] = middle + 1;
          stack_end[stack_size] = end;
          stack_parent[stack_size] = middle;
          stack_depth[stack_size] = depth + 1;
          stack_side[stack_size] = 1;
          ++stack_size;
        }
      }
      if (begin < middle) {
        end = middle;
        parent = middle;
        depth += 1;
        side = -1;
        continue;
      }
    }

    if (stack_size == 0) {
      return;
    }
    --stack_size;
    begin = stack_begin[stack_size];
    end = stack_end[stack_size];
    parent = stack_parent[stack_size];
    depth = stack_depth[stack_size];
    side = stack_side[stack_size];
  }
}

__global__ void kd_query_kernel(
    const float *__restrict__ points, const float *__restrict__ queries,
    const int64_t *__restrict__ query_ptr,
    const int64_t *__restrict__ node_point, const int64_t *__restrict__ left,
    const int64_t *__restrict__ right, const int8_t *__restrict__ axis,
    const int64_t *__restrict__ roots, int64_t query_count, int batch_count,
    int k, float radius_squared, int64_t *__restrict__ out_index,
    float *__restrict__ out_distance, uint8_t *__restrict__ out_valid) {
  const int64_t qi =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (qi >= query_count) {
    return;
  }

  float best_distance[kMaxK];
  int64_t best_index[kMaxK];
#pragma unroll
  for (int i = 0; i < kMaxK; ++i) {
    best_distance[i] = INFINITY;
    best_index[i] = 0;
  }

  const float qx = queries[3 * qi];
  const float qy = queries[3 * qi + 1];
  const float qz = queries[3 * qi + 2];
  const float query_coordinate[3] = {qx, qy, qz};

  const int batch = find_batch(qi, query_ptr, batch_count);
  int64_t node = roots[batch];
  int64_t stack[kMaxStack];
  int stack_size = 0;

  while (node >= 0) {
    const int64_t pi = node_point[node];
    const float px = points[3 * pi];
    const float py = points[3 * pi + 1];
    const float pz = points[3 * pi + 2];
    const float dx = px - qx;
    const float dy = py - qy;
    const float dz = pz - qz;
    const float distance = dx * dx + dy * dy + dz * dz;

    if (isfinite(distance) && distance <= radius_squared &&
        candidate_is_better(distance, pi, best_distance[k - 1],
                            best_index[k - 1])) {
      int position = k - 1;
      while (position > 0 &&
             candidate_is_better(distance, pi, best_distance[position - 1],
                                 best_index[position - 1])) {
        best_distance[position] = best_distance[position - 1];
        best_index[position] = best_index[position - 1];
        --position;
      }
      best_distance[position] = distance;
      best_index[position] = pi;
    }

    const int split_axis = static_cast<int>(axis[node]);
    const float split_value = points[3 * pi + split_axis];
    const float delta = query_coordinate[split_axis] - split_value;

    const int64_t near_child = delta <= 0.0f ? left[node] : right[node];
    const int64_t far_child = delta <= 0.0f ? right[node] : left[node];
    const float current_limit = fminf(radius_squared, best_distance[k - 1]);

    if (far_child >= 0 && delta * delta <= current_limit) {
      // A balanced median tree has logarithmic depth. kMaxStack=96 is
      // deliberately larger than the maximum practical tensor tree depth.
      if (stack_size < kMaxStack) {
        stack[stack_size++] = far_child;
      }
    }

    if (near_child >= 0) {
      node = near_child;
    } else if (stack_size > 0) {
      node = stack[--stack_size];
    } else {
      node = -1;
    }
  }

  for (int i = 0; i < k; ++i) {
    const int64_t output = qi * k + i;
    const bool valid = isfinite(best_distance[i]);
    out_index[output] = best_index[i];
    out_distance[output] = best_distance[i];
    out_valid[output] = static_cast<uint8_t>(valid);
  }
}

void check_cuda_contiguous(const torch::Tensor &tensor, const char *name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_same_device(const torch::Tensor &reference,
                       const torch::Tensor &tensor, const char *name) {
  TORCH_CHECK(tensor.device() == reference.device(), name,
              " must be on the same CUDA device as points");
}

} // namespace


std::vector<torch::Tensor>
kd_build_cuda(torch::Tensor points, torch::Tensor point_ptr) {
  TORCH_CHECK(points.is_cuda(), "points must be CUDA");
  TORCH_CHECK(point_ptr.is_cuda(), "point_ptr must be CUDA");
  TORCH_CHECK(points.device() == point_ptr.device(),
              "points and point_ptr must be on the same CUDA device");
  TORCH_CHECK(points.scalar_type() == torch::kFloat32,
              "points must be float32");
  TORCH_CHECK(point_ptr.scalar_type() == torch::kInt64,
              "point_ptr must be int64");

  const int64_t point_count = points.size(0);
  const int batch_count = static_cast<int>(point_ptr.numel() - 1);
  auto i64 = points.options().dtype(torch::kInt64);
  auto i8 = points.options().dtype(torch::kInt8);

  auto order = torch::arange(point_count, i64);
  auto node_point = torch::empty({point_count}, i64);
  auto left = torch::full({point_count}, -1, i64);
  auto right = torch::full({point_count}, -1, i64);
  auto axis = torch::empty({point_count}, i8);
  auto roots = torch::full({batch_count}, -1, i64);

  if (point_count == 0) {
    return {node_point, left, right, axis, roots};
  }

  at::cuda::CUDAGuard device_guard(points.device());
  constexpr int threads = 64;
  const int blocks = (batch_count + threads - 1) / threads;
  kd_build_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      points.data_ptr<float>(), point_ptr.data_ptr<int64_t>(), batch_count,
      order.data_ptr<int64_t>(), node_point.data_ptr<int64_t>(),
      left.data_ptr<int64_t>(), right.data_ptr<int64_t>(),
      axis.data_ptr<int8_t>(), roots.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {node_point, left, right, axis, roots};
}

std::vector<torch::Tensor>
kd_query_cuda(torch::Tensor points, torch::Tensor queries,
            torch::Tensor query_ptr, torch::Tensor node_point,
            torch::Tensor left, torch::Tensor right, torch::Tensor axis,
            torch::Tensor roots, int64_t k, double radius) {
  check_cuda_contiguous(points, "points");
  check_cuda_contiguous(queries, "queries");
  check_cuda_contiguous(query_ptr, "query_ptr");
  check_cuda_contiguous(node_point, "node_point");
  check_cuda_contiguous(left, "left");
  check_cuda_contiguous(right, "right");
  check_cuda_contiguous(axis, "axis");
  check_cuda_contiguous(roots, "roots");

  check_same_device(points, queries, "queries");
  check_same_device(points, query_ptr, "query_ptr");
  check_same_device(points, node_point, "node_point");
  check_same_device(points, left, "left");
  check_same_device(points, right, "right");
  check_same_device(points, axis, "axis");
  check_same_device(points, roots, "roots");

  TORCH_CHECK(points.scalar_type() == torch::kFloat32 &&
                  queries.scalar_type() == torch::kFloat32,
              "points and queries must be float32");
  TORCH_CHECK(query_ptr.scalar_type() == torch::kInt64 &&
                  node_point.scalar_type() == torch::kInt64 &&
                  left.scalar_type() == torch::kInt64 &&
                  right.scalar_type() == torch::kInt64 &&
                  roots.scalar_type() == torch::kInt64,
              "query_ptr, node_point, left, right, and roots must be int64");
  TORCH_CHECK(axis.scalar_type() == torch::kInt8, "axis must be int8");

  TORCH_CHECK(points.dim() == 2 && points.size(1) == 3,
              "points must have shape [P, 3]");
  TORCH_CHECK(queries.dim() == 2 && queries.size(1) == 3,
              "queries must have shape [Q, 3]");
  TORCH_CHECK(query_ptr.dim() == 1, "query_ptr must be one-dimensional");
  TORCH_CHECK(node_point.dim() == 1, "node_point must be one-dimensional");
  TORCH_CHECK(left.dim() == 1, "left must be one-dimensional");
  TORCH_CHECK(right.dim() == 1, "right must be one-dimensional");
  TORCH_CHECK(axis.dim() == 1, "axis must be one-dimensional");
  TORCH_CHECK(roots.dim() == 1, "roots must be one-dimensional");

  TORCH_CHECK(k >= 1 && k <= kMaxK, "k must be in [1, 16]");
  TORCH_CHECK(!std::isnan(radius) && radius >= 0.0,
              "radius must be nonnegative");
  TORCH_CHECK(roots.numel() >= 1, "the tree must contain at least one batch");
  TORCH_CHECK(query_ptr.numel() == roots.numel() + 1,
              "query_ptr must have shape [B + 1]");
  TORCH_CHECK(
      node_point.numel() == points.size(0) && left.numel() == points.size(0) &&
          right.numel() == points.size(0) && axis.numel() == points.size(0),
      "tree tensors must each contain one entry per point");

  auto out_index = torch::empty({queries.size(0), k},
                                queries.options().dtype(torch::kInt64));
  auto out_distance = torch::empty({queries.size(0), k}, queries.options());
  auto out_valid = torch::empty({queries.size(0), k},
                                queries.options().dtype(torch::kUInt8));

  if (queries.size(0) == 0) {
    return {out_index, out_distance, out_valid};
  }

  at::cuda::CUDAGuard device_guard(points.device());
  constexpr int threads = 256;
  const int blocks =
      static_cast<int>((queries.size(0) + threads - 1) / threads);
  const float radius_squared = static_cast<float>(radius * radius);

  kd_query_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      points.data_ptr<float>(), queries.data_ptr<float>(),
      query_ptr.data_ptr<int64_t>(), node_point.data_ptr<int64_t>(),
      left.data_ptr<int64_t>(), right.data_ptr<int64_t>(),
      axis.data_ptr<int8_t>(), roots.data_ptr<int64_t>(), queries.size(0),
      static_cast<int>(roots.numel()), static_cast<int>(k), radius_squared,
      out_index.data_ptr<int64_t>(), out_distance.data_ptr<float>(),
      out_valid.data_ptr<uint8_t>());

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_index, out_distance, out_valid};
}
