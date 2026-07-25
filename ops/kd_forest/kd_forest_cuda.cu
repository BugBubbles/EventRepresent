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

__global__ void kd_knn_kernel(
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
kd_knn_cuda(torch::Tensor points, torch::Tensor queries,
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

  kd_knn_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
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
