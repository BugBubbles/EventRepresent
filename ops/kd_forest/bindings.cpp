#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

std::vector<torch::Tensor>
kd_build_cuda(torch::Tensor points, torch::Tensor point_ptr);

std::vector<torch::Tensor>
kd_query_cuda(torch::Tensor points, torch::Tensor queries,
            torch::Tensor query_ptr, torch::Tensor node_point,
            torch::Tensor left, torch::Tensor right, torch::Tensor axis,
            torch::Tensor roots, int64_t k, double radius);

namespace {

struct BatchBuilder {
  const float *points;
  std::vector<int64_t> &order;
  int64_t *node_point;
  int64_t *left;
  int64_t *right;
  int8_t *axis;
  int64_t &next_node;

  int choose_axis(int64_t begin, int64_t end, int depth) const {
    if (end - begin <= 1) {
      return depth % 3;
    }

    float lo[3] = {std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::infinity()};
    float hi[3] = {-std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity()};

    for (int64_t i = begin; i < end; ++i) {
      const int64_t p = order[i];
      for (int d = 0; d < 3; ++d) {
        const float v = points[3 * p + d];
        lo[d] = std::min(lo[d], v);
        hi[d] = std::max(hi[d], v);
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

  int64_t build(int64_t begin, int64_t end, int depth) {
    if (begin >= end) {
      return -1;
    }

    const int split_axis = choose_axis(begin, end, depth);
    const int64_t middle = begin + (end - begin) / 2;

    std::nth_element(order.begin() + begin, order.begin() + middle,
                     order.begin() + end, [&](int64_t a, int64_t b) {
                       const float va = points[3 * a + split_axis];
                       const float vb = points[3 * b + split_axis];
                       if (va < vb) {
                         return true;
                       }
                       if (va > vb) {
                         return false;
                       }
                       return a < b;
                     });

    const int64_t node = next_node++;
    node_point[node] = order[middle];
    axis[node] = static_cast<int8_t>(split_axis);
    left[node] = build(begin, middle, depth + 1);
    right[node] = build(middle + 1, end, depth + 1);
    return node;
  }
};

void validate_point_ptr(const int64_t *ptr, int64_t n, int64_t point_count) {
  TORCH_CHECK(n >= 2, "point_ptr must have shape [B + 1] with B >= 1");
  TORCH_CHECK(ptr[0] == 0, "point_ptr[0] must be 0");
  for (int64_t i = 0; i + 1 < n; ++i) {
    TORCH_CHECK(ptr[i] <= ptr[i + 1], "point_ptr must be nondecreasing");
  }
  TORCH_CHECK(ptr[n - 1] == point_count,
              "point_ptr[-1] must equal points.size(0)");
}

std::vector<torch::Tensor> kd_build_cpu(torch::Tensor points,
                                        torch::Tensor point_ptr) {
  auto points_cpu = points.detach().contiguous();
  auto point_ptr_cpu = point_ptr.detach().contiguous();

  const int64_t point_count = points_cpu.size(0);
  const int64_t batch_count = point_ptr_cpu.numel() - 1;
  const float *point_data = points_cpu.data_ptr<float>();
  const int64_t *ptr_data = point_ptr_cpu.data_ptr<int64_t>();

  validate_point_ptr(ptr_data, point_ptr_cpu.numel(), point_count);
  for (int64_t i = 0; i < point_count * 3; ++i) {
    TORCH_CHECK(std::isfinite(point_data[i]),
                "points must contain only finite coordinates");
  }

  const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
  const auto i8 = torch::TensorOptions().dtype(torch::kInt8).device(torch::kCPU);

  auto node_point = torch::empty({point_count}, i64);
  auto left = torch::full({point_count}, -1, i64);
  auto right = torch::full({point_count}, -1, i64);
  auto axis = torch::empty({point_count}, i8);
  auto roots = torch::full({batch_count}, -1, i64);

  int64_t *node_point_data = node_point.data_ptr<int64_t>();
  int64_t *left_data = left.data_ptr<int64_t>();
  int64_t *right_data = right.data_ptr<int64_t>();
  int8_t *axis_data = axis.data_ptr<int8_t>();
  int64_t *root_data = roots.data_ptr<int64_t>();

  int64_t next_node = 0;
  for (int64_t b = 0; b < batch_count; ++b) {
    const int64_t begin = ptr_data[b];
    const int64_t end = ptr_data[b + 1];
    std::vector<int64_t> order(static_cast<size_t>(end - begin));
    std::iota(order.begin(), order.end(), begin);

    BatchBuilder builder{point_data, order,     node_point_data, left_data,
                         right_data, axis_data, next_node};
    root_data[b] = builder.build(0, end - begin, 0);
  }

  TORCH_CHECK(next_node == point_count, "internal KD-tree build error");
  return {node_point, left, right, axis, roots};
}

} // namespace

std::vector<torch::Tensor> kd_build(torch::Tensor points,
                                    torch::Tensor point_ptr) {
  TORCH_CHECK(points.scalar_type() == torch::kFloat32,
              "points must be float32");
  TORCH_CHECK(points.dim() == 2 && points.size(1) == 3,
              "points must have shape [P, 3]");
  TORCH_CHECK(point_ptr.scalar_type() == torch::kInt64,
              "point_ptr must be int64");
  TORCH_CHECK(point_ptr.dim() == 1, "point_ptr must be one-dimensional");
  TORCH_CHECK(point_ptr.numel() >= 2,
              "point_ptr must have shape [B + 1] with B >= 1");
  TORCH_CHECK(points.device() == point_ptr.device(),
              "points and point_ptr must be on the same device");

  if (points.is_cuda()) {
    return kd_build_cuda(points.contiguous(), point_ptr.contiguous());
  }
  return kd_build_cpu(points, point_ptr);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("build", &kd_build,
        "Build a batched 3D KD-tree without changing input device");
  m.def("query", &kd_query_cuda,
        "Exact radius-bounded batched KD-tree neighbor query (CUDA)");
}
