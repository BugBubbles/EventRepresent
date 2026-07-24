#include <torch/extension.h>
std::vector<torch::Tensor> splat_forward_cuda(torch::Tensor feat,
                                              torch::Tensor xy,
                                              torch::Tensor ptr, int64_t h,
                                              int64_t w);
std::vector<torch::Tensor>
splat_backward_cuda(torch::Tensor grad_sum, torch::Tensor grad_weight,
                    torch::Tensor feat, torch::Tensor xy, torch::Tensor ptr,
                    int64_t h, int64_t w);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("splat_forward", &splat_forward_cuda);
  m.def("splat_backward", &splat_backward_cuda);
}
