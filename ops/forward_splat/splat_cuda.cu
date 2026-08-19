#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
__device__ int batch_of(int i, const int64_t *p, int b) {
  int x = 0;
  while (x + 1 < b && i >= p[x + 1])
    ++x;
  return x;
}
__global__ void sfwd(const float *f, const float *xy, const int64_t *ptr, int n,
                     int b, int c, int h, int w, float *sum, float *den,
                     int *hard) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int bi = batch_of(i, ptr, b);
  float x = xy[2 * i], y = xy[2 * i + 1];
  int x0 = floorf(x), y0 = floorf(y);
  for (int oy = 0; oy < 2; oy++)
    for (int ox = 0; ox < 2; ox++) {
      int xx = x0 + ox, yy = y0 + oy;
      if (xx < 0 || xx >= w || yy < 0 || yy >= h)
        continue;
      float ww = fmaxf(0, 1 - fabsf(x - xx)) * fmaxf(0, 1 - fabsf(y - yy));
      if (!ww)
        continue;
      int pix = ((bi * h + yy) * w + xx);
      atomicAdd(den + pix, ww);
      atomicAdd(hard + pix, 1);
      for (int k = 0; k < c; k++)
        atomicAdd(sum + ((bi * c + k) * h + yy) * w + xx, f[i * c + k] * ww);
    }
}
__global__ void sbwd(const float *gs, const float *gd, const float *f,
                     const float *xy, const int64_t *ptr, int n, int b, int c,
                     int h, int w, float *gf, float *gxy) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int bi = batch_of(i, ptr, b);
  float x = xy[2 * i], y = xy[2 * i + 1];
  int x0 = floorf(x), y0 = floorf(y), gx = 0, gy = 0;
  for (int oy = 0; oy < 2; oy++)
    for (int ox = 0; ox < 2; ox++) {
      int xx = x0 + ox, yy = y0 + oy;
      if (xx < 0 || xx >= w || yy < 0 || yy >= h)
        continue;
      float ax = 1 - fabsf(x - xx), ay = 1 - fabsf(y - yy);
      if (ax <= 0 || ay <= 0)
        continue;
      float ww = ax * ay, dx = (x >= xx ? -1 : 1) * ay,
            dy = (y >= yy ? -1 : 1) * ax;
      int pix = ((bi * h + yy) * w + xx);
      float dot = gd[pix];
      for (int k = 0; k < c; k++) {
        float g = gs[((bi * c + k) * h + yy) * w + xx];
        gf[i * c + k] += g * ww;
        dot += g * f[i * c + k];
      }
      gx += dot * dx;
      gy += dot * dy;
    }
  gxy[2 * i] = gx;
  gxy[2 * i + 1] = gy;
}
std::vector<torch::Tensor> splat_forward_cuda(torch::Tensor f, torch::Tensor xy,
                                              torch::Tensor ptr, int64_t h,
                                              int64_t w) {
  auto opt = f.options().dtype(torch::kFloat);
  auto sum = torch::zeros({ptr.size(0) - 1, f.size(1), h, w}, opt);
  auto den = torch::zeros({ptr.size(0) - 1, 1, h, w}, opt);
  auto hard =
      torch::zeros({ptr.size(0) - 1, 1, h, w}, f.options().dtype(torch::kInt));
  at::cuda::CUDAGuard device_guard(f.device());
  sfwd<<<(f.size(0) + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      f.data_ptr<float>(), xy.data_ptr<float>(), ptr.data_ptr<int64_t>(),
      f.size(0), ptr.size(0) - 1, f.size(1), h, w, sum.data_ptr<float>(),
      den.data_ptr<float>(), hard.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {sum, den, hard};
}
std::vector<torch::Tensor>
splat_backward_cuda(torch::Tensor gs, torch::Tensor gd, torch::Tensor f,
                    torch::Tensor xy, torch::Tensor ptr, int64_t h, int64_t w) {
  auto gf = torch::zeros_like(f);
  auto gx = torch::zeros_like(xy);
  at::cuda::CUDAGuard device_guard(f.device());
  sbwd<<<(f.size(0) + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      gs.data_ptr<float>(), gd.data_ptr<float>(), f.data_ptr<float>(),
      xy.data_ptr<float>(), ptr.data_ptr<int64_t>(), f.size(0), ptr.size(0) - 1,
      f.size(1), h, w, gf.data_ptr<float>(), gx.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gf, gx};
}
