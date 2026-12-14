// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"

namespace {

template <typename T>
__global__ void axpby_kernel(const T* __restrict__ x, const T* __restrict__ y, T* __restrict__ out, float a, float b,
                             int64_t n) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = static_cast<T>(a * static_cast<float>(x[i]) + b * static_cast<float>(y[i]));
  }
}

__global__ void arch_kernel(int32_t* out) {
#if defined(__CUDA_ARCH__)
  out[0] = __CUDA_ARCH__;
#if defined(__CUDA_ARCH_SPECIFIC__)
  out[1] = __CUDA_ARCH_SPECIFIC__;
#else
  out[1] = 0;
#endif
#endif
}

at::Tensor skeleton_axpby(const at::Tensor& x, const at::Tensor& y, double a, double b) {
  Q36_CHECK_INPUT(x);
  Q36_CHECK_INPUT(y);
  TORCH_CHECK(x.sizes() == y.sizes(), "x and y must have the same shape");
  TORCH_CHECK(x.scalar_type() == y.scalar_type(), "x and y must have the same dtype");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto out = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return out;
  const int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 4 * q36_ops::sm_count(x)));
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "skeleton_axpby", [&] {
    axpby_kernel<scalar_t><<<blocks, threads, 0, q36_ops::stream_for(x)>>>(
        x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), static_cast<float>(a),
        static_cast<float>(b), n);
  });
  Q36_CUDA_CHECK(cudaGetLastError());
  return out;
}

at::Tensor skeleton_arch(const at::Tensor& x) {
  Q36_CHECK_CUDA_TENSOR(x);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto out = at::zeros({2}, x.options().dtype(at::kInt));
  arch_kernel<<<1, 1, 0, q36_ops::stream_for(x)>>>(out.data_ptr<int32_t>());
  Q36_CUDA_CHECK(cudaGetLastError());
  return out;
}

}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("skeleton_axpby", &skeleton_axpby);
  m.impl("skeleton_arch", &skeleton_arch);
}
