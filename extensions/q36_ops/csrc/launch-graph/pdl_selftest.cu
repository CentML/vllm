// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"
#include "q36_ops/pdl.cuh"

namespace q36_ops {
namespace {

__global__ void pdl_step_kernel(const float* __restrict__ x, float* __restrict__ y, int n,
                                const float* __restrict__ w, int nw, int prologue) {
  float acc = 0.0f;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < prologue; ++k) acc += __ldg(w + (tid + k * 4099) % nw);
  pdl_wait_trigger();
  for (int i = tid; i < n; i += gridDim.x * blockDim.x) {
    float v = __ldcg(x + i) + 1.0f;
    if (acc == 1.2345e30f) v += 1.0f;
    y[i] = v;
  }
}

__global__ void pdl_rider_p_kernel(const int* __restrict__ seed, int* __restrict__ a, int it) {
  pdl_wait();
  if (threadIdx.x == 0) a[0] = __ldcg(seed) + it;
  pdl_trigger();
}

__global__ void pdl_rider_q_kernel(const int* __restrict__ a, int* __restrict__ b) {
  pdl_wait();

  pdl_trigger();
  if (threadIdx.x == 0) {
    int v = __ldcg(a);

    for (int k = 0; k < 64; ++k) v = __shfl_sync(0xffffffffu, v, 0);
    b[0] = 2 * v;
  }
}

__global__ void pdl_rider_r_kernel(const int* __restrict__ seed, const int* __restrict__ a,
                                   const int* __restrict__ b, int* __restrict__ ok, int it) {
  const int early_a = __ldcg(a);
  pdl_wait();
  if (threadIdx.x == 0) {
    const int want = __ldcg(seed) + it;
    ok[it] = (early_a == want && __ldcg(b) == 2 * want) ? 1 : 0;
  }
  pdl_trigger();
}

}

at::Tensor graph_pdl_chain(const at::Tensor& x, int64_t n_kernels, bool pdl, int64_t ctas, int64_t prologue) {
  Q36_CHECK_INPUT(x);
  Q36_CHECK_DTYPE(x, at::kFloat);
  TORCH_CHECK(n_kernels >= 1, "n_kernels >= 1");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor bufs[2] = {at::empty_like(x), at::empty_like(x)};
  const int n = static_cast<int>(x.numel());
  const int grid = static_cast<int>(ctas > 0 ? ctas : std::max(1, std::min(sm_count(x), (n + 255) / 256)));
  cudaStream_t s = stream_for(x);
  const float* src = x.data_ptr<float>();
  for (int64_t i = 0; i < n_kernels; ++i) {
    float* dst = bufs[i & 1].data_ptr<float>();
    Q36_CUDA_CHECK(Launch::pdl_if(pdl, dim3(grid), dim3(256), 0, s)(pdl_step_kernel, src, dst, n,
                                                                    x.data_ptr<float>(), n,
                                                                    static_cast<int>(prologue)));
    src = dst;
  }
  return bufs[(n_kernels - 1) & 1];
}

at::Tensor graph_pdl_rider(const at::Tensor& seed, int64_t n_iters) {
  Q36_CHECK_INPUT(seed);
  Q36_CHECK_DTYPE(seed, at::kInt);
  const c10::cuda::CUDAGuard guard(seed.device());
  auto opts = seed.options();
  at::Tensor a = at::zeros({1}, opts), b = at::zeros({1}, opts), ok = at::zeros({n_iters}, opts);
  cudaStream_t s = stream_for(seed);
  for (int64_t it = 0; it < n_iters; ++it) {
    const int i = static_cast<int>(it);
    Q36_CUDA_CHECK(Launch::pdl(dim3(1), dim3(32), 0, s)(pdl_rider_p_kernel, seed.data_ptr<int>(),
                                                         a.data_ptr<int>(), i));
    Q36_CUDA_CHECK(Launch::pdl(dim3(1), dim3(32), 0, s)(pdl_rider_q_kernel, a.data_ptr<int>(), b.data_ptr<int>()));
    Q36_CUDA_CHECK(Launch::pdl(dim3(1), dim3(32), 0, s)(pdl_rider_r_kernel, seed.data_ptr<int>(),
                                                         a.data_ptr<int>(), b.data_ptr<int>(), ok.data_ptr<int>(),
                                                         i));
  }
  return ok;
}

void graph_pdl_set_override(int64_t v) { set_pdl_override(static_cast<int>(v)); }

bool graph_pdl_enabled() { return pdl_enabled(); }

}
