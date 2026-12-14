// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp4.h>

#include "q36k/launch.cuh"
#include "q36k/mxfp8_device.cuh"

namespace q36_ops::mg::mxfp4 {
namespace {

struct Params {
  const __nv_bfloat16* x;
  uint8_t* q;
  uint8_t* sf;
  int64_t rows, k;
};

__device__ __forceinline__ float e2m1_abs(uint32_t c) {
  const uint32_t e = c >> 1, m = c & 1;
  return e == 0 ? 0.5f * static_cast<float>(m) : static_cast<float>(2u + m) * static_cast<float>(1u << e) * 0.25f;
}

__device__ __forceinline__ uint32_t pack8(const float* v, float inv) {
  uint32_t out = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_fp4x2_storage_t b =
        __nv_cvt_float2_to_fp4x2(make_float2(v[2 * i] * inv, v[2 * i + 1] * inv), __NV_E2M1, cudaRoundNearest);
    out |= static_cast<uint32_t>(b) << (8 * i);
  }
  return out;
}

__device__ __forceinline__ float sse8(const float* v, uint32_t packed, float scale) {
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t c = (packed >> (4 * j)) & 15u;
    const float d = e2m1_abs(c & 7u) * scale;
    const float e = v[j] - ((c & 8u) ? -d : d);
    s = fmaf(e, e, s);
  }
  return s;
}

__device__ __forceinline__ float ue8m0_scale(uint32_t s) { return __uint_as_float(s << 23); }

__global__ void __launch_bounds__(256) prep_kernel(Params p) {
  const int64_t chunks_per_row = p.k / 8;
  const int64_t total = p.rows * chunks_per_row;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int lane = threadIdx.x & 31;
  const int64_t warp_base0 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) - lane;
  for (int64_t base = warp_base0; base < total; base += stride) {
    const int64_t t = base + lane;
    const bool valid = t < total;
    float vals[8] = {};
    float amax = 0.f;
    int64_t row = 0, chunk = 0;
    if (valid) {
      chunk = t % chunks_per_row;
      row = t / chunks_per_row;
      const uint4 raw = *reinterpret_cast<const uint4*>(p.x + row * p.k + chunk * 8);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t s_hi = q36k::mxfp8::float_to_ue8m0(amax / 6.0f);
    const uint32_t s_lo = s_hi > 1 ? s_hi - 1 : s_hi;
    const uint32_t q_hi = pack8(vals, q36k::mxfp8::ue8m0_to_inv_scale(s_hi));
    const uint32_t q_lo = pack8(vals, q36k::mxfp8::ue8m0_to_inv_scale(s_lo));
    float e_hi = sse8(vals, q_hi, ue8m0_scale(s_hi));
    float e_lo = sse8(vals, q_lo, ue8m0_scale(s_lo));
    e_hi += __shfl_xor_sync(0xffffffffu, e_hi, 1);
    e_lo += __shfl_xor_sync(0xffffffffu, e_lo, 1);
    e_hi += __shfl_xor_sync(0xffffffffu, e_hi, 2);
    e_lo += __shfl_xor_sync(0xffffffffu, e_lo, 2);
    if (valid) {
      const bool lo = e_lo < e_hi;
      *reinterpret_cast<uint32_t*>(p.q + row * (p.k / 2) + chunk * 4) = lo ? q_lo : q_hi;
      if ((lane & 3) == 0) p.sf[row * (p.k / 32) + chunk / 4] = static_cast<uint8_t>(lo ? s_lo : s_hi);
    }
  }
}

}

void quantize(at::Tensor& q, at::Tensor& sf, const at::Tensor& x) {
  Q36_CHECK_INPUT(x);
  Q36_CHECK_DTYPE(x, at::kBFloat16);
  const int64_t k = x.size(-1), rows = x.numel() / k;
  TORCH_CHECK(k % 32 == 0 && q.numel() == rows * k / 2 && sf.numel() == rows * k / 32, "mxfp4 quantize: shapes");
  if (rows == 0) return;
  Params p{reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), rows, k};
  const int64_t threads = rows * (k / 8);
  LaunchCfg c;
  c.grid = dim3(static_cast<unsigned>(std::min<int64_t>((threads + 255) / 256, 16384)));
  c.block = dim3(256);
  c.stream = q36_ops::stream_for(x);
  launch(prep_kernel, c, p);
}

}
