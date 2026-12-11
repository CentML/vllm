#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/ptx.cuh"
#include "mxfp8.h"

namespace q36k::mxfp8 {

template <SfLayout L>
__device__ __forceinline__ int64_t sf_offset(int64_t r, int64_t c, int64_t kb) {
  if constexpr (L == SfLayout::Linear) {
    return r * kb + c;
  } else if constexpr (L == SfLayout::R8c4) {
    const int64_t kt = (kb + 3) / 4;
    return ((r >> 3) * kt + (c >> 2)) * 32 + (r & 7) * 4 + (c & 3);
  } else {
    const int64_t kt = (kb + 3) / 4;
    return ((r >> 7) * kt + (c >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (c & 3);
  }
}

__device__ __forceinline__ uint32_t float_to_ue8m0(float v) {
  if (!(v > 0.f)) return 0;
  const uint32_t bits = __float_as_uint(v);
  const uint32_t e = (bits >> 23) & 255u;
  const uint32_t mant = bits & 0x7FFFFFu;
  uint32_t bump = mant != 0;
  if (e == 0 && mant <= 0x400000u) bump = 0;
  const uint32_t r = e + bump;
  return r > 254u ? 254u : r;
}

__device__ __forceinline__ float ue8m0_to_inv_scale(uint32_t s) {
  if (s == 0) return 0.f;
  const int e = 254 - static_cast<int>(s);
  return __uint_as_float(static_cast<uint32_t>(e > 0 ? e : 0) << 23);
}

__device__ __forceinline__ int64_t shuffle_src_row(int64_t d) {
  const int64_t j = d & 31;
  return (d & ~int64_t{31}) + (j & 7) * 4 + (j >> 3);
}

__device__ __forceinline__ int64_t w13_gated_src_row(int64_t d, int64_t rows) {
  const int64_t p = shuffle_src_row(d);
  const int64_t half = rows / 2;
  const int64_t q = (p & 1) ? half + (p >> 1) : (p >> 1);
  return q < half ? q + half : q - half;
}

template <SfLayout L>
__device__ __forceinline__ void quant8_store(const float (&v)[8], bool valid, uint8_t* q, uint8_t* sf, uint32_t row,
                                             uint32_t col8, uint32_t k) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (!valid) return;
  const uint32_t s = float_to_ue8m0(amax * (1.0f / 448.0f));
  const float inv = ue8m0_to_inv_scale(s);
  uint32_t packed[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i] * inv, v[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i + 2] * inv, v[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
    packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  *reinterpret_cast<uint2*>(q + static_cast<size_t>(row) * k + col8 * 8) = make_uint2(packed[0], packed[1]);
  if ((threadIdx.x & 3) == 0) sf[sf_offset<L>(row, col8 / 4, k / 32)] = static_cast<uint8_t>(s);
}

template <SfLayout L>
__device__ __forceinline__ void zero_pad_sf(uint8_t* sf, uint32_t m, uint32_t k, uint32_t pad_rows, uint32_t tid,
                                            uint32_t nthreads) {
  if constexpr (L != SfLayout::Linear) {
    const uint32_t kb = k / 32, kbp = (kb + 3) / 4 * 4;
    for (uint32_t i = tid; i < pad_rows * kbp; i += nthreads) sf[sf_offset<L>(m + i / kbp, i % kbp, kb)] = 0;
  }
}

__device__ __forceinline__ float norm_row_sum(float ss, bool canonical, float* red) {
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  if (canonical) {
    red[threadIdx.x] = ss;
    uint32_t span = 1;
    while (span < nwarps) span <<= 1;
    for (uint32_t h = span >> 1; h > 0; h >>= 1) {
      __syncthreads();
      if (warp < h && warp + h < nwarps) red[threadIdx.x] += red[threadIdx.x + 32 * h];
    }
    __syncthreads();
    return q36k::warp_sum(red[lane]);
  }
  ss = q36k::warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  return q36k::warp_sum(lane < nwarps ? red[lane] : 0.f);
}

}
