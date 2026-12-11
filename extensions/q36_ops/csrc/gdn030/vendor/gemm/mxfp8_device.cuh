#pragma once

#include <cuda_runtime.h>

#include <cstdint>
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

}
