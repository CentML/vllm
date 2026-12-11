

#include "../gemm/mxfp8_device.cuh"
#include "gdn_common.cuh"

namespace q36k::gdn {
namespace {

namespace mx = q36k::mxfp8;

[[maybe_unused]]
__global__ void prepare_kernel(uint8_t* par, const __nv_bfloat16* conv_w, const __nv_bfloat16* a_log,
                               const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_w) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  __nv_bfloat16* w = reinterpret_cast<__nv_bfloat16*>(par + kParConvW);
  if (c < kConvDim) {
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j * kConvDim + c] = conv_w[c * 4 + j];
  }
  if (blockIdx.x == 0) {
    const int t = threadIdx.x;
    if (t < kHV) {
      reinterpret_cast<float*>(par + kParNegA)[t] = -expf(bf2f(a_log[t]));
      reinterpret_cast<float*>(par + kParDtb)[t] = bf2f(dt_bias[t]);
    }
    if (t < kD) reinterpret_cast<float*>(par + kParNormW)[t] = bf2f(norm_w[t]);
  }
}

template <int QL, int U>
__global__ void __launch_bounds__(256)
    gated_norm_kernel(__nv_bfloat16* out, int64_t ld_out, const __nv_bfloat16* o, int64_t ld_o, const __nv_bfloat16* z,
                      int64_t ld_z, const uint8_t* par, int64_t rows, const int32_t* omap, uint8_t* xq, uint8_t* xsf,
                      int64_t q_m, int64_t q_row0, const int32_t* row_lo) {
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  constexpr int kKb = kHV * kD / 32;
  if constexpr (QL != 0) {
    if (blockIdx.x == 0) {
      const int64_t pad = (QL == 1 ? (q_m + 7) / 8 * 8 : (q_m + 127) / 128 * 128) - q_m;
      for (int64_t i = threadIdx.x; i < pad * kKb; i += blockDim.x) {
        xsf[mx::sf_offset<kL>(q_m + i / kKb, i % kKb, kKb)] = 0;
      }
    }
  }
  const int l = threadIdx.x & 15;

  const int64_t lo = row_lo != nullptr ? static_cast<int64_t>(*row_lo) : 0;
  bool ok[U];
  int64_t r[U];
  int col[U];
  uint4 ou[U], zu[U];
#pragma unroll
  for (int k = 0; k < U; ++k) {
    const int64_t gu = (static_cast<int64_t>(blockIdx.x) * U + k) * 16 + (threadIdx.x >> 4);
    ok[k] = gu < rows * kHV && gu / kHV >= lo;
    r[k] = ok[k] ? gu / kHV : 0;
    col[k] = static_cast<int>(gu % kHV) * kD + 8 * l;
    ou[k] = zu[k] = make_uint4(0, 0, 0, 0);
    if (ok[k]) {
      ou[k] = *reinterpret_cast<const uint4*>(o + (omap ? omap[r[k]] : r[k]) * ld_o + col[k]);
      zu[k] = *reinterpret_cast<const uint4*>(z + r[k] * ld_z + col[k]);
    }
  }
  const float4* wp = reinterpret_cast<const float4*>(par + kParNormW) + 2 * l;
  const float4 w0 = wp[0], w1 = wp[1];
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int k = 0; k < U; ++k) {
    const float ov[8] = {bf_lo(ou[k].x), bf_hi(ou[k].x), bf_lo(ou[k].y), bf_hi(ou[k].y),
                         bf_lo(ou[k].z), bf_hi(ou[k].z), bf_lo(ou[k].w), bf_hi(ou[k].w)};
    const float zv[8] = {bf_lo(zu[k].x), bf_hi(zu[k].x), bf_lo(zu[k].y), bf_hi(zu[k].y),
                         bf_lo(zu[k].z), bf_hi(zu[k].z), bf_lo(zu[k].w), bf_hi(zu[k].w)};
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(ov[i], ov[i], ss);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = ov[i] * rstd * wv[i] * silu_f(zv[i]);
    const uint4 yb = make_uint4(pack_bf2(y[0], y[1]), pack_bf2(y[2], y[3]), pack_bf2(y[4], y[5]), pack_bf2(y[6], y[7]));
    if constexpr (QL == 0) {
      if (ok[k]) *reinterpret_cast<uint4*>(out + r[k] * ld_out + col[k]) = yb;
    } else {

      const float v[8] = {bf_lo(yb.x), bf_hi(yb.x), bf_lo(yb.y), bf_hi(yb.y),
                          bf_lo(yb.z), bf_hi(yb.z), bf_lo(yb.w), bf_hi(yb.w)};
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      if (ok[k]) {
        const uint32_t s = mx::float_to_ue8m0(amax * (1.0f / 448.0f));
        const float inv = mx::ue8m0_to_inv_scale(s);
        uint32_t packed[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const __nv_fp8x2_storage_t lo =
              __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i] * inv, v[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
          const __nv_fp8x2_storage_t hi =
              __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i + 2] * inv, v[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
          packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        }
        const int64_t qr = q_row0 + r[k];
        *reinterpret_cast<uint2*>(xq + qr * (kHV * kD) + col[k]) = make_uint2(packed[0], packed[1]);
        if ((l & 3) == 0) xsf[mx::sf_offset<kL>(qr, col[k] / 32, kKb)] = static_cast<uint8_t>(s);
      }
    }
  }
}

#define Q36K_GATED_NORM(QL, U)                                                                                       \
  template __global__ void gated_norm_kernel<QL, U>(__nv_bfloat16*, int64_t, const __nv_bfloat16*, int64_t,           \
                                                    const __nv_bfloat16*, int64_t, const uint8_t*, int64_t,           \
                                                    const int32_t*, uint8_t*, uint8_t*, int64_t, int64_t,          \
                                                    const int32_t*);
Q36K_GATED_NORM(0, 4)
Q36K_GATED_NORM(1, 4)
Q36K_GATED_NORM(2, 4)
Q36K_GATED_NORM(0, 1)
Q36K_GATED_NORM(1, 1)
Q36K_GATED_NORM(2, 1)
#undef Q36K_GATED_NORM

}
}
