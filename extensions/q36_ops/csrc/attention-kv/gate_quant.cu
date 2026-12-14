// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp8.h>

#include <cstdlib>

#include "attn_common.cuh"
#include "common/pdl.cuh"
#include "gemm/mxfp8_device.cuh"

namespace {

using q36k::mxfp8::float_to_ue8m0;
using q36k::mxfp8::sf_offset;
using q36k::mxfp8::ue8m0_to_inv_scale;
using SfLayout = q36k::mxfp8::SfLayout;

struct ActParams {
  uint8_t* q;
  uint8_t* sf;
  uint32_t m, k, pad_rows;
  uint32_t pad_vec;
};

struct SrcAttnGate {
  const __nv_bfloat16* x;
  const __nv_bfloat16* gate;
  uint32_t ld, ld_gate, hd;
  __device__ __forceinline__ void load(uint32_t row, uint32_t col8, float (&v)[8]) const {
    const uint32_t c = col8 * 8, h = c / hd, d = c - h * hd;
    const uint4 oraw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ld + c));
    const uint4 graw =
        __ldg(reinterpret_cast<const uint4*>(gate + static_cast<size_t>(row) * ld_gate + h * 2 * hd + hd + d));
    const __nv_bfloat16* o = reinterpret_cast<const __nv_bfloat16*>(&oraw);
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&graw);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(o[i]) / (1.0f + __expf(-__bfloat162float(g[i])))));
  }
};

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
                                            uint32_t nthreads, uint32_t pad_vec) {
  if constexpr (L != SfLayout::Linear) {
    const uint32_t kb = k / 32, kbp = (kb + 3) / 4 * 4, kt = kbp / 4;
    if (pad_vec) {
      for (uint32_t i = tid; i < pad_rows * kt; i += nthreads) {
        const uint32_t r = i / kt, c4 = i - r * kt;
        *reinterpret_cast<uint32_t*>(sf + sf_offset<L>(m + r, c4 * 4, kb)) = 0u;
      }
      return;
    }
    for (uint32_t i = tid; i < pad_rows * kbp; i += nthreads) sf[sf_offset<L>(m + i / kbp, i % kbp, kb)] = 0;
  }
}

template <SfLayout L, int U, class Src>
__global__ void __launch_bounds__(256) act_quant_kernel(ActParams p, Src src) {
  q36k::pdl_wait_trigger();
  const uint32_t cpr = p.k / 8;
  const uint32_t total = p.m * cpr;
  const uint32_t base = blockIdx.x * (256u * U) + threadIdx.x;
  float v[U][8];
  uint32_t row[U], col[U];
#pragma unroll
  for (int j = 0; j < U; ++j) {
    const uint32_t idx = base + 256u * j;
    row[j] = idx / cpr;
    col[j] = idx - row[j] * cpr;
    if (idx < total) {
      src.load(row[j], col[j], v[j]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[j][i] = 0.f;
    }
  }
#pragma unroll
  for (int j = 0; j < U; ++j) quant8_store<L>(v[j], base + 256u * j < total, p.q, p.sf, row[j], col[j], p.k);
  zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, blockIdx.x * 256 + threadIdx.x, gridDim.x * 256, p.pad_vec);
}

template <SfLayout L, int U>
void launch_gq(cudaStream_t st, bool pdl, const ActParams& p, const SrcAttnGate& src) {
  const int64_t groups = static_cast<int64_t>(p.m) * (p.k / 8);
  int64_t ctas = std::max<int64_t>(1, (groups + 256 * U - 1) / (256 * U));

  if (L != SfLayout::Linear && p.pad_vec && p.pad_rows > 0)
    ctas = std::max<int64_t>(ctas, (static_cast<int64_t>(p.pad_rows) * ((p.k / 32 + 3) / 4) + 255) / 256);
  Q36_CUDA_CHECK(q36_attn::launch(act_quant_kernel<L, U, SrcAttnGate>, dim3(static_cast<unsigned>(ctas)), dim3(256),
                                  0, st, pdl, p, src));
}

void attn_gate_quant(const at::Tensor& attn_out, const at::Tensor& qkv, const at::Tensor& q, const at::Tensor& sf,
                     int64_t m, int64_t sf_layout, bool pdl) {
  const int64_t k = attn_out.size(-1);
  TORCH_CHECK(attn_out.scalar_type() == at::kBFloat16 && qkv.scalar_type() == at::kBFloat16, "bf16 inputs");
  TORCH_CHECK(attn_out.stride(-1) == 1 && attn_out.stride(0) == k && k % 256 == 0, "attn_out [m, k] dense");
  TORCH_CHECK(qkv.stride(-1) == 1 && qkv.stride(0) % 8 == 0 && qkv.size(-1) >= 2 * k, "qkv rows hold [q | gate] x heads");
  TORCH_CHECK(q.element_size() == 1 && q.is_contiguous() && q.numel() >= m * k, "q e4m3 [m, k]");
  if (m <= 0) return;
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  const int sms = q36_ops::sm_count(attn_out);
  static const bool lowb_pad = [] {
    const char* v = std::getenv("VLLM_Q36_LOWB_PAD");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  const uint32_t pad_vec = lowb_pad && (reinterpret_cast<uintptr_t>(sf.data_ptr()) & 3u) == 0 ? 1u : 0u;
  ActParams p{q36_attn::u8m(q), q36_attn::u8m(sf), static_cast<uint32_t>(m), static_cast<uint32_t>(k), 0, pad_vec};
  SrcAttnGate src{reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr()),
                  reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), static_cast<uint32_t>(k),
                  static_cast<uint32_t>(qkv.stride(0)), 256u};
  const int64_t groups = m * (k / 8);
  const bool u4 = groups >= static_cast<int64_t>(sms) * 256 * 4 * 8;
  const cudaStream_t st = q36_ops::stream_for(attn_out);
  if (sf_layout == 2) {
    const int64_t mp = (m + 127) / 128 * 128;
    TORCH_CHECK(sf.numel() >= mp * ((k / 32 + 3) / 4 * 4), "sf: 128x4 swizzled [round_up(m, 128), round_up(k/32, 4)]");
    p.pad_rows = static_cast<uint32_t>(mp - m);
    if (u4) launch_gq<SfLayout::R128c4, 4>(st, pdl, p, src);
    else launch_gq<SfLayout::R128c4, 1>(st, pdl, p, src);
  } else if (sf_layout == 1) {
    const int64_t mp = (m + 7) / 8 * 8;
    TORCH_CHECK(sf.numel() >= mp * ((k / 32 + 3) / 4 * 4), "sf: 8x4 swizzled [round_up(m, 8), round_up(k/32, 4)]");
    p.pad_rows = static_cast<uint32_t>(mp - m);
    if (u4) launch_gq<SfLayout::R8c4, 4>(st, pdl, p, src);
    else launch_gq<SfLayout::R8c4, 1>(st, pdl, p, src);
  } else {
    TORCH_CHECK(sf_layout == 0 && sf.numel() >= m * (k / 32), "sf: linear [m, k/32]");
    if (u4) launch_gq<SfLayout::Linear, 4>(st, pdl, p, src);
    else launch_gq<SfLayout::Linear, 1>(st, pdl, p, src);
  }
}

}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("attn_gate_quant", &attn_gate_quant); }
