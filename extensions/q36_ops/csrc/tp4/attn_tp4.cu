// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <mutex>
#include <unordered_map>

#include "attn_common.cuh"
#include "vendor/common/sincosf.cuh"
#include "vendor/gemm/mxfp8_device.cuh"
#include "vendor/attn/attn_prep.cu"

namespace q36_ops::tp4_attn {
namespace {

template <int TPB, bool KV4>
__global__ void __launch_bounds__(kWarps * 32)
    tp4_attn_prep_slots_kernel(const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
                               const __nv_bfloat16* __restrict__ q_w, const __nv_bfloat16* __restrict__ k_w,
                               const int64_t* __restrict__ positions, const int64_t* __restrict__ slots,
                               uint8_t* __restrict__ kv_cache, int64_t page_bytes, uint8_t* __restrict__ q_out,
                               int num_tokens) {
  __shared__ float s_cos[TPB][kRotHalf], s_sin[TPB][kRotHalf];
  const int t0 = blockIdx.x * TPB;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_q = warp < kNumQHeads;
  const bool is_v = warp >= kNumQHeads + kNumKvHeads;
  const int head = is_q ? warp : (warp - kNumQHeads) % kNumKvHeads;
  const int col = (is_q ? head * 2 * kHeadDim : (is_v ? kVOffset : kKOffset) + head * kHeadDim) + lane * 8;

  float x[TPB][8], w[8];
  if (!is_v) load8((is_q ? q_w : k_w) + lane * 8, w);
  int pos[TPB];
#pragma unroll
  for (int k = 0; k < TPB; ++k) pos[k] = t0 + k < num_tokens ? static_cast<int>(__ldcg(positions + t0 + k)) : 0;

  if (warp == 0) {
    const float inv_freq = 1.0f / powf(kRopeTheta, static_cast<float>(2 * lane) / (2 * kRotHalf));
#pragma unroll
    for (int k = 0; k < TPB; ++k) {
      float s, c;
      q36k::sincosf_nofp64(static_cast<float>(pos[k]) * inv_freq, &s, &c);
      s_cos[k][lane] = q36k::bf16_round(c);
      s_sin[k][lane] = q36k::bf16_round(s);
    }
  }

  uint8_t* kv_dst[TPB];
  int row[TPB];
#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    kv_dst[k] = nullptr;
    row[k] = 0;
    if (!is_q && t0 + k < num_tokens) {
      const int64_t slot = __ldcg(slots + t0 + k);
      if (slot >= 0) {
        const int64_t page = slot / kPageSize;
        row[k] = static_cast<int>(slot % kPageSize);
        if constexpr (KV4) {
          kv_dst[k] = kv_cache + page * page_bytes + head * Q36K_ATTN_KV4_HEAD_BYTES;
        } else {
          kv_dst[k] = kv_cache + page * page_bytes + ((head * kPageSize) + row[k]) * (2 * kHeadDim);
        }
      }
    }
  }
  q36k::pdl_wait();
  q36k::pdl_trigger();
#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    if (t0 + k < num_tokens) load8(qkv + static_cast<int64_t>(t0 + k) * qkv_stride + col, x[k]);
  }
  if (!is_v) {
#pragma unroll
    for (int k = 0; k < TPB; ++k) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[k][i] * x[k][i];
      ss = q36k::warp_sum(ss);
      const float inv_rms = rsqrtf(ss / kHeadDim + kEps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[k][i] = q36k::bf16_round(x[k][i] * inv_rms * (w[i] + 1.0f));
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    if (t0 + k >= num_tokens) break;
    if (is_v) {
      if (kv_dst[k]) {
        if constexpr (KV4) {
          store_kv4(kv_dst[k], row[k], true, lane, x[k]);
        } else {
          *reinterpret_cast<uint2*>(kv_dst[k] + kHeadDim + lane * 8) = to_e4m3x8(x[k]);
        }
      }
      continue;
    }
    if (lane < kRotHalf / 4) {
      const bool first_half = lane < kRotHalf / 8;
      const int partner_lane = first_half ? lane + kRotHalf / 8 : lane - kRotHalf / 8;
      float partner[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) partner[i] = __shfl_sync(0xFFu, x[k][i], partner_lane);
      const int base_rot = (lane & (kRotHalf / 8 - 1)) * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float c = s_cos[k][base_rot + i], s = s_sin[k][base_rot + i];
        x[k][i] = first_half ? q36k::bf16_round(x[k][i] * c - partner[i] * s)
                             : q36k::bf16_round(x[k][i] * c + partner[i] * s);
      }
    }
    if (is_q) {
      *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(t0 + k) * kNumQHeads + head) * kHeadDim + lane * 8) =
          to_e4m3x8(x[k]);
    } else if (kv_dst[k]) {
      if constexpr (KV4) {
        store_kv4(kv_dst[k], row[k], false, lane, x[k]);
      } else {
        *reinterpret_cast<uint2*>(kv_dst[k] + lane * 8) = to_e4m3x8(x[k]);
      }
    }
  }
}

__global__ void __launch_bounds__(256)
    tp4_attn_gate_rows_kernel(__nv_bfloat16* __restrict__ out, int64_t out_stride,
                              const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride, int64_t n_vec) {
  q36k::pdl_wait_trigger();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec) return;
  constexpr int kVecsPerRow = kNumQHeads * kHeadDim / 8;
  const int64_t tok = idx / kVecsPerRow;
  const int vec = static_cast<int>(idx - tok * kVecsPerRow);
  const int head = (vec * 8) / kHeadDim;
  const int d = (vec * 8) % kHeadDim;
  __nv_bfloat16* const dst = out + tok * out_stride + vec * 8;
  const __nv_bfloat16* const gsrc = qkv + tok * qkv_stride + head * 2 * kHeadDim + kHeadDim + d;
  uint4 ov = *reinterpret_cast<const uint4*>(dst);
  uint4 gv = *reinterpret_cast<const uint4*>(gsrc);
  __nv_bfloat16* const op = reinterpret_cast<__nv_bfloat16*>(&ov);
  const __nv_bfloat16* const gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    op[i] = __float2bfloat16_rn(__bfloat162float(op[i]) / (1.0f + __expf(-__bfloat162float(gp[i]))));
  }
  *reinterpret_cast<uint4*>(dst) = ov;
}

using SfLayout = q36k::mxfp8::SfLayout;

struct GateActParams {
  uint8_t* q;
  uint8_t* sf;
  const __nv_bfloat16* x;
  const __nv_bfloat16* gate;
  uint32_t m, k, ld, ld_gate, hd, pad_rows;
};

template <SfLayout L, int U>
__global__ void __launch_bounds__(256) tp4_attn_gate_quant_kernel(GateActParams p) {
  q36k::pdl_wait_trigger();
  const uint32_t cpr = p.k / 8;
  const uint32_t total = p.m * cpr;
  const uint32_t base = blockIdx.x * (256u * U) + threadIdx.x;
  if (base >= total) {
    if constexpr (L != SfLayout::Linear) {
      if (p.pad_rows > 0) {
        const uint32_t pad_blk = blockIdx.x - (total + 256u * U - 1) / (256u * U);
        const uint32_t pad_ctas = gridDim.x - (total + 256u * U - 1) / (256u * U);
        const uint32_t kb = p.k / 32, kbp = (kb + 3) / 4 * 4, kt = kbp / 4;
        const uint32_t tid = pad_blk * 256u + threadIdx.x;
        const uint32_t stride = pad_ctas * 256u;
        for (uint32_t i = tid; i < p.pad_rows * kt; i += stride) {
          const uint32_t r = i / kt, c4 = i - r * kt;
          *reinterpret_cast<uint32_t*>(p.sf + q36k::mxfp8::sf_offset<L>(p.m + r, c4 * 4, kb)) = 0u;
        }
      }
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < U; ++j) {
    const uint32_t idx = base + 256u * j;
    const bool valid = idx < total;
    float v[8] = {};
    uint32_t row = 0, col8 = 0;
    if (valid) {
      row = idx / cpr;
      col8 = idx - row * cpr;
      const uint32_t c = col8 * 8, h = c / p.hd, d = c - h * p.hd;
      const uint4 oraw = __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(row) * p.ld + c));
      const uint4 graw = __ldg(
          reinterpret_cast<const uint4*>(p.gate + static_cast<size_t>(row) * p.ld_gate + h * 2 * p.hd + p.hd + d));
      const __nv_bfloat16* o = reinterpret_cast<const __nv_bfloat16*>(&oraw);
      const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&graw);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        v[i] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(o[i]) / (1.0f + __expf(-__bfloat162float(g[i])))));
    }
    q36k::mxfp8::quant8_store<L>(v, valid, p.q, p.sf, row, col8, p.k);
  }
}

void tp4_attn_prep(const at::Tensor& qkv, const at::Tensor& q_w, const at::Tensor& k_w, const at::Tensor& positions,
                   const at::Tensor& slot_mapping, const at::Tensor& kv_cache, const at::Tensor& q_out,
                   int64_t num_tokens, int64_t kv_format, int64_t page_bytes, int64_t tpb4_min, bool pdl) {
  if (num_tokens <= 0) return;
  TORCH_CHECK(kv_format == 0 || kv_format == 1, "tp4_attn_prep: kv_format 0 (FP8) or 1 (KV4)");
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.size(-1) >= Q36K_ATTN_QKV_DIM && qkv.stride(-1) == 1,
              "tp4_attn_prep: qkv [T, >=2560] bf16");
  TORCH_CHECK(q_out.element_size() == 1 && q_out.is_contiguous() && q_out.numel() >= num_tokens * Q36K_ATTN_OUT_DIM,
              "tp4_attn_prep: q_out e4m3 [T, 4, 256]");
  if (page_bytes <= 0) page_bytes = kv_format == 1 ? Q36K_ATTN_KV4_HEAD_BYTES : (kNumKvHeads * kPageSize * 2 * kHeadDim);
  const at::cuda::OptionalCUDAGuard guard(qkv.device());
  const cudaStream_t st = q36_ops::stream_for(qkv);
  const int nt = static_cast<int>(num_tokens);
  const bool use4 = tpb4_min > 0 && num_tokens >= tpb4_min;
  auto go = [&](auto kern, int tpb) {
    Q36_CUDA_CHECK(q36_attn::launch(kern, dim3(static_cast<unsigned>((nt + tpb - 1) / tpb)), dim3(kWarps * 32), 0, st,
                                    pdl, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0),
                                    reinterpret_cast<const __nv_bfloat16*>(q_w.data_ptr()),
                                    reinterpret_cast<const __nv_bfloat16*>(k_w.data_ptr()),
                                    positions.data_ptr<int64_t>(), slot_mapping.data_ptr<int64_t>(),
                                    q36_attn::u8m(kv_cache), page_bytes, q36_attn::u8m(q_out), nt));
  };
  if (kv_format == 1) {
    if (use4) go(tp4_attn_prep_slots_kernel<4, true>, 4);
    else go(tp4_attn_prep_slots_kernel<1, true>, 1);
  } else {
    if (use4) go(tp4_attn_prep_slots_kernel<4, false>, 4);
    else go(tp4_attn_prep_slots_kernel<1, false>, 1);
  }
}

void tp4_attn_gate(const at::Tensor& out, const at::Tensor& qkv, int64_t num_tokens, bool pdl) {
  if (num_tokens <= 0) return;
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && qkv.scalar_type() == at::kBFloat16, "tp4_attn_gate: bf16");
  TORCH_CHECK(out.stride(-1) == 1 && qkv.stride(-1) == 1 && out.size(-1) == Q36K_ATTN_OUT_DIM, "tp4_attn_gate: shape");
  const at::cuda::OptionalCUDAGuard guard(out.device());
  const int64_t n_vec = num_tokens * (Q36K_ATTN_OUT_DIM / 8);
  Q36_CUDA_CHECK(q36_attn::launch(tp4_attn_gate_rows_kernel, dim3(static_cast<unsigned>((n_vec + 255) / 256)),
                                  dim3(256), 0, q36_ops::stream_for(out), pdl,
                                  reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0),
                                  reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0), n_vec));
}

void tp4_attn_gate_quant(const at::Tensor& attn_out, const at::Tensor& qkv, const at::Tensor& q, const at::Tensor& sf,
                         int64_t m, int64_t sf_layout, bool pdl) {
  if (m <= 0) return;
  TORCH_CHECK(sf_layout >= 0 && sf_layout <= 2, "tp4_attn_gate_quant: sf_layout 0/1/2");
  GateActParams p{};
  p.q = q36_attn::u8m(q);
  p.sf = q36_attn::u8m(sf);
  p.x = reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr());
  p.gate = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.m = static_cast<uint32_t>(m);
  p.k = Q36K_ATTN_OUT_DIM;
  p.ld = static_cast<uint32_t>(attn_out.stride(0));
  p.ld_gate = static_cast<uint32_t>(qkv.stride(0));
  p.hd = Q36K_ATTN_HEAD_DIM;
  p.pad_rows = sf_layout == 1 ? static_cast<uint32_t>(((m + 7) & ~7LL) - m)
                              : (sf_layout == 2 ? static_cast<uint32_t>(((m + 127) & ~127LL) - m) : 0u);
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  const int sms = q36_ops::sm_count(attn_out);
  const uint32_t total = p.m * (p.k / 8);
  const bool u4 = (total / (256u * 4)) >= static_cast<uint32_t>(8 * sms);
  const uint32_t data_ctas = (total + 256u * (u4 ? 4u : 1u) - 1) / (256u * (u4 ? 4u : 1u));
  const uint32_t kb = p.k / 32, kbp = (kb + 3) / 4 * 4, kt = kbp / 4;
  const uint32_t pad_ctas = p.pad_rows > 0 ? std::min<uint32_t>((p.pad_rows * kt + 255u) / 256u, 8u) : 0u;
  const dim3 grid(data_ctas + pad_ctas);
  const cudaStream_t st = q36_ops::stream_for(attn_out);
  auto go = [&](auto kern) { Q36_CUDA_CHECK(q36_attn::launch(kern, grid, dim3(256), 0, st, pdl, p)); };
  if (u4) {
    if (sf_layout == 0) go(tp4_attn_gate_quant_kernel<SfLayout::Linear, 4>);
    else if (sf_layout == 1) go(tp4_attn_gate_quant_kernel<SfLayout::R8c4, 4>);
    else go(tp4_attn_gate_quant_kernel<SfLayout::R128c4, 4>);
  } else {
    if (sf_layout == 0) go(tp4_attn_gate_quant_kernel<SfLayout::Linear, 1>);
    else if (sf_layout == 1) go(tp4_attn_gate_quant_kernel<SfLayout::R8c4, 1>);
    else go(tp4_attn_gate_quant_kernel<SfLayout::R128c4, 1>);
  }
}

}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("tp4_attn_prep", &q36_ops::tp4_attn::tp4_attn_prep);
  m.impl("tp4_attn_gate", &q36_ops::tp4_attn::tp4_attn_gate);
  m.impl("tp4_attn_gate_quant", &q36_ops::tp4_attn::tp4_attn_gate_quant);
}
