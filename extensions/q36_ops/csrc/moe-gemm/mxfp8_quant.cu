// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdlib>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "q36k/launch.cuh"
#include "q36k/mxfp8_device.cuh"
#include "q36k/pdl.cuh"
#include "q36k/ptx.cuh"

namespace q36_ops::mg::mxfp8q {
using q36k::mxfp8::float_to_ue8m0;
using q36k::mxfp8::sf_offset;
using q36k::mxfp8::SfLayout;
using q36k::mxfp8::ue8m0_to_inv_scale;

namespace {

struct ActParams {
  uint8_t* q;
  uint8_t* sf;
  uint32_t m, k, pad_rows;
  uint32_t pad_vec;
};

struct SrcBf16 {
  const __nv_bfloat16* x;
  uint32_t ld;
  __device__ __forceinline__ void load(uint32_t row, uint32_t col8, float (&v)[8]) const {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ld + col8 * 8));
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  }
};

struct SrcSiluMul {
  const __nv_bfloat16* x;
  uint32_t ld, k;
  __device__ __forceinline__ void load(uint32_t row, uint32_t col8, float (&v)[8]) const {
    const __nv_bfloat16* p = x + static_cast<size_t>(row) * ld + col8 * 8;
    const uint4 graw = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 uraw = __ldg(reinterpret_cast<const uint4*>(p + k));
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&graw);
    const __nv_bfloat16* u = reinterpret_cast<const __nv_bfloat16*>(&uraw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float gf = __bfloat162float(g[i]);
      const float s = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
      v[i] = __bfloat162float(__float2bfloat16(s * __bfloat162float(u[i])));
    }
  }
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
                                            uint32_t nthreads) {
  if constexpr (L != SfLayout::Linear) {
    const uint32_t kb = k / 32, kbp = (kb + 3) / 4 * 4;
    for (uint32_t i = tid; i < pad_rows * kbp; i += nthreads) sf[sf_offset<L>(m + i / kbp, i % kbp, kb)] = 0;
  }
}

template <SfLayout L>
__device__ __forceinline__ void zero_pad_sf_vec(uint8_t* sf, uint32_t m, uint32_t k, uint32_t pad_rows, uint32_t tid,
                                                uint32_t nthreads) {
  if constexpr (L != SfLayout::Linear) {
    const uint32_t kb = k / 32, kt = (kb + 3) / 4;
    const uint32_t n = pad_rows * kt;
    for (uint32_t i = tid; i < n; i += nthreads) {
      const uint32_t r = i / kt;
      *reinterpret_cast<uint32_t*>(sf + sf_offset<L>(m + r, (i - r * kt) * 4, kb)) = 0u;
    }
  }
}

template <SfLayout L>
__device__ __forceinline__ void pad_sf(uint8_t* sf, uint32_t m, uint32_t k, uint32_t pad_rows, uint32_t pad_vec,
                                       uint32_t tid, uint32_t nthreads) {
  if (pad_vec) zero_pad_sf_vec<L>(sf, m, k, pad_rows, tid, nthreads);
  else zero_pad_sf<L>(sf, m, k, pad_rows, tid, nthreads);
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
  pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, p.pad_vec, blockIdx.x * 256 + threadIdx.x, gridDim.x * 256);
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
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

struct NormParams {
  uint8_t* q;
  uint8_t* sf;
  __nv_bfloat16* y;
  __nv_bfloat16* residual;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  float eps;
  uint32_t m, k, pad_rows;
  uint32_t pad_vec;
};

template <SfLayout L>
__global__ void __launch_bounds__(1024) add_rmsnorm_quant_kernel(NormParams p) {
  if (blockIdx.x >= p.m) {
    q36k::pdl_wait_trigger();
    if (p.pad_vec) zero_pad_sf_vec<L>(p.sf, p.m, p.k, p.pad_rows, blockIdx.x * blockDim.x + threadIdx.x,
                                      gridDim.x * blockDim.x);
    else zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  uint4 rr = make_uint4(0, 0, 0, 0);
  if (p.residual) rr = __ldcg(reinterpret_cast<const uint4*>(p.residual + off));
  q36k::pdl_wait_trigger();
  float s[8];
  {
    const uint4 xr = *reinterpret_cast<const uint4*>(p.x + off);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
    if (p.residual) {
      const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
      uint4 out;
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i] = __bfloat162float(xb[i]) + __bfloat162float(rb[i]);
        ob[i] = __float2bfloat16(s[i]);
      }
      *reinterpret_cast<uint4*>(p.residual + off) = out;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i] = __bfloat162float(xb[i]);
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += s[i] * s[i];
  __shared__ float red[1024];
  const float rstd = rsqrtf(norm_row_sum(ss, !p.residual, red) / static_cast<float>(p.k) + p.eps);
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
  float v[8];
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yb[i] = __float2bfloat16((s[i] * rstd) * (__bfloat162float(wb[i]) + 1.0f));
    v[i] = __bfloat162float(yb[i]);
  }
  if (p.y) *reinterpret_cast<uint4*>(p.y + off) = yo;
  quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
  if (p.pad_vec) zero_pad_sf_vec<L>(p.sf, p.m, p.k, p.pad_rows, blockIdx.x * blockDim.x + threadIdx.x,
                                    gridDim.x * blockDim.x);
}

struct EmbedNormParams {
  uint8_t* q;
  uint8_t* sf;
  __nv_bfloat16* y;
  __nv_bfloat16* residual;
  const __nv_bfloat16* table;
  const void* ids;
  const __nv_bfloat16* w;
  int64_t vocab;
  float eps;
  uint32_t m, k, pad_rows, pad_vec;
};

template <SfLayout L, typename IdT>
__global__ void __launch_bounds__(1024) embed_rmsnorm_quant_kernel(EmbedNormParams p) {
  if (blockIdx.x >= p.m) {
    q36k::pdl_wait_trigger();
    if (p.pad_vec) zero_pad_sf_vec<L>(p.sf, p.m, p.k, p.pad_rows, blockIdx.x * blockDim.x + threadIdx.x,
                                      gridDim.x * blockDim.x);
    else zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  q36k::pdl_wait_trigger();
  const int64_t id = static_cast<int64_t>(reinterpret_cast<const IdT*>(p.ids)[row]);
  const uint4 xr = (id >= 0 && id < p.vocab)
                       ? __ldg(reinterpret_cast<const uint4*>(p.table + static_cast<size_t>(id) * p.k + col8 * 8))
                       : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(p.residual + off) = xr;
  float s[8];
  {
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = __bfloat162float(xb[i]);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += s[i] * s[i];
  __shared__ float red[1024];
  const float rstd = rsqrtf(norm_row_sum(ss, true, red) / static_cast<float>(p.k) + p.eps);
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
  float v[8];
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yb[i] = __float2bfloat16((s[i] * rstd) * (__bfloat162float(wb[i]) + 1.0f));
    v[i] = __bfloat162float(yb[i]);
  }
  if (p.y) *reinterpret_cast<uint4*>(p.y + off) = yo;
  quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
  if (p.pad_vec) zero_pad_sf_vec<L>(p.sf, p.m, p.k, p.pad_rows, blockIdx.x * blockDim.x + threadIdx.x,
                                    gridDim.x * blockDim.x);
}

struct MtpPrepParams {
  __nv_bfloat16* out;
  const __nv_bfloat16* table;
  const void* ids;
  const __nv_bfloat16* h;
  const __nv_bfloat16* w_emb;
  const __nv_bfloat16* w_hid;
  int64_t ld_out, ld_table, ld_h, vocab;
  float eps;
  uint32_t m, k;
};

template <typename IdT>
__global__ void __launch_bounds__(1024) mtp_prep_kernel(MtpPrepParams p) {
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const uint4 we = *reinterpret_cast<const uint4*>(p.w_emb + col8 * 8);
  const uint4 wh = *reinterpret_cast<const uint4*>(p.w_hid + col8 * 8);
  q36k::pdl_wait_trigger();
  const int64_t id = static_cast<int64_t>(reinterpret_cast<const IdT*>(p.ids)[row]);
  const uint4 er = (id >= 0 && id < p.vocab)
                       ? __ldg(reinterpret_cast<const uint4*>(p.table + static_cast<size_t>(id) * p.ld_table + col8 * 8))
                       : make_uint4(0, 0, 0, 0);
  const uint4 hr = __ldg(reinterpret_cast<const uint4*>(p.h + static_cast<size_t>(row) * p.ld_h + col8 * 8));
  float ef[8], hf[8], sse = 0.f, ssh = 0.f;
  {
    const __nv_bfloat16* eb = reinterpret_cast<const __nv_bfloat16*>(&er);
    const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ef[i] = __bfloat162float(eb[i]);
      hf[i] = __bfloat162float(hb[i]);
      sse += ef[i] * ef[i];
      ssh += hf[i] * hf[i];
    }
  }
  __shared__ float red[1024];
  const float rstd_e = rsqrtf(norm_row_sum(sse, true, red) / static_cast<float>(p.k) + p.eps);
  __syncthreads();
  const float rstd_h = rsqrtf(norm_row_sum(ssh, true, red) / static_cast<float>(p.k) + p.eps);
  const __nv_bfloat16* web = reinterpret_cast<const __nv_bfloat16*>(&we);
  const __nv_bfloat16* whb = reinterpret_cast<const __nv_bfloat16*>(&wh);
  uint4 eo, ho;
  __nv_bfloat16* eob = reinterpret_cast<__nv_bfloat16*>(&eo);
  __nv_bfloat16* hob = reinterpret_cast<__nv_bfloat16*>(&ho);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    eob[i] = __float2bfloat16((ef[i] * rstd_e) * (__bfloat162float(web[i]) + 1.0f));
    hob[i] = __float2bfloat16((hf[i] * rstd_h) * (__bfloat162float(whb[i]) + 1.0f));
  }
  __nv_bfloat16* o = p.out + static_cast<size_t>(row) * p.ld_out;
  *reinterpret_cast<uint4*>(o + col8 * 8) = eo;
  *reinterpret_cast<uint4*>(o + p.k + col8 * 8) = ho;
}

constexpr int kNormRingStages = 2;
constexpr int kNormRingCtas = 4;
template <SfLayout L>
__global__ void __launch_bounds__(256, kNormRingCtas) add_rmsnorm_quant_ring_kernel(NormParams p, uint32_t ctas) {
  constexpr int S = kNormRingStages;
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  __shared__ uint4 xs[S][256], rs[S][256];
  __shared__ float red[256];
  const uint32_t col8 = threadIdx.x;
  const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * p.m / ctas);
  const uint32_t n = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1) * p.m / ctas) - r0;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  const auto off = [&](uint32_t i) { return static_cast<size_t>(r0 + i) * p.k + col8 * 8; };
  if (p.residual)
    for (uint32_t i = 0; i < S - 1 && i < n; ++i) cp_async16(q36k::smem_u32(&rs[i % S][col8]), p.residual + off(i));
  q36k::pdl_wait_trigger();
#pragma unroll
  for (uint32_t i = 0; i < S - 1; ++i) {
    if (i < n) cp_async16(q36k::smem_u32(&xs[i % S][col8]), p.x + off(i));
    cp_async_commit();
  }
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t j = i + S - 1;
    if (j < n) {
      if (p.residual) cp_async16(q36k::smem_u32(&rs[j % S][col8]), p.residual + off(j));
      cp_async16(q36k::smem_u32(&xs[j % S][col8]), p.x + off(j));
    }
    cp_async_commit();
    cp_async_wait<S - 1>();
    float s[8];
    {
      const uint4 xr = xs[i % S][col8];
      const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
      if (p.residual) {
        const uint4 rr = rs[i % S][col8];
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
        uint4 out;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          s[e] = __bfloat162float(xb[e]) + __bfloat162float(rb[e]);
          ob[e] = __float2bfloat16(s[e]);
        }
        *reinterpret_cast<uint4*>(p.residual + off(i)) = out;
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) s[e] = __bfloat162float(xb[e]);
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += s[e] * s[e];
    __syncthreads();
    const float rstd = rsqrtf(norm_row_sum(ss, !p.residual, red) / static_cast<float>(p.k) + p.eps);
    float v[8];
    uint4 yo;
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      yb[e] = __float2bfloat16((s[e] * rstd) * (__bfloat162float(wb[e]) + 1.0f));
      v[e] = __bfloat162float(yb[e]);
    }
    if (p.y) *reinterpret_cast<uint4*>(p.y + off(i)) = yo;
    quant8_store<L>(v, true, p.q, p.sf, r0 + i, col8, p.k);
  }
}

struct MoeCombineSrc {
  const __nv_bfloat16* fc2;
  const int32_t* exp2perm;
  const __nv_bfloat16* expw;
  uint32_t top_k;
  const __nv_bfloat16* shared;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w_gate;
};

struct CombineParams {
  uint8_t* q;
  uint8_t* sf;
  __nv_bfloat16* y;
  __nv_bfloat16* residual;
  MoeCombineSrc src;
  const __nv_bfloat16* w;
  float eps;
  uint32_t m, k, pad_rows;
  uint32_t pad_vec;
};

__device__ __forceinline__ float cta_sum(float v, float* red) {
  v = q36k::warp_sum(v);
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = lane < nwarps ? red[lane] : 0.f;
  return q36k::warp_sum(t);
}

__device__ __forceinline__ void unpack8f(const uint4& raw, float (&v)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ float combine_gate(const uint4& x_raw, const uint4& wg_raw, float* red) {
  float a[8], b[8];
  unpack8f(x_raw, a);
  unpack8f(wg_raw, b);
  float d = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) d = fmaf(a[i], b[i], d);
  const float g = q36k::bf16_round(cta_sum(d, red));
  return 1.0f / (1.0f + expf(-g));
}

template <SfLayout L, bool Q, int kMaxTopK, bool kNorm = true>
__device__ __forceinline__ void combine_finish(const CombineParams& p, uint32_t row, uint32_t col8, size_t off,
                                               float sg, const int32_t (&pi)[kMaxTopK], const float (&wt)[kMaxTopK],
                                               const uint4 (&rows)[kMaxTopK], const uint4& sh_raw, const uint4& r_raw,
                                               const uint4& wn_raw, float* red) {
  float b[8];
  unpack8f(sh_raw, b);
  float acc[8] = {};
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j) {
    if (pi[j] < 0) continue;
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&rows[j]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      acc[2 * i] += wt[j] * f.x;
      acc[2 * i + 1] += wt[j] * f.y;
    }
  }
  if constexpr (!kNorm) {
    uint4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(q36k::bf16_round(acc[i]) + sg * b[i]);
    *reinterpret_cast<uint4*>(p.y + off) = out;
    return;
  }
  float v[8];
  {
    const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&r_raw);
    uint4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float routed = q36k::bf16_round(acc[i]);
      v[i] = routed + sg * b[i];
      v[i] += __bfloat162float(rb[i]);
      ob[i] = __float2bfloat16(v[i]);
    }
    *reinterpret_cast<uint4*>(p.residual + off) = out;
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
  const float rstd = rsqrtf(cta_sum(ss, red) / static_cast<float>(p.k) + p.eps);
  unpack8f(wn_raw, b);
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yb[i] = __float2bfloat16((v[i] * rstd) * (b[i] + 1.0f));
    v[i] = __bfloat162float(yb[i]);
  }
  if (p.y) *reinterpret_cast<uint4*>(p.y + off) = yo;
  if constexpr (Q) quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
}

template <SfLayout L, bool Q, bool kNorm = true>
__global__ void __launch_bounds__(512) moe_combine_norm_kernel(CombineParams p) {
  const MoeCombineSrc& s = p.src;
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = kNorm ? *reinterpret_cast<const uint4*>(p.w + col8 * 8) : make_uint4(0, 0, 0, 0);
  if (blockIdx.x >= p.m) {
    q36k::pdl_wait_trigger();

    if constexpr (Q) {
      if (p.pad_vec) zero_pad_sf_vec<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
      else zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    }
    return;
  }
  __shared__ float red[32];
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
  constexpr int kMaxTopK = 8;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);
  int32_t pi[kMaxTopK];
  float wt[kMaxTopK];
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j) {
    pi[j] = -1;
    wt[j] = 0.f;
    if (static_cast<uint32_t>(j) < s.top_k) {
      const uint32_t e = row * stride + j;
      pi[j] = __ldcg(s.exp2perm + e);
      wt[j] = __bfloat162float(__ldcg(s.expw + e));
    }
  }
  const int32_t psh = s.shared ? -1 : __ldcg(s.exp2perm + row * stride + s.top_k);
  const uint4 x_raw = __ldcg(reinterpret_cast<const uint4*>(s.x + off));
  const uint4 r_raw = kNorm ? __ldcg(reinterpret_cast<const uint4*>(p.residual + off)) : make_uint4(0, 0, 0, 0);
  const float sg = combine_gate(x_raw, wg_raw, red);
  q36k::pdl_wait_trigger();
  uint4 rows[kMaxTopK];
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j)
    if (pi[j] >= 0) rows[j] = *reinterpret_cast<const uint4*>(s.fc2 + static_cast<size_t>(pi[j]) * p.k + col8 * 8);
  const uint4 sh_raw =
      *reinterpret_cast<const uint4*>(s.shared ? s.shared + off : s.fc2 + static_cast<size_t>(psh) * p.k + col8 * 8);
  combine_finish<L, Q, kMaxTopK, kNorm>(p, row, col8, off, sg, pi, wt, rows, sh_raw, r_raw, wn_raw, red);
}

template <SfLayout L>
__device__ __forceinline__ void combine_finish_q36(const CombineParams& p, uint32_t row, uint32_t col8, size_t off,
                                                   float sg, const int32_t (&pi)[8], const float (&wt)[8],
                                                   const uint4 (&rows)[8], const uint4& sh_raw, const uint4& r_raw,
                                                   const uint4& wn_raw, float* red) {
  float b[8];
  unpack8f(sh_raw, b);
  float acc[8] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (pi[j] < 0) continue;
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&rows[j]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      acc[2 * i] += wt[j] * f.x;
      acc[2 * i + 1] += wt[j] * f.y;
    }
  }
  float v[8];
  {
    const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&r_raw);
    uint4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float routed = q36k::bf16_round(acc[i]);
      v[i] = routed + sg * b[i];
      v[i] += __bfloat162float(rb[i]);
      ob[i] = __float2bfloat16(v[i]);
    }
    *reinterpret_cast<uint4*>(p.residual + off) = out;
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
  const float rstd = rsqrtf(cta_sum(ss, red) / static_cast<float>(p.k) + p.eps);
  unpack8f(wn_raw, b);
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yb[i] = __float2bfloat16((v[i] * rstd) * (b[i] + 1.0f));
    v[i] = __bfloat162float(yb[i]);
  }
  if (p.y) *reinterpret_cast<uint4*>(p.y + off) = yo;
  quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
}

template <SfLayout L>
__global__ void __launch_bounds__(512) moe_combine_norm_q36_kernel(CombineParams p) {
  const MoeCombineSrc& s = p.src;
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  if (blockIdx.x >= p.m) {
    q36k::pdl_wait_trigger();
    if (p.pad_vec) zero_pad_sf_vec<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    else zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  __shared__ float red[32];
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
  constexpr int kMaxTopK = 8;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);
  int32_t pi[kMaxTopK];
  float wt[kMaxTopK];
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j) {
    pi[j] = -1;
    if (static_cast<uint32_t>(j) < s.top_k) {
      const uint32_t e = row * stride + j;
      pi[j] = __ldcg(s.exp2perm + e);
      wt[j] = __bfloat162float(__ldcg(s.expw + e));
    }
  }
  const int32_t psh = s.shared ? -1 : __ldcg(s.exp2perm + row * stride + s.top_k);
  const uint4 x_raw = __ldcg(reinterpret_cast<const uint4*>(s.x + off));
  const uint4 r_raw = __ldcg(reinterpret_cast<const uint4*>(p.residual + off));
  const float sg = combine_gate(x_raw, wg_raw, red);
  q36k::pdl_wait_trigger();
  uint4 rows[kMaxTopK];
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j)
    if (pi[j] >= 0) rows[j] = *reinterpret_cast<const uint4*>(s.fc2 + static_cast<size_t>(pi[j]) * p.k + col8 * 8);
  const uint4 sh_raw =
      *reinterpret_cast<const uint4*>(s.shared ? s.shared + off : s.fc2 + static_cast<size_t>(psh) * p.k + col8 * 8);
  combine_finish_q36<L>(p, row, col8, off, sg, pi, wt, rows, sh_raw, r_raw, wn_raw, red);
}

constexpr int kCbTopK = 8;
constexpr int kCbStages = 2;
constexpr int kCbCtas = 3;
constexpr uint32_t kCbK = 2048;
constexpr uint32_t kCbThreads = kCbK / 8;
constexpr uint32_t kCbWarps = kCbThreads / 32;
constexpr uint32_t kCbMaxRows = 64;
constexpr uint32_t kCbMaxStride = kCbTopK + 1;
constexpr uint32_t kCbGateRows = 32;
struct CbSmem {
  uint4 d[kCbStages][kCbTopK][kCbThreads];
  int32_t pi[kCbMaxRows * kCbMaxStride];
  __nv_bfloat16 wt[kCbMaxRows * kCbMaxStride];
  float sg[kCbMaxRows];
  float gred[kCbGateRows][kCbWarps];
  float red[32];
};

template <SfLayout L, bool Q, bool kNorm = true>
__global__ void __launch_bounds__(kCbThreads, kCbCtas) moe_combine_norm_ring_kernel(CombineParams p, uint32_t ctas) {
  constexpr int S = kCbStages;
  extern __shared__ __align__(16) unsigned char cb_raw[];
  CbSmem& sm = *reinterpret_cast<CbSmem*>(cb_raw);
  const MoeCombineSrc& s = p.src;
  const uint32_t col8 = threadIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = p.w ? *reinterpret_cast<const uint4*>(p.w + col8 * 8) : make_uint4(0, 0, 0, 0);
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    if constexpr (Q) zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * p.m / ctas);
  const uint32_t n = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1) * p.m / ctas) - r0;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);
  const uint32_t base = q36k::smem_u32(&sm.d[0][0][col8]);
  constexpr uint32_t kChunkBytes = kCbThreads * 16, kStageBytes = kCbTopK * kChunkBytes;
  const auto off = [&](uint32_t i) { return static_cast<size_t>(r0 + i) * kCbK + col8 * 8; };
  const auto ld = [](const __nv_bfloat16* ptr) { return __ldcg(reinterpret_cast<const uint4*>(ptr)); };
  constexpr uint32_t kU = 4;
  uint4 xr[kU];
  const auto load_x = [&](uint32_t i) {
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u)
      if (i + u < n) xr[u] = ld(s.x + off(i + u));
  };
  uint4 res_n = make_uint4(0, 0, 0, 0), sh_n = res_n;
  if (n > 0 && p.residual) res_n = ld(p.residual + off(0));
  load_x(0);
  for (uint32_t i = threadIdx.x; i < n * stride; i += kCbThreads) {
    sm.pi[i] = __ldcg(s.exp2perm + r0 * stride + i);
    sm.wt[i] = __ldcg(s.expw + r0 * stride + i);
  }
  {
    float b[8];
    unpack8f(wg_raw, b);
    for (uint32_t g0 = 0; g0 < n; g0 += kCbGateRows) {
      const uint32_t gn = min(kCbGateRows, n - g0);
      for (uint32_t i = 0; i < gn; i += kU) {
        uint4 cur[kU];
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) cur[u] = xr[u];
        load_x(g0 + i + kU);
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
          if (i + u >= gn) break;
          float a[8];
          unpack8f(cur[u], a);
          float d = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) d = fmaf(a[e], b[e], d);
          d = q36k::warp_sum(d);
          if (lane == 0) sm.gred[i + u][warp] = d;
        }
      }
      __syncthreads();
      for (uint32_t i = warp; i < gn; i += kCbWarps) {
        const float g = q36k::bf16_round(q36k::warp_sum(lane < kCbWarps ? sm.gred[i][lane] : 0.f));
        if (lane == 0) sm.sg[g0 + i] = 1.0f / (1.0f + expf(-g));
      }
      __syncthreads();
    }
  }
  q36k::pdl_wait_trigger();
  __syncthreads();
  const auto issue = [&](uint32_t i) {
    const uint32_t st = base + (i % S) * kStageBytes;
#pragma unroll
    for (int j = 0; j < kCbTopK; ++j) {
      const int32_t pj = static_cast<uint32_t>(j) < s.top_k ? sm.pi[i * stride + j] : -1;
      if (pj >= 0) cp_async16(st + j * kChunkBytes, s.fc2 + static_cast<size_t>(pj) * kCbK + col8 * 8);
    }
    sh_n = ld(s.shared ? s.shared + off(i) : s.fc2 + static_cast<size_t>(sm.pi[i * stride + s.top_k]) * kCbK + col8 * 8);
  };
  if (n > 0) issue(0);
  cp_async_commit();
  for (uint32_t i = 0; i < n; ++i) {
    const uint4 sh_raw = sh_n, r_raw = res_n;
    if (i + 1 < n) {
      issue(i + 1);
      if (p.residual) res_n = ld(p.residual + off(i + 1));
    }
    cp_async_commit();
    cp_async_wait<S - 1>();
    const uint4(&d)[kCbTopK][kCbThreads] = sm.d[i % S];
    int32_t pi[kCbTopK];
    float wt[kCbTopK];
    uint4 rows[kCbTopK];
#pragma unroll
    for (int j = 0; j < kCbTopK; ++j) {
      pi[j] = -1;
      wt[j] = 0.f;
      if (static_cast<uint32_t>(j) < s.top_k) {
        pi[j] = sm.pi[i * stride + j];
        wt[j] = __bfloat162float(sm.wt[i * stride + j]);
      }
      if (pi[j] >= 0) rows[j] = d[j][col8];
    }
    combine_finish<L, Q, kCbTopK, kNorm>(p, r0 + i, col8, off(i), sm.sg[i], pi, wt, rows, sh_raw, r_raw, wn_raw, sm.red);
  }
}

__device__ __forceinline__ int64_t sf_off_rt(uint32_t l, int64_t r, int64_t c, int64_t kb) {
  return l == 0 ? q36k::mxfp8::sf_offset<SfLayout::Linear>(r, c, kb)
       : l == 1 ? q36k::mxfp8::sf_offset<SfLayout::R8c4>(r, c, kb)
                : q36k::mxfp8::sf_offset<SfLayout::R128c4>(r, c, kb);
}
__global__ void __launch_bounds__(256) sf_relayout_kernel(uint8_t* dst, const uint8_t* src, uint32_t m, uint32_t kb,
                                                          uint32_t rows, uint32_t src_l, uint32_t dst_l) {
  q36k::pdl_wait_trigger();
  const uint32_t kbp = (kb + 3) / 4 * 4, total = rows * kbp;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
    const uint32_t r = i / kbp, c = i - r * kbp;
    dst[sf_off_rt(dst_l, r, c, kb)] = (r < m && c < kb) ? src[sf_off_rt(src_l, r, c, kb)] : uint8_t{0};
  }
}

}

namespace {
inline uint32_t div_up_u(int64_t a, int64_t b) { return static_cast<uint32_t>((a + b - 1) / b); }
inline uint32_t pad_rows_r128(int64_t m) { return static_cast<uint32_t>((m + 127) / 128 * 128 - m); }

inline SfLayout layout_of(bool r128, int64_t sf_layout) {
  if (sf_layout < 0) return r128 ? SfLayout::R128c4 : SfLayout::Linear;
  TORCH_CHECK(sf_layout <= 2, "MXFP8 producer: scale layout 0 (Linear), 1 (R8c4) or 2 (R128c4)");
  return sf_layout == 0 ? SfLayout::Linear : sf_layout == 1 ? SfLayout::R8c4 : SfLayout::R128c4;
}

inline uint32_t pad_rows_for(SfLayout l, int64_t m) {
  if (l == SfLayout::R128c4) return pad_rows_r128(m);
  if (l == SfLayout::R8c4) return static_cast<uint32_t>((m + 7) / 8 * 8 - m);
  return 0u;
}
inline int64_t sf_bytes_for(SfLayout l, int64_t m, int64_t k) {
  const int64_t kb = k / 32, kbp = (kb + 3) / 4 * 4;
  if (l == SfLayout::R128c4) return (m + 127) / 128 * 128 * kbp;
  if (l == SfLayout::R8c4) return (m + 7) / 8 * 8 * kbp;
  return m * kb;
}

inline uint32_t pad_vec_for(const uint8_t* sf) {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_Q36_LOWB_PAD");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  return on && (reinterpret_cast<uintptr_t>(sf) & 3u) == 0 ? 1u : 0u;
}

inline bool combine_q36_on() {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_Q36_MOE_COMBINE_Q36");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
}

void act_quant(at::Tensor& q, at::Tensor& sf, const at::Tensor& x, const c10::optional<at::Tensor>& gate, int64_t src,
               int64_t m, int64_t k, int64_t ld, int64_t ld_gate, int64_t hd, bool r128, bool pdl, int64_t sf_layout) {
  if (m == 0) return;
  TORCH_CHECK(k % 32 == 0 && ld % 8 == 0, "act_quant: k % 32, ld % 8");
  const SfLayout lay = layout_of(r128, sf_layout);
  TORCH_CHECK(lay != SfLayout::R8c4 || sf.numel() >= sf_bytes_for(lay, m, k), "act_quant: R8c4 scale buffer size");
  ActParams p{q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), static_cast<uint32_t>(m), static_cast<uint32_t>(k),
              pad_rows_for(lay, m), pad_vec_for(sf.data_ptr<uint8_t>())};
  const int sms = q36_ops::sm_count(x);
  const int64_t groups = m * (k / 8);
  const int64_t u4_waves = src == 2 ? 8 : 1;
  const bool u4 = div_up_u(groups, 256 * 4) >= static_cast<uint32_t>(u4_waves * sms);
  LaunchCfg c;
  c.grid = dim3(std::max<uint32_t>(1, div_up_u(groups, 256 * (u4 ? 4 : 1))));
  c.block = dim3(256);
  c.stream = q36_ops::stream_for(x);
  c.pdl = pdl;
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
#define Q36_ACT(L)                                                                                                 \
  do {                                                                                                             \
    if (src == 0) {                                                                                                \
      SrcBf16 s{xp, static_cast<uint32_t>(ld)};                                                                    \
      if (u4) launch(act_quant_kernel<L, 4, SrcBf16>, c, p, s); else launch(act_quant_kernel<L, 1, SrcBf16>, c, p, s); \
    } else if (src == 1) {                                                                                         \
      SrcSiluMul s{xp, static_cast<uint32_t>(ld), static_cast<uint32_t>(k)};                                       \
      if (u4) launch(act_quant_kernel<L, 4, SrcSiluMul>, c, p, s); else launch(act_quant_kernel<L, 1, SrcSiluMul>, c, p, s); \
    } else {                                                                                                       \
      TORCH_CHECK(gate.has_value(), "act_quant: attention gate source needs gate");                                \
      SrcAttnGate s{xp, reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr()), static_cast<uint32_t>(ld),       \
                    static_cast<uint32_t>(ld_gate), static_cast<uint32_t>(hd)};                                    \
      if (u4) launch(act_quant_kernel<L, 4, SrcAttnGate>, c, p, s); else launch(act_quant_kernel<L, 1, SrcAttnGate>, c, p, s); \
    }                                                                                                              \
  } while (0)
  if (lay == SfLayout::R128c4) Q36_ACT(SfLayout::R128c4);
  else if (lay == SfLayout::R8c4) Q36_ACT(SfLayout::R8c4);
  else Q36_ACT(SfLayout::Linear);
#undef Q36_ACT
}

void add_rmsnorm_quant(at::Tensor& q, at::Tensor& sf, const c10::optional<at::Tensor>& y,
                       const c10::optional<at::Tensor>& residual, const at::Tensor& x, const at::Tensor& w, double eps,
                       int64_t m, int64_t k, bool r128, bool pdl, int64_t sf_layout) {
  if (m == 0) return;
  TORCH_CHECK(k % 256 == 0 && k / 8 <= 1024, "add_rmsnorm_quant: k");
  const SfLayout lay = layout_of(r128, sf_layout);
  TORCH_CHECK(lay != SfLayout::R8c4 || sf.numel() >= sf_bytes_for(lay, m, k), "add_rmsnorm_quant: R8c4 scale buffer size");
  NormParams p{q.data_ptr<uint8_t>(),
               sf.data_ptr<uint8_t>(),
               y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr,
               residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual->data_ptr()) : nullptr,
               reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
               reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
               static_cast<float>(eps),
               static_cast<uint32_t>(m),
               static_cast<uint32_t>(k),
               pad_rows_for(lay, m),
               0u};

  p.pad_vec = (k == 2048 && m >= 2048) ? 0u : pad_vec_for(p.sf);
  LaunchCfg c;
  c.stream = q36_ops::stream_for(x);
  c.pdl = pdl;
  const bool extra = p.pad_rows > 0;
  if (k == 2048 && m >= 2048) {
    const uint32_t ctas = std::min<uint32_t>(static_cast<uint32_t>(m), q36_ops::sm_count(x) * kNormRingCtas);
    c.grid = dim3(ctas + (extra ? 1 : 0));
    c.block = dim3(256);
    if (lay == SfLayout::R128c4) launch(add_rmsnorm_quant_ring_kernel<SfLayout::R128c4>, c, p, ctas);
    else if (lay == SfLayout::R8c4) launch(add_rmsnorm_quant_ring_kernel<SfLayout::R8c4>, c, p, ctas);
    else launch(add_rmsnorm_quant_ring_kernel<SfLayout::Linear>, c, p, ctas);
    return;
  }
  c.grid = dim3(static_cast<uint32_t>(m) + (extra ? 1 : 0));
  c.block = dim3(static_cast<uint32_t>(k / 8));
  if (lay == SfLayout::R128c4) launch(add_rmsnorm_quant_kernel<SfLayout::R128c4>, c, p);
  else if (lay == SfLayout::R8c4) launch(add_rmsnorm_quant_kernel<SfLayout::R8c4>, c, p);
  else launch(add_rmsnorm_quant_kernel<SfLayout::Linear>, c, p);
}

void embed_rmsnorm_quant(at::Tensor& q, at::Tensor& sf, const c10::optional<at::Tensor>& y, at::Tensor& residual,
                         const at::Tensor& table, const at::Tensor& ids, const at::Tensor& w, double eps, int64_t m,
                         int64_t k, bool r128, bool pdl, int64_t sf_layout) {
  if (m == 0) return;
  TORCH_CHECK(k % 256 == 0 && k / 8 <= 1024, "embed_rmsnorm_quant: k");
  TORCH_CHECK(table.is_cuda() && table.is_contiguous() && table.scalar_type() == at::kBFloat16 && table.dim() == 2 &&
                  table.size(1) == k,
              "embed_rmsnorm_quant: table [V, k] bf16");
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() &&
                  (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) && ids.numel() >= m,
              "embed_rmsnorm_quant: ids int32/int64 [>= m]");
  const SfLayout lay = layout_of(r128, sf_layout);
  TORCH_CHECK(lay != SfLayout::R8c4 || sf.numel() >= sf_bytes_for(lay, m, k),
              "embed_rmsnorm_quant: R8c4 scale buffer size");
  EmbedNormParams p{q.data_ptr<uint8_t>(),
                    sf.data_ptr<uint8_t>(),
                    y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr,
                    reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(table.data_ptr()),
                    ids.data_ptr(),
                    reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
                    table.size(0),
                    static_cast<float>(eps),
                    static_cast<uint32_t>(m),
                    static_cast<uint32_t>(k),
                    pad_rows_for(lay, m),
                    0u};
  p.pad_vec = pad_vec_for(p.sf);
  LaunchCfg c;
  c.stream = q36_ops::stream_for(ids);
  c.pdl = pdl;
  const bool extra = p.pad_rows > 0;
  c.grid = dim3(static_cast<uint32_t>(m) + (extra ? 1 : 0));
  c.block = dim3(static_cast<uint32_t>(k / 8));
  const bool i32 = ids.scalar_type() == at::kInt;
#define Q36_EMB(L)                                                        \
  do {                                                                    \
    if (i32) launch(embed_rmsnorm_quant_kernel<L, int32_t>, c, p);        \
    else launch(embed_rmsnorm_quant_kernel<L, int64_t>, c, p);            \
  } while (0)
  if (lay == SfLayout::R128c4) Q36_EMB(SfLayout::R128c4);
  else if (lay == SfLayout::R8c4) Q36_EMB(SfLayout::R8c4);
  else Q36_EMB(SfLayout::Linear);
#undef Q36_EMB
}

void mtp_prep(at::Tensor& out, const at::Tensor& table, const at::Tensor& ids, const at::Tensor& h,
              const at::Tensor& w_emb, const at::Tensor& w_hid, double eps, int64_t m, int64_t k, bool pdl) {
  if (m == 0) return;
  TORCH_CHECK(k % 256 == 0 && k / 8 <= 1024, "mtp_prep: k");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(0) >= m &&
                  out.size(1) == 2 * k && out.stride(1) == 1 && out.stride(0) % 8 == 0,
              "mtp_prep: out [>= m, 2k] bf16");
  TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kBFloat16 && table.dim() == 2 && table.size(1) == k &&
                  table.stride(1) == 1 && table.stride(0) % 8 == 0,
              "mtp_prep: table [V, k] bf16");
  TORCH_CHECK(h.is_cuda() && h.scalar_type() == at::kBFloat16 && h.dim() == 2 && h.size(0) >= m && h.size(1) == k &&
                  h.stride(1) == 1 && h.stride(0) % 8 == 0,
              "mtp_prep: h [>= m, k] bf16");
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() &&
                  (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) && ids.numel() >= m,
              "mtp_prep: ids int32/int64 [>= m]");
  MtpPrepParams p{reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                  reinterpret_cast<const __nv_bfloat16*>(table.data_ptr()),
                  ids.data_ptr(),
                  reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
                  reinterpret_cast<const __nv_bfloat16*>(w_emb.data_ptr()),
                  reinterpret_cast<const __nv_bfloat16*>(w_hid.data_ptr()),
                  out.stride(0),
                  table.stride(0),
                  h.stride(0),
                  table.size(0),
                  static_cast<float>(eps),
                  static_cast<uint32_t>(m),
                  static_cast<uint32_t>(k)};
  LaunchCfg c;
  c.grid = dim3(static_cast<uint32_t>(m));
  c.block = dim3(static_cast<uint32_t>(k / 8));
  c.stream = q36_ops::stream_for(ids);
  c.pdl = pdl;
  if (ids.scalar_type() == at::kInt) launch(mtp_prep_kernel<int32_t>, c, p);
  else launch(mtp_prep_kernel<int64_t>, c, p);
}

static inline int64_t combine_ring_min_m() {
  static const int64_t min_m = [] {
    const char* v = std::getenv("VLLM_Q36_MOE_COMBINE_RING_MIN_M");
    if (!v || v[0] == '\0') return int64_t{512};
    const int64_t parsed = std::strtoll(v, nullptr, 10);
    return parsed > 0 ? parsed : int64_t{512};
  }();
  return min_m;
}

void moe_combine(const c10::optional<at::Tensor>& q, const c10::optional<at::Tensor>& sf,
                 const c10::optional<at::Tensor>& y, const c10::optional<at::Tensor>& residual, const at::Tensor& fc2,
                 const at::Tensor& exp2perm, const at::Tensor& expw, const c10::optional<at::Tensor>& shared,
                 const at::Tensor& x, const at::Tensor& w_gate, const c10::optional<at::Tensor>& w_norm, double eps,
                 int64_t m, int64_t top_k, bool r128, bool pdl, int64_t sf_layout) {
  if (m == 0) return;
  const int64_t k = x.size(-1);
  TORCH_CHECK(k % 256 == 0 && k / 8 <= 512 && top_k >= 1 && top_k <= 8, "moe_combine: k, top_k");
  TORCH_CHECK(residual.has_value() == w_norm.has_value(), "moe_combine: residual and w_norm together");
  TORCH_CHECK(residual.has_value() || y.has_value(), "moe_combine: no output");
  const bool quant = q.has_value();
  TORCH_CHECK(!quant || (sf.has_value() && residual.has_value()), "moe_combine: quantized output needs sf and the norm");
  const SfLayout lay = layout_of(r128, sf_layout);
  TORCH_CHECK(!quant || lay != SfLayout::R8c4 || sf->numel() >= sf_bytes_for(lay, m, k), "moe_combine: R8c4 scale buffer size");
  CombineParams p{};
  p.q = quant ? q->data_ptr<uint8_t>() : nullptr;
  p.sf = quant ? sf->data_ptr<uint8_t>() : nullptr;
  p.y = y.has_value() ? reinterpret_cast<__nv_bfloat16*>(y->data_ptr()) : nullptr;
  p.residual = residual.has_value() ? reinterpret_cast<__nv_bfloat16*>(residual->data_ptr()) : nullptr;
  p.src.fc2 = reinterpret_cast<const __nv_bfloat16*>(fc2.data_ptr());
  p.src.exp2perm = exp2perm.data_ptr<int32_t>();
  p.src.expw = reinterpret_cast<const __nv_bfloat16*>(expw.data_ptr());
  p.src.top_k = static_cast<uint32_t>(top_k);
  p.src.shared = shared.has_value() ? reinterpret_cast<const __nv_bfloat16*>(shared->data_ptr()) : nullptr;
  p.src.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.src.w_gate = reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr());
  p.w = w_norm.has_value() ? reinterpret_cast<const __nv_bfloat16*>(w_norm->data_ptr()) : nullptr;
  p.eps = static_cast<float>(eps);
  p.m = static_cast<uint32_t>(m);
  p.k = static_cast<uint32_t>(k);
  p.pad_rows = quant ? pad_rows_for(lay, m) : 0u;
  const bool use_ring = k == static_cast<int64_t>(kCbK) && m >= combine_ring_min_m();

  p.pad_vec = quant && !use_ring ? pad_vec_for(p.sf) : 0u;
  LaunchCfg c;
  c.stream = q36_ops::stream_for(x);
  c.pdl = pdl;
  const bool extra = p.pad_rows > 0;
  if (use_ring) {
    const uint32_t ctas = std::min<uint32_t>(static_cast<uint32_t>(m), q36_ops::sm_count(x) * kCbCtas);

    const uint32_t need = div_up_u(m, kCbMaxRows);
    const uint32_t nct = std::max(ctas, need);
    c.grid = dim3(nct + (extra ? 1 : 0));
    c.block = dim3(kCbThreads);
    c.smem = sizeof(CbSmem);
    if (quant) {
      if (lay == SfLayout::R128c4) { ensure_attrs(moe_combine_norm_ring_kernel<SfLayout::R128c4, true, true>, sizeof(CbSmem)); launch(moe_combine_norm_ring_kernel<SfLayout::R128c4, true, true>, c, p, nct); }
      else if (lay == SfLayout::R8c4) { ensure_attrs(moe_combine_norm_ring_kernel<SfLayout::R8c4, true, true>, sizeof(CbSmem)); launch(moe_combine_norm_ring_kernel<SfLayout::R8c4, true, true>, c, p, nct); }
      else { ensure_attrs(moe_combine_norm_ring_kernel<SfLayout::Linear, true, true>, sizeof(CbSmem)); launch(moe_combine_norm_ring_kernel<SfLayout::Linear, true, true>, c, p, nct); }
    } else if (residual.has_value()) {
      ensure_attrs(moe_combine_norm_ring_kernel<SfLayout::Linear, false, true>, sizeof(CbSmem));
      launch(moe_combine_norm_ring_kernel<SfLayout::Linear, false, true>, c, p, nct);
    } else {
      ensure_attrs(moe_combine_norm_ring_kernel<SfLayout::Linear, false, false>, sizeof(CbSmem));
      launch(moe_combine_norm_ring_kernel<SfLayout::Linear, false, false>, c, p, nct);
    }
    return;
  }
  c.grid = dim3(static_cast<uint32_t>(m) + (extra ? 1 : 0));
  c.block = dim3(static_cast<uint32_t>(k / 8));
  if (quant && combine_q36_on()) {
    if (lay == SfLayout::R128c4) launch(moe_combine_norm_q36_kernel<SfLayout::R128c4>, c, p);
    else if (lay == SfLayout::R8c4) launch(moe_combine_norm_q36_kernel<SfLayout::R8c4>, c, p);
    else launch(moe_combine_norm_q36_kernel<SfLayout::Linear>, c, p);
    return;
  }
  if (quant) {
    if (lay == SfLayout::R128c4) launch(moe_combine_norm_kernel<SfLayout::R128c4, true, true>, c, p);
    else if (lay == SfLayout::R8c4) launch(moe_combine_norm_kernel<SfLayout::R8c4, true, true>, c, p);
    else launch(moe_combine_norm_kernel<SfLayout::Linear, true, true>, c, p);
  } else if (residual.has_value()) {
    launch(moe_combine_norm_kernel<SfLayout::Linear, false, true>, c, p);
  } else {
    launch(moe_combine_norm_kernel<SfLayout::Linear, false, false>, c, p);
  }
}

void sf_relayout(at::Tensor& dst, const at::Tensor& src, int64_t m, int64_t k, int64_t src_layout, int64_t dst_layout,
                 bool pdl) {
  if (m == 0) return;
  TORCH_CHECK(k % 32 == 0 && src_layout >= 0 && src_layout <= 2 && (dst_layout == 1 || dst_layout == 2),
              "sf_relayout: k % 32, src layout 0..2, dst layout 1 or 2");
  const SfLayout sl = layout_of(false, src_layout), dl = layout_of(false, dst_layout);
  TORCH_CHECK(src.numel() >= sf_bytes_for(sl, m, k) && dst.numel() >= sf_bytes_for(dl, m, k),
              "sf_relayout: buffer sizes");
  const int64_t rows = dl == SfLayout::R8c4 ? (m + 7) / 8 * 8 : (m + 127) / 128 * 128;
  const int64_t total = rows * ((k / 32 + 3) / 4 * 4);
  LaunchCfg c;
  c.grid = dim3(std::max<uint32_t>(1, std::min<uint32_t>(div_up_u(total, 256), 1024)));
  c.block = dim3(256);
  c.stream = q36_ops::stream_for(dst);
  c.pdl = pdl;
  launch(sf_relayout_kernel, c, dst.data_ptr<uint8_t>(), src.data_ptr<uint8_t>(), static_cast<uint32_t>(m),
         static_cast<uint32_t>(k / 32), static_cast<uint32_t>(rows), static_cast<uint32_t>(src_layout),
         static_cast<uint32_t>(dst_layout));
}

}
