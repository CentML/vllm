

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "../common/pdl.cuh"
#include "mxfp8_device.cuh"
#include "q36k/comm.cuh"

namespace q36k::mxfp8 {
namespace {

enum class Map { Identity, Shuffle, W13 };

struct Params {
  const __nv_bfloat16* x;
  int64_t ldx;
  int64_t x_batch;
  uint8_t* q;
  uint8_t* sf;
  int64_t sf_batch;
  int64_t rows;
  int64_t row_begin;
  int64_t num_rows;
  int64_t k;
  int64_t batches;
  int64_t pad_rows;
};

template <Map M>
__device__ __forceinline__ int64_t src_row(int64_t d, int64_t rows) {
  if constexpr (M == Map::Identity) {
    return d;
  } else if constexpr (M == Map::Shuffle) {
    return shuffle_src_row(d);
  } else {
    return w13_gated_src_row(d, rows);
  }
}

template <SfLayout L, Map M>
__global__ void __launch_bounds__(256) quant_kernel(Params p) {
  const int64_t chunks_per_row = p.k / 8;
  const int64_t kb = p.k / 32;
  const int64_t total = p.batches * p.num_rows * chunks_per_row;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int lane = threadIdx.x & 31;

  const int64_t warp_base0 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) - lane;

  q36k::pdl_wait();
  for (int64_t base = warp_base0; base < total; base += stride) {
    const int64_t t = base + lane;
    const bool valid = t < total;
    float vals[8];
    float amax = 0.f;
    int64_t out_row = 0, batch = 0, chunk = 0;
    if (valid) {
      chunk = t % chunks_per_row;
      const int64_t rr = t / chunks_per_row;
      out_row = p.row_begin + rr % p.num_rows;
      batch = rr / p.num_rows;
      const int64_t srow = src_row<M>(out_row, p.rows) - p.row_begin;
      const uint4 raw = *reinterpret_cast<const uint4*>(p.x + batch * p.x_batch + srow * p.ldx + chunk * 8);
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
    if (valid) {
      const uint32_t s = float_to_ue8m0(amax * (1.0f / 448.0f));
      const float inv = ue8m0_to_inv_scale(s);
      uint32_t packed[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const __nv_fp8x2_storage_t lo =
            __nv_cvt_float2_to_fp8x2(make_float2(vals[4 * i] * inv, vals[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vals[4 * i + 2] * inv, vals[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
        packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
      }
      if (p.q != nullptr) {
        *reinterpret_cast<uint2*>(p.q + (batch * p.rows + out_row) * p.k + chunk * 8) =
            make_uint2(packed[0], packed[1]);
      }
      if ((lane & 3) == 0) {
        p.sf[batch * p.sf_batch + sf_offset<L>(out_row, chunk / 4, kb)] = static_cast<uint8_t>(s);
      }
    }
  }
  if constexpr (L != SfLayout::Linear) {
    const int64_t kbp = (kb + 3) / 4 * 4;
    const int64_t pad = p.pad_rows * kbp;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pad; i += stride) {
      p.sf[sf_offset<L>(p.rows + i / kbp, i % kbp, kb)] = 0;
    }
  }
  q36k::pdl_trigger();
}

struct ActParams {
  uint8_t* q;
  uint8_t* sf;
  uint32_t m, k, pad_rows;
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
  zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, blockIdx.x * 256 + threadIdx.x, gridDim.x * 256);
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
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
};

template <SfLayout L>
__global__ void __launch_bounds__(1024) add_rmsnorm_quant_kernel(NormParams p) {
  if (blockIdx.x >= p.m) {
    q36k::pdl_wait_trigger();
    zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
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

struct CombineParams {
  uint8_t* q;
  uint8_t* sf;
  __nv_bfloat16* y;
  __nv_bfloat16* residual;
  MoeCombineSrc src;
  const __nv_bfloat16* w;
  float eps;
  uint32_t m, k, pad_rows;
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

template <SfLayout L, bool Q, int kMaxTopK>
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

template <SfLayout L, bool Q>
__global__ void __launch_bounds__(512) moe_combine_norm_kernel(CombineParams p) {
  const MoeCombineSrc& s = p.src;
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  if (blockIdx.x >= p.m) {
    q36k::pdl_wait_trigger();
    if constexpr (Q) zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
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
  combine_finish<L, Q, kMaxTopK>(p, row, col8, off, sg, pi, wt, rows, sh_raw, r_raw, wn_raw, red);
}

constexpr int kCbTopK = 8;
constexpr int kCbChunks = kCbTopK + 3;
constexpr int kCbShared = kCbTopK, kCbX = kCbTopK + 1, kCbRes = kCbTopK + 2;
constexpr int kCbStages = 2;
constexpr int kCbCtas = 2;
constexpr uint32_t kCbK = 2048;
constexpr uint32_t kCbThreads = kCbK / 8;
constexpr uint32_t kCbMaxRows = 192;
constexpr uint32_t kCbMaxStride = kCbTopK + 1;
struct CbSmem {
  uint4 d[kCbStages][kCbChunks][kCbThreads];
  int32_t pi[kCbMaxRows * kCbMaxStride];
  __nv_bfloat16 wt[kCbMaxRows * kCbMaxStride];
  float red[32];
};

template <SfLayout L, bool Q>
__global__ void __launch_bounds__(kCbThreads, kCbCtas) moe_combine_norm_ring_kernel(CombineParams p, uint32_t ctas) {
  constexpr int S = kCbStages;
  extern __shared__ __align__(16) unsigned char cb_raw[];
  CbSmem& sm = *reinterpret_cast<CbSmem*>(cb_raw);
  const MoeCombineSrc& s = p.src;
  const uint32_t col8 = threadIdx.x;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    if constexpr (Q) zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * p.m / ctas);
  const uint32_t n = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1) * p.m / ctas) - r0;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);

  for (uint32_t i = threadIdx.x; i < n * stride; i += kCbThreads) {
    sm.pi[i] = __ldcg(s.exp2perm + r0 * stride + i);
    sm.wt[i] = __ldcg(s.expw + r0 * stride + i);
  }
  q36k::pdl_wait_trigger();
  __syncthreads();
  const uint32_t base = q36k::smem_u32(&sm.d[0][0][col8]);
  constexpr uint32_t kChunkBytes = kCbThreads * 16, kStageBytes = kCbChunks * kChunkBytes;
  const auto issue = [&](uint32_t i) {
    const uint32_t st = base + (i % S) * kStageBytes;
    const uint32_t row = r0 + i;
    const size_t off = static_cast<size_t>(row) * kCbK + col8 * 8;
#pragma unroll
    for (int j = 0; j < kCbTopK; ++j) {
      const int32_t pj = static_cast<uint32_t>(j) < s.top_k ? sm.pi[i * stride + j] : -1;
      if (pj >= 0) cp_async16(st + j * kChunkBytes, s.fc2 + static_cast<size_t>(pj) * kCbK + col8 * 8);
    }
    cp_async16(st + kCbShared * kChunkBytes,
               s.shared ? s.shared + off : s.fc2 + static_cast<size_t>(sm.pi[i * stride + s.top_k]) * kCbK + col8 * 8);
    cp_async16(st + kCbX * kChunkBytes, s.x + off);
    cp_async16(st + kCbRes * kChunkBytes, p.residual + off);
  };
#pragma unroll
  for (uint32_t i = 0; i < S - 1; ++i) {
    if (i < n) issue(i);
    cp_async_commit();
  }
  for (uint32_t i = 0; i < n; ++i) {

    if (i + S - 1 < n) issue(i + S - 1);
    cp_async_commit();
    cp_async_wait<S - 1>();
    const uint4(&d)[kCbChunks][kCbThreads] = sm.d[i % S];
    const uint32_t row = r0 + i;
    const size_t off = static_cast<size_t>(row) * kCbK + col8 * 8;
    const float sg = combine_gate(d[kCbX][col8], wg_raw, sm.red);
    int32_t pi[kCbTopK];
    float wt[kCbTopK];
    uint4 rows[kCbTopK];
#pragma unroll
    for (int j = 0; j < kCbTopK; ++j) {
      pi[j] = -1;
      if (static_cast<uint32_t>(j) < s.top_k) {
        pi[j] = sm.pi[i * stride + j];
        wt[j] = __bfloat162float(sm.wt[i * stride + j]);
      }
      if (pi[j] >= 0) rows[j] = d[j][col8];
    }
    combine_finish<L, Q, kCbTopK>(p, row, col8, off, sg, pi, wt, rows, d[kCbShared][col8], d[kCbRes][col8], wn_raw,
                                  sm.red);
  }
}

template <SfLayout L, bool kQuant = true>
__device__ __forceinline__ void ar_norm_row(const NormParams& p, uint32_t row, uint32_t col8, size_t off,
                                            const uint4& xr, const uint4& rr, const uint4& wr, float* red) {
  float s[8];
  {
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
  if constexpr (kQuant) quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
}

__device__ __forceinline__ uint4 ar_exchange(const q36k_comm_t& c, uint32_t b, uint32_t kc, uint32_t col8, uint4 part,
                                             bool first) {
  const comm::LamportRow lr = comm::lamport_row(c, b, kc);
  const uint32_t voff = col8 * 16;
  comm::lamport_push(lr, voff, comm::lamport_fix(part));
  if (first) q36k::pdl_trigger();
  uint4 w[comm::kWorld];
  comm::lamport_poll1(lr, voff, w);
  comm::lamport_repoison(lr, voff);
  return comm::lamport_reduce(w);
}

template <SfLayout L>
__global__ void __launch_bounds__(1024) ar_add_rmsnorm_quant_kernel(NormParams p, q36k_comm_t c, uint32_t ctas) {
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t b = blockIdx.x, col8 = threadIdx.x;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  uint4 rr = make_uint4(0, 0, 0, 0);
  if (p.residual) rr = __ldcg(reinterpret_cast<const uint4*>(p.residual + static_cast<size_t>(b) * p.k + col8 * 8));
  __shared__ float red[1024];
  q36k::pdl_wait();
  uint32_t* ctr = comm::counters(c);
  uint32_t kc = comm::ld_volatile_u32(ctr + b);
  for (uint32_t row = b; row < p.m; row += c.max_rows, ++kc) {
    const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
    if (row != b) {
      comm::lamport_fence();
      __syncthreads();
      if (p.residual) rr = *reinterpret_cast<const uint4*>(p.residual + off);
    }
    const uint4 xr = ar_exchange(c, b, kc, col8, *reinterpret_cast<const uint4*>(p.x + off), row == b);
    ar_norm_row<L>(p, row, col8, off, xr, rr, wr, red);
  }
  if (threadIdx.x == 0) ctr[b] = kc;
}

template <SfLayout L>
__global__ void __launch_bounds__(1024) ar_pushed_add_rmsnorm_quant_kernel(NormParams p, q36k_comm_t c, uint32_t ctas) {
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  uint4 rr = make_uint4(0, 0, 0, 0);
  if (p.residual) rr = __ldcg(reinterpret_cast<const uint4*>(p.residual + off));
  uint32_t* ctr = comm::counters(c);
  const uint32_t kc = comm::ld_cg_u32(ctr + row);
  const comm::LamportRow lr = comm::lamport_row(c, row, kc);
  uint4 w[comm::kWorld];
  comm::lamport_poll1(lr, col8 * 16, w);
  comm::lamport_repoison(lr, col8 * 16);
  q36k::pdl_wait_trigger();
  __shared__ float red[1024];
  ar_norm_row<L>(p, row, col8, off, comm::lamport_reduce(w), rr, wr, red);
  if (threadIdx.x == 0) ctr[row] = kc + 1;
}

template <SfLayout L, bool Q>
__global__ void __launch_bounds__(512) ar_moe_combine_norm_kernel(CombineParams p, q36k_comm_t c, uint32_t ctas) {
  const MoeCombineSrc& s = p.src;
  const uint32_t b = blockIdx.x, col8 = threadIdx.x;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    if constexpr (Q) zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  __shared__ float red[32];
  constexpr int kMaxTopK = 8;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);
  int32_t pi[kMaxTopK], psh;
  float wt[kMaxTopK], sg;
  uint4 r_raw;

  const auto row_inputs = [&](uint32_t row) {
    const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
#pragma unroll
    for (int j = 0; j < kMaxTopK; ++j) {
      pi[j] = -1;
      if (static_cast<uint32_t>(j) < s.top_k) {
        const uint32_t e = row * stride + j;
        pi[j] = __ldcg(s.exp2perm + e);
        wt[j] = __bfloat162float(__ldcg(s.expw + e));
      }
    }
    psh = s.shared ? -1 : __ldcg(s.exp2perm + row * stride + s.top_k);
    const uint4 x_raw = __ldcg(reinterpret_cast<const uint4*>(s.x + off));
    r_raw = __ldcg(reinterpret_cast<const uint4*>(p.residual + off));
    sg = combine_gate(x_raw, wg_raw, red);
  };
  row_inputs(b);
  q36k::pdl_wait();
  uint32_t* ctr = comm::counters(c);
  uint32_t kc = comm::ld_volatile_u32(ctr + b);
  for (uint32_t row = b; row < p.m; row += c.max_rows, ++kc) {
    const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
    if (row != b) {
      comm::lamport_fence();
      row_inputs(row);
    }
    uint4 rows[kMaxTopK];
#pragma unroll
    for (int j = 0; j < kMaxTopK; ++j)
      if (pi[j] >= 0) rows[j] = *reinterpret_cast<const uint4*>(s.fc2 + static_cast<size_t>(pi[j]) * p.k + col8 * 8);
    const uint4 sh_raw =
        *reinterpret_cast<const uint4*>(s.shared ? s.shared + off : s.fc2 + static_cast<size_t>(psh) * p.k + col8 * 8);
    uint4 part;
    {
      float bsh[8];
      unpack8f(sh_raw, bsh);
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
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&part);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float routed = q36k::bf16_round(acc[i]);
        float v = routed + sg * bsh[i];
        v += 0.0f;
        ob[i] = __float2bfloat16(v);
      }
    }
    const uint4 xr = ar_exchange(c, b, kc, col8, part, row == b);

    float v[8];
    {
      const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
      const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&r_raw);
      uint4 out;
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(xb[i]) + __bfloat162float(rb[i]);
        ob[i] = __float2bfloat16(v[i]);
      }
      *reinterpret_cast<uint4*>(p.residual + off) = out;
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
    const float rstd = rsqrtf(cta_sum(ss, red) / static_cast<float>(p.k) + p.eps);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wn_raw);
    uint4 yo;
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      yb[i] = __float2bfloat16((v[i] * rstd) * (__bfloat162float(wb[i]) + 1.0f));
      v[i] = __bfloat162float(yb[i]);
    }
    if (p.y) *reinterpret_cast<uint4*>(p.y + off) = yo;
    if constexpr (Q) quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
  }
  if (threadIdx.x == 0) ctr[b] = kc;
}

constexpr int kBulkPf = 4;

template <SfLayout L, bool kQuant>
__device__ __forceinline__ void bulk_norm_rows(const NormParams& p, const q36k_comm_t& c, const comm::BulkCall& k,
                                               float* red) {
  const uint32_t col8 = threadIdx.x;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  uint32_t r0, r1;
  comm::bulk_rows(k, r0, r1);
  for (uint32_t r = r0; r < r1; r += kBulkPf) {
    uint4 xr[kBulkPf], rr[kBulkPf];
#pragma unroll
    for (int u = 0; u < kBulkPf; ++u) {
      if (r + u < r1)
        rr[u] = p.residual ? __ldcg(reinterpret_cast<const uint4*>(p.residual + static_cast<size_t>(r + u) * p.k) + col8)
                           : make_uint4(0, 0, 0, 0);
    }
    comm::bulk_take(c, k, r, r1, col8, xr);
#pragma unroll
    for (int u = 0; u < kBulkPf; ++u) {
      if (r + u < r1) {
        __syncthreads();
        ar_norm_row<L, kQuant>(p, r + u, col8, static_cast<size_t>(r + u) * p.k + col8 * 8, xr[u], rr[u], wr, red);
      }
    }
  }
}

template <SfLayout L>
__global__ void __launch_bounds__(512) bulk_add_rmsnorm_quant_kernel(NormParams p, q36k_comm_t c, uint32_t ctas) {
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  q36k::pdl_wait_trigger();
  const comm::BulkCall k = comm::bulk_begin(c, p.m, ctas);
  const uint32_t vpr = p.k / 8;
  comm::bulk_push<4>(c, k, vpr, [&](uint32_t r, uint32_t v) {
    return __ldcg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(r) * p.k) + v);
  });
  comm::bulk_reduce(c, k, vpr);
  __shared__ float red[512];
  bulk_norm_rows<L, true>(p, c, k, red);
  comm::bulk_end(c, k);
}

__device__ __forceinline__ uint4 combine_partial(const CombineParams& p, uint32_t row, uint32_t col8,
                                                 const uint4& wg_raw, float* red) {
  const MoeCombineSrc& s = p.src;
  constexpr int kMaxTopK = 8;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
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
  uint4 rows[kMaxTopK];
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j)
    if (pi[j] >= 0) rows[j] = __ldcg(reinterpret_cast<const uint4*>(s.fc2 + static_cast<size_t>(pi[j]) * p.k + col8 * 8));
  const uint4 sh_raw =
      __ldcg(reinterpret_cast<const uint4*>(s.shared ? s.shared + off : s.fc2 + static_cast<size_t>(psh) * p.k + col8 * 8));
  const float sg = combine_gate(x_raw, wg_raw, red);
  float bsh[8];
  unpack8f(sh_raw, bsh);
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
  uint4 part;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&part);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float routed = q36k::bf16_round(acc[i]);
    float v = routed + sg * bsh[i];
    v += 0.0f;
    ob[i] = __float2bfloat16(v);
  }
  return part;
}

template <SfLayout L, bool Q>
__global__ void __launch_bounds__(512) bulk_moe_combine_norm_kernel(CombineParams p, q36k_comm_t c, uint32_t ctas) {
  if (blockIdx.x >= ctas) {
    q36k::pdl_wait_trigger();
    if constexpr (Q) zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  q36k::pdl_wait_trigger();
  const uint32_t col8 = threadIdx.x;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(p.src.w_gate + col8 * 8);
  __shared__ float red[512];
  const comm::BulkCall k = comm::bulk_begin(c, p.m, ctas);
  const uint32_t vpr = p.k / 8;
  comm::bulk_push<1>(c, k, vpr, [&](uint32_t r, uint32_t) { return combine_partial(p, r, col8, wg_raw, red); });
  comm::bulk_reduce(c, k, vpr);
  NormParams np;
  np.q = p.q;
  np.sf = p.sf;
  np.y = p.y;
  np.residual = p.residual;
  np.x = nullptr;
  np.w = p.w;
  np.eps = p.eps;
  np.m = p.m;
  np.k = p.k;
  np.pad_rows = p.pad_rows;
  bulk_norm_rows<L, Q>(np, c, k, red);
  comm::bulk_end(c, k);
}

template __global__ void quant_kernel<SfLayout::R128c4, Map::Identity>(Params);
template __global__ void quant_kernel<SfLayout::R128c4, Map::Shuffle>(Params);
template __global__ void quant_kernel<SfLayout::R128c4, Map::W13>(Params);

#define Q36K_ACT_QUANT(L)                                                                \
  template __global__ void act_quant_kernel<L, 1, SrcBf16>(ActParams, SrcBf16);         \
  template __global__ void act_quant_kernel<L, 4, SrcBf16>(ActParams, SrcBf16);         \
  template __global__ void act_quant_kernel<L, 1, SrcSiluMul>(ActParams, SrcSiluMul);   \
  template __global__ void act_quant_kernel<L, 4, SrcSiluMul>(ActParams, SrcSiluMul);   \
  template __global__ void act_quant_kernel<L, 1, SrcAttnGate>(ActParams, SrcAttnGate); \
  template __global__ void act_quant_kernel<L, 4, SrcAttnGate>(ActParams, SrcAttnGate); \
  template __global__ void add_rmsnorm_quant_kernel<L>(NormParams);                     \
  template __global__ void add_rmsnorm_quant_ring_kernel<L>(NormParams, uint32_t);      \
  template __global__ void moe_combine_norm_kernel<L, true>(CombineParams);             \
  template __global__ void moe_combine_norm_ring_kernel<L, true>(CombineParams, uint32_t);
Q36K_ACT_QUANT(SfLayout::Linear)
Q36K_ACT_QUANT(SfLayout::R8c4)
Q36K_ACT_QUANT(SfLayout::R128c4)
#undef Q36K_ACT_QUANT

template __global__ void moe_combine_norm_kernel<SfLayout::Linear, false>(CombineParams);
template __global__ void moe_combine_norm_ring_kernel<SfLayout::Linear, false>(CombineParams, uint32_t);

#define Q36K_AR(L)                                                                             \
  template __global__ void ar_add_rmsnorm_quant_kernel<L>(NormParams, q36k_comm_t, uint32_t); \
  template __global__ void ar_pushed_add_rmsnorm_quant_kernel<L>(NormParams, q36k_comm_t, uint32_t); \
  template __global__ void ar_moe_combine_norm_kernel<L, true>(CombineParams, q36k_comm_t, uint32_t);
Q36K_AR(SfLayout::Linear)
Q36K_AR(SfLayout::R8c4)
Q36K_AR(SfLayout::R128c4)
#undef Q36K_AR
template __global__ void ar_moe_combine_norm_kernel<SfLayout::Linear, false>(CombineParams, q36k_comm_t, uint32_t);

#define Q36K_BULK(L)                                                                             \
  template __global__ void bulk_add_rmsnorm_quant_kernel<L>(NormParams, q36k_comm_t, uint32_t); \
  template __global__ void bulk_moe_combine_norm_kernel<L, true>(CombineParams, q36k_comm_t, uint32_t);
Q36K_BULK(SfLayout::Linear)
Q36K_BULK(SfLayout::R8c4)
Q36K_BULK(SfLayout::R128c4)
#undef Q36K_BULK
template __global__ void bulk_moe_combine_norm_kernel<SfLayout::Linear, false>(CombineParams, q36k_comm_t, uint32_t);

}
}
