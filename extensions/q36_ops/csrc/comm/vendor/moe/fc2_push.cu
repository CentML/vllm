#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "../gemm/mxfp8_device.cuh"
#include "q36k/comm.cuh"

namespace q36k::moe {

struct Fc2PushParams {
  const uint8_t* g1;
  const uint8_t* g1_sf;
  const uint8_t* w2;
  const uint8_t* w2_sf;
  const int32_t* exp2perm;
  const __nv_bfloat16* expw;
  const int32_t* cta_batch;
  const int32_t* non_exiting;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w_gate;
  __nv_bfloat16* residual;
  __nv_bfloat16* y;
  uint8_t* q;
  uint8_t* sf;
  const __nv_bfloat16* w_norm;
  int64_t w2_expert_bytes;
  int64_t w2_sf_expert_bytes;
  float eps;
  uint32_t t;
  uint32_t top_k;
  uint32_t max_tiles;
  uint32_t chunk_tiles;
  uint32_t n_stages;
  uint32_t act_sf_layout;
  uint32_t pad_rows;
};

namespace {

using mxfp8::SfLayout;

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kHidden = 2048;
constexpr int kInter = 128;
constexpr int kCols = 16;
constexpr int kMaxT = 24;
constexpr int kGateBatch = 8;
constexpr int kMaxEnt = kMaxT * 9;
constexpr int kBatch = 6;
constexpr int kSfRun = 64;

template <bool kFp8>
struct Geo {
  static constexpr int kRowBytes = kFp8 ? kInter : kInter / 2;
  static constexpr int kTileWBytes = kCols * kRowBytes;
};

struct alignas(16) Smem {
  int32_t perm[kMaxEnt];
  float wt[kMaxEnt];
  float sg[kMaxT];
  float red[kMaxT][8];
  float nred[kWarps];
  uint64_t bar[2];
  uint32_t ntiles;
};

__device__ __forceinline__ uint32_t cvt_e2m1x2(uint32_t byte) {
  uint32_t r;
  const uint16_t h = static_cast<uint16_t>(byte & 0xffu);
  asm("{ .reg .b8 lo, hi;\n mov.b16 {lo, hi}, %1;\n cvt.rn.f16x2.e2m1x2 %0, lo;\n}" : "=r"(r) : "h"(h));
  return r;
}
__device__ __forceinline__ uint32_t cvt_e4m3x2(uint32_t two) {
  uint32_t r;
  const uint16_t h = static_cast<uint16_t>(two & 0xffffu);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h));
  return r;
}
__device__ __forceinline__ float e8m0(uint32_t s) { return __uint_as_float((s & 0xffu) << 23); }

__device__ __forceinline__ uint32_t act_sf_off(uint32_t p, uint32_t layout) {
  if (layout == 0) return p * 4;
  if (layout == 1) return (p >> 3) * 32 + (p & 7) * 4;
  return (p >> 7) * 512 + (p & 31) * 16 + ((p & 127) >> 5) * 4;
}

template <bool kFp8, int kQ>
__global__ void __launch_bounds__(kThreads, 1) fc2_push_kernel(Fc2PushParams p, q36k_comm_t c) {
  using G = Geo<kFp8>;
  constexpr SfLayout kL = static_cast<SfLayout>(kQ > 0 ? kQ - 1 : 0);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  int32_t* texp = reinterpret_cast<int32_t*>(smem_raw + sizeof(Smem));
  unsigned char* wbase = reinterpret_cast<unsigned char*>(texp) + ((p.max_tiles * 4 + 15) & ~15u);
  unsigned char* sfbase = wbase + static_cast<size_t>(p.n_stages) * p.chunk_tiles * G::kTileWBytes;
  __nv_bfloat16* rows =
      reinterpret_cast<__nv_bfloat16*>(sfbase + static_cast<size_t>(p.n_stages) * p.chunk_tiles * 4 * kSfRun);

  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t blk = blockIdx.x, grp = blk >> 1, hf = blk & 1;
  const uint32_t t = p.t, stride = p.top_k + 1, nent = t * stride;
  const bool row_cta = blk < t;
  const uint32_t bar0 = q36k::smem_u32(&sm.bar[0]);
  const uint32_t bar1 = q36k::smem_u32(&sm.bar[1]);

  if (tid == 0) {
    sm.ntiles = min(static_cast<uint32_t>(__ldcg(p.non_exiting)), p.max_tiles);
    q36k::mbar_init(bar0, 1);
    if (p.n_stages > 1) q36k::mbar_init(bar1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (uint32_t i = tid; i < p.max_tiles; i += kThreads) texp[i] = __ldcg(p.cta_batch + i);
  for (uint32_t i = tid; i < nent; i += kThreads) {
    sm.perm[i] = __ldcg(p.exp2perm + i);
    sm.wt[i] = __bfloat162float(__ldcg(p.expw + i));
  }

  const bool col_thread = tid < kHidden / 8;
  uint4 wg = make_uint4(0, 0, 0, 0);
  if (col_thread) wg = *reinterpret_cast<const uint4*>(p.w_gate + tid * 8);
  const size_t roff = static_cast<size_t>(blk) * kHidden + tid * 8;
  uint4 rr = make_uint4(0, 0, 0, 0), wn = make_uint4(0, 0, 0, 0);
  if (row_cta && col_thread) {
    rr = __ldcg(reinterpret_cast<const uint4*>(p.residual + roff));
    wn = *reinterpret_cast<const uint4*>(p.w_norm + tid * 8);
  }
  __syncthreads();
  const uint32_t ntiles = sm.ntiles;
  const uint32_t chunk = p.chunk_tiles;
  constexpr uint32_t kRun = 4 * G::kRowBytes;
  auto issue_chunk = [&](uint32_t c0, uint32_t c1, uint32_t stg) {
    const uint32_t nc = c1 - c0;
    const uint32_t bar = stg == 0 ? bar0 : bar1;
    if (tid == 0) q36k::mbar_arrive_tx(bar, nc * (4 * kRun + 4 * kSfRun));
    const uint32_t wb = q36k::smem_u32(wbase + static_cast<size_t>(stg) * chunk * G::kTileWBytes);
    const uint32_t sb = q36k::smem_u32(sfbase + static_cast<size_t>(stg) * chunk * 4 * kSfRun);
    for (uint32_t i = tid; i < nc * 8; i += kThreads) {
      const uint32_t lu = i >> 3, u = c0 + lu, s = i & 3;
      const uint32_t j0 = 8 * s + 4 * hf;
      if ((i & 4) == 0) {
        const uint8_t* src = p.w2 + texp[u] * p.w2_expert_bytes + static_cast<size_t>(32 * grp + j0) * G::kRowBytes;
        q36k::bulk_load(wb + (lu * 4 + s) * kRun, src, kRun, bar);
      } else {
        const uint8_t* src = p.w2_sf + texp[u] * p.w2_sf_expert_bytes + (grp >> 2) * 512 + j0 * 16;
        q36k::bulk_load(sb + (lu * 4 + s) * kSfRun, src, kSfRun, bar);
      }
    }
  };
  if (ntiles > 0) issue_chunk(0, min(chunk, ntiles), 0);

  if (col_thread) {
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wg);
    for (uint32_t r0 = 0; r0 < t; r0 += kGateBatch) {
      uint4 xg[kGateBatch];
#pragma unroll
      for (int i = 0; i < kGateBatch; ++i) {
        const uint32_t r = r0 + i;
        if (r < t) xg[i] = __ldcg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(r) * kHidden + tid * 8));
      }
#pragma unroll
      for (int i = 0; i < kGateBatch; ++i) {
        const uint32_t r = r0 + i;
        if (r >= t) break;
        const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xg[i]);
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 a = __bfloat1622float2(xh[j]), w = __bfloat1622float2(wh[j]);
          d = fmaf(a.x, w.x, d);
          d = fmaf(a.y, w.y, d);
        }
        d = q36k::warp_sum(d);
        if (lane == 0) sm.red[r][warp] = d;
      }
    }
  }
  __syncthreads();

  for (uint32_t r = warp; r < t; r += kWarps) {
    float v = lane < 8 ? sm.red[r][lane] : 0.f;
    v = q36k::warp_sum(v);
    if (lane == 0) sm.sg[r] = 1.0f / (1.0f + expf(-q36k::bf16_round(v)));
  }

  q36k::pdl_wait();
  q36k::pdl_trigger();

  const uint32_t g = lane >> 2, q = lane & 3;
  uint32_t ph[2] = {0u, 0u};
  uint32_t stg = 0u;
  for (uint32_t c0 = 0; c0 < ntiles; c0 += chunk, stg ^= 1u) {
    const uint32_t c1 = min(c0 + chunk, ntiles);
    const uint32_t nc = c1 - c0;
    if (c1 < ntiles) issue_chunk(c1, min(c1 + chunk, ntiles), stg ^ 1u);
    const uint32_t bar = stg == 0 ? bar0 : bar1;
    const unsigned char* w_stg = wbase + static_cast<size_t>(stg) * chunk * G::kTileWBytes;
    const unsigned char* sf_stg = sfbase + static_cast<size_t>(stg) * chunk * 4 * kSfRun;
    for (uint32_t lu0 = warp; lu0 < nc; lu0 += kWarps * kBatch) {
      uint2 act[kBatch][4];
      uint32_t asf[kBatch];
#pragma unroll
      for (int i = 0; i < kBatch; ++i) {
        const uint32_t lu = lu0 + i * kWarps;
        if (lu < nc) {
          const uint32_t u = c0 + lu;
          const uint32_t prow = u * 8 + g;
          const uint8_t* a = p.g1 + static_cast<size_t>(prow) * kInter + 8 * q;
#pragma unroll
          for (int b = 0; b < 4; ++b) act[i][b] = __ldcg(reinterpret_cast<const uint2*>(a + 32 * b));
          asf[i] = __ldcg(reinterpret_cast<const uint32_t*>(p.g1_sf + act_sf_off(prow, p.act_sf_layout)));
        }
      }
      if (lu0 == warp) q36k::mbar_wait(bar, ph[stg]);
#pragma unroll
      for (int i = 0; i < kBatch; ++i) {
        const uint32_t lu = lu0 + i * kWarps;
        if (lu >= nc) break;
        const uint32_t u = c0 + lu;
        const uint32_t sa0 = __shfl_sync(0xffffffffu, asf[i], (2 * q) * 4);
        const uint32_t sa1 = __shfl_sync(0xffffffffu, asf[i], (2 * q + 1) * 4);
        const unsigned char* sft = sf_stg + lu * 4 * kSfRun + (grp & 3) * 4;
        const uint32_t sw0 = *reinterpret_cast<const uint32_t*>(sft + (g >> 2) * kSfRun + (g & 3) * 16);
        const uint32_t sw1 = *reinterpret_cast<const uint32_t*>(sft + ((g + 8) >> 2) * kSfRun + (g & 3) * 16);
        const unsigned char* w0 = w_stg + (lu * kCols + g) * G::kRowBytes;
        const unsigned char* w1 = w_stg + (lu * kCols + g + 8) * G::kRowBytes;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          uint32_t a[2][4];
          if constexpr (kFp8) {
            const uint2 x0 = *reinterpret_cast<const uint2*>(w0 + 32 * b + 8 * q);
            const uint2 x1 = *reinterpret_cast<const uint2*>(w1 + 32 * b + 8 * q);
            a[0][0] = cvt_e4m3x2(x0.x);
            a[0][2] = cvt_e4m3x2(x0.x >> 16);
            a[0][1] = cvt_e4m3x2(x1.x);
            a[0][3] = cvt_e4m3x2(x1.x >> 16);
            a[1][0] = cvt_e4m3x2(x0.y);
            a[1][2] = cvt_e4m3x2(x0.y >> 16);
            a[1][1] = cvt_e4m3x2(x1.y);
            a[1][3] = cvt_e4m3x2(x1.y >> 16);
          } else {
            const uint32_t x0 = *reinterpret_cast<const uint32_t*>(w0 + 16 * b + 4 * q);
            const uint32_t x1 = *reinterpret_cast<const uint32_t*>(w1 + 16 * b + 4 * q);
            a[0][0] = cvt_e2m1x2(x0);
            a[0][2] = cvt_e2m1x2(x0 >> 8);
            a[1][0] = cvt_e2m1x2(x0 >> 16);
            a[1][2] = cvt_e2m1x2(x0 >> 24);
            a[0][1] = cvt_e2m1x2(x1);
            a[0][3] = cvt_e2m1x2(x1 >> 8);
            a[1][1] = cvt_e2m1x2(x1 >> 16);
            a[1][3] = cvt_e2m1x2(x1 >> 24);
          }
          const uint2 ab = act[i][b];
          float d[4] = {0.f, 0.f, 0.f, 0.f};
          q36k::mma_f16(d, a[0], cvt_e4m3x2(ab.x), cvt_e4m3x2(ab.x >> 16));
          q36k::mma_f16(d, a[1], cvt_e4m3x2(ab.y), cvt_e4m3x2(ab.y >> 16));
          const float fw0 = e8m0(sw0 >> (8 * b)), fw1 = e8m0(sw1 >> (8 * b));
          const float fa0 = e8m0(sa0 >> (8 * b)), fa1 = e8m0(sa1 >> (8 * b));
          acc[0] = fmaf(d[0], fw0 * fa0, acc[0]);
          acc[1] = fmaf(d[1], fw0 * fa1, acc[1]);
          acc[2] = fmaf(d[2], fw1 * fa0, acc[2]);
          acc[3] = fmaf(d[3], fw1 * fa1, acc[3]);
        }
        const uint32_t oc0 = 4 * (g & 3) + (g >> 2), oc1 = oc0 + 2;
        __nv_bfloat16* r0 = rows + static_cast<size_t>(u * 8 + 2 * q) * kCols;
        r0[oc0] = __float2bfloat16(acc[0]);
        r0[kCols + oc0] = __float2bfloat16(acc[1]);
        r0[oc1] = __float2bfloat16(acc[2]);
        r0[kCols + oc1] = __float2bfloat16(acc[3]);
      }
    }
    ph[stg] ^= 1u;
    __syncthreads();
  }
  if (ntiles == 0) __syncthreads();

  uint32_t* ctr = comm::counters(c);
  if (tid < 2 * t) {
    const uint32_t r = tid >> 1, v = tid & 1;
    const uint32_t e0 = r * stride;
    float acc[8] = {};
    for (uint32_t j = 0; j < p.top_k; ++j) {
      const int32_t pj = sm.perm[e0 + j];
      if (pj < 0) continue;
      const uint4 raw = *reinterpret_cast<const uint4*>(rows + static_cast<size_t>(pj) * kCols + 8 * v);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float w = sm.wt[e0 + j];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        acc[2 * i] += w * f.x;
        acc[2 * i + 1] += w * f.y;
      }
    }
    const uint4 shr = *reinterpret_cast<const uint4*>(rows + static_cast<size_t>(sm.perm[e0 + p.top_k]) * kCols + 8 * v);
    const __nv_bfloat16* sh = reinterpret_cast<const __nv_bfloat16*>(&shr);
    const float sg = sm.sg[r];
    uint4 part;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&part);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x = q36k::bf16_round(acc[i]) + sg * __bfloat162float(sh[i]);
      x += 0.0f;
      ob[i] = __float2bfloat16(x);
    }
    const uint32_t kc = __ldcg(ctr + r);
    comm::lamport_push(comm::lamport_row(c, r, kc), (blk * kCols + 8 * v) * 2, comm::lamport_fix(part));
  }

  if constexpr (kQ > 1) {
    if (blk == gridDim.x - 1) mxfp8::zero_pad_sf<kL>(p.sf, t, kHidden, p.pad_rows, tid, kThreads);
  }
  if (!row_cta) return;

  const uint32_t row = blk;
  const uint32_t kc = __ldcg(ctr + row);
  float s[8] = {};
  if (tid < kHidden / 8) {
    const comm::LamportRow lr = comm::lamport_row(c, row, kc);
    comm::lamport_repoison(lr, tid * 16);
    uint4 w[comm::kWorld];
    comm::lamport_poll1(lr, tid * 16, w);
    const uint4 xr = comm::lamport_reduce(w);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
    const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
    uint4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i] = __bfloat162float(xb[i]) + __bfloat162float(rb[i]);
      ob[i] = __float2bfloat16(s[i]);
    }
    *reinterpret_cast<uint4*>(p.residual + roff) = out;
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += s[i] * s[i];
  const float rstd = rsqrtf(mxfp8::norm_row_sum(ss, false, sm.nred) / static_cast<float>(kHidden) + p.eps);
  if (tid >= kHidden / 8) return;
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wn);
  float v[8];
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yb[i] = __float2bfloat16((s[i] * rstd) * (__bfloat162float(wb[i]) + 1.0f));
    v[i] = __bfloat162float(yb[i]);
  }
  if (p.y) *reinterpret_cast<uint4*>(p.y + roff) = yo;
  if constexpr (kQ > 0) mxfp8::quant8_store<kL>(v, true, p.q, p.sf, row, tid, kHidden);

  if (tid == 0) ctr[row] = kc + 1;
}

#define Q36K_FC2_PUSH(F)                                                  \
  template __global__ void fc2_push_kernel<F, 0>(Fc2PushParams, q36k_comm_t); \
  template __global__ void fc2_push_kernel<F, 1>(Fc2PushParams, q36k_comm_t); \
  template __global__ void fc2_push_kernel<F, 2>(Fc2PushParams, q36k_comm_t); \
  template __global__ void fc2_push_kernel<F, 3>(Fc2PushParams, q36k_comm_t);
Q36K_FC2_PUSH(false)
Q36K_FC2_PUSH(true)
#undef Q36K_FC2_PUSH

}

}
