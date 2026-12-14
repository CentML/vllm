#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "../gemm/mxfp8_device.cuh"
#include "q36k/comm.cuh"

namespace cg = cooperative_groups;

namespace q36k::moe {
namespace {

constexpr int kE = 256;
constexpr int kRound = 2048;
constexpr int64_t kRouteLogitsMaxTiles = 256;

struct Params {
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  uint32_t* packed;
  __nv_bfloat16* logits;
  uint8_t* xq;
  uint8_t* xsf;
  int t, h, k;

  uint4* hist;
  __nv_bfloat16* expw;
  int32_t* exp2perm;
  int ns;
};

__device__ __forceinline__ uint4 ld_weight(const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

__device__ __forceinline__ uint32_t twiddle_in(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b ^ 0x8000u); }
__device__ __forceinline__ uint32_t twiddle_out(uint32_t b) { return (b & 0x8000u) ? (b ^ 0x8000u) : (~b & 0xFFFFu); }

__device__ __forceinline__ void quant8(const uint4& raw, bool valid, uint8_t* xq, uint8_t* xsf, int row, int col, int h,
                                       int q) {
  const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(hv[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (!valid) return;
  const uint32_t s = mxfp8::float_to_ue8m0(amax * (1.0f / 448.0f));
  const float inv = mxfp8::ue8m0_to_inv_scale(s);
  uint32_t packed[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i] * inv, v[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i + 2] * inv, v[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
    packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  *reinterpret_cast<uint2*>(xq + static_cast<size_t>(row) * h + col) = make_uint2(packed[0], packed[1]);
  if (q == 0) xsf[static_cast<size_t>(row) * (h / 32) + col / 32] = static_cast<uint8_t>(s);
}

__device__ __forceinline__ uint32_t topk_softmax(const uint4 raw, int lane, int k) {
  const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t bits = (w4[i / 2] >> (16 * (i & 1))) & 0xFFFFu;
    key[i] = (twiddle_in(bits) << 16) | static_cast<uint32_t>(65535 - (8 * lane + i));
  }

  constexpr int kNet[19][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {1, 2}, {5, 6},
                               {0, 4}, {1, 5}, {2, 6}, {3, 7}, {2, 4}, {3, 5}, {1, 2}, {3, 4}, {5, 6}};
#pragma unroll
  for (int c = 0; c < 19; ++c) {
    const uint32_t a = key[kNet[c][0]], b = key[kNet[c][1]];
    key[kNet[c][0]] = max(a, b);
    key[kNet[c][1]] = min(a, b);
  }
  uint32_t sel = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (r >= k) break;
    uint32_t best;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(best) : "r"(key[0]));
    const bool pop = key[0] == best;
#pragma unroll
    for (int i = 0; i < 7; ++i) key[i] = pop ? key[i + 1] : key[i];
    key[7] = pop ? 0u : key[7];
    if (lane == r) sel = best;
  }

  __nv_bfloat16 score = __float2bfloat16(-INFINITY);
  if (lane < k) score = __ushort_as_bfloat16(static_cast<unsigned short>(twiddle_out(sel >> 16)));
  const float maxScore = __shfl_sync(0xffffffffu, static_cast<float>(score), 0);
  float sumScore = 0.f;
  float newScore = 0.f;
  if (lane < k) {
    newScore = static_cast<float>(score) - maxScore;
    newScore = expf(newScore);
    sumScore += newScore;
  }
#pragma unroll
  for (int m = 4; m > 0; m >>= 1) sumScore += __shfl_xor_sync(0xffffffffu, sumScore, m);
  score = static_cast<__nv_bfloat16>(newScore / sumScore);
  const uint32_t expert = 65535u - (sel & 0xFFFFu);
  return static_cast<uint32_t>(__bfloat16_as_ushort(score)) | (expert << 16);
}

template <int TT, int CL, int NW>
__global__ void __launch_bounds__(NW * 32) router_topk_kernel(Params p) {
  constexpr int kEb = kE / CL;
  constexpr int kMt = kEb / 16;
  constexpr int kNt = TT / 8;
  constexpr int kKw = kRound / NW;
  constexpr int kNb = kKw / 128;
  static_assert(kEb % 16 == 0 && TT % 8 == 0 && kKw % 128 == 0, "router tile");

  constexpr int kRw = kEb / 2;
  constexpr int kRpb = kEb >= 64 ? 1 : 64 / kEb;
  constexpr int kWpw = TT >= 16 ? 1 : 16 / TT;
  const auto swz = [](int tk) { return ((tk / kRpb) * kWpw) % kRw; };
  extern __shared__ __align__(16) float part[];
  __shared__ __align__(16) __nv_bfloat16 lg[TT * kEb];
  __shared__ int32_t cnt[kE];

  const cg::cluster_group cluster = cg::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int tile0 = static_cast<int>(blockIdx.y) * TT;
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
  const int g = lane >> 2, q = lane & 3;
  const int e0 = rank * kEb;
  const int h = p.h;

  float acc[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;

  const __nv_bfloat16* wrow = p.w + static_cast<size_t>(e0 + g) * h + q * 8;
  bool waited = false;
  for (int r0 = 0; r0 < h; r0 += kRound) {
#pragma unroll
    for (int b = 0; b < kNb; ++b) {
      const int kb = r0 + warp * kKw + b * 128;
      uint4 wa[4][kMt][2];
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          wa[c][mt][0] = ld_weight(wrow + static_cast<size_t>(mt * 16) * h + kb + c * 32);
          wa[c][mt][1] = ld_weight(wrow + static_cast<size_t>(mt * 16 + 8) * h + kb + c * 32);
        }
      if (!waited) q36k::pdl_wait();
      uint4 xb[4][kNt];
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const int tok = tile0 + nt * 8 + g;
          xb[c][nt] = tok < p.t
                          ? *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok) * h + kb + c * 32 + q * 8)
                          : make_uint4(0, 0, 0, 0);
        }
      if (!waited) {
        q36k::pdl_trigger();
        waited = true;
      }
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const uint4& a = wa[c][mt][0];
            const uint4& a8 = wa[c][mt][1];
            const uint4& bx = xb[c][nt];
            q36k::mma_bf16(acc[mt][nt], a.x, a8.x, a.y, a8.y, bx.x, bx.y);
            q36k::mma_bf16(acc[mt][nt], a.z, a8.z, a.w, a8.w, bx.z, bx.w);
          }
    }
  }

  float* mine = part + warp * (kEb * TT);
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const int r = mt * 16 + g, col = nt * 8 + 2 * q;
      mine[r * TT + col] = acc[mt][nt][0];
      mine[r * TT + col + 1] = acc[mt][nt][1];
      mine[(r + 8) * TT + col] = acc[mt][nt][2];
      mine[(r + 8) * TT + col + 1] = acc[mt][nt][3];
    }
  __syncthreads();
  for (int idx = static_cast<int>(threadIdx.x); idx < kEb * TT; idx += NW * 32) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += part[w * (kEb * TT) + idx];
    const int el = idx / TT, tk = idx % TT;
    const __nv_bfloat16 v = __float2bfloat16(s);
    lg[tk * kEb + 2 * ((el >> 1) ^ swz(tk)) + (el & 1)] = v;
    if (p.logits && tile0 + tk < p.t) p.logits[static_cast<size_t>(tile0 + tk) * kE + e0 + el] = v;
  }
  if (p.hist && rank == 0)
    for (int i = static_cast<int>(threadIdx.x); i < kE; i += NW * 32) cnt[i] = 0;
  cluster.sync();

  constexpr int kTpc = (TT + CL - 1) / CL;
  const int j = warp * CL + rank;
  if (warp < kTpc && j < TT && tile0 + j < p.t) {
    const __nv_bfloat16* src = cluster.map_shared_rank(lg, (8 * lane) / kEb);

    const int s = swz(j), w0 = ((8 * lane) % kEb) / 2;
    uint4 raw = *reinterpret_cast<const uint4*>(src + j * kEb + 2 * (w0 ^ (s & ~3)));
    if (s & 1) raw = make_uint4(raw.y, raw.x, raw.w, raw.z);
    if (s & 2) raw = make_uint4(raw.z, raw.w, raw.x, raw.y);
    const uint32_t pk = topk_softmax(raw, lane, p.k);
    const size_t i = static_cast<size_t>(tile0 + j) * (p.k + p.ns) + lane;
    if (lane < p.k) {
      p.packed[i] = pk;
      if (p.hist) {
        const uint32_t e = pk >> 16;
        const int slot = atomicAdd(cluster.map_shared_rank(cnt, 0) + e, 1);
        p.expw[i] = __ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu));
        p.exp2perm[i] = static_cast<int32_t>((e << 24) | static_cast<uint32_t>(slot));
      }
    } else if (p.ns && lane == p.k) {

      p.packed[i] = (static_cast<uint32_t>(kE) << 16) | 0x3F80u;
      p.expw[i] = __float2bfloat16(1.0f);
    }
  }
  if (p.xq) {

    for (int r0 = 0; r0 < h; r0 += kRound)
#pragma unroll
      for (int b = 0; b < kNb; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const int col = r0 + warp * kKw + b * 128 + c * 32;
            if (((col / 32) * kNt + nt) % CL == rank) {
              const int tok = tile0 + nt * 8 + g;
              const uint4 raw = tok < p.t
                                    ? *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok) * h + col + q * 8)
                                    : make_uint4(0, 0, 0, 0);
              quant8(raw, tok < p.t, p.xq, p.xsf, tok, col + q * 8, h, q);
            }
          }
  }
  if (p.hist) {

    cluster.sync();
    if (rank == 0 && threadIdx.x < kE / 2)
      reinterpret_cast<uint32_t*>(p.hist + static_cast<size_t>(blockIdx.y) * (kE / 8))[threadIdx.x] =
          static_cast<uint32_t>(cnt[2 * threadIdx.x]) | (static_cast<uint32_t>(cnt[2 * threadIdx.x + 1]) << 16);
    return;
  }

  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

struct RouteParams {
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  uint32_t* packed;
  __nv_bfloat16* logits;
  uint8_t* xq;
  uint8_t* xsf;
  __nv_bfloat16* expw;
  int32_t* exp2perm;
  int32_t* perm2tok;
  int32_t* cta_batch;
  int32_t* cta_limit;
  int32_t* total_padded;
  int32_t* non_exiting;
  int t, k, ns, tile_log2;
  int32_t* hist;
};

constexpr int kRouteCl = 16;
constexpr int kRouteWarps = 16;
constexpr int kRouteThreads = kRouteWarps * 32;
constexpr int kRouteEb = kE / kRouteCl;
static_assert(kRound == kRouteWarps * 128 && kRouteEb == 16, "route split");

__device__ __forceinline__ uint32_t cluster_addr(const void* p, int rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(q36k::smem_u32(p)), "r"(rank));
  return a;
}

struct RouteNormParams {
  RouteParams r;
  __nv_bfloat16* residual;
  const __nv_bfloat16* h;
  const __nv_bfloat16* nw;
  float eps;
  q36k_comm_t c;
};

constexpr int kRouteNormMaxT = 32;
constexpr int kNormThreads = kRound / 8;
constexpr int kNormWarps = kNormThreads / 32;
static_assert(kRouteNormMaxT == 2 * kRouteCl, "route norm rows");

__device__ __forceinline__ const RouteParams& route_params(const RouteParams& p) { return p; }
__device__ __forceinline__ const RouteParams& route_params(const RouteNormParams& p) { return p.r; }

__host__ __device__ constexpr int route_part_floats(int nt) { return kRouteWarps * nt * 8 * kRouteEb; }

template <int kNorm>
__device__ __forceinline__ void route_norm_row(const RouteNormParams& np, int tid, int row, const uint4& wr,
                                               const uint4& rr, const uint4& xr_in, __nv_bfloat16* xs,
                                               uint32_t xbar, float* red) {
  const RouteParams& p = np.r;
  const int warp = tid >> 5, lane = tid & 31;
  const size_t off = static_cast<size_t>(row) * kRound + tid * 8;
  uint4 xr;
  if constexpr (kNorm == 2) {
    xr = xr_in;
  } else {
    xr = *reinterpret_cast<const uint4*>(np.h + off);
  }
  float s[8];
  {
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
    const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
    uint4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i] = __bfloat162float(xb[i]) + __bfloat162float(rb[i]);
      ob[i] = __float2bfloat16(s[i]);
    }
    *reinterpret_cast<uint4*>(np.residual + off) = out;
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += s[i] * s[i];
  ss = q36k::warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  q36k::bar_sync(1, kNormThreads);
  const float rstd = rsqrtf(q36k::warp_sum(lane < kNormWarps ? red[lane] : 0.f) / static_cast<float>(kRound) + np.eps);
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) yb[i] = __float2bfloat16((s[i] * rstd) * (__bfloat162float(wb[i]) + 1.0f));

  *reinterpret_cast<uint4*>(const_cast<__nv_bfloat16*>(p.x) + off) = yo;
  asm volatile("fence.proxy.async.global;" ::: "memory");
  q36k::bar_sync(1, kNormThreads);
  if (tid == 0)
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" ::
            "r"(q36k::smem_u32(xs + row * kRound)),
        "l"(p.x + static_cast<size_t>(row) * kRound), "n"(kRound * 2), "r"(xbar), "h"(static_cast<uint16_t>(0xFFFF))
        : "memory");
  if (p.xq) quant8(yo, true, p.xq, p.xsf, row, tid * 8, kRound, lane & 3);
}

template <int NT, int kNorm, class P>
__device__ __forceinline__ void route_body(const P& pp, const int tid) {
  const RouteParams& p = route_params(pp);
  constexpr int kTt = NT * 8;
  constexpr int kRounds = (kTt + kRouteWarps - 1) / kRouteWarps;
  static_assert(kRounds <= 2 && (kTt * kRouteEb) % 32 == 0, "route tile");
  static_assert(kNorm == 0 || kTt <= kRouteNormMaxT, "route norm tile");
  extern __shared__ __align__(16) float part[];
  __shared__ __align__(16) __nv_bfloat16 lg[kTt * kE];
  __shared__ __align__(8) uint64_t lg_bar;
  __shared__ __align__(16) int32_t cnt[kE];
  __shared__ int32_t offs[kE + 1], ent[kTt * 9];

  const cg::cluster_group cluster = cg::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int t = p.t;
  const int e0 = rank * kRouteEb, k0 = warp * 128;
  const uint32_t bar = q36k::smem_u32(&lg_bar);

  [[maybe_unused]] __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(part + route_part_floats(NT));
  [[maybe_unused]] const uint32_t xbar = q36k::smem_u32(xs + kTt * kRound);
  [[maybe_unused]] float* red = reinterpret_cast<float*>(xs + kTt * kRound + 4);

  if constexpr (kNorm != 0) {
    if (tid == 0) {
      q36k::mbar_init(xbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      q36k::mbar_arrive_tx(xbar, static_cast<uint32_t>(kRound * 2 * t));
    }
  }
  if (rank == 0) {
    for (int i = tid; i < kE; i += kRouteThreads) cnt[i] = 0;
    if (tid == 0) {
      q36k::mbar_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      q36k::mbar_arrive_tx(bar, static_cast<uint32_t>(kE * 2 * t));
    }
  }

  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");

  const __nv_bfloat16* wrow = p.w + static_cast<size_t>(e0 + g) * kRound + k0 + q * 8;
  uint4 wa[4][2];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    wa[c][0] = ld_weight(wrow + c * 32);
    wa[c][1] = ld_weight(wrow + size_t{8} * kRound + c * 32);
  }
  uint4 xb[4][NT];
  if constexpr (kNorm == 0) {
    q36k::pdl_wait();
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int tok = nt * 8 + g;
        xb[c][nt] = tok < t
                        ? *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok) * kRound + k0 + c * 32 + q * 8)
                        : make_uint4(0, 0, 0, 0);
      }
    q36k::pdl_trigger();
  } else {

    const bool nrow0 = rank < t && tid < kNormThreads;
    const int r1 = rank + kRouteCl;
    const bool nrow1 = (NT > 2) && r1 < t && tid < kNormThreads;
    uint4 wr = make_uint4(0, 0, 0, 0), rr0 = make_uint4(0, 0, 0, 0), xr0 = make_uint4(0, 0, 0, 0);
    uint4 rr1 = make_uint4(0, 0, 0, 0), xr1 = make_uint4(0, 0, 0, 0);
    uint32_t kc0 = 0, kc1 = 0;
    if (nrow0) {
      wr = *reinterpret_cast<const uint4*>(pp.nw + tid * 8);
      rr0 = __ldcg(reinterpret_cast<const uint4*>(pp.residual + static_cast<size_t>(rank) * kRound + tid * 8));
      if constexpr (kNorm == 2) {
        kc0 = comm::ld_cg_u32(comm::counters(pp.c) + rank);
        const comm::LamportRow lr = comm::lamport_row(pp.c, static_cast<uint32_t>(rank), kc0);
        comm::lamport_repoison(lr, static_cast<uint32_t>(tid) * 16);
        uint4 hw[comm::kWorld];
        comm::lamport_poll1(lr, static_cast<uint32_t>(tid) * 16, hw);
        xr0 = comm::lamport_reduce(hw);
      }
    }
    if constexpr (NT > 2) {
      if (nrow1) {
        rr1 = __ldcg(reinterpret_cast<const uint4*>(pp.residual + static_cast<size_t>(r1) * kRound + tid * 8));
        if constexpr (kNorm == 2) {
          kc1 = comm::ld_cg_u32(comm::counters(pp.c) + r1);
          const comm::LamportRow lr = comm::lamport_row(pp.c, static_cast<uint32_t>(r1), kc1);
          comm::lamport_repoison(lr, static_cast<uint32_t>(tid) * 16);
          uint4 hw[comm::kWorld];
          comm::lamport_poll1(lr, static_cast<uint32_t>(tid) * 16, hw);
          xr1 = comm::lamport_reduce(hw);
        }
      }
    }
    q36k::pdl_wait_trigger();
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (rank < t && warp < kNormWarps) {
      route_norm_row<kNorm>(pp, tid, rank, wr, rr0, xr0, xs, xbar, red);
      if constexpr (kNorm == 2) {
        if (tid == 0) comm::counters(pp.c)[rank] = kc0 + 1;
      }
    }
    if constexpr (NT > 2) {
      if (r1 < t && warp < kNormWarps) {
        q36k::bar_sync(1, kNormThreads);
        route_norm_row<kNorm>(pp, tid, r1, wr, rr1, xr1, xs, xbar, red);
        if constexpr (kNorm == 2) {
          if (tid == 0) comm::counters(pp.c)[r1] = kc1 + 1;
        }
      }
    }
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}" ::"r"(xbar)
        : "memory");
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int tok = nt * 8 + g;
        xb[c][nt] = tok < t ? *reinterpret_cast<const uint4*>(xs + tok * kRound + k0 + c * 32 + q * 8)
                            : make_uint4(0, 0, 0, 0);
      }
  }
  {
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        q36k::mma_bf16(acc[nt], wa[c][0].x, wa[c][1].x, wa[c][0].y, wa[c][1].y, xb[c][nt].x, xb[c][nt].y);
        q36k::mma_bf16(acc[nt], wa[c][0].z, wa[c][1].z, wa[c][0].w, wa[c][1].w, xb[c][nt].z, xb[c][nt].w);
      }
    float* mine = part + warp * (kTt * kRouteEb);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = nt * 8 + 2 * q;
      mine[col * kRouteEb + g] = acc[nt][0];
      mine[(col + 1) * kRouteEb + g] = acc[nt][1];
      mine[col * kRouteEb + g + 8] = acc[nt][2];
      mine[(col + 1) * kRouteEb + g + 8] = acc[nt][3];
    }
  }
  __syncthreads();

  if constexpr (kNorm == 0) asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  const uint32_t lg0 = cluster_addr(lg, 0), bar0 = cluster_addr(&lg_bar, 0);
  for (int idx = tid; idx < kTt * kRouteEb; idx += kRouteThreads) {
    const int tk = idx / kRouteEb, el = idx % kRouteEb;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < kRouteWarps; ++w) s += part[w * (kTt * kRouteEb) + idx];
    const float s1 = __shfl_xor_sync(0xffffffffu, s, 1);
    if ((el & 1) == 0 && tk < t) {
      const __nv_bfloat162 v = __halves2bfloat162(__float2bfloat16(s), __float2bfloat16(s1));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(
                       lg0 + static_cast<uint32_t>(tk * kE + e0 + el) * 2),
                   "r"(*reinterpret_cast<const uint32_t*>(&v)), "r"(bar0)
                   : "memory");
      if (p.logits) *reinterpret_cast<__nv_bfloat162*>(p.logits + static_cast<size_t>(tk) * kE + e0 + el) = v;
    }
  }

  if (rank != 0) {

    if constexpr (kNorm == 0) {
      if (p.xq) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            if (((warp * 4 + c) * NT + nt) % (kRouteCl - 1) == rank - 1) {
              const int tok = nt * 8 + g;
              quant8(xb[c][nt], tok < t, p.xq, p.xsf, tok, k0 + c * 32 + q * 8, kRound, q);
            }
      }
    }
    return;
  }

  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
      "@!p bra WAIT_%=;\n}" ::"r"(bar)
      : "memory");
  const int ke = p.k + p.ns;
#pragma unroll
  for (int i = 0; i < kRounds; ++i) {
    const int j = warp + kRouteWarps * i;
    if (j < t) {
      uint32_t pk = topk_softmax(*reinterpret_cast<const uint4*>(lg + j * kE + 8 * lane), lane, p.k);
      if (lane < ke) {
        if (lane >= p.k) pk = (uint32_t{kE} << 16) | 0x3F80u;
        const int e = static_cast<int>(pk >> 16);
        const int slot = lane < p.k ? atomicAdd(&cnt[e], 1) : j;
        const int idx = j * ke + lane;
        ent[idx] = (e << 16) | slot;
        p.expw[idx] = __ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu));
        if (p.packed) p.packed[idx] = pk;
      }
    }
  }
  __syncthreads();

  const int lg2 = p.tile_log2, tile = 1 << lg2;
  const int ncta_sh = p.ns ? (t + tile - 1) >> lg2 : 0;
  if (warp == 0) {
    const int4 ca = reinterpret_cast<const int4*>(cnt)[2 * lane], cb = reinterpret_cast<const int4*>(cnt)[2 * lane + 1];
    const int c8[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
    int nc[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      nc[i] = (c8[i] + tile - 1) >> lg2;
      sum += nc[i];
    }
    int incl = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    int cta = incl - sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      offs[8 * lane + i] = cta;
      cta += nc[i];
    }
    if (lane == 31) {
      offs[kE] = incl;
      *p.total_padded = (incl + ncta_sh) << lg2;
      *p.non_exiting = incl + ncta_sh;
      if (p.hist) p.hist[0] = incl + ncta_sh;
    }
  }
  __syncthreads();
  if (tid <= kE) {
    const int cta0 = offs[tid];
    const int n = tid < kE ? offs[tid + 1] - cta0 : ncta_sh;
    const int count = tid < kE ? cnt[tid] : t;
    for (int c = 0; c < n; ++c) {
      p.cta_batch[cta0 + c] = tid;
      if (p.hist) p.hist[1 + cta0 + c] = tid;
      const int lim1 = (cta0 + c + 1) << lg2;
      const int lim = min(lim1, (cta0 << lg2) + count);
      p.cta_limit[cta0 + c] = lim;
      for (int r = lim; r < lim1; ++r) p.perm2tok[r] = -1;
    }
  }
  if (tid < t * ke) {
    const int v = ent[tid];
    const int perm = (offs[v >> 16] << lg2) + (v & 0xFFFF);
    p.exp2perm[tid] = perm;
    p.perm2tok[perm] = tid / ke;
  }
}

template <int NT>
__global__ void __launch_bounds__(kRouteThreads, 1) router_route_kernel(RouteParams p) {
  route_body<NT, 0>(p, static_cast<int>(threadIdx.x));
}

template <int NT, bool kPushed>
__global__ void __launch_bounds__(kRouteThreads, 1) router_route_norm_kernel(RouteNormParams p) {
  route_body<NT, kPushed ? 2 : 1>(p, static_cast<int>(threadIdx.x));
}

template __global__ void router_topk_kernel<8, 16, 16>(Params);
template __global__ void router_topk_kernel<8, 16, 8>(Params);
template __global__ void router_topk_kernel<16, 8, 16>(Params);
template __global__ void router_topk_kernel<16, 8, 8>(Params);

template __global__ void router_route_kernel<1>(RouteParams);
template __global__ void router_route_kernel<2>(RouteParams);
template __global__ void router_route_kernel<3>(RouteParams);
template __global__ void router_route_kernel<4>(RouteParams);

template __global__ void router_route_norm_kernel<1, false>(RouteNormParams);
template __global__ void router_route_norm_kernel<2, false>(RouteNormParams);
template __global__ void router_route_norm_kernel<1, true>(RouteNormParams);
template __global__ void router_route_norm_kernel<2, true>(RouteNormParams);
template __global__ void router_route_norm_kernel<3, true>(RouteNormParams);
template __global__ void router_route_norm_kernel<4, true>(RouteNormParams);

constexpr int kRlThreads = 1024;
constexpr int kRlWarps = kRlThreads / 32;
constexpr int kQu = 1024;
constexpr int kRpThreads = 1024;
constexpr int kRpWarps = kRpThreads / 32;
constexpr int kRpGroup = 4;
constexpr int kRpRows = kRouteLogitsMaxTiles / kRpWarps;
static_assert(kRpRows * kRpWarps == kRouteLogitsMaxTiles && kRpGroup <= kRpWarps, "route_permute split");

struct LogitsParams {
  const __nv_bfloat16* logits;
  const __nv_bfloat16* x;
  uint32_t* packed;
  __nv_bfloat16* expw;
  uint8_t* xq;
  uint8_t* xsf;
  uint4* hist;
  int32_t* exp2perm;
  int32_t* perm2tok;
  int32_t* cta_batch;
  int32_t* cta_limit;
  int32_t* total_padded;
  int32_t* non_exiting;
  int t, k, ns, h, tpb, nb, tile_log2;
};

__device__ __forceinline__ void quant32(const uint4 (&raw)[4], uint8_t* q, uint8_t* sf) {
  const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(raw);
  float m[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float2 f = __bfloat1622float2(hv[i]);
    m[i] = fmaxf(fabsf(f.x), fabsf(f.y));
  }
#pragma unroll
  for (int s = 8; s > 0; s >>= 1)
#pragma unroll
    for (int i = 0; i < s; ++i) m[i] = fmaxf(m[i], m[i + s]);
  const uint32_t s = mxfp8::float_to_ue8m0(fmaxf(m[0], 0.f) * (1.0f / 448.0f));
  const float inv = mxfp8::ue8m0_to_inv_scale(s);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 a = __bfloat1622float2(hv[2 * i]), b = __bfloat1622float2(hv[2 * i + 1]);
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(a.x * inv, a.y * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(b.x * inv, b.y * inv), __NV_SATFINITE, __NV_E4M3);
    o[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  reinterpret_cast<uint4*>(q)[0] = make_uint4(o[0], o[1], o[2], o[3]);
  reinterpret_cast<uint4*>(q)[1] = make_uint4(o[4], o[5], o[6], o[7]);
  *sf = static_cast<uint8_t>(s);
}

[[maybe_unused]]
__global__ void __launch_bounds__(kRlThreads, 1) route_topk_kernel(LogitsParams p) {
  __shared__ int32_t cnt[kE];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  if (tid < kE) cnt[tid] = 0;
  q36k::pdl_wait_trigger();
  __syncthreads();
  const int tok0 = static_cast<int>(blockIdx.x) * p.tpb;
  const int n = min(p.t, tok0 + p.tpb) - tok0;
  const int qpt = p.h / kQu;
  const int nu = n * (1 + qpt);

  auto load = [&](int u, uint4(&b)[4]) {
    if (u < n) {
      b[0] = *reinterpret_cast<const uint4*>(p.logits + static_cast<size_t>(tok0 + u) * kE + 8 * lane);
    } else {
      const int v = u - n;
      const uint4* src = reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok0 + v / qpt) * p.h +
                                                        static_cast<size_t>(v % qpt) * kQu + lane * 32);
#pragma unroll
      for (int j = 0; j < 4; ++j) b[j] = src[j];
    }
  };
  uint4 next[4];
  if (warp < nu) load(warp, next);
  for (int u = warp; u < nu; u += kRlWarps) {
    const uint4 cur[4] = {next[0], next[1], next[2], next[3]};
    if (u + kRlWarps < nu) load(u + kRlWarps, next);
    if (u < n) {
      const int tok = tok0 + u;
      const uint32_t pk = topk_softmax(cur[0], lane, p.k);
      if (p.ns && lane == p.k) {

        const int i = tok * (p.k + 1) + p.k;
        p.packed[i] = (static_cast<uint32_t>(kE) << 16) | 0x3F80u;
        p.expw[i] = __float2bfloat16(1.0f);
      }
      if (lane < p.k) {
        const int i = tok * (p.k + p.ns) + lane;
        const uint32_t e = pk >> 16;
        const int slot = atomicAdd(&cnt[e], 1);
        p.packed[i] = pk;
        p.expw[i] = __ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu));
        p.exp2perm[i] = static_cast<int32_t>((e << 24) | static_cast<uint32_t>(slot));
      }
    } else {
      const int v = u - n;
      const size_t off = static_cast<size_t>(tok0 + v / qpt) * p.h + static_cast<size_t>(v % qpt) * kQu + lane * 32;
      quant32(cur, p.xq + off, p.xsf + off / 32);
    }
  }
  __syncthreads();
  if (tid < kE / 2)
    reinterpret_cast<uint32_t*>(p.hist + static_cast<size_t>(blockIdx.x) * (kE / 8))[tid] =
        static_cast<uint32_t>(cnt[2 * tid]) | (static_cast<uint32_t>(cnt[2 * tid + 1]) << 16);
}

__device__ __forceinline__ void add4(uint4& a, const uint4& v) { a.x += v.x, a.y += v.y, a.z += v.z, a.w += v.w; }

[[maybe_unused]]
__global__ void __launch_bounds__(kRpThreads, 1) route_permute_kernel(LogitsParams p) {
  constexpr int kWords = kE / 2;

  __shared__ uint32_t part_all[kRpWarps][kWords], part_before[kRpWarps][kWords];

  __shared__ int32_t gpre[kRpGroup][kE];
  __shared__ int32_t count[kE], cstart[kE + 1];
  __shared__ int32_t wsum[kE / 32];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g = static_cast<int>(blockIdx.x), r0 = g * kRpGroup;
  const int tile = 1 << p.tile_log2;
  const int tok0 = r0 * p.tpb;
  const int kk = p.k + p.ns;
  const int i0 = tok0 * kk, i1 = min(p.t, tok0 + kRpGroup * p.tpb) * kk;
  q36k::pdl_wait_trigger();

  uint32_t e2p[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = i0 + tid + j * kRpThreads;
    e2p[j] = i < i1 ? static_cast<uint32_t>(p.exp2perm[i]) : 0u;
  }
  {

    uint4 v[kRpRows];
#pragma unroll
    for (int j = 0; j < kRpRows; ++j) {
      const int r = warp + j * kRpWarps;
      v[j] = r < p.nb ? p.hist[static_cast<size_t>(r) * (kE / 8) + lane] : make_uint4(0, 0, 0, 0);
    }
    uint4 own = make_uint4(0, 0, 0, 0);
    if (warp < kRpGroup && r0 + warp < p.nb) own = p.hist[static_cast<size_t>(r0 + warp) * (kE / 8) + lane];
    uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < kRpRows; ++j) {
      add4(a, v[j]);
      if (warp + j * kRpWarps < r0) add4(b, v[j]);
    }
    reinterpret_cast<uint4*>(part_all[warp])[lane] = a;
    reinterpret_cast<uint4*>(part_before[warp])[lane] = b;
    if (warp < kRpGroup) {
      const uint32_t w4[4] = {own.x, own.y, own.z, own.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        gpre[warp][8 * lane + 2 * i] = static_cast<int32_t>(w4[i] & 0xFFFFu);
        gpre[warp][8 * lane + 2 * i + 1] = static_cast<int32_t>(w4[i] >> 16);
      }
    }
  }
  __syncthreads();
  if (tid < 2 * kWords) {

    const int wd = tid % kWords;
    const uint32_t(*part)[kWords] = tid < kWords ? part_all : part_before;
    uint32_t s = 0;
#pragma unroll
    for (int w = 0; w < kRpWarps; ++w) s += part[w][wd];
    int32_t* dst = tid < kWords ? count : cstart;
    dst[2 * wd] = static_cast<int32_t>(s & 0xFFFFu);
    dst[2 * wd + 1] = static_cast<int32_t>(s >> 16);
  }
  __syncthreads();
  int ncta = 0, incl = 0, before = 0;
  if (tid < kE) {
    before = cstart[tid];
    ncta = (count[tid] + tile - 1) >> p.tile_log2;
    incl = ncta;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (lane == 31) wsum[warp] = incl;
  }
  __syncthreads();
  if (tid < kE) {
    int cbase = 0, total = 0;
#pragma unroll
    for (int w = 0; w < kE / 32; ++w) {
      cbase += w < warp ? wsum[w] : 0;
      total += wsum[w];
    }
    const int cta0 = cbase + incl - ncta;
    cstart[tid] = cta0;
    if (tid == kE - 1) cstart[kE] = total;
    int run = (cta0 << p.tile_log2) + before;
#pragma unroll
    for (int m = 0; m < kRpGroup; ++m) {
      const int c = gpre[m][tid];
      gpre[m][tid] = run;
      run += c;
    }
    if (g == 0 && tid == 0) {
      const int all = total + (p.ns ? (p.t + tile - 1) >> p.tile_log2 : 0);
      *p.total_padded = all << p.tile_log2;
      *p.non_exiting = all;
    }
  }
  __syncthreads();
  const int sh0 = cstart[kE] << p.tile_log2;
  auto rewrite = [&](int i, uint32_t v) {
    const int tok = i / kk;
    const int perm =
        p.ns && i - tok * kk == p.k ? sh0 + tok : gpre[(tok - tok0) / p.tpb][v >> 24] + static_cast<int>(v & 0xFFFFFFu);
    p.exp2perm[i] = perm;
    p.perm2tok[perm] = tok;
  };
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = i0 + tid + j * kRpThreads;
    if (i < i1) rewrite(i, e2p[j]);
  }
  for (int i = i0 + tid + 2 * kRpThreads; i < i1; i += kRpThreads) rewrite(i, static_cast<uint32_t>(p.exp2perm[i]));
  const int total = cstart[kE];
  const int sh_tiles = p.ns ? (p.t + tile - 1) >> p.tile_log2 : 0;

  for (int c = g * kRpThreads + tid; c < total + sh_tiles; c += static_cast<int>(gridDim.x) * kRpThreads) {
    if (c >= total) {
      p.cta_batch[c] = kE;
      p.cta_limit[c] = min((c + 1) << p.tile_log2, sh0 + p.t);
      continue;
    }
    int lo = 0;
#pragma unroll
    for (int st = kE / 2; st > 0; st >>= 1)
      if (cstart[lo + st] <= c) lo += st;
    p.cta_batch[c] = lo;
    p.cta_limit[c] = min((c + 1) << p.tile_log2, (cstart[lo] << p.tile_log2) + count[lo]);
  }

  for (int e = g + static_cast<int>(gridDim.x) * warp; e < kE; e += static_cast<int>(gridDim.x) * kRpWarps) {
    const int lim1 = cstart[e + 1] << p.tile_log2;
    for (int r = (cstart[e] << p.tile_log2) + count[e] + lane; r < lim1; r += 32) p.perm2tok[r] = -1;
  }
  if (g == 0)
    for (int r = sh0 + p.t + tid; r < ((total + sh_tiles) << p.tile_log2); r += kRpThreads) p.perm2tok[r] = -1;
}

}
}
