

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "q36k/attn.h"

namespace {

constexpr int kNumQHeads = Q36K_ATTN_NUM_Q_HEADS;
constexpr int kNumKvHeads = Q36K_ATTN_NUM_KV_HEADS;
constexpr int kGroup = kNumQHeads / kNumKvHeads;
constexpr int kMmaN = 8;
constexpr int kHeadDim = Q36K_ATTN_HEAD_DIM;
constexpr int kPageSize = Q36K_ATTN_PAGE_SIZE;
constexpr int kHeadBytes = Q36K_ATTN_KV4_HEAD_BYTES;
constexpr int kKOff = 0, kVOff = kPageSize * kHeadDim / 2, kKsOff = 2 * kVOff,
              kVsOff = kKsOff + kPageSize * kHeadDim / 16;
static_assert(kVsOff + kPageSize * kHeadDim / 16 == kHeadBytes, "head block layout");
static_assert((kGroup == 8 || kGroup == 4) && kHeadDim == 256 && kPageSize == 128,
              "fragment mapping assumes this geometry");
static_assert(kNumKvHeads == 1 || kNumKvHeads == 2, "unit encoding u = kNumKvHeads b + head");

constexpr int kWarps = 8;

constexpr int kTilesPerWarp = 1;
constexpr int kWarpsPerPage = kPageSize / (16 * kTilesPerWarp);
static_assert(kWarpsPerPage * kTilesPerWarp == kWarps, "consumer warps cover the 128-token page");

constexpr int kStages = 5;
static_assert(kStages % kTilesPerWarp == 0, "stages per group");
constexpr int kThreads = (kWarps + 1) * 32;

constexpr int kSegCost = 2;
constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;
constexpr float kLazyMax = 8.0f;

constexpr int kPartFloats = kGroup * kHeadDim + 2 * kGroup;

constexpr size_t kScratchOffset = 4u << 20;
static_assert(Q36K_ATTN_KV4_COUNTER_OFFSET + Q36K_ATTN_KV4_COUNTER_BYTES <= kScratchOffset, "counters in the header");

constexpr int kMaxSms = 1023;
constexpr int kCtrGroups = 2 * Q36K_ATTN_MAX_SEQS;
static_assert(Q36K_ATTN_KV4_COUNTER_BYTES >= (kCtrGroups + 2 * kMaxSms) * 4, "counter space");

constexpr int kMergeG = 36, kMergeHead = 292, kMergeSlot = 8 * kMergeHead;
static_assert(8 * kMergeG <= kMergeHead, "merge head block");
constexpr int kSmStage = 0;
constexpr int kSmMergeO = kStages * kHeadBytes;
constexpr int kSmMergeMl = kSmMergeO + kWarps / 2 * kMergeSlot * 4;
constexpr int kSmCum = kSmMergeMl + kWarps / 2 * kMmaN * 8;
constexpr int kSmRed = kSmCum + (Q36K_ATTN_MAX_SEQS + 4) * 4;

constexpr int kSmMList = kSmRed + (kWarps + 1) * 4;
constexpr int kSmSched = (kSmMList + 10 * 4 + 7) / 8 * 8;
constexpr int kSmBar = kSmSched + 32;
constexpr int kSmBytes = kSmBar + 2 * kStages * 8;
static_assert(kSmBytes <= 227 * 1024, "smem budget");

__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}

__device__ __forceinline__ void e2m1x8_to_h2(uint32_t w, uint32_t (&o)[4]) {
  asm("{ .reg .b8 a, b, c, d;\n mov.b32 {a, b, c, d}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, a;\n cvt.rn.f16x2.e2m1x2 %1, b;\n"
      " cvt.rn.f16x2.e2m1x2 %2, c;\n cvt.rn.f16x2.e2m1x2 %3, d;}"
      : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
      : "r"(w));
}

__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t w) {
  uint32_t o;
  asm("{ .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(o) : "r"(w));
  return o;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t movmatrix_t(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ void build_cum(const int32_t* __restrict__ kv_lens, int num_seqs, int* s_cum, int* s_red) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int kPer = (Q36K_ATTN_MAX_SEQS + kThreads - 1) / kThreads;
  int cost[kPer];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = tid * kPer + i;
    cost[i] = b < num_seqs ? (max(__ldcg(kv_lens + b), 0) + kPageSize - 1) / kPageSize + kSegCost : 0;
    sum += cost[i];
  }

  int incl = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += n;
  }
  if (lane == 31) s_red[warp] = incl;
  __syncthreads();
  int run = incl - sum;
  for (int w = 0; w < warp; ++w) run += s_red[w];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = tid * kPer + i;
    if (b <= num_seqs) s_cum[b] = run;
    run += cost[i];
  }
  __syncthreads();
}

__device__ __forceinline__ int find_seq(const int* s_cum, int num_seqs, int64_t x) {
  int lo = 0, hi = num_seqs;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (s_cum[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

struct Seg {
  int p0, p1, len;
};

struct SchedPrm {
  int64_t x0, x1, C;
  int G, units;
};

__device__ __forceinline__ void init_sched(SchedPrm* prm, const int* s_cum, int num_seqs) {
  const int64_t C = kNumKvHeads * static_cast<int64_t>(s_cum[num_seqs]);
  int64_t grid = gridDim.x;
  if (kNumKvHeads == 1 && num_seqs <= 2) grid = grid * 3 / 4;
  const int G = static_cast<int>(min(grid, C));
  const int64_t i = min(static_cast<int>(blockIdx.x), G);
  prm->x0 = i * C / G;
  prm->x1 = min(i + 1, static_cast<int64_t>(G)) * C / G;
  prm->C = C;
  prm->G = G;
  prm->units = kNumKvHeads * num_seqs;
}

struct Sched {
  const volatile SchedPrm* prm;
  const int* s_cum;
  int u;

  __device__ __forceinline__ int pages(int b) const { return s_cum[b + 1] - s_cum[b] - kSegCost; }

  __device__ __forceinline__ int64_t page0(int v) const {
    const int b = v / kNumKvHeads;
    return kNumKvHeads * static_cast<int64_t>(s_cum[b]) + (v % kNumKvHeads) * (pages(b) + kSegCost) + kSegCost;
  }
  __device__ __forceinline__ int b() const { return (u - 1) / kNumKvHeads; }
  __device__ __forceinline__ int head() const { return (u - 1) % kNumKvHeads; }

  __device__ __forceinline__ Sched(const SchedPrm* p, const int* cum, int num_seqs) : prm(p), s_cum(cum) {
    const int64_t x0 = prm->x0;
    u = kNumKvHeads * (x0 < prm->C ? find_seq(s_cum, num_seqs, x0 / kNumKvHeads) : num_seqs);
  }

  __device__ __forceinline__ bool next(const int32_t* __restrict__ kv_lens, Seg& s) {
    const int64_t x0 = prm->x0, x1 = prm->x1;
    const int units = prm->units;
    for (; u < units; ++u) {
      const int b = u / kNumKvHeads, p = pages(b);
      const int64_t a = page0(u);
      if (a - kSegCost >= x1) return false;
      if (p == 0) {
        if (a - kSegCost < x0) continue;
        s = Seg{0, 0, __ldg(kv_lens + b)};
        ++u;
        return true;
      }
      const int lo = static_cast<int>(min(max(x0 - a, int64_t{0}), static_cast<int64_t>(p)));
      const int hi = static_cast<int>(min(max(x1 - a, int64_t{0}), static_cast<int64_t>(p)));
      if (hi <= lo) continue;
      s = Seg{lo, hi, __ldg(kv_lens + b)};
      ++u;
      return true;
    }
    return false;
  }

  __device__ __forceinline__ void split_of(int v, int& n, int& first) const {
    const int p = pages(v / kNumKvHeads);
    const int64_t a = page0(v), C = prm->C;
    const int G = prm->G;
    const int i_lo = static_cast<int>(((a + 1) * G + C - 1) / C);
    const int i_hi = static_cast<int>(((a + p) * G + C - 1) / C);
    n = i_hi - i_lo + 1;
    first = i_lo - 1;
  }

  __device__ __forceinline__ void split(int& n, int& first) const { split_of(u - 1, n, first); }
};

__device__ __forceinline__ int64_t part_slot(int first, int k) {
  return k == 0 ? 2 * static_cast<int64_t>(first) + 1 : 2 * static_cast<int64_t>(first + k);
}

__device__ __forceinline__ int arrive(int32_t* c) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
  return old;
}

constexpr int kMergeFlat = 16;
__device__ __forceinline__ void merge_groups(int n, int& T, int& ng) {
  T = n <= kMergeFlat ? n : max(8, (n + 31) / 32);
  ng = (n + T - 1) / T;
}

struct KTile {
  uint4 k0a, k0b, k1a, k1b;
  uint32_t ks0, ks1;
};
__device__ __forceinline__ KTile load_k(uint32_t base, int r0, int g, int j) {
  const int r1 = r0 + 8;
  const uint32_t ca = ((2 * j) ^ g) << 4, cb = ((2 * j + 1) ^ g) << 4;
  KTile t;
  t.k0a = lds128(base + kKOff + r0 * 128 + ca);
  t.k0b = lds128(base + kKOff + r0 * 128 + cb);
  t.k1a = lds128(base + kKOff + r1 * 128 + ca);
  t.k1b = lds128(base + kKOff + r1 * 128 + cb);
  t.ks0 = lds32(base + kKsOff + r0 * 16 + 4 * j);
  t.ks1 = lds32(base + kKsOff + r1 * 16 + 4 * j);
  return t;
}
__device__ __forceinline__ void tile_qk(const KTile& kt, const uint32_t (&qf)[16][2], float (&acc)[4]) {
  const uint4 k0a = kt.k0a, k0b = kt.k0b, k1a = kt.k1a, k1b = kt.k1b;
  const uint32_t ks0 = kt.ks0, ks1 = kt.ks1;
  uint32_t sc0[4], sc1[4];
  {
    const uint32_t a = e4m3x2_to_h2(ks0), b = e4m3x2_to_h2(ks0 >> 16);
    const uint32_t c = e4m3x2_to_h2(ks1), d = e4m3x2_to_h2(ks1 >> 16);
    sc0[0] = prmt(a, a, 0x1010);
    sc0[1] = prmt(a, a, 0x3232);
    sc0[2] = prmt(b, b, 0x1010);
    sc0[3] = prmt(b, b, 0x3232);
    sc1[0] = prmt(c, c, 0x1010);
    sc1[1] = prmt(c, c, 0x3232);
    sc1[2] = prmt(d, d, 0x1010);
    sc1[3] = prmt(d, d, 0x3232);
  }
  float a2[2][4] = {};
#pragma unroll
  for (int w4 = 0; w4 < 8; ++w4) {
    uint32_t h0[4], h1[4];
    e2m1x8_to_h2(word(w4 < 4 ? k0a : k0b, w4 & 3), h0);
    e2m1x8_to_h2(word(w4 < 4 ? k1a : k1b, w4 & 3), h1);
    const uint32_t s0 = sc0[w4 >> 1], s1 = sc1[w4 >> 1];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int st = 2 * w4 + e;
      q36k::mma_f16(a2[e], hmul2(h0[2 * e], s0), hmul2(h1[2 * e], s1), hmul2(h0[2 * e + 1], s0),
                    hmul2(h1[2 * e + 1], s1), qf[st][0], qf[st][1]);
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = a2[0][e] + a2[1][e];
}

struct VTile {
  uint4 va, vb, vc, vd;
  uint32_t x0, x1, x2, x3;
};
__device__ __forceinline__ VTile load_v(uint32_t base, int pr0, int g, int j) {
  const uint32_t hv = (j & 1) | ((j & 2) << 1);
  const uint32_t ca = ((2 * g) ^ hv) << 4, cb = ((2 * g + 1) ^ hv) << 4;
  VTile t;
  t.va = lds128(base + kVOff + pr0 * 256 + ca);
  t.vb = lds128(base + kVOff + pr0 * 256 + cb);
  t.vc = lds128(base + kVOff + (pr0 + 4) * 256 + ca);
  t.vd = lds128(base + kVOff + (pr0 + 4) * 256 + cb);
  const int t0r = 2 * pr0;
  t.x0 = lds16(base + kVsOff + t0r * 16 + 2 * g);
  t.x1 = lds16(base + kVsOff + (t0r + 1) * 16 + 2 * g);
  t.x2 = lds16(base + kVsOff + (t0r + 8) * 16 + 2 * g);
  t.x3 = lds16(base + kVsOff + (t0r + 9) * 16 + 2 * g);
  return t;
}
__device__ __forceinline__ void tile_pv(const VTile& vt, int j, int rel, uint32_t b01, uint32_t b23,
                                        float (&o)[16][4]) {
  const uint4 va = vt.va, vb = vt.vb, vc = vt.vc, vd = vt.vd;
  const uint32_t x0 = vt.x0, x1 = vt.x1, x2 = vt.x2, x3 = vt.x3;

  uint32_t pa01 = e4m3x2_to_h2(prmt(x0, x1, 0x0040));
  uint32_t pb01 = e4m3x2_to_h2(prmt(x0, x1, 0x0051));
  uint32_t pa23 = e4m3x2_to_h2(prmt(x2, x3, 0x0040));
  uint32_t pb23 = e4m3x2_to_h2(prmt(x2, x3, 0x0051));
  if (rel < 16) {
    const uint32_t m01 = (2 * j < rel ? 0x0000ffffu : 0u) | (2 * j + 1 < rel ? 0xffff0000u : 0u);
    const uint32_t m23 = (2 * j + 8 < rel ? 0x0000ffffu : 0u) | (2 * j + 9 < rel ? 0xffff0000u : 0u);
    pa01 &= m01;
    pb01 &= m01;
    pa23 &= m23;
    pb23 &= m23;
  }
#pragma unroll
  for (int w8 = 0; w8 < 8; ++w8) {
    uint32_t y0[4], y2[4];
    e2m1x8_to_h2(word(w8 < 4 ? va : vb, w8 & 3), y0);
    e2m1x8_to_h2(word(w8 < 4 ? vc : vd, w8 & 3), y2);
    const uint32_t sa = w8 < 4 ? pa01 : pb01, sb = w8 < 4 ? pa23 : pb23;
#pragma unroll
    for (int e = 0; e < 2; ++e)
      q36k::mma_f16(o[2 * w8 + e], hmul2(y0[2 * e], sa), hmul2(y0[2 * e + 1], sa), hmul2(y2[2 * e], sb),
                    hmul2(y2[2 * e + 1], sb), b01, b23);
  }
}

__device__ __forceinline__ __nv_bfloat16* out_unit(__nv_bfloat16* out, const int32_t* __restrict__ cu_seqlens_q, int u) {
  return out + static_cast<int64_t>(__ldg(cu_seqlens_q + u / kNumKvHeads)) * Q36K_ATTN_OUT_DIM +
         (u % kNumKvHeads) * kGroup * kHeadDim;
}

__device__ __noinline__ void merge_partials(const float* part, int first, int kbeg, int kstep, int cnt, float* dpart,
                                            __nv_bfloat16* dout, int warp, int lane) {
  constexpr int kBatch = 8;
  if (warp >= kGroup) return;
  const int h = warp, c = 8 * lane;
  auto at = [&](int i) { return part + part_slot(first, kbeg + i * kstep) * kPartFloats; };
  float m = -INFINITY, l = 0.f;
  if (lane < cnt) {
    const float* p = at(lane) + kGroup * kHeadDim;
    m = __ldcg(p + h);
    l = __ldcg(p + kGroup + h);
  }
  float4 v0[kBatch], v1[kBatch];
  auto load = [&](int t0) {
#pragma unroll
    for (int t = 0; t < kBatch; ++t) {
      if (t0 + t < cnt) {
        const float4* p = reinterpret_cast<const float4*>(at(t0 + t) + h * kHeadDim + c);
        v0[t] = __ldcg(p);
        v1[t] = __ldcg(p + 1);
      }
    }
  };
  load(0);
  const float M = q36k::warp_max(m);
  const float f = m == -INFINITY ? 0.f : exp2f(m - M);
  const float L = q36k::warp_sum(f * l);
  float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f), acc1 = acc0;
  for (int t0 = 0; t0 < cnt; t0 += kBatch) {
    if (t0 > 0) load(t0);
#pragma unroll
    for (int t = 0; t < kBatch; ++t) {
      const float ft = __shfl_sync(0xffffffffu, f, (t0 + t) & 31);
      if (t0 + t < cnt) {
        acc0.x += ft * v0[t].x;
        acc0.y += ft * v0[t].y;
        acc0.z += ft * v0[t].z;
        acc0.w += ft * v0[t].w;
        acc1.x += ft * v1[t].x;
        acc1.y += ft * v1[t].y;
        acc1.z += ft * v1[t].z;
        acc1.w += ft * v1[t].w;
      }
    }
  }
  if (dout == nullptr) {
    float4* d = reinterpret_cast<float4*>(dpart + h * kHeadDim + c);
    d[0] = acc0;
    d[1] = acc1;
    if (lane == 0) {
      dpart[kGroup * kHeadDim + h] = M;
      dpart[kGroup * kHeadDim + kGroup + h] = L;
    }
    return;
  }
  const float inv = L > 0.f ? 1.f / L : 0.f;
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(acc0.x * inv, acc0.y * inv);
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(acc0.z * inv, acc0.w * inv);
  const __nv_bfloat162 r2 = __floats2bfloat162_rn(acc1.x * inv, acc1.y * inv);
  const __nv_bfloat162 r3 = __floats2bfloat162_rn(acc1.z * inv, acc1.w * inv);
  uint4 v;
  v.x = *reinterpret_cast<const uint32_t*>(&r0);
  v.y = *reinterpret_cast<const uint32_t*>(&r1);
  v.z = *reinterpret_cast<const uint32_t*>(&r2);
  v.w = *reinterpret_cast<const uint32_t*>(&r3);
  *reinterpret_cast<uint4*>(dout + h * kHeadDim + c) = v;
}

[[maybe_unused]]
__global__ void __launch_bounds__(kThreads, 1)
    attn_kv4_decode_kernel(__nv_bfloat16* __restrict__ out, float* __restrict__ part, int32_t* __restrict__ ctr,
                           int32_t* __restrict__ unit_info, const uint8_t* __restrict__ q_fp8,
                           const uint8_t* __restrict__ kv, int64_t page_bytes,
                           const int32_t* __restrict__ page_table, int64_t page_table_stride,
                           const int32_t* __restrict__ kv_lens, const int32_t* __restrict__ cu_seqlens_q,
                           int num_seqs) {
  extern __shared__ __align__(128) uint8_t smem[];
  int* s_cum = reinterpret_cast<int*>(smem + kSmCum);
  int* s_red = reinterpret_cast<int*>(smem + kSmRed);
  const uint32_t bar_full = q36k::smem_u32(smem + kSmBar), bar_empty = bar_full + kStages * 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      q36k::mbar_init(bar_full + s * 8, 1);
      q36k::mbar_init(bar_empty + s * 8, kWarpsPerPage);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  build_cum(kv_lens, num_seqs, s_cum, s_red);
  SchedPrm* s_sched = reinterpret_cast<SchedPrm*>(smem + kSmSched);
  volatile int* s_mlist = reinterpret_cast<int*>(smem + kSmMList);
  if (tid == 0) {
    init_sched(s_sched, s_cum, num_seqs);
    s_mlist[0] = 0;
  }
  __syncthreads();
  q36k::pdl_wait();
  q36k::pdl_trigger();

  if (unit_info != nullptr && blockIdx.x == 0) {
    const Sched s0(s_sched, s_cum, num_seqs);
    for (int v = tid; v < kNumKvHeads * num_seqs; v += kThreads) {
      int n, first;
      s0.split_of(v, n, first);
      unit_info[2 * v] = first;
      unit_info[2 * v + 1] = s0.pages(v / kNumKvHeads) > 0 ? n : 0;
    }
  }

  if (warp == kWarps) {
    if (lane == 0) {
      const uint64_t pol = q36k::evict_first_policy();
      uint32_t k = 0;
      Sched sc(s_sched, s_cum, num_seqs);
      Seg sg;
      while (sc.next(kv_lens, sg)) {
        const int32_t* pt = page_table + static_cast<int64_t>(sc.b()) * page_table_stride;
        for (int p = sg.p0; p < sg.p1; ++p, ++k) {
          const uint32_t s = k % kStages;
          q36k::mbar_wait(bar_empty + s * 8, ((k / kStages) & 1) ^ 1);
          q36k::mbar_arrive_tx(bar_full + s * 8, kHeadBytes);
          const uint8_t* src =
              kv + static_cast<int64_t>(__ldg(pt + p)) * page_bytes + static_cast<int64_t>(sc.head()) * kHeadBytes;
          q36k::bulk_load(q36k::smem_u32(smem + kSmStage + s * kHeadBytes), src, kHeadBytes, bar_full + s * 8, pol);
        }
      }
    }
    return;
  }

  const int g = lane >> 2, j = lane & 3;
  const int grp = warp / kWarpsPerPage, wq = warp % kWarpsPerPage;
  float* s_mo = reinterpret_cast<float*>(smem + kSmMergeO);
  float2* s_ml = reinterpret_cast<float2*>(smem + kSmMergeMl);
  uint32_t k = 0;
  Sched sc(s_sched, s_cum, num_seqs);
  Seg it;
  while (sc.next(kv_lens, it)) {
    if (it.p0 == it.p1) {
      if (warp < kGroup)
        *reinterpret_cast<uint4*>(out_unit(out, cu_seqlens_q, sc.u - 1) + warp * kHeadDim + 8 * lane) =
            make_uint4(0, 0, 0, 0);
      continue;
    }

    uint32_t qf[16][2];
    {
      const int row = __ldg(cu_seqlens_q + sc.b());
      const uint4* qp = reinterpret_cast<const uint4*>(
          q_fp8 + (static_cast<int64_t>(row) * kNumQHeads + sc.head() * kGroup + g) * kHeadDim + 64 * j);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 v = g < kGroup ? __ldg(qp + c) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t w = word(v, e);
          qf[c * 4 + e][0] = e4m3x2_to_h2(w);
          qf[c * 4 + e][1] = e4m3x2_to_h2(w >> 16);
        }
      }
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

    for (int p = it.p0; p < it.p1; ++p, ++k) {
      if (static_cast<int>(k % kTilesPerWarp) != grp) continue;
      const uint32_t s = k % kStages;
      q36k::mbar_wait(bar_full + s * 8, (k / kStages) & 1);
      const int tok0 = p * kPageSize + 16 * kTilesPerWarp * wq;
      if (tok0 < it.len) {
        const uint32_t base = q36k::smem_u32(smem + kSmStage + s * kHeadBytes);
        const int rel = it.len - tok0;

        float sv[kTilesPerWarp][4];
#pragma unroll
        for (int t = 0; t < kTilesPerWarp; ++t) {
          float acc[4];
          tile_qk(load_k(base, 16 * (kTilesPerWarp * wq + t) + g, g, j), qf, acc);
#pragma unroll
          for (int e = 0; e < 4; ++e) sv[t][e] = acc[e] * kScaleLog2;
          if (rel < 16 * kTilesPerWarp) {
            if (16 * t + g >= rel) sv[t][0] = sv[t][1] = -INFINITY;
            if (16 * t + g + 8 >= rel) sv[t][2] = sv[t][3] = -INFINITY;
          }
        }
        float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll
        for (int t = 0; t < kTilesPerWarp; ++t) {
          t0 = fmaxf(t0, fmaxf(sv[t][0], sv[t][2]));
          t1 = fmaxf(t1, fmaxf(sv[t][1], sv[t][3]));
        }
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, off));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, off));
        }
        if (__any_sync(0xffffffffu, t0 > m0 + kLazyMax || t1 > m1 + kLazyMax)) {
          const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
          const float c0 = m0 == -INFINITY ? 0.f : exp2f(m0 - n0);
          const float c1 = m1 == -INFINITY ? 0.f : exp2f(m1 - n1);
          l0 *= c0;
          l1 *= c1;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            o[i][0] *= c0;
            o[i][2] *= c0;
            o[i][1] *= c1;
            o[i][3] *= c1;
          }
          m0 = n0;
          m1 = n1;
        }

#pragma unroll
        for (int t = 0; t < kTilesPerWarp; ++t) {
          const float p0 = exp2f(sv[t][0] - m0), p1 = exp2f(sv[t][1] - m1);
          const float p2 = exp2f(sv[t][2] - m0), p3 = exp2f(sv[t][3] - m1);
          l0 += p0 + p2;
          l1 += p1 + p3;
          const uint32_t b01 = movmatrix_t(pack_h2(p0, p1));
          const uint32_t b23 = movmatrix_t(pack_h2(p2, p3));
          tile_pv(load_v(base, 8 * (kTilesPerWarp * wq + t) + j, g, j), j, rel - 16 * t, b01, b23, o);
        }
      }
      __syncwarp();
      if (lane == 0) q36k::mbar_arrive(bar_empty + s * 8);
    }

#pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, off);
      l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
#pragma unroll
    for (int half = kWarps / 2; half >= 1; half >>= 1) {
      const int slot = warp & (half - 1);
      float* x0 = s_mo + slot * kMergeSlot + (2 * j) * kMergeHead + g * kMergeG;
      float* x1 = x0 + kMergeHead;
      if (warp >= half && warp < 2 * half) {
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          *reinterpret_cast<float4*>(x0 + 2 * i) = make_float4(o[i][0], o[i][2], o[i + 1][0], o[i + 1][2]);
          *reinterpret_cast<float4*>(x1 + 2 * i) = make_float4(o[i][1], o[i][3], o[i + 1][1], o[i + 1][3]);
        }
        if (g == 0) {
          s_ml[slot * kMmaN + 2 * j] = make_float2(m0, l0);
          s_ml[slot * kMmaN + 2 * j + 1] = make_float2(m1, l1);
        }
      }
      q36k::bar_sync(1, kWarps * 32);
      if (warp < half) {
        const float2 p0 = s_ml[slot * kMmaN + 2 * j], p1 = s_ml[slot * kMmaN + 2 * j + 1];
        const float n0 = fmaxf(m0, p0.x), n1 = fmaxf(m1, p1.x);
        const float a0 = m0 == -INFINITY ? 0.f : exp2f(m0 - n0), b0 = p0.x == -INFINITY ? 0.f : exp2f(p0.x - n0);
        const float a1 = m1 == -INFINITY ? 0.f : exp2f(m1 - n1), b1 = p1.x == -INFINITY ? 0.f : exp2f(p1.x - n1);
        l0 = l0 * a0 + p0.y * b0;
        l1 = l1 * a1 + p1.y * b1;
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          const float4 y0 = *reinterpret_cast<const float4*>(x0 + 2 * i);
          const float4 y1 = *reinterpret_cast<const float4*>(x1 + 2 * i);
          o[i][0] = o[i][0] * a0 + y0.x * b0;
          o[i][2] = o[i][2] * a0 + y0.y * b0;
          o[i + 1][0] = o[i + 1][0] * a0 + y0.z * b0;
          o[i + 1][2] = o[i + 1][2] * a0 + y0.w * b0;
          o[i][1] = o[i][1] * a1 + y1.x * b1;
          o[i][3] = o[i][3] * a1 + y1.y * b1;
          o[i + 1][1] = o[i + 1][1] * a1 + y1.z * b1;
          o[i + 1][3] = o[i + 1][3] * a1 + y1.w * b1;
        }
      }
      q36k::bar_sync(1, kWarps * 32);
    }
    int n, first;
    sc.split(n, first);
    if (n == 1) {
      if (warp == 0 && 2 * j < kGroup) {
        const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
        __nv_bfloat16* d0 = out_unit(out, cu_seqlens_q, sc.u - 1) + (2 * j) * kHeadDim + 32 * g;
        __nv_bfloat16* d1 = d0 + kHeadDim;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          const __nv_bfloat162 a = __floats2bfloat162_rn(o[i][0] * inv0, o[i][2] * inv0);
          const __nv_bfloat162 b = __floats2bfloat162_rn(o[i + 1][0] * inv0, o[i + 1][2] * inv0);
          const __nv_bfloat162 c = __floats2bfloat162_rn(o[i][1] * inv1, o[i][3] * inv1);
          const __nv_bfloat162 d = __floats2bfloat162_rn(o[i + 1][1] * inv1, o[i + 1][3] * inv1);
          *reinterpret_cast<uint2*>(d0 + 2 * i) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
          *reinterpret_cast<uint2*>(d1 + 2 * i) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&c), *reinterpret_cast<const uint32_t*>(&d));
        }
      }
      continue;
    }

    if (warp == 0) {
      const int k = static_cast<int>(blockIdx.x) - first;
      float* pd = part + part_slot(first, k) * kPartFloats;
      float* d0 = pd + (2 * j) * kHeadDim + 32 * g;
      float* d1 = d0 + kHeadDim;
      if (2 * j < kGroup) {
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          *reinterpret_cast<float4*>(d0 + 2 * i) = make_float4(o[i][0], o[i][2], o[i + 1][0], o[i + 1][2]);
          *reinterpret_cast<float4*>(d1 + 2 * i) = make_float4(o[i][1], o[i][3], o[i + 1][1], o[i + 1][3]);
        }
      }
      if (g == 0 && 2 * j < kGroup) {
        pd[kGroup * kHeadDim + 2 * j] = m0;
        pd[kGroup * kHeadDim + 2 * j + 1] = m1;
        pd[kGroup * kHeadDim + kGroup + 2 * j] = l0;
        pd[kGroup * kHeadDim + kGroup + 2 * j + 1] = l1;
      }

      __syncwarp();
      if (lane == 0 && unit_info == nullptr) {
        int T, ng;
        merge_groups(n, T, ng);
        const int gi = ng == 1 ? -1 : k / T;
        int32_t* c = gi < 0 ? ctr + (sc.u - 1) : ctr + kCtrGroups + part_slot(first, gi * T);
        if (arrive(c) == (gi < 0 ? n : min(T, n - gi * T)) - 1) {
          *c = 0;
          const int e = s_mlist[0];
          s_mlist[1 + 4 * e] = sc.u - 1;
          s_mlist[2 + 4 * e] = n;
          s_mlist[3 + 4 * e] = first;
          s_mlist[4 + 4 * e] = gi;
          s_mlist[0] = e + 1;
        }
      }
    }
  }
  q36k::bar_sync(1, kWarps * 32);
  const int merges = s_mlist[0];
  for (int e = 0; e < merges; ++e) {
    const int u = s_mlist[1 + 4 * e], n = s_mlist[2 + 4 * e], first = s_mlist[3 + 4 * e], gi = s_mlist[4 + 4 * e];
    __nv_bfloat16* dst = out_unit(out, cu_seqlens_q, u);
    if (gi < 0) {
      merge_partials(part, first, 0, 1, n, nullptr, dst, warp, lane);
      continue;
    }
    int T, ng;
    merge_groups(n, T, ng);
    merge_partials(part, first, gi * T, 1, min(T, n - gi * T), part + part_slot(first, gi * T) * kPartFloats, nullptr,
                   warp, lane);
    q36k::bar_sync(1, kWarps * 32);
    if (tid == 0) {
      int32_t* c = ctr + u;
      const bool last = arrive(c) == ng - 1;
      if (last) *c = 0;
      s_mlist[9] = last;
    }
    q36k::bar_sync(1, kWarps * 32);
    if (s_mlist[9]) merge_partials(part, first, 0, T, ng, nullptr, dst, warp, lane);
  }
}

constexpr int kMergeThreads = 256;
constexpr int kMergeStage = 4096;
template <int G>
constexpr int kMergeCw = kHeadDim / G;
template <int G>
__global__ void __launch_bounds__(kMergeThreads)
    attn_kv4_merge_kernel(__nv_bfloat16* __restrict__ out, const float* __restrict__ part,
                          const int32_t* __restrict__ unit_info, const int32_t* __restrict__ cu_seqlens_q,
                          int max_items) {
  constexpr int kCw = kMergeCw<G>;
  constexpr int kItems = kMergeStage / kCw;
  constexpr int kPerThread = kMergeStage / kMergeThreads;
  static_assert(kCw % 32 == 0 && kMergeStage % kCw == 0 && kMergeStage % kMergeThreads == 0, "merge tiling");
  extern __shared__ __align__(16) float s_merge[];
  __shared__ float s_red[kMergeThreads / 32];
  const int b = blockIdx.x, kvh = blockIdx.y / kGroup, h = blockIdx.y % kGroup, c0 = blockIdx.z * kCw;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  q36k::pdl_wait();
  q36k::pdl_trigger();
  const int u = kNumKvHeads * b + kvh, first = unit_info[2 * u], n = unit_info[2 * u + 1];
  if (n <= 1) return;
  float* const s_f = s_merge;
  float* const s_l = s_merge + max_items;
  float* const s_stage = s_merge + 2 * ((max_items + 1) / 2 * 2);
  auto item = [&](int i) { return part + part_slot(first, i) * kPartFloats; };
  float M = -INFINITY;
  for (int i = tid; i < n; i += kMergeThreads) {
    const float mi = item(i)[kGroup * kHeadDim + h];
    s_f[i] = mi;
    s_l[i] = item(i)[kGroup * kHeadDim + kGroup + h];
    M = fmaxf(M, mi);
  }
  M = q36k::warp_max(M);
  if (lane == 0) s_red[warp] = M;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kMergeThreads / 32; ++w) M = fmaxf(M, s_red[w]);
  for (int i = tid; i < n; i += kMergeThreads) {
    const float mi = s_f[i];
    s_f[i] = mi == -INFINITY ? 0.f : exp2f(mi - M);
  }

  float v[kPerThread];
  auto load = [&](int st) {
#pragma unroll
    for (int e2 = 0; e2 < kPerThread; ++e2) {
      const int e = tid + e2 * kMergeThreads, i = st * kItems + e / kCw;
      v[e2] = i < n ? item(i)[h * kHeadDim + c0 + e % kCw] : 0.f;
    }
  };
  auto store = [&](int st) {
    float* const dst = s_stage + (st & 1) * kMergeStage;
#pragma unroll
    for (int e2 = 0; e2 < kPerThread; ++e2) dst[tid + e2 * kMergeThreads] = v[e2];
  };
  const int stages = (n + kItems - 1) / kItems;
  load(0);
  store(0);
  __syncthreads();
  float L = 0.f, acc = 0.f;
  const int cl = warp * 32 + lane;
  for (int st = 0; st < stages; ++st) {
    if (st + 1 < stages) load(st + 1);
    if (cl < kCw) {
      const float* const src = s_stage + (st & 1) * kMergeStage + cl;
      const int ib = st * kItems, ie = min(kItems, n - ib);
      for (int i = 0; i < ie; ++i) {
        const float f = s_f[ib + i];
        L += f * s_l[ib + i];
        acc += f * src[i * kCw];
      }
    }
    if (st + 1 < stages) store(st + 1);
    __syncthreads();
  }
  if (cl < kCw) {
    const float inv = L > 0.f ? 1.f / L : 0.f;
    out[static_cast<int64_t>(__ldg(cu_seqlens_q + b)) * Q36K_ATTN_OUT_DIM + (kvh * kGroup + h) * kHeadDim + c0 + cl] =
        __float2bfloat16_rn(acc * inv);
  }
}

template __global__ void attn_kv4_merge_kernel<1>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);
template __global__ void attn_kv4_merge_kernel<2>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);
template __global__ void attn_kv4_merge_kernel<4>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);
template __global__ void attn_kv4_merge_kernel<8>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);

[[maybe_unused]] constexpr size_t kUnitInfoBytes = 2 * Q36K_ATTN_MAX_SEQS * 2 * sizeof(int32_t);

}
