// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include "q36k/launch.cuh"
#include "q36k/mxfp8_device.cuh"
#include "q36k/pdl.cuh"
#include "q36k/ptx.cuh"

namespace q36_ops::mg::mxskinny {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kRows = 16 * kWarps;
constexpr int kStageK = 256;
constexpr int kStageBytes = 16 * kStageK;
constexpr int kPairs = 4;
constexpr int kMaxM = 32;
constexpr int kSplitMaxSmem = 113 * 1024;

struct Params {
  __nv_bfloat16* y;
  const uint8_t* xq;
  const uint8_t* xsf;
  const uint8_t* wq;
  const uint8_t* wsf;
  int32_t m, n, k;
  int32_t ldy;
  int32_t ks;
  int32_t nring;
  int32_t prefill;
  uint32_t off_sw;
  uint32_t off_xh;
  uint32_t off_sxm;
  uint32_t off_red;
  uint32_t off_bar;
  int32_t early_trigger;
};

__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

__device__ __forceinline__ uint32_t e4m3x2_lo(uint32_t w) {
  uint32_t o;
  asm("{ .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(o) : "r"(w));
  return o;
}
__device__ __forceinline__ uint32_t e4m3x2_hi(uint32_t w) {
  uint32_t o;
  asm("{ .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, hi;}" : "=r"(o) : "r"(w));
  return o;
}

__device__ __forceinline__ void hmma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1, const float (&c)[4]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t pow2_h2(int e) {
  const uint32_t h = e >= -14 ? static_cast<uint32_t>(e + 15) << 10 : e >= -24 ? 1u << (e + 24) : 0u;
  return h | h << 16;
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ float e8m0_byte(uint32_t w, int j) { return __uint_as_float(((w >> (8 * j)) & 255u) << 23); }

__device__ __forceinline__ uint32_t cluster_addr(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}

template <int NT, int S, bool R8>
__global__ void __launch_bounds__(kThreads, 1)
    skinny_mxfp8_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  constexpr int kTok = 8 * NT;
  constexpr int kOwn = kWarps / S;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = S > 1 ? static_cast<int>(blockIdx.x % S) : 0;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x / S) * kRows;
  const int ks = p.ks, nst = ks / kStageK, nring = p.nring;
  const int64_t k0 = static_cast<int64_t>(rank) * ks;
  const uint32_t sbase = (q36k::smem_u32(smem_raw) + 1023u) & ~1023u;
  uint8_t* const smem = smem_raw + (sbase - q36k::smem_u32(smem_raw));
  const uint32_t ring = sbase + static_cast<uint32_t>(warp * nring * kStageBytes);
  const uint32_t wbar = sbase + p.off_bar + static_cast<uint32_t>(warp * nring * 8);
  const uint32_t bar_sw = sbase + p.off_bar + static_cast<uint32_t>(kWarps * nring * 8), bar_red = bar_sw + 8;
  int* const sxm = reinterpret_cast<int*>(smem + p.off_sxm);

  if (lane == 0) {
    for (int s = 0; s < nring; ++s) q36k::mbar_init(wbar + s * 8, 1);
    if (warp == 0) {
      q36k::mbar_init(bar_sw, 1);
      for (int i = 0; i < kOwn; ++i) q36k::mbar_init(bar_red + i * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < kTok) sxm[tid] = 0;
  __syncthreads();

  const uint64_t pol = q36k::evict_first_policy();
  const int wr = static_cast<int>(row0) + 16 * warp, wk = static_cast<int>(k0 / 128);
  auto fill = [&](int f) {
    if (lane == 0) {
      const int slot = f % nring;
      const uint32_t bar = wbar + slot * 8;
      q36k::mbar_arrive_tx(bar, kStageBytes);
      asm volatile(
          "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, "
          "{%2, %3, %4}], [%5], %6;" ::"r"(ring + slot * kStageBytes),
          "l"(reinterpret_cast<uint64_t>(&wmap)), "r"(0), "r"(wr), "r"(wk + f * (kStageK / 128)), "r"(bar), "l"(pol)
          : "memory");
    }
  };

  if (tid == 32) {
    const uint32_t bytes = static_cast<uint32_t>(ks / 128 * 512);
    q36k::mbar_arrive_tx(bar_sw, bytes);
    q36k::bulk_load(sbase + p.off_sw, p.wsf + (static_cast<int64_t>(blockIdx.x / S) * (p.k / 128) + k0 / 128) * 512,
                    bytes, bar_sw);
  }
  for (int f = 0; f < p.prefill; ++f) fill(f);
  if constexpr (S > 1) {
    if (tid == 0) {
      for (int i = 0; i < kOwn; ++i) q36k::mbar_arrive_tx(bar_red + i * 8, (S - 1) * 32 * NT * 16);
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }

  q36k::pdl_wait();

  if (p.early_trigger) q36k::pdl_trigger();
  const int m = p.m, nkb = ks / 32, npair = kTok * nkb, kbt = p.k / 32;
  uint4 xv[kPairs][2];
  int sb[kPairs];
#pragma unroll
  for (int c = 0; c < kPairs; ++c) {
    const int i = tid + c * kThreads, tk = i % kTok, kb = i / kTok, kg = static_cast<int>(k0 / 32) + kb;
    xv[c][0] = xv[c][1] = make_uint4(0, 0, 0, 0);
    sb[c] = 0;
    if (i < npair && tk < m) {
      const uint4* const src = reinterpret_cast<const uint4*>(p.xq + static_cast<int64_t>(tk) * p.k + 32 * kg);
      xv[c][0] = __ldcg(src);
      xv[c][1] = __ldcg(src + 1);

      if constexpr (R8) {
        sb[c] = __ldcg(p.xsf + q36k::mxfp8::sf_offset<q36k::mxfp8::SfLayout::R8c4>(tk, kg, kbt));
      } else {
        sb[c] = __ldcg(p.xsf + q36k::mxfp8::sf_offset<q36k::mxfp8::SfLayout::R128c4>(tk, kg, kbt));
      }
    }
  }
  for (int f = p.prefill; f < nring; ++f) fill(f);
#pragma unroll
  for (int c = 0; c < kPairs; ++c) {
    const int i = tid + c * kThreads;
    if (i < npair && sb[c] > 0) atomicMax(sxm + i % kTok, sb[c]);
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < kPairs; ++c) {
    const int i = tid + c * kThreads, tk = i % kTok, kb = i / kTok;
    if (i < npair) {
      const uint32_t f = pow2_h2(sb[c] - sxm[tk]);
      const uint32_t w[8] = {xv[c][0].x, xv[c][0].y, xv[c][0].z, xv[c][0].w,
                             xv[c][1].x, xv[c][1].y, xv[c][1].z, xv[c][1].w};
      uint4* const dst = reinterpret_cast<uint4*>(smem + p.off_xh) + (kb * NT + (tk >> 3)) * 32 + 4 * (tk & 7);
#pragma unroll
      for (int u = 0; u < 4; ++u)
        dst[u] = make_uint4(hmul2(e4m3x2_lo(w[u]), f), hmul2(e4m3x2_hi(w[u]), f), hmul2(e4m3x2_lo(w[4 + u]), f),
                            hmul2(e4m3x2_hi(w[4 + u]), f));
    }
  }
  if (!p.early_trigger) q36k::pdl_trigger();
  __syncthreads();
  q36k::mbar_wait(bar_sw, 0);

  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  uint32_t a_off[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a_off[j] =
        static_cast<uint32_t>(((lane & 7) + ((lane >> 3) & 1) * 8) * 128 + (((2 * j + (lane >> 4)) ^ (lane & 7)) << 4));
  const uint32_t xh = sbase + p.off_xh + static_cast<uint32_t>(lane * 16);
  const int d0 = 16 * warp + g, d1 = d0 + 8;
  const uint32_t sw0 = sbase + p.off_sw + static_cast<uint32_t>((d0 & 31) * 16 + (d0 >> 5) * 4);
  const uint32_t sw1 = sbase + p.off_sw + static_cast<uint32_t>((d1 & 31) * 16 + (d1 >> 5) * 4);
  const float zero[4] = {0.f, 0.f, 0.f, 0.f};

  int slot = 0;
  uint32_t phase = 0;
#pragma unroll 1
  for (int f = 0; f < nst; ++f) {
    q36k::mbar_wait(wbar + slot * 8, phase);
    const uint32_t st = ring + slot * kStageBytes;
#pragma unroll
    for (int h = 0; h < kStageK / 128; ++h) {
      const int q = f * (kStageK / 128) + h;
      const uint32_t w0 = lds32(sw0 + q * 512), w1 = lds32(sw1 + q * 512);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t r[4];
        q36k::ldsm_x4(r, st + h * 2048 + a_off[j]);
        const uint32_t a00 = e4m3x2_lo(r[0]), a01 = e4m3x2_lo(r[1]), a02 = e4m3x2_hi(r[0]), a03 = e4m3x2_hi(r[1]);
        const uint32_t a10 = e4m3x2_lo(r[2]), a11 = e4m3x2_lo(r[3]), a12 = e4m3x2_hi(r[2]), a13 = e4m3x2_hi(r[3]);
        const float fw0 = e8m0_byte(w0, j), fw1 = e8m0_byte(w1, j);
        const int kb = 4 * q + j;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint4 b = lds128(xh + static_cast<uint32_t>((kb * NT + nt) * 512));
          float d[4];
          hmma(d, a00, a01, a02, a03, b.x, b.y, zero);
          hmma(d, a10, a11, a12, a13, b.z, b.w, d);
          acc[nt][0] = fmaf(d[0], fw0, acc[nt][0]);
          acc[nt][1] = fmaf(d[1], fw0, acc[nt][1]);
          acc[nt][2] = fmaf(d[2], fw1, acc[nt][2]);
          acc[nt][3] = fmaf(d[3], fw1, acc[nt][3]);
        }
      }
    }
    __syncwarp();
    if (f + nring < nst) fill(f + nring);
    if (++slot == nring) slot = 0, phase ^= 1;
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const float s0 = __uint_as_float(static_cast<uint32_t>(sxm[8 * nt + 2 * t]) << 23);
    const float s1 = __uint_as_float(static_cast<uint32_t>(sxm[8 * nt + 2 * t + 1]) << 23);
    acc[nt][0] *= s0, acc[nt][1] *= s1, acc[nt][2] *= s0, acc[nt][3] *= s1;
  }

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int owner = warp / kOwn, oi = warp - owner * kOwn;
    if (owner != rank) {
      const uint32_t dst =
          cluster_addr(sbase + p.off_red + static_cast<uint32_t>(((oi * S + rank) * 32 + lane) * NT * 16), owner);
      const uint32_t bar = cluster_addr(bar_red + oi * 8, owner);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(
                         dst + nt * 16),
                     "f"(acc[nt][0]), "f"(acc[nt][1]), "f"(acc[nt][2]), "f"(acc[nt][3]), "r"(bar)
                     : "memory");
      return;
    }
    q36k::mbar_wait(bar_red + oi * 8, 0);
    const float4* const red = reinterpret_cast<const float4*>(smem + p.off_red) + (oi * S * 32 + lane) * NT;
    float sum[NT][4];
#pragma unroll
    for (int r = 0; r < S; ++r) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        float v[4];
        if (r == rank) {
          v[0] = acc[nt][0], v[1] = acc[nt][1], v[2] = acc[nt][2], v[3] = acc[nt][3];
        } else {
          const float4 q = red[r * 32 * NT + nt];
          v[0] = q.x, v[1] = q.y, v[2] = q.z, v[3] = q.w;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) sum[nt][e] = r == 0 ? v[e] : sum[nt][e] + v[e];
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[nt][e] = sum[nt][e];
  }

  const int64_t r0g = row0 + d0, r1g = row0 + d1;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int tk = 8 * nt + 2 * t;
    if (tk < m) {
      __nv_bfloat16* yy = p.y + static_cast<int64_t>(tk) * p.ldy;
      yy[r0g] = __float2bfloat16_rn(acc[nt][0]);
      yy[r1g] = __float2bfloat16_rn(acc[nt][2]);
    }
    if (tk + 1 < m) {
      __nv_bfloat16* yy = p.y + static_cast<int64_t>(tk + 1) * p.ldy;
      yy[r0g] = __float2bfloat16_rn(acc[nt][1]);
      yy[r1g] = __float2bfloat16_rn(acc[nt][3]);
    }
  }
}

struct Tactic {
  const char* name;
  int splits;
  int prefill;
  int ring;
};

constexpr Tactic kTactics[] = {
    {"skinny_mxfp8_s2_p1", 2, 1, 2}, {"skinny_mxfp8_s2_p2", 2, 2, 2}, {"skinny_mxfp8_s4_p1", 4, 1, 2},
    {"skinny_mxfp8_s4_p2", 4, 2, 2}, {"skinny_mxfp8_s8_p1", 8, 1, 2}, {"skinny_mxfp8_s8_p2", 8, 2, 2},
};
constexpr int kNumTactics = sizeof(kTactics) / sizeof(kTactics[0]);

struct Plan {
  int nring, prefill;
  uint32_t off_sw, off_xh, off_sxm, off_red, off_bar, smem;
};

inline int64_t rup(int64_t a, int64_t b) { return (a + b - 1) / b * b; }

bool make_plan(const Tactic& t, int64_t m, int64_t n, int64_t k, int sms, Plan* out) {
  const int64_t s = t.splits;
  if (m < 1 || m > kMaxM || n < kRows || n % kRows != 0 || k < kStageK * s || k % (kStageK * s) != 0) return false;
  if (n / kRows * s > sms) return false;
  const int64_t ks = k / s, num_stages = ks / kStageK, nt = (m + 7) / 8, tok = nt * 8;
  if (tok * (ks / 32) > kPairs * kThreads || nt > 4) return false;
  const int64_t fixed_sw = ks / 128 * 512, fixed_xh = ks * nt * 16, fixed_sxm = tok * 4;
  const int64_t fixed_red = s > 1 ? kWarps * 32 * nt * 16 : 0;
  const int64_t nr = std::min<int64_t>(t.ring, num_stages);
  const int64_t ring_bytes = kWarps * nr * kStageBytes, bar_bytes = (kWarps * nr + 1 + kWarps) * 8;
  const int64_t total = ring_bytes + fixed_sw + fixed_xh + fixed_sxm + fixed_red + bar_bytes + 64 + 1024;
  if (total > kSplitMaxSmem) return false;
  if (out) {
    out->nring = static_cast<int>(nr);
    out->prefill = static_cast<int>(std::min<int64_t>(t.prefill, nr));
    const int64_t off_sw = rup(ring_bytes, 16), off_xh = rup(off_sw + fixed_sw, 16),
                  off_sxm = rup(off_xh + fixed_xh, 16), off_red = rup(off_sxm + fixed_sxm, 16),
                  off_bar = rup(off_red + fixed_red, 16);
    out->off_sw = static_cast<uint32_t>(off_sw);
    out->off_xh = static_cast<uint32_t>(off_xh);
    out->off_sxm = static_cast<uint32_t>(off_sxm);
    out->off_red = static_cast<uint32_t>(off_red);
    out->off_bar = static_cast<uint32_t>(off_bar);
    out->smem = static_cast<uint32_t>(off_bar + bar_bytes + 1024);
  }
  return true;
}

using KernelFn = void (*)(const CUtensorMap, const Params);

template <int S, bool R8>
KernelFn kernel_for(int nt) {
  switch (nt) {
    case 1: return skinny_mxfp8_kernel<1, S, R8>;
    case 2: return skinny_mxfp8_kernel<2, S, R8>;
    case 3: return skinny_mxfp8_kernel<3, S, R8>;
    default: return skinny_mxfp8_kernel<4, S, R8>;
  }
}

template <bool R8>
KernelFn kernel_for(int s, int nt) {
  switch (s) {
    case 2: return kernel_for<2, R8>(nt);
    case 4: return kernel_for<4, R8>(nt);
    default: return kernel_for<8, R8>(nt);
  }
}

CUtensorMap weight_map(const void* wq, int64_t n, int64_t k) {
  static std::mutex mu;
  static std::unordered_map<const void*, std::pair<std::pair<int64_t, int64_t>, CUtensorMap>> cache;
  std::lock_guard<std::mutex> g(mu);
  auto it = cache.find(wq);
  if (it != cache.end() && it->second.first == std::make_pair(n, k)) return it->second.second;
  CUtensorMap wmap;
  const cuuint64_t dims[3] = {128, static_cast<cuuint64_t>(n), static_cast<cuuint64_t>(k / 128)};
  const cuuint64_t strides[2] = {static_cast<cuuint64_t>(k), 128};
  const cuuint32_t box[3] = {128, 16, kStageK / 128};
  const cuuint32_t elem[3] = {1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(&wmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(wq), dims,
                                            strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
  cache[wq] = {{n, k}, wmap};
  return wmap;
}

bool early_trigger_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_Q36_SKINNY_EARLY_PDL");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

}

std::vector<int64_t> valid_tactics(int64_t m, int64_t n, int64_t k, int sms) {
  std::vector<int64_t> v;
  for (int i = 0; i < kNumTactics; ++i)
    if (make_plan(kTactics[i], m, n, k, sms, nullptr)) v.push_back(i);
  return v;
}

int64_t ctas(int64_t tactic, int64_t n) { return n / kRows * kTactics[tactic].splits; }

void run(int64_t tactic, at::Tensor& y, const at::Tensor& xq, const at::Tensor& xsf, const at::Tensor& wq,
         const at::Tensor& wsf, int64_t m, bool pdl, int64_t sf_layout) {
  TORCH_CHECK(tactic >= 0 && tactic < kNumTactics, "skinny mxfp8: bad tactic ", tactic);
  TORCH_CHECK(sf_layout == 1 || sf_layout == 2, "skinny mxfp8: activation scale layout 1 (R8c4) or 2 (R128c4)");
  const int64_t n = wq.size(0), k = wq.size(1);
  TORCH_CHECK(xq.size(-1) == k && y.size(-1) >= n, "skinny mxfp8: shape mismatch");
  const bool r8 = sf_layout == 1;
  if (r8)
    TORCH_CHECK(xsf.numel() >= rup(m, 8) * rup(k / 32, 4), "skinny mxfp8: R8c4 activation scales of ", m,
                " rows need ", rup(m, 8) * rup(k / 32, 4), " bytes");
  const int sms = q36_ops::sm_count(y);
  const Tactic& t = kTactics[tactic];
  Plan plan;
  TORCH_CHECK(make_plan(t, m, n, k, sms, &plan), "skinny mxfp8: tactic ", t.name, " invalid for m=", m, " n=", n,
              " k=", k);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(xq.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(wq.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(wsf.data_ptr()) % 16 == 0,
              "skinny mxfp8: 16-byte aligned xq, wq, wsf");
  const int nt = static_cast<int>((m + 7) / 8);
  KernelFn kernel = r8 ? kernel_for<true>(t.splits, nt) : kernel_for<false>(t.splits, nt);
  ensure_attrs(kernel, kSplitMaxSmem);
  Params p{};
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.xq = reinterpret_cast<const uint8_t*>(xq.data_ptr());
  p.xsf = reinterpret_cast<const uint8_t*>(xsf.data_ptr());
  p.wq = reinterpret_cast<const uint8_t*>(wq.data_ptr());
  p.wsf = reinterpret_cast<const uint8_t*>(wsf.data_ptr());
  p.m = static_cast<int32_t>(m);
  p.n = static_cast<int32_t>(n);
  p.k = static_cast<int32_t>(k);
  TORCH_CHECK(y.dim() == 2 && y.stride(1) == 1 && y.size(0) >= m, "skinny mxfp8: y must be [>= m, n] row-major");
  p.ldy = static_cast<int32_t>(y.stride(0));
  p.ks = static_cast<int32_t>(k / t.splits);
  p.nring = plan.nring;
  p.prefill = plan.prefill;
  p.off_sw = plan.off_sw;
  p.off_xh = plan.off_xh;
  p.off_sxm = plan.off_sxm;
  p.off_red = plan.off_red;
  p.off_bar = plan.off_bar;
  p.early_trigger = early_trigger_enabled() ? 1 : 0;
  const CUtensorMap wmap = weight_map(wq.data_ptr(), n, k);
  LaunchCfg c;
  c.grid = dim3(static_cast<unsigned>(n / kRows * t.splits));
  c.block = dim3(kThreads);
  c.smem = plan.smem;
  c.stream = q36_ops::stream_for(y);
  c.pdl = pdl;
  c.cluster = static_cast<unsigned>(t.splits);
  launch(kernel, c, wmap, p);
}

const char* tactic_name(int64_t tactic) { return tactic >= 0 && tactic < kNumTactics ? kTactics[tactic].name : ""; }

}
