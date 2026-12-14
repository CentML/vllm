// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <mutex>
#include <tuple>
#include <vector>

#include "q36_mtp/ptx.cuh"
#include "q36_ops/common.h"

namespace {

constexpr int kChunkK = 64;
constexpr int kChunkBytes = 512;
constexpr int kChunkSfBytes = 64;
constexpr int kWarps = 16;
constexpr int kThreads = 32 * kWarps;
constexpr int kPrefillStages = 1;

struct Params {
  __nv_bfloat16* y;
  int64_t ldy;
  const __nv_bfloat16* x;
  int64_t ldx;
  const uint8_t* wq;
  const uint8_t* wsf;
  const float* rs;
  int32_t m, nrb, kc;
  int32_t stages;
  const int64_t* xrow;
};

__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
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
__device__ __forceinline__ __half2 u2h(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }
__device__ __forceinline__ uint32_t h2u(__half2 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ uint32_t f2_to_h2_sat(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__host__ __device__ constexpr uint32_t x_bytes(int nt, int kc) { return static_cast<uint32_t>(nt) * kc * 2 * 32 * 16; }
__host__ __device__ constexpr uint32_t red_bytes(int nt, int s) {
  return s > 1 ? 2u * (kWarps / s) * (s - 1) * 32 * nt * 16 : 0u;
}
__host__ __device__ constexpr uint32_t ring_offset(int nt, int s, int kc) { return x_bytes(nt, kc) + red_bytes(nt, s); }
__host__ __device__ constexpr int stage_bytes(int c) { return c * (kChunkBytes + kChunkSfBytes); }

template <int NT, int S, int kStageChunks>
__global__ void __launch_bounds__(kThreads, 1) nvfp4_head_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int kStageBytes = stage_bytes(kStageChunks);
  constexpr int kG = kWarps / S;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int grp = warp / S, ks = warp % S;
  const int cps = p.kc / S;
  const int spu = cps / kStageChunks;
  const int ngroups = static_cast<int>(gridDim.x) * kG;
  const int rb0 = static_cast<int>(blockIdx.x) * kG + grp;
  const int nunits = rb0 < p.nrb ? (p.nrb - 1 - rb0) / ngroups + 1 : 0;
  const int nst = nunits * spu;
  const int nring = p.stages;
  const uint32_t ring = q36k::smem_u32(smem) + ring_offset(NT, S, p.kc) + warp * nring * kStageBytes;
  const uint32_t bars =
      q36k::smem_u32(smem) + ring_offset(NT, S, p.kc) + kWarps * nring * kStageBytes + warp * nring * 8;

  int fslot = 0, fq = 0, nfill = 0;
  int64_t fc = static_cast<int64_t>(rb0) * p.kc + ks * cps;
  uint64_t pol = 0;
  auto fill = [&]() {
    const uint32_t dst = ring + fslot * kStageBytes, bar = bars + fslot * 8;
    q36k::mbar_arrive_tx(bar, kStageBytes);
    q36k::bulk_load(dst, p.wq + fc * kChunkBytes, kStageChunks * kChunkBytes, bar, pol);
    q36k::bulk_load(dst + kStageChunks * kChunkBytes, p.wsf + fc * kChunkSfBytes, kStageChunks * kChunkSfBytes, bar,
                    pol);
    ++nfill;
    if (++fslot == nring) fslot = 0;
    if (++fq == spu) {
      fq = 0;
      fc += static_cast<int64_t>(ngroups) * p.kc - (spu - 1) * kStageChunks;
    } else {
      fc += kStageChunks;
    }
  };
  if (lane == 0) {
    pol = q36k::evict_first_policy();
    for (int s = 0; s < nring; ++s) q36k::mbar_init(bars + s * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    while (nfill < kPrefillStages && nfill < nring && nfill < nst) fill();
  }
  __syncwarp();

  q36k::pdl_wait();

  {
    static_assert(kThreads % 256 == 0, "staging: whole 256-word chunk halves per thread row");
    constexpr int kJStep = kThreads / 256;
    constexpr int kPer = (NT <= 2 ? 32 : 16) / kJStep;
    uint32_t* xs = reinterpret_cast<uint32_t*>(smem);
    const int r = static_cast<int>(threadIdx.x) & 255, j0 = static_cast<int>(threadIdx.x) >> 8;
    const int w = r & 3, l = (r >> 2) & 31, h = r >> 7;
    const int koff = 16 * (2 * h + w / 2) + 8 * (w & 1) + 2 * (l & 3);
    for (int c0 = j0; c0 < p.kc; c0 += kJStep * kPer) {
      uint32_t v[NT][kPer];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int n = nt * 8 + l / 4;
        const int64_t xr = n < p.m ? (p.xrow != nullptr ? __ldg(p.xrow + n) : static_cast<int64_t>(n)) : 0;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.x + xr * p.ldx + koff);
#pragma unroll
        for (int b = 0; b < kPer; ++b) {
          const int c = c0 + b * kJStep;
          v[nt][b] = n < p.m && c < p.kc ? src[c * (kChunkK / 2)] : 0u;
        }
      }
      if (c0 == j0 && lane == 0)
        while (nfill < nring && nfill < nst) fill();
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int b = 0; b < kPer; ++b) {
          const int c = c0 + b * kJStep;
          if (c < p.kc) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[nt][b]));
            xs[(nt * p.kc + c) * 256 + r] = f2_to_h2_sat(f.x, f.y);
          }
        }
      }
    }
  }
  __syncthreads();
  q36k::pdl_trigger();

  const uint32_t xs0 = q36k::smem_u32(smem) + lane * 16;
  float4* red = reinterpret_cast<float4*>(smem + x_bytes(NT, p.kc));
  const int g = lane / 4, t = lane % 4;

  int slot = 0;
  uint32_t phase = 0;
#pragma unroll 1
  for (int u = 0; u < nunits; ++u) {
    const int rb = rb0 + u * ngroups;
    const int r0 = rb * 16 + g;
    const float rs0 = __ldg(p.rs + r0), rs1 = __ldg(p.rs + r0 + 8);
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll 1
    for (int q = 0; q < spu; ++q) {
      const uint32_t st = ring + slot * kStageBytes;
      q36k::mbar_wait(bars + slot * 8, phase);
#pragma unroll
      for (int j = 0; j < kStageChunks; ++j) {
        const uint4 wv = lds128(st + j * kChunkBytes + lane * 16);
        const uint2 sv = lds64(st + kStageChunks * kChunkBytes + j * kChunkSfBytes + g * 8);
        const int c = ks * cps + q * kStageChunks + j;
        uint4 xv[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint32_t a = xs0 + static_cast<uint32_t>((nt * p.kc + c) * 2) * 512;
          xv[nt][0] = lds128(a);
          xv[nt][1] = lds128(a + 512);
        }
        const uint32_t wk[4] = {wv.x, wv.y, wv.z, wv.w};
        const uint32_t sk[2] = {sv.x, sv.y};
#pragma unroll
        for (int s = 0; s < 4; ++s) {

          const __half2 hs = u2h(e4m3x2_to_h2(sk[s / 2] >> (16 * (s & 1))));
          const __half2 s0 = __low2half2(hs), s1 = __high2half2(hs);
          uint32_t a[4];
          e2m1x8_to_h2(wk[s], a);
          const uint32_t a0 = h2u(__hmul2(u2h(a[0]), s0)), a1 = h2u(__hmul2(u2h(a[1]), s1));
          const uint32_t a2 = h2u(__hmul2(u2h(a[2]), s0)), a3 = h2u(__hmul2(u2h(a[3]), s1));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint4& xq = xv[nt][s / 2];
            const uint32_t b0 = (s & 1) ? xq.z : xq.x, b1 = (s & 1) ? xq.w : xq.y;
            q36k::mma_f16(acc[nt], a0, a1, a2, a3, b0, b1);
          }
        }
      }

      __syncwarp();
      if (lane == 0 && nfill < nst) fill();
      if (++slot == nring) slot = 0, phase ^= 1;
    }
    if constexpr (S > 1) {
      float4* sl = red + ((u & 1) * kG + grp) * (S - 1) * 32 * NT;
      if (ks > 0) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          sl[((ks - 1) * 32 + lane) * NT + nt] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
      }
      q36k::bar_sync(grp + 1, 32 * S);
      if (ks > 0) continue;
#pragma unroll
      for (int r = 0; r < S - 1; ++r) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const float4 v = sl[(r * 32 + lane) * NT + nt];
          acc[nt][0] += v.x;
          acc[nt][1] += v.y;
          acc[nt][2] += v.z;
          acc[nt][3] += v.w;
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n0 = nt * 8 + 2 * t;
      if (n0 < p.m) {
        p.y[static_cast<int64_t>(n0) * p.ldy + r0] = __float2bfloat16(acc[nt][0] * rs0);
        p.y[static_cast<int64_t>(n0) * p.ldy + r0 + 8] = __float2bfloat16(acc[nt][2] * rs1);
      }
      if (n0 + 1 < p.m) {
        p.y[static_cast<int64_t>(n0 + 1) * p.ldy + r0] = __float2bfloat16(acc[nt][1] * rs0);
        p.y[static_cast<int64_t>(n0 + 1) * p.ldy + r0 + 8] = __float2bfloat16(acc[nt][3] * rs1);
      }
    }
  }
}

#define Q36K_NVFP4_HEAD(NT)                                                               \
  template __global__ void nvfp4_head_kernel<NT, 1, 4>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 1, 8>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 2, 4>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 2, 8>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 4, 4>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 4, 8>(const __grid_constant__ Params);
Q36K_NVFP4_HEAD(1)
Q36K_NVFP4_HEAD(2)
Q36K_NVFP4_HEAD(3)
Q36K_NVFP4_HEAD(4)
#undef Q36K_NVFP4_HEAD

__device__ __forceinline__ uint32_t e2m1_rn(float v) {
  const float a = fabsf(v);
  uint32_t c = a <= 0.25f   ? 0u
               : a < 0.75f  ? 1u
               : a <= 1.25f ? 2u
               : a < 1.75f  ? 3u
               : a <= 2.5f  ? 4u
               : a < 3.5f   ? 5u
               : a <= 5.f   ? 6u
                            : 7u;
  return c | (v < 0.f && c ? 8u : 0u);
}

[[maybe_unused]]
__global__ void __launch_bounds__(256)
    nvfp4_head_prep_kernel(uint8_t* wq, uint8_t* wsf, float* rs, const __nv_bfloat16* src, int64_t k, int64_t row_begin,
                           int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= rows) return;
  const __nv_bfloat16* s = src + row * k;
  float amax = 0.f;
  for (int64_t i = lane * 8; i < k; i += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(s + i);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(b[e]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  amax = q36k::warp_max(amax);
  const float rsc = amax > 0.f ? amax / (6.f * 448.f) : 1.f;
  const int64_t r = row_begin + row;
  if (lane == 0) rs[r] = rsc;
  const int64_t rb = r / 16;
  const int r16 = static_cast<int>(r % 16), g = r16 % 8, hi = r16 / 8;
  const int64_t kc = k / kChunkK;
  for (int64_t blk = lane; blk < k / 16; blk += 32) {
    float f[16];
    float bmax = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      f[e] = __bfloat162float(s[blk * 16 + e]);
      bmax = fmaxf(bmax, fabsf(f[e]));
    }
    const __nv_fp8_e4m3 sc(bmax / 6.f / rsc);
    const float sd = static_cast<float>(sc);
    const float inv = sd > 0.f ? 1.f / (sd * rsc) : 0.f;
    const int64_t c = blk / 4;
    const int step = static_cast<int>(blk % 4);
    uint8_t* chunk = wq + (rb * kc + c) * kChunkBytes;
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {
      const int tt = pr % 4, khi = pr / 4;
      const uint32_t b = e2m1_rn(f[2 * pr] * inv) | (e2m1_rn(f[2 * pr + 1] * inv) << 4);
      chunk[(g * 4 + tt) * 16 + step * 4 + khi * 2 + hi] = static_cast<uint8_t>(b);
    }
    wsf[(rb * kc + c) * kChunkSfBytes + g * 8 + step * 2 + hi] = sc.__x;
  }
}

constexpr int64_t kMaxM = 32;
constexpr int64_t kNAlign = 16;
constexpr int64_t kKAlign = 512;
constexpr uint32_t kMaxSmem = 227 * 1024;
constexpr int kMinStages = 2;
constexpr int kPrepThreads = 256;

__host__ constexpr uint32_t smem_total(int nt, int s, int kc, int c, int stages) {
  return ring_offset(nt, s, kc) + static_cast<uint32_t>(kWarps) * static_cast<uint32_t>(stages) *
                                      static_cast<uint32_t>(stage_bytes(c) + 8);
}

using HeadKernel = void (*)(const Params);

template <int NT, int S, int C>
HeadKernel kernel_ptr() {
  return nvfp4_head_kernel<NT, S, C>;
}

template <int NT, int S>
HeadKernel pick_c(int c) {
  return c == 8 ? kernel_ptr<NT, S, 8>() : kernel_ptr<NT, S, 4>();
}

template <int NT>
HeadKernel pick_s(int s, int c) {
  return s == 1 ? pick_c<NT, 1>(c) : s == 2 ? pick_c<NT, 2>(c) : pick_c<NT, 4>(c);
}

HeadKernel pick(int nt, int s, int c) {
  switch (nt) {
    case 1: return pick_s<1>(s, c);
    case 2: return pick_s<2>(s, c);
    case 3: return pick_s<3>(s, c);
    default: return pick_s<4>(s, c);
  }
}

struct Plan {
  int nt, s, c, stages;
  uint32_t smem;
};

bool select_plan(int64_t m, int64_t n, int64_t k, int sms, Plan& out) {
  const int nt = static_cast<int>((m + 7) / 8);
  const int64_t nrb = n / kNAlign;
  const int kc = static_cast<int>(k / kChunkK);
  const int64_t warps = static_cast<int64_t>(sms) * kWarps;
  for (int chunks : {8, 4}) {
    int best_s = 0;
    double best_cost = 0.0;
    for (int s : {1, 2, 4}) {
      if (kc % (s * chunks) != 0 || smem_total(nt, s, kc, chunks, kMinStages) > kMaxSmem) continue;
      const double cost = static_cast<double>((nrb * s + warps - 1) / warps) / s;
      if (best_s == 0 || cost < best_cost) {
        best_s = s;
        best_cost = cost;
      }
    }
    if (best_s == 0) continue;
    const int stages = static_cast<int>(static_cast<int64_t>(kMaxSmem - ring_offset(nt, best_s, kc)) /
                                        (kWarps * static_cast<int64_t>(stage_bytes(chunks) + 8)));
    out = {nt, best_s, chunks, stages, smem_total(nt, best_s, kc, chunks, stages)};
    return true;
  }
  return false;
}

void set_max_smem_once(HeadKernel k) {

  static std::mutex mu;
  static std::vector<HeadKernel> done;
  std::lock_guard<std::mutex> lock(mu);
  for (auto d : done)
    if (d == k) return;
  Q36_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem));
  done.push_back(k);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> mtp_nvfp4_head_prep(const at::Tensor& w) {
  Q36_CHECK_INPUT(w);
  Q36_CHECK_DTYPE(w, at::kBFloat16);
  TORCH_CHECK(w.dim() == 2, "w must be [n, k]");
  const int64_t n = w.size(0), k = w.size(1);
  TORCH_CHECK(n >= kNAlign && n % kNAlign == 0, "n must be a positive multiple of ", kNAlign, ", got ", n);
  TORCH_CHECK(k >= kChunkK && k % kChunkK == 0, "k must be a positive multiple of ", kChunkK, ", got ", k);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "w must be 16-byte aligned");
  const at::cuda::OptionalCUDAGuard guard(w.device());
  auto opts = w.options();
  auto wq = at::empty({n * k / 2}, opts.dtype(at::kByte));
  auto wsf = at::empty({n * k / 16}, opts.dtype(at::kByte));
  auto rs = at::empty({n}, opts.dtype(at::kFloat));
  const int64_t blocks = (n + 7) / 8;
  TORCH_CHECK(blocks <= INT32_MAX, "too many rows");
  nvfp4_head_prep_kernel<<<static_cast<unsigned>(blocks), kPrepThreads, 0, q36_ops::stream_for(w)>>>(
      wq.data_ptr<uint8_t>(), wsf.data_ptr<uint8_t>(), rs.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), k, 0, n);
  Q36_CUDA_CHECK(cudaGetLastError());
  return {wq, wsf, rs};
}

at::Tensor nvfp4_head_launch(const at::Tensor& x, const c10::optional<at::Tensor>& rows, const at::Tensor& wq,
                             const at::Tensor& wsf, const at::Tensor& rs, bool pdl) {
  Q36_CHECK_CUDA_TENSOR(x);
  Q36_CHECK_DTYPE(x, at::kBFloat16);
  Q36_CHECK_INPUT(wq);
  Q36_CHECK_INPUT(wsf);
  Q36_CHECK_INPUT(rs);
  Q36_CHECK_DTYPE(rs, at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 2 == 0, "x must be [m, k] with contiguous rows");

  if (rows.has_value())
    TORCH_CHECK(rows->scalar_type() == at::kLong && rows->dim() == 1 && rows->is_cuda() && rows->stride(0) == 1,
                "rows must be a contiguous int64 [m] CUDA tensor");
  const int64_t m = rows.has_value() ? rows->size(0) : x.size(0), k = x.size(1), n = rs.numel();
  TORCH_CHECK(m >= 0 && m <= kMaxM, "m must be in 0..", kMaxM, ", got ", m);
  TORCH_CHECK(k > 0 && k % kKAlign == 0, "k must be a positive multiple of ", kKAlign, ", got ", k);
  TORCH_CHECK(n >= kNAlign && n % kNAlign == 0, "n must be a positive multiple of ", kNAlign);
  TORCH_CHECK(wq.numel() == n * k / 2 && wsf.numel() == n * k / 16, "packed weight sizes do not match [n, k]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(wq.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(wsf.data_ptr()) % 16 == 0,
              "alignment: x 4 B, wq / wsf 16 B");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty({m, n}, x.options());
  if (m == 0) return y;
  const int sms = q36_ops::sm_count(x);
  Plan plan;
  TORCH_CHECK(select_plan(m, n, k, sms, plan),
              "mtp_nvfp4_head: the f16 activations and two ring stages per warp exceed shared memory");
  Params p;
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.ldy = n;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ldx = x.stride(0);
  p.wq = wq.data_ptr<uint8_t>();
  p.wsf = wsf.data_ptr<uint8_t>();
  p.rs = rs.data_ptr<float>();
  p.m = static_cast<int32_t>(m);
  p.nrb = static_cast<int32_t>(n / kNAlign);
  p.kc = static_cast<int32_t>(k / kChunkK);
  p.stages = plan.stages;
  p.xrow = rows.has_value() ? rows->data_ptr<int64_t>() : nullptr;
  const HeadKernel kern = pick(plan.nt, plan.s, plan.c);
  set_max_smem_once(kern);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned>(sms));
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = plan.smem;
  cfg.stream = q36_ops::stream_for(x);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, p));
  return y;
}

at::Tensor mtp_nvfp4_head(const at::Tensor& x, const at::Tensor& wq, const at::Tensor& wsf, const at::Tensor& rs,
                          bool pdl) {
  return nvfp4_head_launch(x, c10::nullopt, wq, wsf, rs, pdl);
}

at::Tensor mtp_nvfp4_head_rows(const at::Tensor& x, const at::Tensor& rows, const at::Tensor& wq, const at::Tensor& wsf,
                               const at::Tensor& rs, bool pdl) {
  return nvfp4_head_launch(x, rows, wq, wsf, rs, pdl);
}

std::vector<int64_t> mtp_nvfp4_head_plan(const at::Tensor& like, int64_t m, int64_t n, int64_t k) {
  Plan plan;
  if (!select_plan(m, n, k, q36_ops::sm_count(like), plan)) return {};
  return {plan.nt, plan.s, plan.c, plan.stages, static_cast<int64_t>(plan.smem)};
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {

  m.def("mtp_nvfp4_head_prep(Tensor w) -> (Tensor, Tensor, Tensor)");
  m.def("mtp_nvfp4_head(Tensor x, Tensor wq, Tensor wsf, Tensor rs, bool pdl) -> Tensor");
  m.def("mtp_nvfp4_head_rows(Tensor x, Tensor rows, Tensor wq, Tensor wsf, Tensor rs, bool pdl) -> Tensor");
  m.def("mtp_nvfp4_head_plan(Tensor like, int m, int n, int k) -> int[]");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("mtp_nvfp4_head_prep", &mtp_nvfp4_head_prep);
  m.impl("mtp_nvfp4_head", &mtp_nvfp4_head);
  m.impl("mtp_nvfp4_head_rows", &mtp_nvfp4_head_rows);
  m.impl("mtp_nvfp4_head_plan", &mtp_nvfp4_head_plan);
}
