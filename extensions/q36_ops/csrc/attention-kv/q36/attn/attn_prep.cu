

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "../common/sincosf.cuh"
#include "q36k/attn.h"

namespace {

constexpr int kNumQHeads = Q36K_ATTN_NUM_Q_HEADS;
constexpr int kNumKvHeads = Q36K_ATTN_NUM_KV_HEADS;
constexpr int kHeadDim = Q36K_ATTN_HEAD_DIM;
constexpr int kRotHalf = Q36K_ATTN_ROTARY_DIM / 2;
constexpr int kPageSize = Q36K_ATTN_PAGE_SIZE;
constexpr int kQkvDim = Q36K_ATTN_QKV_DIM;
constexpr int kKOffset = kNumQHeads * 2 * kHeadDim;
constexpr int kVOffset = kKOffset + kNumKvHeads * kHeadDim;
constexpr float kEps = 1e-6f;
constexpr float kRopeTheta = 1e7f;

constexpr int kWarps = kNumQHeads + 2 * kNumKvHeads;
static_assert(kHeadDim == 32 * 8, "one warp holds a head as 8 elements per lane");
static_assert(kRotHalf == 32, "rotary pairs (i, i+32) live in lanes (l, l+4), l < 4");
__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&v)[8]) {
  uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint2 to_e4m3x8(const float (&v)[8]) {
  uint32_t w[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i], v[4 * i + 1]), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i + 2], v[4 * i + 3]), __NV_SATFINITE, __NV_E4M3);
    w[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  return make_uint2(w[0], w[1]);
}

__device__ __forceinline__ uint8_t to_e4m3_rto(float x) {
  const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
  const float back = __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3)));
  if (back == x || !(fabsf(x) < 448.f)) return c;
  uint8_t mag = c & 0x7F;
  if (fabsf(back) > fabsf(x)) --mag;
  return (c & 0x80) | mag | 1;
}

__device__ __forceinline__ uint2 to_e4m3x8_rto(const float (&v)[8]) {
  uint32_t w[2] = {0, 0};
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i / 4] |= static_cast<uint32_t>(to_e4m3_rto(v[i])) << (8 * (i % 4));
  return make_uint2(w[0], w[1]);
}

__device__ __forceinline__ uint32_t to_nvfp4x8(const float (&v)[8], uint8_t* sf) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.0f, __NV_SATFINITE, __NV_E4M3);
  const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
  const float inv = s > 0.f ? 1.0f / s : 0.f;
  uint32_t out;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      " cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      " cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      " mov.b32 %0, {b0, b1, b2, b3};}"
      : "=r"(out)
      : "f"(v[0] * inv), "f"(v[1] * inv), "f"(v[2] * inv), "f"(v[3] * inv), "f"(v[4] * inv), "f"(v[5] * inv),
        "f"(v[6] * inv), "f"(v[7] * inv));
  *sf = s8;
  return out;
}

__device__ __forceinline__ void store_kv4(uint8_t* blk, int tok, bool v, int lane, const float (&x)[8]) {
  uint8_t sf;
  const uint32_t q = to_nvfp4x8(x, &sf);
  constexpr int kRowsBytes = kPageSize * kHeadDim / 2;
  if (!v) {
    uint8_t* row = blk + tok * (kHeadDim / 2);
    *reinterpret_cast<uint32_t*>(row + ((((lane >> 2) ^ (tok & 7)) << 4) | ((lane & 3) << 2))) = q;
  } else {
    const int pr = tok >> 1;
    const uint32_t h = (pr & 1) | ((pr & 2) << 1);

    auto spread = [](uint32_t n) {
      return (n & 0xFu) | ((n & 0xF0u) << 4) | ((n & 0xF00u) << 8) | ((n & 0xF000u) << 12);
    };
    const int shift = (tok & 1) * 4;
    const uint32_t keep = (tok & 1) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
    uint32_t* w =
        reinterpret_cast<uint32_t*>(blk + kRowsBytes + pr * kHeadDim + ((((lane >> 1) ^ h) << 4) | ((lane & 1) << 3)));
    atomicAnd(w, keep);
    atomicOr(w, spread(q & 0xFFFFu) << shift);
    atomicAnd(w + 1, keep);
    atomicOr(w + 1, spread(q >> 16) << shift);
  }
  if ((lane & 1) == 0)
    blk[2 * kRowsBytes + (v ? kPageSize * kHeadDim / 16 : 0) + tok * (kHeadDim / 16) + (lane >> 1)] = sf;
}

__device__ __forceinline__ void store_v4pt(uint8_t* blk, int tok, int lane, const float (&x)[8]) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(x[i]));
  amax = q36k::warp_max(amax);
  const float s = __fdiv_rn(amax, 6.0f);
  const float inv = s > 0.f ? __frcp_rn(s) : 0.f;
  uint32_t q;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      " cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      " cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      " mov.b32 %0, {b0, b1, b2, b3};}"
      : "=r"(q)
      : "f"(x[0] * inv), "f"(x[1] * inv), "f"(x[2] * inv), "f"(x[3] * inv), "f"(x[4] * inv), "f"(x[5] * inv),
        "f"(x[6] * inv), "f"(x[7] * inv));
  const int j = tok >> 1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int n = 8 * lane + i;
    const int byte = n * 64 + ((((j >> 4) ^ (n >> 1)) & 3) << 4) + (j & 15);
    const int shift = (byte & 3) * 8 + (tok & 1) * 4;
    uint32_t* const w = reinterpret_cast<uint32_t*>(blk + (byte & ~3));
    atomicAnd(w, ~(0xFu << shift));
    atomicOr(w, ((q >> (4 * i)) & 0xFu) << shift);
  }
  if (lane == 0) *reinterpret_cast<float*>(blk + Q36K_ATTN_V4PT_SCALE_OFFSET + tok * 4) = s;
}

__device__ __forceinline__ int find_seq_warp(const int32_t* __restrict__ cu, int num_seqs, int t, int lane) {
  const int nchunk = (num_seqs + 31) >> 5;
  const int c = lane < nchunk ? __ldcg(cu + lane * 32) : INT32_MAX;
  const int chunk = 31 - __clz(__ballot_sync(0xffffffffu, c <= t));
  const int idx = chunk * 32 + lane;
  const int v = idx < num_seqs ? __ldcg(cu + idx) : INT32_MAX;
  return chunk * 32 + 31 - __clz(__ballot_sync(0xffffffffu, v <= t));
}

template <int TPB, bool KV4, int RTO, bool K8>
__device__ __forceinline__ void prep_body(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_w,
                                          const __nv_bfloat16* __restrict__ k_w, const int32_t* __restrict__ positions,
                                          const int32_t* __restrict__ cu_seqlens_q, int num_seqs,
                                          const int32_t* __restrict__ page_table, int64_t page_table_stride,
                                          uint8_t* __restrict__ kv_cache, int64_t page_bytes,
                                          uint8_t* __restrict__ q_out, int num_tokens, uint8_t* __restrict__ v4_cache,
                                          uint8_t* __restrict__ img, const int32_t* __restrict__ img_pt,
                                          int img_first_seq) {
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
  for (int k = 0; k < TPB; ++k) pos[k] = t0 + k < num_tokens ? __ldcg(positions + t0 + k) : 0;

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
  uint8_t* v4_dst[TPB];
  uint8_t* img_dst[TPB];
  const int n_valid = num_seqs > 0 ? __ldcg(cu_seqlens_q + num_seqs) : 0;
#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    kv_dst[k] = nullptr;
    v4_dst[k] = nullptr;
    img_dst[k] = nullptr;
    if (!is_q && t0 + k < n_valid) {
      const int b = find_seq_warp(cu_seqlens_q, num_seqs, t0 + k, lane);
      const int page = __ldcg(page_table + static_cast<int64_t>(b) * page_table_stride + pos[k] / kPageSize);
      if constexpr (K8) {
        kv_dst[k] = kv_cache + ((static_cast<int64_t>(page) * kNumKvHeads + head) * kPageSize + pos[k] % kPageSize) *
                                   kHeadDim;
        if (is_v)
          v4_dst[k] =
              v4_cache + static_cast<int64_t>(page) * Q36K_ATTN_V4PT_PAGE_BYTES + head * Q36K_ATTN_V4PT_HEAD_BYTES;
        if (img && b >= img_first_seq) {
          const int ip = __ldcg(img_pt + static_cast<int64_t>(b) * page_table_stride + pos[k] / kPageSize);
          img_dst[k] =
              img + ((static_cast<int64_t>(ip) * kNumKvHeads + head) * kPageSize + pos[k] % kPageSize) * (2 * kHeadDim);
        }
      } else {
        kv_dst[k] =
            KV4 ? kv_cache + static_cast<int64_t>(page) * page_bytes + head * Q36K_ATTN_KV4_HEAD_BYTES
                : kv_cache + ((static_cast<int64_t>(page) * kNumKvHeads + head) * kPageSize + pos[k] % kPageSize) *
                                 (2 * kHeadDim);
        if (!KV4 && is_v && v4_cache)
          v4_dst[k] =
              v4_cache + static_cast<int64_t>(page) * Q36K_ATTN_V4PT_PAGE_BYTES + head * Q36K_ATTN_V4PT_HEAD_BYTES;
      }
    }
  }
  q36k::pdl_wait();
  q36k::pdl_trigger();
#pragma unroll
  for (int k = 0; k < TPB; ++k) {
    if (t0 + k < num_tokens) load8(qkv + static_cast<int64_t>(t0 + k) * kQkvDim + col, x[k]);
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
      if constexpr (K8) {
        if (v4_dst[k]) store_v4pt(v4_dst[k], pos[k] % kPageSize, lane, x[k]);
        if (img_dst[k]) *reinterpret_cast<uint2*>(img_dst[k] + kHeadDim + lane * 8) = to_e4m3x8(x[k]);
      } else if (kv_dst[k]) {
        if constexpr (KV4)
          store_kv4(kv_dst[k], pos[k] % kPageSize, true, lane, x[k]);
        else
          *reinterpret_cast<uint2*>(kv_dst[k] + kHeadDim + lane * 8) =
              (RTO & Q36K_ATTN_KV_SIM_V) ? to_e4m3x8_rto(x[k]) : to_e4m3x8(x[k]);
        if (v4_dst[k]) store_v4pt(v4_dst[k], pos[k] % kPageSize, lane, x[k]);
      }
      continue;
    }

    float partner[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, x[k][i], 4);
    if (lane < 8) {
      const bool first_half = lane < 4;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int f = (lane & 3) * 8 + i;
        const float c = s_cos[k][f], s = s_sin[k][f];
        x[k][i] = first_half ? q36k::bf16_round(x[k][i] * c - partner[i] * s)
                             : q36k::bf16_round(x[k][i] * c + partner[i] * s);
      }
    }
    if (is_q) {
      *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(t0 + k) * kNumQHeads + head) * kHeadDim + lane * 8) =
          to_e4m3x8(x[k]);
    } else if (kv_dst[k]) {
      if constexpr (K8) {
        const uint2 e = to_e4m3x8(x[k]);
        *reinterpret_cast<uint2*>(kv_dst[k] + lane * 8) = e;
        if (img_dst[k]) *reinterpret_cast<uint2*>(img_dst[k] + lane * 8) = e;
      } else if constexpr (KV4) {
        store_kv4(kv_dst[k], pos[k] % kPageSize, false, lane, x[k]);
      } else {
        *reinterpret_cast<uint2*>(kv_dst[k] + lane * 8) =
            (RTO & Q36K_ATTN_KV_SIM_K) ? to_e4m3x8_rto(x[k]) : to_e4m3x8(x[k]);
      }
    }
  }
}

template <int TPB, bool KV4, int RTO>
__global__ void __launch_bounds__(kWarps * 32)
    attn_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_w,
                     const __nv_bfloat16* __restrict__ k_w, const int32_t* __restrict__ positions,
                     const int32_t* __restrict__ cu_seqlens_q, int num_seqs, const int32_t* __restrict__ page_table,
                     int64_t page_table_stride, uint8_t* __restrict__ kv_cache, int64_t page_bytes,
                     uint8_t* __restrict__ q_out, int num_tokens, uint8_t* __restrict__ v4_cache) {
  prep_body<TPB, KV4, RTO, false>(qkv, q_w, k_w, positions, cu_seqlens_q, num_seqs, page_table, page_table_stride,
                                  kv_cache, page_bytes, q_out, num_tokens, v4_cache, nullptr, nullptr, 0);
}

template <int TPB>
__global__ void __launch_bounds__(kWarps * 32)
    attn_prep_k8v4_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_w,
                          const __nv_bfloat16* __restrict__ k_w, const int32_t* __restrict__ positions,
                          const int32_t* __restrict__ cu_seqlens_q, int num_seqs,
                          const int32_t* __restrict__ page_table, int64_t page_table_stride,
                          uint8_t* __restrict__ k_cache, uint8_t* __restrict__ q_out, int num_tokens,
                          uint8_t* __restrict__ v4_cache, uint8_t* __restrict__ img,
                          const int32_t* __restrict__ img_pt, int img_first_seq) {
  prep_body<TPB, false, 0, true>(qkv, q_w, k_w, positions, cu_seqlens_q, num_seqs, page_table, page_table_stride,
                                 k_cache, 0, q_out, num_tokens, v4_cache, img, img_pt, img_first_seq);
}

constexpr int kImgThreads = 256;
constexpr int kImgKChunks = kPageSize * kHeadDim / 16 / kImgThreads;
constexpr int kImgVChunks = (Q36K_ATTN_V4PT_HEAD_BYTES / 16 + kImgThreads - 1) / kImgThreads;
static_assert(kPageSize * kHeadDim / 16 % kImgThreads == 0, "K chunks per thread");
[[maybe_unused]] __global__ void __launch_bounds__(kImgThreads)
    attn_image_k8v4_kernel(uint8_t* __restrict__ img, const int32_t* __restrict__ img_pt,
                           const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v4_cache,
                           const int32_t* __restrict__ page_table, int64_t page_table_stride,
                           const int32_t* __restrict__ kv_lens, const int32_t* __restrict__ cu_seqlens_q,
                           int first_seq, int64_t k_page_bytes, int64_t v4_page_bytes) {
  __shared__ __align__(16) uint8_t s_vt[Q36K_ATTN_V4PT_HEAD_BYTES];
  __shared__ __align__(16) uint8_t s_out[kPageSize / 2 * kHeadDim];
  const int j = blockIdx.x, b = first_seq + blockIdx.y, h = blockIdx.z, tid = threadIdx.x;

  const int p0 = __ldcg(kv_lens + b) - (__ldcg(cu_seqlens_q + b + 1) - __ldcg(cu_seqlens_q + b));
  const int rows = min(kPageSize, p0 - j * kPageSize);

  if (rows <= 0) {
    q36k::pdl_wait();
    return;
  }
  const int64_t src = __ldcg(page_table + static_cast<int64_t>(b) * page_table_stride + j);
  const int64_t dst = __ldcg(img_pt + static_cast<int64_t>(b) * page_table_stride + j);
  const uint4* const kb = reinterpret_cast<const uint4*>(k_cache + src * k_page_bytes + h * kPageSize * kHeadDim);
  const uint4* const vb = reinterpret_cast<const uint4*>(v4_cache + src * v4_page_bytes + h * Q36K_ATTN_V4PT_HEAD_BYTES);
  uint8_t* const ib = img + (dst * kNumKvHeads + h) * kPageSize * (2 * kHeadDim);
  uint4 kr[kImgKChunks], vr[kImgVChunks];
#pragma unroll
  for (int i = 0; i < kImgKChunks; ++i) {
    const int c = tid + i * kImgThreads;
    kr[i] = (c >> 4) < rows ? __ldg(kb + c) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int i = 0; i < kImgVChunks; ++i) {
    const int c = tid + i * kImgThreads;
    if (c < Q36K_ATTN_V4PT_HEAD_BYTES / 16) vr[i] = __ldg(vb + c);
  }
#pragma unroll
  for (int i = 0; i < kImgVChunks; ++i) {
    const int c = tid + i * kImgThreads;
    if (c < Q36K_ATTN_V4PT_HEAD_BYTES / 16) reinterpret_cast<uint4*>(s_vt)[c] = vr[i];
  }
  q36k::pdl_wait();
  q36k::pdl_trigger();
#pragma unroll
  for (int i = 0; i < kImgKChunks; ++i) {
    const int c = tid + i * kImgThreads;
    if ((c >> 4) < rows) *reinterpret_cast<uint4*>(ib + (c >> 4) * (2 * kHeadDim) + (c & 15) * 16) = kr[i];
  }
  __syncthreads();
  const float* const sc = reinterpret_cast<const float*>(s_vt + Q36K_ATTN_V4PT_SCALE_OFFSET);
  const int dg = tid >> 3;
  for (int pass = 0; pass < 2; ++pass) {
    const int tl = tid & 7, tg = 8 * pass + tl;

    uint32_t w[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int d = 8 * dg + r;
      w[r] = *reinterpret_cast<const uint32_t*>(s_vt + d * 64 + ((((tg >> 2) ^ (d >> 1)) & 3) << 4) + ((4 * tg) & 15));
    }

#pragma unroll
    for (int r = 0; r < 8; r += 2) {
      const uint32_t t = ((w[r] >> 4) ^ w[r + 1]) & 0x0F0F0F0Fu;
      w[r + 1] ^= t;
      w[r] ^= t << 4;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r & 2) continue;
      const uint32_t t = ((w[r] >> 8) ^ w[r + 2]) & 0x00FF00FFu;
      w[r + 2] ^= t;
      w[r] ^= t << 8;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint32_t t = ((w[r] >> 16) ^ w[r + 4]) & 0x0000FFFFu;
      w[r + 4] ^= t;
      w[r] ^= t << 16;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int t = 8 * tl + k;
      const float s = sc[8 * tg + k];
      uint32_t hf[4];
      asm("{ .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
          " cvt.rn.f16x2.e2m1x2 %0, b0;\n cvt.rn.f16x2.e2m1x2 %1, b1;\n"
          " cvt.rn.f16x2.e2m1x2 %2, b2;\n cvt.rn.f16x2.e2m1x2 %3, b3;}"
          : "=r"(hf[0]), "=r"(hf[1]), "=r"(hf[2]), "=r"(hf[3])
          : "r"(w[k]));
      float x[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hf[i]));
        x[2 * i] = f.x * s;
        x[2 * i + 1] = f.y * s;
      }
      *reinterpret_cast<uint2*>(s_out + t * kHeadDim + ((dg ^ (2 * tl)) << 3)) = to_e4m3x8(x);
    }
    __syncthreads();

    for (int c = tid; c < kPageSize / 2 * kHeadDim / 16; c += kImgThreads) {
      const int t = c >> 4, ch = c & 15, row = 64 * pass + t;
      if (row < rows)
        *reinterpret_cast<uint4*>(ib + row * (2 * kHeadDim) + kHeadDim + ch * 16) =
            *reinterpret_cast<const uint4*>(s_out + t * kHeadDim + ((ch ^ (t >> 3)) << 4));
    }
    __syncthreads();
  }
}

[[maybe_unused]]
__global__ void attn_gate_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ qkv,
                                 int64_t n_vec) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec) return;

  const int64_t t = i / (Q36K_ATTN_OUT_DIM / 8);
  const int c = static_cast<int>(i % (Q36K_ATTN_OUT_DIM / 8)) * 8;
  const int h = c / kHeadDim, d = c % kHeadDim;
  float o[8], g[8];
  load8(out + t * Q36K_ATTN_OUT_DIM + c, o);
  load8(qkv + t * kQkvDim + h * 2 * kHeadDim + kHeadDim + d, g);
  uint4 res;
  __nv_bfloat162* r = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = o[2 * j] / (1.0f + __expf(-g[2 * j]));
    const float b = o[2 * j + 1] / (1.0f + __expf(-g[2 * j + 1]));
    r[j] = __floats2bfloat162_rn(a, b);
  }
  *reinterpret_cast<uint4*>(out + t * Q36K_ATTN_OUT_DIM + c) = res;
}

constexpr int kSimBlock = 32;
constexpr int kStageRows = 2 * kSimBlock;
constexpr int64_t kStageSlotBytes = static_cast<int64_t>(kNumKvHeads) * kStageRows * 2 * kHeadDim;

__device__ __forceinline__ float e2m1_rne(float y) {
  const float a = fminf(fabsf(y), 6.f);
  const float step = a < 2.f ? 0.5f : (a < 4.f ? 1.f : 2.f);
  return copysignf(rintf(a / step) * step, y);
}

__device__ __forceinline__ float mx_scale(float amax) {
  int e;
  frexpf(amax, &e);
  return ldexpf(1.f, e - 3);
}

__device__ __forceinline__ void fp8x16_to_float(uint4 r, float* x) {
  const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&r);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3)));
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 float_to_fp8x16(const float* x) {
  uint4 r;
  uint32_t* w = reinterpret_cast<uint32_t*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(x[4 * i], x[4 * i + 1]), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(x[4 * i + 2], x[4 * i + 3]), __NV_SATFINITE, __NV_E4M3);
    w[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  return r;
}

[[maybe_unused]]
__global__ void kv_sim_restore_kernel(uint8_t* __restrict__ kv, const uint8_t* __restrict__ staging,
                                      const int32_t* __restrict__ slots, const int32_t* __restrict__ positions,
                                      const int32_t* __restrict__ cu, const int32_t* __restrict__ page_table,
                                      int64_t page_table_stride, int parts) {
  const int b = blockIdx.x;
  const int t0 = __ldg(cu + b);
  if (t0 >= __ldg(cu + b + 1)) return;
  const int pos0 = __ldg(positions + t0);
  const int r0 = pos0 & (kSimBlock - 1);
  if (r0 == 0) return;
  const int bs = pos0 - r0;
  const int64_t page = __ldg(page_table + static_cast<int64_t>(b) * page_table_stride + bs / kPageSize);
  const uint8_t* st = staging + static_cast<int64_t>(__ldg(slots + b)) * kStageSlotBytes;

  for (int i = threadIdx.x; i < kNumKvHeads * r0 * 32; i += blockDim.x) {
    const int c = i & 31, hr = i >> 5, row = hr % r0, h = hr / r0;
    if (!(parts & (c < 16 ? Q36K_ATTN_KV_SIM_K : Q36K_ATTN_KV_SIM_V))) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(
        st + ((h * kStageRows + ((bs / kSimBlock) & 1) * kSimBlock + row) * 2 * kHeadDim) + c * 16);
    *reinterpret_cast<uint4*>(kv + ((page * kNumKvHeads + h) * kPageSize + (bs % kPageSize) + row) * (2 * kHeadDim) +
                              c * 16) = v;
  }
}

template <int FMT>
__global__ void __launch_bounds__(256)
    kv_sim_round_kernel(uint8_t* __restrict__ kv, uint8_t* __restrict__ staging, const int32_t* __restrict__ slots,
                        const int32_t* __restrict__ positions, const int32_t* __restrict__ cu, int num_seqs,
                        const int32_t* __restrict__ page_table, int64_t page_table_stride, int parts) {
  const int t = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (t >= __ldg(cu + num_seqs)) return;
  const int b = find_seq_warp(cu, num_seqs, t, lane);
  const int t0 = __ldg(cu + b), t1 = __ldg(cu + b + 1);
  const int pos = __ldg(positions + t);
  const int r0 = pos & (kSimBlock - 1);
  if (t != t0 && r0 != 0) return;
  const int n_new = min(kSimBlock - r0, t1 - t);
  const int bs = pos - r0;
  const int64_t page = __ldg(page_table + static_cast<int64_t>(b) * page_table_stride + bs / kPageSize);
  const bool two_d = FMT == Q36K_ATTN_KV_SIM_MXFP4_2D;
  const bool stage = two_d && (t1 - t0 <= kSimBlock || bs / kSimBlock == __ldg(positions + t1 - 1) / kSimBlock);
  uint8_t* st = stage ? staging + static_cast<int64_t>(__ldg(slots + b)) * kStageSlotBytes : nullptr;
  const bool fresh = lane >= r0 && lane < r0 + n_new;
  const bool mine = two_d ? lane < r0 + n_new : fresh;
  for (int hp = 0; hp < 2 * kNumKvHeads; ++hp) {
    const int h = hp >> 1, part = hp & 1;
    if (!(parts & (part ? Q36K_ATTN_KV_SIM_V : Q36K_ATTN_KV_SIM_K))) continue;
    const int col = part * kHeadDim + warp * 32;
    uint8_t* p = kv + ((page * kNumKvHeads + h) * kPageSize + (bs % kPageSize) + lane) * (2 * kHeadDim) + col;
    uint4 raw[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (mine) {
      raw[0] = reinterpret_cast<const uint4*>(p)[0];
      raw[1] = reinterpret_cast<const uint4*>(p)[1];
    }
    if (stage && fresh) {
      uint4* s = reinterpret_cast<uint4*>(
          st + (h * kStageRows + ((bs / kSimBlock) & 1) * kSimBlock + lane) * (2 * kHeadDim) + col);
      s[0] = raw[0];
      s[1] = raw[1];
    }
    float x[32];
    fp8x16_to_float(raw[0], x);
    fp8x16_to_float(raw[1], x + 16);
    if (FMT == Q36K_ATTN_KV_SIM_NVFP4) {
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(x[16 * g + i]));
        const float s = __half2float(
            __half(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(amax / 6.0f, __NV_SATFINITE, __NV_E4M3), __NV_E4M3)));
#pragma unroll
        for (int i = 0; i < 16; ++i) x[16 * g + i] = s > 0.f ? e2m1_rne(x[16 * g + i] / s) * s : 0.f;
      }
    } else {
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
      if (two_d) amax = q36k::warp_max(amax);
      const float s = amax > 0.f ? mx_scale(amax) : 1.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) x[i] = amax > 0.f ? e2m1_rne(x[i] / s) * s : 0.f;
    }
    if (mine) {
      reinterpret_cast<uint4*>(p)[0] = float_to_fp8x16(x);
      reinterpret_cast<uint4*>(p)[1] = float_to_fp8x16(x + 16);
    }
  }
}

#define Q36K_ATTN_PREP(TPB, KV4, RTO)                                                                              \
  template __global__ void attn_prep_kernel<TPB, KV4, RTO>(                                                         \
      const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,      \
      const int32_t* __restrict__, const int32_t* __restrict__, int, const int32_t* __restrict__, int64_t,          \
      uint8_t* __restrict__, int64_t, uint8_t* __restrict__, int, uint8_t* __restrict__);
Q36K_ATTN_PREP(1, false, 0)
Q36K_ATTN_PREP(4, false, 0)
Q36K_ATTN_PREP(1, true, 0)
Q36K_ATTN_PREP(4, true, 0)
Q36K_ATTN_PREP(1, false, Q36K_ATTN_KV_SIM_K)
Q36K_ATTN_PREP(4, false, Q36K_ATTN_KV_SIM_K)
Q36K_ATTN_PREP(1, false, Q36K_ATTN_KV_SIM_V)
Q36K_ATTN_PREP(4, false, Q36K_ATTN_KV_SIM_V)
Q36K_ATTN_PREP(1, false, Q36K_ATTN_KV_SIM_K | Q36K_ATTN_KV_SIM_V)
Q36K_ATTN_PREP(4, false, Q36K_ATTN_KV_SIM_K | Q36K_ATTN_KV_SIM_V)
#undef Q36K_ATTN_PREP

#define Q36K_ATTN_PREP_K8V4(TPB)                                                                                   \
  template __global__ void attn_prep_k8v4_kernel<TPB>(                                                              \
      const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,      \
      const int32_t* __restrict__, const int32_t* __restrict__, int, const int32_t* __restrict__, int64_t,          \
      uint8_t* __restrict__, uint8_t* __restrict__, int, uint8_t* __restrict__, uint8_t* __restrict__,              \
      const int32_t* __restrict__, int);
Q36K_ATTN_PREP_K8V4(1)
Q36K_ATTN_PREP_K8V4(4)
#undef Q36K_ATTN_PREP_K8V4

#define Q36K_KV_SIM_ROUND(FMT)                                                                                     \
  template __global__ void kv_sim_round_kernel<FMT>(uint8_t* __restrict__, uint8_t* __restrict__,                  \
                                                    const int32_t* __restrict__, const int32_t* __restrict__,      \
                                                    const int32_t* __restrict__, int, const int32_t* __restrict__, \
                                                    int64_t, int);
Q36K_KV_SIM_ROUND(Q36K_ATTN_KV_SIM_MXFP4_2D)
Q36K_KV_SIM_ROUND(Q36K_ATTN_KV_SIM_MXFP4_1D)
Q36K_KV_SIM_ROUND(Q36K_ATTN_KV_SIM_NVFP4)
#undef Q36K_KV_SIM_ROUND

}
