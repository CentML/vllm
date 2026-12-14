// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "q36_mtp/sample_ops.h"

#define Q36K_SAMPLE_MAX_ROWS_PER_REQ 16
#define Q36K_SAMPLE_FAST_TOP_K 256
#define Q36K_SAMPLE_EXACT_TOP_K 4096
#define Q36K_SAMPLE_DRAFT_TOP_K 32

struct q36k_sample_state {
  const float* temperature;
  const int32_t* top_k;
  const float* top_p;
  const float* presence_penalty;
  const float* repetition_penalty;
  const uint64_t* seed;
  const uint32_t* prompt_bits;
  const uint32_t* output_bits;
  int64_t bits_stride;
  int64_t output_stride;
  int64_t num_slots;
  int64_t vocab;
};

struct q36k_sample_draft_q {
  int32_t* n;
  int32_t* id;
  float* val;
  float* lse;
  int64_t max_drafts;
  int64_t num_slots;
};

namespace q36k {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_wait_trigger() {
  pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ unsigned long long timing[4][16];
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
}

namespace {

constexpr int kMaxRows = Q36K_SAMPLE_MAX_ROWS_PER_REQ;
constexpr int kFastK = Q36K_SAMPLE_FAST_TOP_K;
constexpr int kExactK = Q36K_SAMPLE_EXACT_TOP_K;
constexpr int kChunk = 8192;
constexpr int kSlice = 1024;
constexpr int kPrepThreads = 256;
constexpr int kSub = 32;
constexpr int kGrp = 512;
constexpr int kSubPerGrp = kGrp / kSub;
constexpr int kSelThreads = 256;
constexpr int kMaxVocab = 1 << 18;
constexpr int kMaxGrp = kMaxVocab / kGrp;
constexpr int kMaxSlices = kMaxVocab / kSlice;
constexpr int kIdBits = 18;
constexpr uint32_t kIdMask = (1u << kIdBits) - 1;
constexpr int kCandCap = 4096;
constexpr int kRankMax = 256;
constexpr int kBins = 1024;
constexpr float kHistScale = 25.6f;
constexpr int kRadixBits = 10;
constexpr int kLevels = 5;
constexpr int kRadixCap = 2048;
constexpr float kMassScale = 1099511627776.0f;
constexpr float kM31 = 2147483648.0f;
constexpr float kGumbelSkip = 25.82f;
constexpr int kProp = 8;
constexpr int kMaxRounds = 64;
constexpr uint32_t kOrdNegInf = 0x007FFFFFu;
constexpr int kDraftK = Q36K_SAMPLE_DRAFT_TOP_K;

constexpr size_t kDynCand = 0;
constexpr size_t kDynHist = kDynCand + size_t(kCandCap) * 8;
constexpr size_t kDynGrp = kDynHist + size_t(kBins) * 12;
constexpr size_t kSelDynSmem = kDynGrp + size_t(kMaxGrp) * 8;

static_assert(kExactK <= kCandCap, "exact top-k fits the candidate buffer");
static_assert(kDraftK == 32, "draft sampling: one survivor per lane of one warp");
static_assert(kSelDynSmem >= size_t(kBins) * 12 + size_t(kRadixCap) * 16, "radix smem");

static_assert(size_t(kCandCap) * 8 >= size_t(kMaxVocab / kSub) * 4, "submax ords fit");
static_assert(kSelDynSmem - kDynHist >= size_t(kExactK) * 4, "sub-block list fits");

enum Mode : int { kGreedy = 0, kFast = 1, kAll = 2, kGeneral = 3, kTopP = 4 };

struct Params {
  float temp, top_p, pres, rep, inv_rep;
  int top_k, mode;
  uint64_t seed;
  bool use_pen, use_rep;
  bool round_pen;
};

struct Args {
  const __nv_bfloat16* logits;
  int64_t ld;
  int vocab, num_reqs, num_rows, max_rows, nch, nsl, nsub, ngrp;
  const int32_t* cu_rows;
  const int64_t* row_slot;
  const int32_t* row_pos;
  const int64_t* slots;
  const int64_t* kv_lens;
  const void* drafts;
  bool drafts32;
  int64_t ld_drafts;
  int64_t ld_dstep;
  bool draft;
  const int64_t* draft_step;
  const int32_t* seq_lens;
  const int32_t* prefill_len;
  int32_t* num_rej;

  const int32_t* tok_ids;
  const int64_t* tok_pos;
  const int64_t* logit_idx;
  q36k_sample_draft_q dq;
  int64_t* draft_out;
  int64_t ld_dout;

  const void* rider_src;
  int64_t rider_src_ld;
  void* rider_dst;
  int64_t rider_dst_ld;
  int rider_h;
  int64_t* rider_req;
  int64_t rider_req_ld;
  q36k_sample_state st;
  float* wmax;
  int32_t* warg;
  float* wsum;
  float* submax;
  float* gmax;
  float* surv_val;
  int32_t* surv_id;
  float* rsum;
  uint64_t* prop;
  int64_t* out_tokens;
  int64_t ld_out;
  int32_t* num_out;
  bool timing;

  Q36SampleAdvance adv;
};

struct Req {
  int start, n, slot, seq, pos0;
  int drafts[kMaxRows - 1];
  Params p;
};

__device__ __forceinline__ void mark(const Args& a, int i) {
  if (a.timing && (blockIdx.x | blockIdx.y) == 0 && threadIdx.x == 0) q36k::timing[a.draft ? 0 : 1][i] = q36k::gtime();
}

__device__ __forceinline__ void span_start(const Args& a, int i) {
  if (a.timing && threadIdx.x == 0) atomicMin(&q36k::timing[a.draft ? 2 : 3][i], q36k::gtime());
}
struct SpanEnd {
  const Args& a;
  int i;
  __device__ ~SpanEnd() {
    if (a.timing && threadIdx.x == 0) atomicMax(&q36k::timing[a.draft ? 2 : 3][i], q36k::gtime());
  }
};

__device__ __forceinline__ Params load_params(const q36k_sample_state& st, int slot, int vocab, bool draft) {
  Params p;
  p.temp = fmaxf(__ldcg(st.temperature + slot), 0.0f);
  p.top_k = __ldcg(st.top_k + slot);
  p.top_p = __ldcg(st.top_p + slot);
  p.pres = __ldcg(st.presence_penalty + slot);
  p.rep = __ldcg(st.repetition_penalty + slot);
  p.seed = __ldcg(st.seed + slot);
  p.use_rep = p.rep != 1.0f;
  p.inv_rep = 1.0f / p.rep;
  p.use_pen = p.use_rep || p.pres != 0.0f;
  p.round_pen = draft && p.use_pen;
  bool k_on = p.top_k > 0 && p.top_k < vocab;
  if (!k_on && p.top_p <= 0.0f) {
    p.top_k = 1;
    k_on = true;
  }
  if (!(p.temp > 0.0f))
    p.mode = kGreedy;
  else if (k_on && p.top_k <= kExactK)
    p.mode = kFast;
  else if (k_on)
    p.mode = kGeneral;
  else
    p.mode = p.top_p < 1.0f ? kTopP : kAll;

  if (draft) {
    if (p.mode == kFast || p.mode == kGeneral) {
      p.mode = kFast;
      p.top_k = min(p.top_k, kDraftK);
    } else {
      p.mode = kGreedy;
    }
  }
  return p;
}

__device__ __forceinline__ int draft_pass_of(const Args& a) {
  return min(max(int(__ldcg(a.draft_step)), 0), kMaxRows - 2);
}

__device__ __forceinline__ int64_t fused_pos(const Args& a, int64_t i) {
  return __ldcg(a.tok_pos + __ldcg(a.logit_idx + i));
}
__device__ __forceinline__ int fused_draft(const Args& a, int64_t i) {
  const int64_t t = __ldcg(a.logit_idx + i);
  const int lp = __ldcg(a.row_pos + i);
  if (lp > 0 && __ldcg(a.tok_pos + t) - lp < int64_t(__ldcg(a.prefill_len + __ldcg(a.row_slot + i)))) return -1;
  return __ldcg(a.tok_ids + t);
}

__device__ __forceinline__ int draft_at(const Args& a, int64_t i) {
  if (!a.draft && a.tok_ids) return fused_draft(a, i);
  return a.drafts32 ? __ldcg(static_cast<const int32_t*>(a.drafts) + i)
                    : int(__ldcg(static_cast<const int64_t*>(a.drafts) + i));
}

__device__ __forceinline__ bool load_req(const Args& a, int r, Req& q, int dp) {
  if (dp >= 0) {
    q.n = dp + 1;
    q.start = r - dp;
    q.seq = r;
    q.slot = __ldcg(a.slots + r);
    if (q.slot < 0) return false;
    q.pos0 = __ldcg(a.kv_lens + r);
    for (int j = 0; j < q.n - 1; ++j)
      q.drafts[j] = draft_at(a, int64_t(r) * a.ld_dstep + int64_t(j) * a.ld_drafts);
  } else {
    q.start = __ldcg(a.cu_rows + r);
    q.n = min(__ldcg(a.cu_rows + r + 1) - q.start, a.max_rows);
    q.seq = r;
    q.slot = __ldcg(a.slots + r);
    if (q.slot < 0 || q.n <= 0) return false;
    q.pos0 = a.tok_ids ? fused_pos(a, q.start) : __ldcg(a.kv_lens + q.start);
    for (int j = 0; j < q.n - 1; ++j)
      q.drafts[j] = draft_at(a, q.start + j + 1);
  }
  q.p = load_params(a.st, q.slot, a.vocab, dp >= 0);
  return true;
}

__device__ __forceinline__ float resid(float v, float lse, float lq) {
  const float ratio = expf(lq - (v - lse));
  return ratio < 1.0f ? v + log1pf(-ratio) : -INFINITY;
}

__device__ __forceinline__ float penalize(float x, bool in_out, bool in_prompt, const Params& p) {
  if (p.use_pen) {
    if (p.use_rep) {
      const bool hit = in_out || in_prompt;
      x *= x > 0.0f ? (hit ? p.inv_rep : 1.0f) : (hit ? p.rep : 1.0f);
    }
    x -= p.pres * (in_out ? 1.0f : 0.0f);
    if (p.round_pen) x = __bfloat162float(__float2bfloat16_rn(x));
  }
  return x;
}

__device__ __forceinline__ float temper(float x, const Params& p) {
  return (p.temp != 0.0f && p.temp != 1.0f) ? __fdiv_rn(x, p.temp) : x;
}

__device__ __forceinline__ float process(float x, bool in_out, bool in_prompt, const Params& p) {
  if (!(x == x)) x = -INFINITY;
  return temper(penalize(x, in_out, in_prompt, p), p);
}

__device__ __forceinline__ bool bit_of(const uint32_t* bits, int id) { return (bits[id >> 5] >> (id & 31)) & 1u; }
__device__ __forceinline__ uint32_t output_mask8(const Args& a, int slot, int t0) {
  return (a.st.output_bits[int64_t(slot) * a.st.output_stride + (t0 >> 5)] >> (t0 & 31)) & 0xFFu;
}

__device__ __forceinline__ float pen_one(const Args& a, const Req& q, int j, int id) {
  float x = __bfloat162float(a.logits[int64_t(q.start + j) * a.ld + id]);
  if (!(x == x)) x = -INFINITY;
  bool in_out = false, in_prompt = false;
  if (q.p.use_pen) {
    in_out = bit_of(a.st.output_bits + int64_t(q.slot) * a.st.output_stride, id);
    for (int i = 0; i < j; ++i) in_out |= q.drafts[i] == id;
    if (q.p.use_rep) in_prompt = bit_of(a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride, id);
  }
  return penalize(x, in_out, in_prompt, q.p);
}

__device__ __forceinline__ float process_one(const Args& a, const Req& q, int j, int id) {
  return temper(pen_one(a, q, j, id), q.p);
}

__device__ __forceinline__ void bits8(const Args& a, const Req& q, int j, int t0, uint32_t& out_m, uint32_t& pr_m) {
  out_m = pr_m = 0;
  if (!q.p.use_pen) return;
  out_m = output_mask8(a, q.slot, t0);
  if (q.p.use_rep) pr_m = (a.st.prompt_bits[int64_t(q.slot) * a.st.bits_stride + (t0 >> 5)] >> (t0 & 31)) & 0xFFu;
  for (int i = 0; i < j; ++i) {
    const uint32_t off = uint32_t(q.drafts[i] - t0);
    if (off < 8) out_m |= 1u << off;
  }
}

__device__ __forceinline__ uint32_t ord32(float v) {
  const uint32_t b = __float_as_uint(v + 0.0f);
  return b ^ (uint32_t(int32_t(b) >> 31) | 0x80000000u);
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float unord32(uint32_t o) {
  return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}

__device__ __forceinline__ uint64_t key50(float v, int id) {
  return (uint64_t(ord32(v)) << kIdBits) | uint32_t(kIdMask - uint32_t(id));
}
__device__ __forceinline__ float key_val(uint64_t k) { return unord32(uint32_t(k >> kIdBits)); }
__device__ __forceinline__ int key_id(uint64_t k) { return int(kIdMask - uint32_t(k & kIdMask)); }
__device__ __forceinline__ unsigned long long mass_fp(float v, float rowmax) {
  return __float2ull_rn(__expf(v - rowmax) * kMassScale);
}
__device__ __forceinline__ int hist_bin(float v, float rowmax) {
  const float d = (rowmax - v) * kHistScale;
  return d < float(kBins - 1) ? int(d) : kBins - 1;
}

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

__device__ __forceinline__ uint4 philox4(uint64_t seed, int64_t offset, uint32_t c2, uint32_t c3) {
  uint32_t c0 = uint32_t(uint64_t(offset)), c1 = uint32_t(uint64_t(offset) >> 32);
  uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const uint32_t a0 = c0, a2 = c2;
    c0 = __umulhi(0xCD9E8D57u, a2) ^ c1 ^ k0;
    c2 = __umulhi(0xD2511F53u, a0) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * a2;
    c3 = 0xD2511F53u * a0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float philox_uniform(uint64_t seed, int64_t offset) {
  int32_t x = int32_t(philox4(seed, offset, 0, 0).x);
  if (x < 0) x = ~x;
  return fmaxf(float(x) * 4.6566127342e-10f, 4.6566127342e-10f);
}

__device__ __forceinline__ float prop_uniform(uint64_t seed, int64_t offset, uint32_t c2, int w) {
  const uint4 r = philox4(seed, offset, c2, uint32_t(w >> 2));
  const uint32_t x = (w & 3) == 0 ? r.x : (w & 3) == 1 ? r.y : (w & 3) == 2 ? r.z : r.w;
  return (float(x >> 8) + 0.5f) * 5.9604644775390625e-08f;
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
__device__ __forceinline__ uint32_t mm_mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = rotl32(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}
__device__ __forceinline__ uint32_t mm_fmix(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t mm_prefix(uint64_t seed, int64_t pos) {
  uint32_t h = 0;
  h = mm_mix(h, uint32_t(seed));
  h = mm_mix(h, uint32_t(seed >> 32));
  return mm_mix(h, uint32_t(uint64_t(pos)));
}

__device__ __forceinline__ float gumbel(uint32_t prefix, int token) {
  const uint32_t r = mm_fmix(mm_mix(prefix, uint32_t(token)) ^ 16u);
  const float u = float(r >> 16) * 1.52587890625e-05f + (float(r & 0xFFFFu) + 0.5f) * 2.3283064365386963e-10f;
  float l;
  if (u < 0.25f) {
    float p = float(1.0 / 8.0);
    p = fmaf(u, p, float(1.0 / 7.0));
    p = fmaf(u, p, float(1.0 / 6.0));
    p = fmaf(u, p, float(1.0 / 5.0));
    p = fmaf(u, p, float(1.0 / 4.0));
    p = fmaf(u, p, float(1.0 / 3.0));
    p = fmaf(u, p, float(1.0 / 2.0));
    p = fmaf(u, p, 1.0f);
    l = -u * p;
  } else {
    l = logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
  }
  return -logf(-l);
}

__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
}

__device__ __forceinline__ void block_argmax(float& v, int& i, float* redv, int* redi) {
  warp_argmax(v, i);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (lane == 0) {
    redv[warp] = v;
    redi[warp] = i;
  }
  __syncthreads();
  v = lane < nw ? redv[lane] : -INFINITY;
  i = lane < nw ? redi[lane] : INT_MAX;
  warp_argmax(v, i);
}

__device__ __forceinline__ void unpack8(const uint4& raw, float (&f)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __bfloat1622float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&f)[8]) {
  unpack8(*reinterpret_cast<const uint4*>(p), f);
}

__device__ __forceinline__ float bf16_max32(const uint4 (&r)[4]) {
  uint32_t m2 = r[0].x;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t w[4] = {r[k].x, r[k].y, r[k].z, r[k].w};
#pragma unroll
    for (int i = (k == 0 ? 1 : 0); i < 4; ++i) asm("max.bf16x2 %0, %0, %1;" : "+r"(m2) : "r"(w[i]));
  }
  return fmaxf(fmaxf(__uint_as_float(m2 << 16), __uint_as_float(m2 & 0xffff0000u)), -INFINITY);
}

__device__ __forceinline__ float bf16_max32_without(const uint4 (&r)[4], uint32_t drop) {
  uint32_t m2 = 0xFF80FF80u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t w[4] = {r[k].x, r[k].y, r[k].z, r[k].w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t b = drop >> (8 * k + 2 * i);
      const uint32_t v = w[i] | ((b & 1u) * 0xFF80u) | ((b & 2u) * 0x7FC00000u);
      asm("max.bf16x2 %0, %0, %1;" : "+r"(m2) : "r"(v));
    }
  }
  return fmaxf(fmaxf(__uint_as_float(m2 << 16), __uint_as_float(m2 & 0xffff0000u)), -INFINITY);
}

__device__ __forceinline__ float bf16_of32(const uint4 (&r)[4], int e) {
  const int wi = e >> 1;
  uint32_t w = r[0].x;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t ws[4] = {r[k].x, r[k].y, r[k].z, r[k].w};
#pragma unroll
    for (int i = 0; i < 4; ++i) w = 4 * k + i == wi ? ws[i] : w;
  }
  return __uint_as_float((e & 1) ? (w & 0xffff0000u) : (w << 16));
}

struct Sub32 {
  uint4 raw[4];
  uint32_t om, pm;
  int ng;
};

__device__ __forceinline__ void load_sub(const Args& a, const Req& q, int j, int t0, Sub32& s) {
  const __nv_bfloat16* L = a.logits + int64_t(q.start + j) * a.ld + t0;
  s.ng = min(4, max(0, (a.vocab - t0) / 8));
#pragma unroll
  for (int k = 0; k < 4; ++k)
    if (k < s.ng) s.raw[k] = *reinterpret_cast<const uint4*>(L + 8 * k);
  s.om = s.pm = 0;
  if (q.p.use_pen && s.ng > 0) {
    s.om = a.st.output_bits[int64_t(q.slot) * a.st.output_stride + (t0 >> 5)];
    if (q.p.use_rep) s.pm = a.st.prompt_bits[int64_t(q.slot) * a.st.bits_stride + (t0 >> 5)];
    for (int i = 0; i < j; ++i) {
      const uint32_t off = uint32_t(q.drafts[i] - t0);
      if (off < 32) s.om |= 1u << off;
    }
  }
}

__device__ __forceinline__ void sub8(const Sub32& s, int k, const Params& p, float (&f)[8]) {
  if (k < s.ng) {
    unpack8(s.raw[k], f);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = penalize(f[e], (s.om >> (8 * k + e)) & 1u, (s.pm >> (8 * k + e)) & 1u, p);
      f[e] = fmaxf(v, -INFINITY);
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] = -INFINITY;
  }
}

constexpr int kChunkSlices = kChunk / kSlice;

template <int kSpl, bool kRide = false>
__global__ void __launch_bounds__(kPrepThreads) prep_kernel(const __grid_constant__ Args a) {
  span_start(a, 0);
  const SpanEnd span_end{a, 1};
  const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool live = row < a.num_rows;
  const int slice0 = blockIdx.y * kSpl * kChunkSlices + warp;
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld + int64_t(slice0) * kSlice + lane * kSub;
  int slot = -1, jr = 0;
  Params p{};
  uint32_t om_r[kSpl], pm_r[kSpl];
  if constexpr (kRide) {
    if (live) {
      slot = __ldcg(a.slots + row);
      jr = draft_pass_of(a);
    }
#pragma unroll
    for (int c = 0; c < kSpl; ++c) om_r[c] = pm_r[c] = 0u;
    if (slot >= 0) {
      p = load_params(a.st, slot, a.vocab, true);
      if (p.use_pen) {
        const int64_t ostride = int64_t(slot) * a.st.output_stride;
#pragma unroll
        for (int c = 0; c < kSpl; ++c) {
          const int t0 = (slice0 + c * kChunkSlices) * kSlice + lane * kSub;
          if (t0 < a.vocab) {
            om_r[c] = __ldcg(a.st.output_bits + ostride + (t0 >> 5));
            if (p.use_rep) pm_r[c] = __ldcg(a.st.prompt_bits + int64_t(slot) * a.st.bits_stride + (t0 >> 5));
          }
        }
        for (int i = 0; i < jr; ++i) {
          const int d = draft_at(a, int64_t(row) * a.ld_dstep + int64_t(i) * a.ld_drafts);
#pragma unroll
          for (int c = 0; c < kSpl; ++c) {
            const int t0 = (slice0 + c * kChunkSlices) * kSlice + lane * kSub;
            const uint32_t off = uint32_t(d - t0);
            if (t0 < a.vocab && off < 32) om_r[c] |= 1u << off;
          }
        }
      }
    }
  }
  q36k::pdl_wait_trigger();

  uint4 raw[kSpl][4];
#pragma unroll
  for (int c = 0; c < kSpl; ++c) {
    const int t0 = (slice0 + c * kChunkSlices) * kSlice + lane * kSub;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      raw[c][k] = live && t0 + 8 * k < a.vocab
                      ? __ldcs(reinterpret_cast<const uint4*>(L + c * kChunk + 8 * k))
                      : make_uint4(0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u);
  }

  if constexpr (!kRide) {
    if (live && a.draft) {
      slot = __ldcg(a.slots + row);
      jr = draft_pass_of(a);
    } else if (live && a.row_slot) {
      slot = int(__ldcg(a.row_slot + row));
      jr = __ldcg(a.row_pos + row);
      if (jr >= a.max_rows) slot = -1;
    } else if (live) {
      slot = __ldcg(a.slots + row);
    }
    if ((blockIdx.y | threadIdx.x) == 0 && row < a.num_reqs && a.num_out) {

      a.num_out[row] = INT_MAX;
      if (a.num_rej) a.num_rej[row] = 0;
    }
  }
  if (slot < 0) return;
  if constexpr (!kRide) p = load_params(a.st, slot, a.vocab, a.draft);

  auto emit_fast = [&](int t0, float sm) {
    if (t0 < a.vocab) a.submax[int64_t(row) * a.nsub + (t0 >> 5)] = temper(sm, p);
    float g = sm;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, o));
    if ((lane & 15) == 0 && t0 < a.vocab) a.gmax[int64_t(row) * a.ngrp + t0 / kGrp] = temper(g, p);
  };
  if (!p.use_pen && p.mode == kFast) {
#pragma unroll
    for (int c = 0; c < kSpl; ++c) {
      const int slice = slice0 + c * kChunkSlices;
      if (slice * kSlice >= a.vocab) break;
      emit_fast(slice * kSlice + lane * kSub, bf16_max32(raw[c]));
    }
    return;
  }
  const int64_t ostride = int64_t(slot) * a.st.output_stride;
#pragma unroll
  for (int c = 0; c < kSpl; ++c) {
    const int slice = slice0 + c * kChunkSlices;
    const int t0 = slice * kSlice + lane * kSub;
    if (slice * kSlice >= a.vocab) break;
    float sm = -INFINITY;
    uint32_t om = 0, pm = 0;

    auto value = [&](int e) {
      const uint4& v = raw[c][e >> 3];
      const int i = (e >> 1) & 3;
      const uint32_t w = i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
      const float f = __uint_as_float((e & 1) ? (w & 0xffff0000u) : (w << 16));
      return penalize(f, (om >> e) & 1u, (pm >> e) & 1u, p);
    };
    if constexpr (kRide) {
      om = om_r[c];
      pm = pm_r[c];
    } else if (p.use_pen && t0 < a.vocab) {
      om = __ldcg(a.st.output_bits + ostride + (t0 >> 5));
      for (int i = 0; i < jr; ++i) {
        const int64_t at = a.draft ? int64_t(row) * a.ld_dstep + int64_t(i) * a.ld_drafts
                                   : int64_t(row - jr) + i + 1;
        const uint32_t off = uint32_t(draft_at(a, at) - t0);
        if (off < 32) om |= 1u << off;
      }
      if (p.use_rep) pm = __ldcg(a.st.prompt_bits + int64_t(slot) * a.st.bits_stride + (t0 >> 5));
    }
    if (p.mode == kFast) {

      const uint32_t hit = om | pm;
      sm = hit ? bf16_max32_without(raw[c], hit) : bf16_max32(raw[c]);
      for (uint32_t h = hit; h; h &= h - 1) {
        const int e = __ffs(h) - 1;
        sm = fmaxf(sm, penalize(bf16_of32(raw[c], e), (om >> e) & 1u, (pm >> e) & 1u, p));
      }
      emit_fast(t0, sm);
      continue;
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) sm = fmaxf(sm, value(e));
    const float w = q36k::warp_max(sm);
    int arg = INT_MAX;
    if (sm == w) {
#pragma unroll
      for (int e = 31; e >= 0; --e)
        if (value(e) == w) arg = t0 + e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) arg = min(arg, __shfl_xor_sync(0xffffffffu, arg, o));
    if (lane == 0) {
      a.wmax[int64_t(row) * a.nsl + slice] = w;
      a.warg[int64_t(row) * a.nsl + slice] = arg;
    }
    if (p.mode == kAll || p.mode == kTopP) {

      const float cc = (p.temp != 1.0f ? 1.0f / p.temp : 1.0f) * 1.4426950408889634f, off = -w * cc;
      float s = 0.0f;
      if (w > -INFINITY) {
#pragma unroll
        for (int e = 0; e < 32; ++e) s += ex2(fmaf(fmaxf(value(e), -INFINITY), cc, off));
      }
      s = q36k::warp_sum(s);
      if (lane == 0) a.wsum[int64_t(row) * a.nsl + slice] = s;
    }
  }
}

struct SelShared {
  float redv[kSelThreads / 32];
  int redi[kSelThreads / 32];
  int part[2][kSelThreads / 32];
  unsigned long long partl[kSelThreads / 32];
  unsigned long long partl2[2][kSelThreads / 32];
  uint64_t cut;
  uint64_t sorted[kFastK];
  int count, ngroups, nsubs, sel_bin, i0;
  float theta, f0, f1;
  unsigned long long above_cnt, above_mass, bin_mass, total_mass;
  int accept;
  int law_id[kDraftK];
  float law_lq[kDraftK];
};

__device__ void bitonic_sort_desc(uint64_t* keys, int n) {
  for (int k = 2; k <= n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const uint64_t x = keys[i], y = keys[ixj];
          const bool desc = (i & k) == 0;
          if (desc ? (x < y) : (x > y)) {
            keys[i] = y;
            keys[ixj] = x;
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int pow2_ceil(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

__device__ void sort_cand(uint64_t* cand, int n, SelShared& sh) {
  if (n <= 1) return;
  if (n <= kRankMax) {

    uint64_t mine[kRankMax / kSelThreads];
    int rank[kRankMax / kSelThreads];
#pragma unroll
    for (int t = 0; t < kRankMax / kSelThreads; ++t) {
      const int i = threadIdx.x + t * kSelThreads;
      rank[t] = -1;
      if (i < n) {
        const uint64_t k = cand[i];
        int r = 0;
        for (int l = 0; l < n; ++l) r += cand[l] > k;
        mine[t] = k;
        rank[t] = r;
      }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kRankMax / kSelThreads; ++t)
      if (rank[t] >= 0) cand[rank[t]] = mine[t];
    __syncthreads();
    (void)sh;
    return;
  }
  const int p = pow2_ceil(n);
  for (int i = n + threadIdx.x; i < p; i += blockDim.x) cand[i] = 0;
  __syncthreads();
  bitonic_sort_desc(cand, p);
}

__device__ void warp_mass_cross(const uint64_t* cand, int n, double base, double target, float rowmax, SelShared& sh) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x, per = (n + 31) / 32;
  const int b = min(lane * per, n), e = min(b + per, n);
  unsigned long long ls = 0;
  for (int i = b; i < e; ++i) ls += mass_fp(key_val(cand[i]), rowmax);
  unsigned long long incl = ls;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  unsigned long long run = incl - ls;
  int hit = -1;
  unsigned long long hit_m = 0;
  if (target >= 0.0) {
    for (int i = b; i < e && hit < 0; ++i) {
      run += mass_fp(key_val(cand[i]), rowmax);
      if (base + double(run) >= target) {
        hit = i;
        hit_m = run;
      }
    }
  }
  const unsigned hits = __ballot_sync(0xffffffffu, hit >= 0);
  const unsigned long long total = __shfl_sync(0xffffffffu, incl, 31);
  if (hits) {
    if (lane == __ffs(hits) - 1) {
      sh.i0 = hit;
      sh.bin_mass = hit_m;
    }
  } else if (lane == 0) {
    sh.i0 = n - 1;
    sh.bin_mass = total;
  }
}

__device__ void bin_scan(const uint32_t* cnt, const unsigned long long* mass, bool desc_index, bool mass_mode,
                         double target, bool frac_of_total, unsigned long long acc_cnt, unsigned long long acc_mass,
                         int lim, uint32_t lim_cnt, unsigned long long lim_mass, SelShared& sh) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  auto bin_at = [&](int pos) { return desc_index ? kBins - 1 - pos : pos; };
  auto get = [&](int pos, uint32_t& c, unsigned long long& m) {
    if (lim >= 0 && pos > lim) {
      c = 0;
      m = 0;
      return;
    }
    if (pos == lim) {
      c = lim_cnt;
      m = lim_mass;
      return;
    }
    c = cnt[bin_at(pos)];
    m = mass[bin_at(pos)];
  };
  unsigned long long lc = 0, lm = 0;
  for (int b = 0; b < 32; ++b) {
    uint32_t c;
    unsigned long long m;
    get(lane * 32 + b, c, m);
    lc += c;
    lm += m;
  }
  unsigned long long ec = lc, em = lm;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long tc = __shfl_up_sync(0xffffffffu, ec, o);
    const unsigned long long tm = __shfl_up_sync(0xffffffffu, em, o);
    if (lane >= o) {
      ec += tc;
      em += tm;
    }
  }
  const unsigned long long tot_m = __shfl_sync(0xffffffffu, em, 31);
  ec -= lc;
  em -= lm;
  if (frac_of_total) target *= double(tot_m);
  int hit = -1, last = -1;
  unsigned long long hc = 0, hm = 0, hb = 0, lastc = 0, lastm = 0, lastb = 0;
  unsigned long long rc = ec, rm = em;
  for (int b = 0; b < 32; ++b) {
    uint32_t c;
    unsigned long long m;
    get(lane * 32 + b, c, m);
    if (c > 0) {
      const double w = mass_mode ? double(acc_mass + rm + m) : double(acc_cnt + rc + c);
      if (hit < 0 && w >= target) {
        hit = lane * 32 + b;
        hc = rc;
        hm = rm;
        hb = m;
      }
      last = lane * 32 + b;
      lastc = rc;
      lastm = rm;
      lastb = m;
    }
    rc += c;
    rm += m;
  }
  const unsigned hit_lanes = __ballot_sync(0xffffffffu, hit >= 0);
  const unsigned any_lanes = __ballot_sync(0xffffffffu, last >= 0);
  int src;
  if (hit_lanes)
    src = __ffs(hit_lanes) - 1;
  else
    src = any_lanes ? 31 - __clz(any_lanes) : -1;
  if (src < 0) {
    if (lane == 0) {
      sh.sel_bin = -1;
      sh.total_mass = tot_m;
    }
    return;
  }
  if (lane == src) {
    const bool h = hit_lanes != 0;
    sh.sel_bin = bin_at(h ? hit : last);
    sh.i0 = h ? hit : last;
    sh.above_cnt = h ? hc : lastc;
    sh.above_mass = h ? hm : lastm;
    sh.bin_mass = h ? hb : lastb;
    sh.total_mass = tot_m;
  }
}

__device__ __forceinline__ void hist_add(uint32_t* cnt, unsigned long long* mass, int bin, unsigned long long m) {
  const unsigned grp = __match_any_sync(__activemask(), bin);
  const uint32_t shi = __reduce_add_sync(grp, uint32_t(m >> 20));
  const uint32_t slo = __reduce_add_sync(grp, uint32_t(m & 0xFFFFFu));
  if ((threadIdx.x & 31) == __ffs(grp) - 1) {
    atomicAdd(&cnt[bin], uint32_t(__popc(grp)));
    atomicAdd(&mass[bin], (static_cast<unsigned long long>(shi) << 20) + slo);
  }
}

struct Cut {
  uint64_t key;
  unsigned long long mass_ge;
};

template <typename F>
__device__ __forceinline__ void for_each_row_elem(const Args& a, const Req& q, int j, F&& f) {
  const __nv_bfloat16* L = a.logits + int64_t(q.start + j) * a.ld;
  for (int vi = threadIdx.x; vi < a.vocab / 8; vi += blockDim.x) {
    const int t0 = vi * 8;
    float x[8];
    load8(L + t0, x);
    uint32_t om, pm;
    bits8(a, q, j, t0, om, pm);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = process(x[e], (om >> e) & 1u, (pm >> e) & 1u, q.p);
      if (v != -INFINITY) f(v, t0 + e);
    }
  }
}

template <typename F>
__device__ __forceinline__ void for_each_row_raw(const Args& a, const Req& q, int j, F&& f) {
  const __nv_bfloat16* L = a.logits + int64_t(q.start + j) * a.ld;
  uint32_t dm = 0;
  for (int s = threadIdx.x; s < a.nsub; s += blockDim.x) {
    const int t0 = s * kSub;
    uint4 raw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (t0 + 8 * k < a.vocab) raw[k] = *reinterpret_cast<const uint4*>(L + t0 + 8 * k);
    uint32_t om = 0, pm = 0;
    if (q.p.use_pen) {
      om = a.st.output_bits[int64_t(q.slot) * a.st.output_stride + s];
      if (q.p.use_rep) pm = a.st.prompt_bits[int64_t(q.slot) * a.st.bits_stride + s];
      dm = 0;
      for (int i = 0; i < j; ++i) {
        const uint32_t off = uint32_t(q.drafts[i] - t0);
        if (off < 32) dm |= 1u << off;
      }
      om |= dm;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (t0 + 8 * k >= a.vocab) break;
      float x[8];
      unpack8(raw[k], x);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int b = 8 * k + e;
        const float v = penalize(x[e], (om >> b) & 1u, (pm >> b) & 1u, q.p);
        if (v == v && v != -INFINITY) f(v, t0 + b);
      }
    }
  }
}

__device__ __forceinline__ float inv_temp(const Params& p) {
  return (p.temp != 0.0f && p.temp != 1.0f) ? 1.0f / p.temp : 1.0f;
}

__device__ Cut radix_cut(const Args& a, const Req& q, int j, uint64_t restrict_key, bool mass_mode, double target,
                         float rowmax, SelShared& sh, uint8_t* dyn) {
  uint32_t* cnt = reinterpret_cast<uint32_t*>(dyn);
  unsigned long long* mass = reinterpret_cast<unsigned long long*>(dyn + kBins * 4);
  uint64_t* ckey = reinterpret_cast<uint64_t*>(dyn + kBins * 12);
  unsigned long long* cmass = reinterpret_cast<unsigned long long*>(dyn + kBins * 12 + kRadixCap * 8);
  uint64_t prefix = 0;
  unsigned long long acc_cnt = 0, acc_mass = 0, sel_cnt = 0;
  bool compacted = false;
  for (int level = 0; level < kLevels; ++level) {
    const int shift = (kLevels - 1 - level) * kRadixBits;
    const uint64_t hmask = level == 0 ? 0 : ~((uint64_t(1) << (shift + kRadixBits)) - 1);
    const bool compact_now = !compacted && level > 0 && sel_cnt <= kRadixCap;
    __syncthreads();
    for (int i = threadIdx.x; i < kBins; i += blockDim.x) {
      cnt[i] = 0;
      mass[i] = 0;
    }
    if (threadIdx.x == 0 && compact_now) sh.count = 0;
    __syncthreads();
    if (!compacted) {
      for_each_row_elem(a, q, j, [&](float v, int id) {
        const uint64_t key = key50(v, id);
        if (key < restrict_key || (key & hmask) != (prefix & hmask)) return;
        const unsigned long long m = mass_fp(v, rowmax);
        if (compact_now) {
          const int pos = atomicAdd(&sh.count, 1);
          ckey[pos] = key;
          cmass[pos] = m;
        }
        hist_add(cnt, mass, int((key >> shift) & (kBins - 1)), m);
      });
    } else {
      for (int i = threadIdx.x; i < sh.count; i += blockDim.x) {
        const uint64_t key = ckey[i];
        if ((key & hmask) != (prefix & hmask)) continue;
        hist_add(cnt, mass, int((key >> shift) & (kBins - 1)), cmass[i]);
      }
    }
    __syncthreads();
    if (compact_now) compacted = true;
    bin_scan(cnt, mass, true, mass_mode, target, mass_mode && level == 0, acc_cnt, acc_mass, -1, 0, 0, sh);
    __syncthreads();
    const int sb = sh.sel_bin;
    if (sb < 0) return Cut{~uint64_t(0), 0ull};
    if (mass_mode && level == 0) target *= double(sh.total_mass);
    acc_cnt += sh.above_cnt;
    acc_mass += sh.above_mass;
    sel_cnt = cnt[sb];
    prefix |= uint64_t(sb) << shift;
  }
  __syncthreads();
  return Cut{prefix, acc_mass + sh.bin_mass};
}

__device__ int compact_bin(const Args& a, const Req& q, int j, int bin, float rowmax, uint64_t* cand, SelShared& sh) {
  __syncthreads();
  if (threadIdx.x == 0) sh.count = 0;
  __syncthreads();
  const float it = inv_temp(q.p);
  for_each_row_raw(a, q, j, [&](float v, int id) {
    if (hist_bin(v * it, rowmax) != bin) return;
    const int pos = atomicAdd(&sh.count, 1);
    if (pos < kCandCap) cand[pos] = key50(temper(v, q.p), id);
  });
  __syncthreads();
  return sh.count;
}

__device__ __noinline__ Cut general_cut(const Args& a, const Req& q, int j, bool k_on, int k, bool p_on, float top_p,
                                        float rowmax, SelShared& sh, uint8_t* dyn) {
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  uint32_t* cnt = reinterpret_cast<uint32_t*>(dyn + kDynHist);
  unsigned long long* mass = reinterpret_cast<unsigned long long*>(dyn + kDynHist + kBins * 4);

  uint32_t* part = reinterpret_cast<uint32_t*>(dyn + kDynHist + kBins * 4);
  static_assert(kDynGrp + size_t(kMaxGrp) * 8 >= kDynHist + size_t(kBins) * 16, "hist parts fit");
  __syncthreads();
  for (int i = threadIdx.x; i < 4 * kBins; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  const float it = inv_temp(q.p);
  for_each_row_raw(a, q, j, [&](float v, int) {
    const float vt = v * it;
    const int b = hist_bin(vt, rowmax);
    const unsigned long long m = mass_fp(vt, rowmax);
    atomicAdd(&cnt[b], 1u);
    atomicAdd(&part[b], uint32_t(m & 0x3FFFu));
    atomicAdd(&part[kBins + b], uint32_t((m >> 14) & 0x3FFFu));
    atomicAdd(&part[2 * kBins + b], uint32_t(m >> 28));
  });
  __syncthreads();
  {
    constexpr int kPerT = kBins / kSelThreads;
    unsigned long long mv[kPerT];
#pragma unroll
    for (int t = 0; t < kPerT; ++t) {
      const int b = threadIdx.x + t * kSelThreads;
      mv[t] = part[b] + (static_cast<unsigned long long>(part[kBins + b]) << 14) +
              (static_cast<unsigned long long>(part[2 * kBins + b]) << 28);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kPerT; ++t) mass[threadIdx.x + t * kSelThreads] = mv[t];
    __syncthreads();
  }

  uint64_t thr = 0;
  int bk = -1, idx_k = -1, cand_bin = -1, cand_n = 0;
  unsigned long long zk, bk_mass = 0;
  bin_scan(cnt, mass, false, false, double(k_on ? k : 0x7fffffff), false, 0, 0, -1, 0, 0, sh);
  __syncthreads();
  if (sh.sel_bin < 0) return Cut{~uint64_t(0), 0ull};
  zk = sh.total_mass;
  const unsigned long long tot_cnt_before = sh.above_cnt;
  if (k_on && tot_cnt_before + cnt[sh.sel_bin] >= unsigned(k)) {
    bk = sh.sel_bin;
    const unsigned long long above_m = sh.above_mass;
    const int need = k - int(tot_cnt_before);
    if (cnt[bk] > kCandCap) {
      const Cut ck = radix_cut(a, q, j, 0, false, double(k), rowmax, sh, dyn);
      if (!p_on) return ck;
      return radix_cut(a, q, j, ck.key, true, double(top_p), rowmax, sh, dyn);
    }
    cand_n = compact_bin(a, q, j, bk, rowmax, cand, sh);
    sort_cand(cand, cand_n, sh);
    cand_bin = bk;
    idx_k = need - 1;
    thr = cand[idx_k];
    warp_mass_cross(cand, idx_k + 1, 0.0, -1.0, rowmax, sh);
    __syncthreads();
    bk_mass = sh.bin_mass;
    zk = above_m + bk_mass;
  }
  if (!p_on) return Cut{thr, zk};

  bin_scan(cnt, mass, false, true, double(top_p) * double(zk), false, 0, 0, bk, bk >= 0 ? idx_k + 1 : 0, bk_mass, sh);
  __syncthreads();
  const int bp = sh.sel_bin;
  const unsigned long long above_mp = sh.above_mass;
  int lim_n;
  if (bp == cand_bin) {
    lim_n = idx_k + 1;
  } else {
    if (cnt[bp] > kCandCap) return radix_cut(a, q, j, thr, true, double(top_p), rowmax, sh, dyn);
    cand_n = compact_bin(a, q, j, bp, rowmax, cand, sh);
    sort_cand(cand, cand_n, sh);
    lim_n = cand_n;
  }
  warp_mass_cross(cand, lim_n, double(above_mp), double(top_p) * double(zk), rowmax, sh);
  __syncthreads();
  return Cut{cand[sh.i0], above_mp + sh.bin_mass};
}

__device__ bool fast_topk(const Args& a, const Req& q, int j, SelShared& sh, uint8_t* dyn, int& nv) {
  const int row = q.start + j, k = q.p.top_k;
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  float* gm = reinterpret_cast<float*>(dyn + kDynGrp);
  int* glist = reinterpret_cast<int*>(dyn + kDynGrp + kMaxGrp * 4);
  for (int i = threadIdx.x; i < a.ngrp; i += blockDim.x) gm[i] = a.gmax[int64_t(row) * a.ngrp + i];
  if (threadIdx.x == 0) {
    sh.theta = -INFINITY;
    sh.count = 0;
    sh.ngroups = 0;
    sh.nsubs = 0;
  }
  __syncthreads();

  if (k < a.ngrp && threadIdx.x < 32) {
    uint32_t h[kMaxGrp / 32];
#pragma unroll
    for (int t = 0; t < kMaxGrp / 32; ++t) {
      const int i = threadIdx.x + 32 * t;
      h[t] = i < a.ngrp ? ord32(gm[i]) >> 16 : 0u;
    }
    uint32_t thr = 0;
#pragma unroll
    for (int b = 14; b >= 0; b -= 2) {
      const uint32_t c1 = thr | (1u << b), c2 = thr | (2u << b), c3 = thr | (3u << b);
      uint32_t n[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int t = 0; t < kMaxGrp / 32; ++t)
        n[t & 3] += uint32_t(h[t] >= c1) | (uint32_t(h[t] >= c2) << 10) | (uint32_t(h[t] >= c3) << 20);
      const uint32_t s = __reduce_add_sync(0xffffffffu, (n[0] + n[1]) + (n[2] + n[3]));
      const int s1 = int(s & 1023u), s2 = int((s >> 10) & 1023u), s3 = int(s >> 20);
      thr = s3 >= k ? c3 : s2 >= k ? c2 : s1 >= k ? c1 : thr;
    }
    if (threadIdx.x == 0) sh.theta = (thr << 16) <= kOrdNegInf ? -INFINITY : unord32(thr << 16);
  }
  __syncthreads();
  const float theta = sh.theta;
  for (int i = threadIdx.x; i < a.ngrp; i += blockDim.x)
    if (gm[i] >= theta && gm[i] > -INFINITY) glist[atomicAdd(&sh.ngroups, 1)] = i;
  __syncthreads();

  int* slist = reinterpret_cast<int*>(dyn + kDynHist);
  constexpr int kSubCap = kBins * 12 / 4;
  const int ng = sh.ngroups;
  if (ng * kSubPerGrp > kSubCap) return false;
  for (int i = threadIdx.x; i < ng * kSubPerGrp; i += blockDim.x) {
    const int s = glist[i / kSubPerGrp] * kSubPerGrp + i % kSubPerGrp;
    if (s < a.nsub) {
      const float sm = a.submax[int64_t(row) * a.nsub + s];
      if (sm >= theta && sm > -INFINITY) {
        const int pos = atomicAdd(&sh.nsubs, 1);
        if (pos < kSubCap) slist[pos] = s;
      }
    }
  }
  __syncthreads();
  const int ns = sh.nsubs;
  if (ns > kSubCap) return false;

  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  const uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.output_stride;
  const uint32_t* pbits = a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride;
  for (int base = 0; base < ns * kSub; base += 4 * kSelThreads) {
    int id[4];
    float x[4];
    uint32_t ow[4], pw[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int i = base + t * kSelThreads + threadIdx.x;
      id[t] = i < ns * kSub ? slist[i / kSub] * kSub + i % kSub : a.vocab;
      const bool in = id[t] < a.vocab;
      x[t] = in ? __bfloat162float(L[id[t]]) : -INFINITY;
      ow[t] = in && q.p.use_pen ? obits[id[t] >> 5] : 0u;
      pw[t] = in && q.p.use_rep ? pbits[id[t] >> 5] : 0u;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (id[t] >= a.vocab) continue;
      bool in_out = (ow[t] >> (id[t] & 31)) & 1u;
      for (int d = 0; d < j; ++d) in_out |= q.drafts[d] == id[t];
      const float v = process(x[t], in_out, (pw[t] >> (id[t] & 31)) & 1u, q.p);
      if (v >= theta && v > -INFINITY) {
        const int pos = atomicAdd(&sh.count, 1);
        if (pos < kCandCap) cand[pos] = key50(v, id[t]);
      }
    }
  }
  __syncthreads();
  const int n = sh.count;
  if (n > kCandCap) return false;
  sort_cand(cand, n, sh);
  nv = min(k, n);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) sh.sorted[i] = cand[i];
  __syncthreads();
  return true;
}

__device__ void fast_topp(int nv, float top_p, SelShared& sh) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const float vmax = nv > 0 ? key_val(sh.sorted[0]) : -INFINITY;
  if (nv <= 32) {
    const float e = lane < nv ? __expf(key_val(sh.sorted[lane]) - vmax) : 0.0f;
    const float z = q36k::warp_sum(e);
    int keep = nv;
    if (top_p < 1.0f && nv > 0) {
      float incl = e / z;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float t = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += t;
      }
      keep = min(__popc(__ballot_sync(0xffffffffu, lane < nv - 1 && incl < top_p)) + 1, nv);
    }
    const float ks = q36k::warp_sum(lane < keep ? e : 0.0f);
    if (lane == 0) {
      sh.i0 = keep;
      sh.f0 = keep > 0 ? vmax + logf(ks) : -INFINITY;
    }
    return;
  }
  constexpr int kPer = kFastK / 32;
  float e[kPer];
  float ls = 0.0f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int i = lane * kPer + t;
    e[t] = i < nv ? __expf(key_val(sh.sorted[i]) - vmax) : 0.0f;
    ls += e[t];
  }
  const float z = q36k::warp_sum(ls);
  int keep = nv;
  if (top_p < 1.0f && nv > 0) {
    float lp = 0.0f;
#pragma unroll
    for (int t = 0; t < kPer; ++t) lp += e[t] / z;
    float incl = lp;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float t = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += t;
    }
    float cum = incl - lp;
    int below = 0;
#pragma unroll
    for (int t = 0; t < kPer; ++t) {
      cum += e[t] / z;
      below += (lane * kPer + t < nv - 1 && cum < top_p) ? 1 : 0;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) below += __shfl_xor_sync(0xffffffffu, below, o);
    keep = min(below + 1, nv);
  }
  float ks = 0.0f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) ks += (lane * kPer + t < keep) ? e[t] : 0.0f;
  ks = q36k::warp_sum(ks);
  if (lane == 0) {
    sh.i0 = keep;
    sh.f0 = keep > 0 ? vmax + logf(ks) : -INFINITY;
  }
}

__device__ __forceinline__ int block_excl_scan(int v, int* part, int& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  __syncthreads();
  if (lane == 31) part[warp] = incl;
  __syncthreads();
  int base = 0, tot = 0;
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    const int pv = part[w];
    base += w < warp ? pv : 0;
    tot += pv;
  }
  total = tot;
  return base + incl - v;
}

__device__ __forceinline__ unsigned long long block_excl_scan64(unsigned long long v, unsigned long long* part,
                                                                unsigned long long& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  __syncthreads();
  if (lane == 31) part[warp] = incl;
  __syncthreads();
  unsigned long long base = 0, tot = 0;
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    const unsigned long long pv = part[w];
    base += w < warp ? pv : 0;
    tot += pv;
  }
  total = tot;
  return base + incl - v;
}

__device__ void block_minmax64(const uint64_t* keys, int n, uint64_t floor, SelShared& sh, uint64_t& lo, uint64_t& hi) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long l = ~0ull, h = 0;
  for (int i = threadIdx.x; i < n; i += kSelThreads) {
    const unsigned long long key = keys[i];
    if (key >= floor) {
      l = min(l, key);
      h = max(h, key);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    l = min(l, __shfl_xor_sync(0xffffffffu, l, o));
    h = max(h, __shfl_xor_sync(0xffffffffu, h, o));
  }
  __syncthreads();
  if (lane == 0) {
    sh.partl2[0][warp] = l;
    sh.partl2[1][warp] = h;
  }
  __syncthreads();
  l = ~0ull;
  h = 0;
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    l = min(l, sh.partl2[0][w]);
    h = max(h, sh.partl2[1][w]);
  }
  __syncthreads();
  lo = l;
  hi = h;
}

__device__ __forceinline__ uint32_t mass31(uint64_t key, float vmax) {
  return __float2uint_rn(__expf(key_val(key) - vmax) * kM31);
}

template <typename T, bool kMass>
__device__ T radix_select(const T* keys, int n, T lo, T hi, T floor, unsigned long long target, float vmax,
                          uint32_t* bins, SelShared& sh) {
  constexpr int kW = kSelThreads / 32;
  if (lo >= hi) return lo;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int top = 64 - __clzll(static_cast<unsigned long long>(lo ^ hi));
  unsigned long long prefix = static_cast<unsigned long long>(hi) & ~((1ull << top) - 1), acc = 0;
  uint32_t* wb = bins + warp * 512;
  for (int sb = (top - 1) / 8 * 8; sb >= 0; sb -= 8) {
    for (int i = threadIdx.x; i < kW * 512; i += kSelThreads) bins[i] = 0;
    __syncthreads();
    const unsigned long long hmask = ~((256ull << sb) - 1);
#pragma unroll 4
    for (int i = threadIdx.x; i < n; i += kSelThreads) {
      const unsigned long long key = static_cast<unsigned long long>(keys[i]);
      if (key >= static_cast<unsigned long long>(floor) && (key & hmask) == (prefix & hmask)) {
        const int dg = int((key >> sb) & 255);
        if (kMass) {
          const uint32_t m = mass31(key, vmax);
          atomicAdd(&wb[dg], m & 0xFFFFu);
          atomicAdd(&wb[256 + dg], m >> 16);
        } else {
          atomicAdd(&wb[dg], 1u);
        }
      }
    }
    __syncthreads();
    if (warp == 0) {

      unsigned long long v[8], s = 0;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int dg = 8 * lane + u;
        uint32_t c = 0, chi = 0;
#pragma unroll
        for (int w = 0; w < kW; ++w) {
          c += bins[w * 512 + dg];
          if (kMass) chi += bins[w * 512 + 256 + dg];
        }
        v[u] = kMass ? c + (static_cast<unsigned long long>(chi) << 16) : c;
        s += v[u];
      }
      unsigned long long suf = s;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long t = __shfl_down_sync(0xffffffffu, suf, o);
        if (lane + o < 32) suf += t;
      }
      unsigned long long run = acc + suf - s, above = 0;
      int best = -1;
#pragma unroll
      for (int u = 7; u >= 0; --u) {
        const unsigned long long before = run;
        run += v[u];
        if (best < 0 && run >= target) {
          best = 8 * lane + u;
          above = before;
        }
      }
      const unsigned hits = __ballot_sync(0xffffffffu, best >= 0);
      if (hits && lane == 31 - __clz(hits)) {
        sh.cut = prefix | (static_cast<unsigned long long>(best) << sb);
        sh.partl[0] = above;
      }
    }
    __syncthreads();
    prefix = sh.cut;
    acc = sh.partl[0];
  }
  __syncthreads();
  return T(prefix);
}

__device__ __noinline__ bool exact_topk(const Args& a, const Req& q, int j, SelShared& sh, uint8_t* dyn, int& n,
                                        uint64_t& K, int& nv) {
  const int row = q.start + j, k = q.p.top_k, nsub = a.nsub;
  const float* smx = a.submax + int64_t(row) * nsub;
  uint32_t* so = reinterpret_cast<uint32_t*>(dyn + kDynCand);
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  int* list = reinterpret_cast<int*>(dyn + kDynHist);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();

  uint32_t lo = 0xFFFFFFFFu, hi = 0;
  for (int s0 = threadIdx.x; s0 < nsub; s0 += 8 * kSelThreads) {
    float v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int s = s0 + u * kSelThreads;
      v[u] = s < nsub ? smx[s] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int s = s0 + u * kSelThreads;
      if (s < nsub) {
        const uint32_t o = ord32(v[u]);
        so[s] = o;
        lo = min(lo, o);
        hi = max(hi, o);
      }
    }
  }
  lo = __reduce_min_sync(0xffffffffu, lo);
  hi = __reduce_max_sync(0xffffffffu, hi);
  if (lane == 0) sh.partl[warp] = (static_cast<unsigned long long>(hi) << 32) | lo;
  if (threadIdx.x == 0) {
    sh.count = 0;
    sh.nsubs = 0;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    lo = min(lo, uint32_t(sh.partl[w]));
    hi = max(hi, uint32_t(sh.partl[w] >> 32));
  }
  uint32_t* bins = reinterpret_cast<uint32_t*>(dyn + kDynHist);

  const uint32_t th =
      k < nsub ? radix_select<uint32_t, false>(so, nsub, lo, hi, 0u, unsigned(k), 0.0f, bins, sh) : kOrdNegInf;
  const float theta = unord32(th);
  for (int s = threadIdx.x; s < nsub; s += blockDim.x)
    if (so[s] > th) list[atomicAdd(&sh.nsubs, 1)] = s;
  __syncthreads();
  const int nl = sh.nsubs;

  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  const uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.output_stride;
  const uint32_t* pbits = a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride;
  const int ntask = nl * 4;
  for (int base = 0; base < ntask; base += 8 * kSelThreads) {
    uint4 raw[8];
    uint32_t ow[8];
    int tt[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int ti = base + u * kSelThreads + threadIdx.x;
      tt[u] = ti < ntask ? list[ti >> 2] * kSub + (ti & 3) * 8 : a.vocab;
      ow[u] = 0;
      if (tt[u] < a.vocab) {
        raw[u] = *reinterpret_cast<const uint4*>(L + tt[u]);
        if (q.p.use_pen) ow[u] = obits[tt[u] >> 5];
      }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (tt[u] >= a.vocab) continue;
      const int t0 = tt[u];
      uint32_t om = (ow[u] >> (t0 & 31)) & 0xFFu;
      const uint32_t pm = q.p.use_rep ? (pbits[t0 >> 5] >> (t0 & 31)) & 0xFFu : 0u;
      if (q.p.use_pen)
        for (int i = 0; i < j; ++i) {
          const uint32_t off = uint32_t(q.drafts[i] - t0);
          if (off < 8) om |= 1u << off;
        }
      float f[8];
      unpack8(raw[u], f);
      uint32_t m = 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        f[e] = temper(fmaxf(penalize(f[e], (om >> e) & 1u, (pm >> e) & 1u, q.p), -INFINITY), q.p);
        m |= uint32_t(f[e] > theta) << e;
      }
      if (m) {
        int pos = atomicAdd(&sh.count, __popc(m));
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if ((m >> e) & 1u) {
            if (pos < kCandCap) cand[pos] = key50(f[e], t0 + e);
            ++pos;
          }
      }
    }
  }
  __syncthreads();
  const int cgt = sh.count;
  if (cgt > kCandCap) return false;
  K = 0;
  if (cgt >= k || th == kOrdNegInf) {
    n = cgt;
    nv = min(cgt, k);
    if (cgt > k) {
      uint64_t lo, hi;
      block_minmax64(cand, cgt, 0, sh, lo, hi);
      K = radix_select<uint64_t, false>(cand, cgt, lo, hi, uint64_t(0), unsigned(k), 0.0f, bins, sh);
    }
    return true;
  }
  const int need = k - cgt;
  int cum = 0;
  for (int c = 0; c * kSelThreads < nsub && cum < need; ++c) {
    const int s = c * kSelThreads + threadIdx.x;
    const bool flag = s < nsub && ord32(smx[s]) >= th;
    if (!__syncthreads_or(flag)) continue;
    uint32_t tm = 0;
    if (flag) {
      Sub32 sb;
      load_sub(a, q, j, s * kSub, sb);
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        float f[8];
        sub8(sb, k8, q.p, f);
#pragma unroll
        for (int e = 0; e < 8; ++e) tm |= uint32_t(temper(f[e], q.p) == theta) << (8 * k8 + e);
      }
    }
    int tot;
    int rk = cum + block_excl_scan(__popc(tm), sh.part[0], tot);
    for (; tm && rk < need; tm &= tm - 1, ++rk) cand[cgt + rk] = key50(theta, s * kSub + __ffs(tm) - 1);
    cum += tot;
  }
  __syncthreads();
  n = nv = cgt + min(cum, need);
  return true;
}

__device__ int compact_ge(const uint64_t* cand, int n, uint64_t K, uint64_t* dst, SelShared& sh) {
  constexpr int kPer = kCandCap / kSelThreads;
  const int b = threadIdx.x * kPer;
  int c = 0;
#pragma unroll
  for (int t = 0; t < kPer; ++t) c += (b + t < n && cand[b + t] >= K) ? 1 : 0;
  int tot;
  int pos = block_excl_scan(c, sh.part[0], tot);
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (b + t < n && cand[b + t] >= K) dst[pos++] = cand[b + t];
  __syncthreads();
  return tot;
}

__device__ __noinline__ void topp_large(const Args& a, int row, const uint64_t* cand, int n, uint64_t K, float top_p,
                                        SelShared& sh, uint8_t* dyn) {
  uint32_t* bins = reinterpret_cast<uint32_t*>(dyn + kDynHist);
  uint64_t lo, hi;
  block_minmax64(cand, n, K, sh, lo, hi);
  if (lo > hi) {
    if (threadIdx.x == 0) {
      sh.i0 = 0;
      sh.f0 = -INFINITY;
      sh.cut = ~uint64_t(0);
    }
    __syncthreads();
    return;
  }
  const float vmax = key_val(hi);
  uint64_t P = lo;
  if (!(top_p > 0.0f)) {
    P = hi;
  } else if (top_p < 1.0f) {
    unsigned long long z = 0, tot;
    for (int i = threadIdx.x; i < n; i += kSelThreads)
      if (cand[i] >= K) z += mass31(cand[i], vmax);
    block_excl_scan64(z, sh.partl, tot);
    P = radix_select<uint64_t, true>(
        cand, n, lo, hi, K, static_cast<unsigned long long>(ceil(double(top_p) * double(tot))), vmax, bins, sh);
  }

  constexpr int kPer = kCandCap / kSelThreads;
  const int b = threadIdx.x * kPer;
  int c = 0;
  unsigned long long ms = 0;
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (b + t < n && cand[b + t] >= P) {
      ++c;
      ms += mass31(cand[b + t], vmax);
    }
  int cnt;
  int pos = block_excl_scan(c, sh.part[0], cnt);
  unsigned long long mass;
  block_excl_scan64(ms, sh.partl, mass);
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (b + t < n && cand[b + t] >= P) {
      a.surv_val[int64_t(row) * kExactK + pos] = key_val(cand[b + t]);
      a.surv_id[int64_t(row) * kExactK + pos] = key_id(cand[b + t]);
      ++pos;
    }
  if (threadIdx.x == 0) {
    sh.i0 = cnt;
    sh.f0 = vmax + float(log(double(mass) / double(kM31)));
    sh.cut = P;
    sh.theta = vmax;
    sh.count = key_id(hi);
  }
  __syncthreads();
}

__device__ __forceinline__ void warp_prefix(const float* w, float* cw, int n) {
  constexpr int kPer = kMaxSlices / 32;
  const int lane = threadIdx.x & 31;
  float v[kPer], s = 0.0f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int i = lane * kPer + t;
    s += i < n ? w[i] : 0.0f;
    v[t] = s;
  }
  float incl = s;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  const float off = incl - s;
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (lane * kPer + t < n) cw[lane * kPer + t] = off + v[t];
}

__device__ uint64_t draw_one(const Args& a, const Req& q, int j, const float* w, const float* cw, int n, uint64_t pivot,
                             float ref, float u) {
  const int lane = threadIdx.x & 31;
  const float t = u * cw[n - 1];
  int s = -1;
  for (int b = 0; b < n; b += 32) {
    const unsigned h = __ballot_sync(0xffffffffu, b + lane < n && cw[b + lane] > t);
    if (h) {
      s = b + __ffs(h) - 1;
      break;
    }
  }
  for (int b = (n - 1) & ~31; s < 0 && b >= 0; b -= 32) {
    const unsigned h = __ballot_sync(0xffffffffu, b + lane < n && w[b + lane] > 0.0f);
    if (h) s = b + 31 - __clz(h);
  }
  if (s < 0) return 0;
  const float frac = fminf(fmaxf((t - (s > 0 ? cw[s - 1] : 0.0f)) / w[s], 0.0f), 1.0f);
  const float sc = inv_temp(q.p) * 1.4426950408889634f, off = -ref * sc;
  const int t0 = s * kSlice + lane * kSub;
  Sub32 sb;
  load_sub(a, q, j, t0, sb);
  float ls = 0.0f;
#pragma unroll
  for (int k8 = 0; k8 < 4; ++k8) {
    float f[8];
    sub8(sb, k8, q.p, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) ls += key50(f[e], t0 + 8 * k8 + e) > pivot ? ex2(fmaf(f[e], sc, off)) : 0.0f;
  }
  float incl = ls;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const float target = frac * __shfl_sync(0xffffffffu, incl, 31);
  unsigned h = __ballot_sync(0xffffffffu, incl > target);
  bool last = h == 0;
  if (last) h = __ballot_sync(0xffffffffu, ls > 0.0f);
  if (!h) return 0;
  const int src = last ? 31 - __clz(h) : __ffs(h) - 1;
  const float tl = target - __shfl_sync(0xffffffffu, incl - ls, src);

  const uint32_t om = __shfl_sync(0xffffffffu, sb.om, src), pm = __shfl_sync(0xffffffffu, sb.pm, src);
  const int id = s * kSlice + src * kSub + lane;
  float x = -INFINITY;
  if (id < a.vocab) {
    x = penalize(__bfloat162float(a.logits[int64_t(q.start + j) * a.ld + id]), (om >> lane) & 1u, (pm >> lane) & 1u,
                 q.p);
    x = fmaxf(x, -INFINITY);
  }
  const uint64_t key = key50(x, id);
  const float ev = key > pivot ? ex2(fmaf(x, sc, off)) : 0.0f;
  float run = ev;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float v = __shfl_up_sync(0xffffffffu, run, o);
    if (lane >= o) run += v;
  }
  const unsigned pos = __ballot_sync(0xffffffffu, ev > 0.0f);
  if (!pos) return 0;
  const unsigned hit = last ? 0u : __ballot_sync(0xffffffffu, ev > 0.0f && run > tl);
  const int pick = hit ? __ffs(hit) - 1 : 31 - __clz(pos);
  return __shfl_sync(0xffffffffu, key, pick);
}

template <int M, bool kTot>
__device__ __forceinline__ void topp_slice(const Args& a, const Req& q, int j, int s, const uint64_t* pk, int np,
                                           float ref, float it, float* out) {
  static_assert(M % 4 == 0, "sweeps of 4 proposals");
  const int lane = threadIdx.x & 31, t0 = s * kSlice + lane * kSub;
  Sub32 sb;
  load_sub(a, q, j, t0, sb);
  const float sc = it * 1.4426950408889634f, off = -ref * sc;
  float tot = 0.0f;
#pragma unroll
  for (int h = 0; h < M; h += 4) {
    uint64_t kk[4];
    float ab[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kk[i] = h + i < np ? pk[h + i] : ~uint64_t(0);
      ab[i] = 0.0f;
    }
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      float f[8];
      sub8(sb, k8, q.p, f);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float ev = ex2(fmaf(f[e], sc, off));
        const uint64_t key = key50(f[e], t0 + 8 * k8 + e);
        if (kTot && h == 0) tot += ev;
#pragma unroll
        for (int i = 0; i < 4; ++i) ab[i] += key > kk[i] ? ev : 0.0f;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) ab[i] = q36k::warp_sum(ab[i]);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (h + i < np) out[kTot + h + i] = ab[i];
    }
  }
  if (kTot) {
    tot = q36k::warp_sum(tot);
    if (lane == 0) out[0] = tot;
  }
}

constexpr int kAdvVecPerLane = 16;
__device__ __forceinline__ void adv_emit(const Args& a, int r, int64_t tok) {
  const Q36SampleAdvance& v = a.adv;
  const int lane = threadIdx.x;
  const int step = v.step;
  if (step >= v.k - 1) {
    if (lane == 0) v.drafts[int64_t(r) * v.drafts_ld + step] = tok;
    return;
  }

  const uint4* hs = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(v.hidden_src) + int64_t(r) * v.hidden_src_ld);
  uint4* hd = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(v.hidden_dst) + int64_t(r) * v.hidden_dst_ld);
  const int nvec = v.hidden / 8;
  uint4 h[kAdvVecPerLane];
#pragma unroll
  for (int t = 0; t < kAdvVecPerLane; ++t)
    if (lane + 32 * t < nvec) h[t] = __ldcg(hs + lane + 32 * t);
  int64_t slots[kAdvMaxGroups];
  int64_t sample_position = 0, position = 0;
  int32_t max_model_len = 0, seq_len = 0;
  if (lane == 0) {
#pragma unroll
    for (int g = 0; g < kAdvMaxGroups; ++g)
      if (g < v.groups) slots[g] = __ldcg(v.meta + (int64_t(step - 1) * v.groups + g) * v.meta_ld + r);
    sample_position = __ldcg(v.sample_src + r);
    max_model_len = __ldcg(v.max_model_len);
    position = __ldcg(v.positions + r);
    seq_len = __ldcg(v.seq_lens + r);
  }
#pragma unroll
  for (int t = 0; t < kAdvVecPerLane; ++t)
    if (lane + 32 * t < nvec) hd[lane + 32 * t] = h[t];
  if (lane == 0) {
    v.drafts[int64_t(r) * v.drafts_ld + step] = tok;
    if (r == 0) *v.step_counter = step + 1;
#pragma unroll
    for (int g = 0; g < kAdvMaxGroups; ++g)
      if (g < v.groups) v.slots[int64_t(g) * v.slots_ld + r] = slots[g];
    v.sample_src[r] = sample_position + 1;
    v.input_ids[r] = static_cast<int32_t>(tok);
    v.positions[r] = min(position + 1, int64_t(max_model_len) - 1);
    v.seq_lens[r] = min(seq_len + 1, max_model_len);
  }
}

__device__ __forceinline__ void rider_copy(const Args& a, int r) {
  if (a.rider_src == nullptr || threadIdx.x < 32) return;
  const uint4* src = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.rider_src) +
                                                    int64_t(r) * a.rider_src_ld);
  uint4* dst = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.rider_dst) + int64_t(r) * a.rider_dst_ld);
  for (int i = int(threadIdx.x) - 32; i < a.rider_h / 8; i += int(blockDim.x) - 32) dst[i] = __ldcg(src + i);
}

__device__ void draft_emit(const Args& a, const Req& q, int j, int r, int mode, int arg, int nsurv,
                           const SelShared& sh) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const bool rec = a.dq.n && j < a.dq.max_drafts && q.slot < a.dq.num_slots;
  const int64_t ri = int64_t(q.slot) * a.dq.max_drafts + j;
  int tok = mode == kGreedy ? max(arg, 0) : 0, qn = 0;
  float lse = 0.0f;
  if (mode == kFast && nsurv > 0) {
    qn = nsurv;
    const float vmax = key_val(sh.sorted[0]);
    const float ks = q36k::warp_sum(
        lane < nsurv ? __expf(key_val(sh.sorted[lane]) - vmax) : 0.0f);
    lse = vmax + logf(ks);

    const uint32_t hp = mm_prefix(q.p.seed ^ (uint64_t(j) << 32), q.pos0 + j + (int64_t(1) << 30));
    float g = -INFINITY;
    int id = INT_MAX;
    if (lane < nsurv) {
      const float v = key_val(sh.sorted[lane]);
      id = key_id(sh.sorted[lane]);
      g = v + gumbel(hp, id);
      if (rec) {
        a.dq.id[ri * kDraftK + lane] = id;

        a.dq.val[ri * kDraftK + lane] = q.p.temp != 1.0f ? pen_one(a, q, j, id) : v;
      }
    }
    warp_argmax(g, id);
    tok = id;
  }
  if (lane == 0) {
    a.draft_out[int64_t(r) * a.ld_dout] = tok;
    if (rec) {
      a.dq.n[ri] = qn;
      a.dq.lse[ri] = lse;
    }
    if (a.rider_req != nullptr && q.slot >= 0) {
      int64_t* row = a.rider_req + int64_t(q.slot) * a.rider_req_ld;
      for (int jj = 0; jj < j; ++jj) row[jj] = q.drafts[jj];
      row[j] = tok;
    }
  }
  if (a.adv.step >= 0) adv_emit(a, r, __shfl_sync(0xffffffffu, tok, 0));
}

constexpr int kWarpSubCap = 256;
constexpr int kSubBatch = 32;
constexpr int kDraftCandCap = 128;
constexpr int kSmPer = kMaxVocab / kSub / 4 / kSelThreads;
static_assert(kSmPer == 8, "32 sub-block maxima per thread: one mask bit each");
static_assert(size_t(kSelThreads / 32) * kWarpSubCap * 4 <= kDynGrp - kDynHist, "per-warp lists fit");
static_assert(size_t(kDraftCandCap) * 8 <= kDynHist - kDynCand, "candidates fit the cand region");
static_assert(kSubBatch % 8 == 0, "whole warp loads per batch");

__device__ __forceinline__ int warp_excl_scan(int v, int& total) {
  const int lane = threadIdx.x & 31;
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  total = __shfl_sync(0xffffffffu, incl, 31);
  return incl - v;
}

__device__ void draft_greedy(const Args& a, const Req& q, int j, int r, const SelShared& sh) {
  const int lane = threadIdx.x, row = q.start + j;
  float m = -INFINITY;
  int i0 = INT_MAX;
#pragma unroll
  for (int t = 0; t < kMaxSlices / 32; ++t) {
    const int s = lane + 32 * t;
    if (s < a.nsl) {
      const float v = a.wmax[int64_t(row) * a.nsl + s];
      const int i = a.warg[int64_t(row) * a.nsl + s];
      if (better(v, i, m, i0)) {
        m = v;
        i0 = i;
      }
    }
  }
  warp_argmax(m, i0);
  draft_emit(a, q, j, r, kGreedy, m > -INFINITY ? i0 : 0, 0, sh);
}

__device__ float draft_theta(const Args& a, int row, int k) {
  if (k >= a.ngrp) return -INFINITY;
  const int lane = threadIdx.x & 31;
  uint32_t lm = 0;
#pragma unroll
  for (int t = 0; t < kMaxGrp / 32; ++t) {
    const int i = lane + 32 * t;
    if (i < a.ngrp) lm = max(lm, ord32(a.gmax[int64_t(row) * a.ngrp + i]) >> 16);
  }
  mark(a, 8);
  int gt = 0, ge = 0;
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const uint32_t x = __shfl_sync(0xffffffffu, lm, l);
    gt += x > lm;
    ge += x >= lm;
  }
  const uint32_t lo = __shfl_sync(
      0xffffffffu, lm,
      __ffs(__ballot_sync(0xffffffffu, gt < k && k <= ge)) - 1);
  mark(a, 9);
  return (lo << 16) <= kOrdNegInf ? -INFINITY : unord32(lo << 16);
}

__device__ float draft_theta_tight(const Args& a, int row, int k) {
  if (k >= a.ngrp) return -INFINITY;
  const int lane = threadIdx.x & 31;
  constexpr int kG = kMaxGrp / 32;
  uint32_t h[kG], lm = 0;
#pragma unroll
  for (int t = 0; t < kG; ++t) {
    const int i = lane + 32 * t;
    h[t] = i < a.ngrp ? ord32(a.gmax[int64_t(row) * a.ngrp + i]) >> 16 : 0u;
    lm = max(lm, h[t]);
  }
  const uint32_t hi = __reduce_max_sync(0xffffffffu, lm);
  int gt = 0, ge = 0;
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const uint32_t x = __shfl_sync(0xffffffffu, lm, l);
    gt += x > lm;
    ge += x >= lm;
  }
  const uint32_t lo = __shfl_sync(0xffffffffu, lm, __ffs(__ballot_sync(0xffffffffu, gt < k && k <= ge)) - 1);

  const uint32_t span = hi - lo;
  uint32_t o = 0;
  for (int b = span ? (31 - __clz(span)) & ~1 : -2; b >= 0; b -= 2) {
    const uint32_t c1 = lo + (o | (1u << b)), c2 = lo + (o | (2u << b)), c3 = lo + (o | (3u << b));
    uint32_t n[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int t = 0; t < kG; ++t)
      n[t & 3] += uint32_t(h[t] >= c1) | (uint32_t(h[t] >= c2) << 10) | (uint32_t(h[t] >= c3) << 20);
    const uint32_t s = __reduce_add_sync(0xffffffffu, (n[0] + n[1]) + (n[2] + n[3]));
    const int s1 = int(s & 1023u), s2 = int((s >> 10) & 1023u), s3 = int(s >> 20);
    o |= (s3 >= k ? 3u : s2 >= k ? 2u : s1 >= k ? 1u : 0u) << b;
  }
  const uint32_t thr = lo + o;
  return (thr << 16) <= kOrdNegInf ? -INFINITY : unord32(thr << 16);
}

template <bool kQ36 = false, bool kRetry = false>
__device__ bool small_topk(const Args& a, const Req& q, int j, SelShared& sh, uint8_t* dyn, int& nv) {
  if (a.nsub & 3) return false;
  const int row = q.start + j, k = q.p.top_k, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

  const float4* sm4 = reinterpret_cast<const float4*>(a.submax + int64_t(row) * a.nsub);
  float4 sv[kSmPer];
#pragma unroll
  for (int i = 0; i < kSmPer; ++i) {
    const int f = threadIdx.x + kSelThreads * i;
    sv[i] = 4 * f < a.nsub ? sm4[f] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
  }
  if (warp == 0) {
    const float th = kQ36 ? draft_theta_tight(a, row, k) : draft_theta(a, row, k);
    if (lane == 0) {
      sh.theta = th;
      sh.count = 0;
    }
  }
  __syncthreads();
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  for (int attempt = 0;; ++attempt) {
  const float theta = sh.theta;
  mark(a, 3);

  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < kSmPer; ++i) {
    const float v[4] = {sv[i].x, sv[i].y, sv[i].z, sv[i].w};
#pragma unroll
    for (int c = 0; c < 4; ++c) m |= uint32_t(v[c] >= theta && v[c] > -INFINITY) << (4 * i + c);
  }
  int* slist = reinterpret_cast<int*>(dyn + kDynHist) + warp * kWarpSubCap;
  int ns;
  int pos = warp_excl_scan(__popc(m), ns);
  bool over = ns > kWarpSubCap;
  if (!over)
    for (uint32_t b = m; b; b &= b - 1) {
      const int e = __ffs(b) - 1;
      slist[pos++] = 4 * (threadIdx.x + kSelThreads * (e >> 2)) + (e & 3);
    }
  __syncwarp();
  mark(a, 11);

  const float x_lo = q.p.temp == 1.0f    ? theta
                     : theta > -INFINITY ? __fmul_rd(nextafterf(theta, -INFINITY), q.p.temp)
                                         : -INFINITY;
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  const uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.output_stride;
  const uint32_t* pbits = a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride;

  auto tok = [](const uint4& w, int e) {
    const uint32_t x = (e & 4) ? ((e & 2) ? w.w : w.z) : ((e & 2) ? w.y : w.x);
    return __uint_as_float((e & 1) ? (x & 0xffff0000u) : (x << 16));
  };
  constexpr int kBatch = kQ36 ? 64 : kSubBatch;
  for (int b0 = 0; !over && b0 < ns; b0 += kBatch) {
    constexpr int kU = kBatch / 8;
    int t0[kU];
    uint4 raw[kU];
    uint32_t ow[kU], pw[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int si = b0 + 8 * u + (lane >> 2);
      t0[u] = si < ns ? slist[si] * kSub + (lane & 3) * 8 : a.vocab;
      const bool in = t0[u] < a.vocab;
      raw[u] = in ? *reinterpret_cast<const uint4*>(L + t0[u]) : make_uint4(0u, 0u, 0u, 0u);
      ow[u] = in && q.p.use_pen ? obits[t0[u] >> 5] : 0u;
      pw[u] = in && q.p.use_rep ? pbits[t0[u] >> 5] : 0u;
    }

    uint32_t om[kU], pm[kU], hit[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      om[u] = (ow[u] >> (t0[u] & 31)) & 0xFFu;
      pm[u] = (pw[u] >> (t0[u] & 31)) & 0xFFu;
    }
    for (int d = 0; d < j; ++d) {
      const int dv = q.drafts[d];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint32_t off = uint32_t(dv - t0[u]);
        if (off < 8) om[u] |= 1u << off;
      }
    }
    int cnt = 0;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      uint32_t pass = 0;
      if (t0[u] < a.vocab) {
        const uint32_t w[4] = {raw[u].x, raw[u].y, raw[u].z, raw[u].w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          pass |= (uint32_t(__uint_as_float(w[i] << 16) >= x_lo) |
                   (uint32_t(__uint_as_float(w[i] & 0xffff0000u) >= x_lo) << 1))
                  << (2 * i);
        pass |= om[u] | pm[u];
      }
      hit[u] = 0;
      for (uint32_t b = pass; b; b &= b - 1) {
        const int e = __ffs(b) - 1;
        const float v = process(tok(raw[u], e), (om[u] >> e) & 1u, (pm[u] >> e) & 1u, q.p);
        if (v >= theta && v > -INFINITY) hit[u] |= 1u << e;
      }
      cnt += __popc(hit[u]);
    }
    int tot;
    pos = warp_excl_scan(cnt, tot);
    int base = 0;
    if (lane == 0 && tot > 0) base = atomicAdd(&sh.count, tot);
    base = __shfl_sync(0xffffffffu, base, 0);
    over = base + tot > (attempt > 0 ? kSelThreads : kDraftCandCap);
    if (over) break;
    pos += base;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      for (uint32_t b = hit[u]; b; b &= b - 1) {
        const int e = __ffs(b) - 1;
        cand[pos++] = key50(process(tok(raw[u], e), (om[u] >> e) & 1u, (pm[u] >> e) & 1u, q.p), t0[u] + e);
      }
    }
  }
  mark(a, 12);
  if (!__syncthreads_or(over)) break;
  if (kQ36 || !kRetry || attempt > 0) return false;
  if (warp == 0) {
    const float th = draft_theta_tight(a, row, k);
    if (lane == 0) {
      sh.theta = th;
      sh.count = 0;
    }
  }
  __syncthreads();
  }
  mark(a, 4);

  static_assert(kDraftCandCap <= kSelThreads, "one candidate per thread");
  const int n = sh.count;
  if (int(threadIdx.x) < n) {
    const uint64_t key = cand[threadIdx.x];
    int rk = 0;
#pragma unroll 4
    for (int l = 0; l < n; ++l) rk += cand[l] > key;
    if (rk < k) sh.sorted[rk] = key;
  }
  __syncthreads();
  nv = min(k, n);
  return true;
}

template <bool kQ36 = false, bool kRetry = false>
__device__ bool draft_topk(const Args& a, const Req& q, int j, int r, SelShared& sh, uint8_t* dyn) {
  int nv;
  if (!small_topk<kQ36, kRetry>(a, q, j, sh, dyn, nv)) return false;
  if (threadIdx.x >= 32) {
    rider_copy(a, r);
    return true;
  }
  mark(a, 5);
  fast_topp(nv, q.p.top_p, sh);
  mark(a, 6);
  __syncwarp();
  draft_emit(a, q, j, r, kFast, 0, sh.i0, sh);
  mark(a, 7);
  return true;
}

__device__ bool draft_topk_fast(const Args& a, const Req& q, int j, int r, SelShared& sh, uint8_t* dyn) {
  if (a.nsub & 3) return false;
  const int row = q.start + j, k = q.p.top_k, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float4* sm4 = reinterpret_cast<const float4*>(a.submax + int64_t(row) * a.nsub);
  float4 sv[kSmPer];
#pragma unroll
  for (int i = 0; i < kSmPer; ++i) {
    const int f = threadIdx.x + kSelThreads * i;
    sv[i] = 4 * f < a.nsub ? sm4[f] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
  }
  if (warp == 0) {
    const float th = draft_theta(a, row, k);
    if (lane == 0) {
      sh.theta = th;
      sh.count = 0;
    }
  }
  __syncthreads();
  const float theta = sh.theta;
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < kSmPer; ++i) {
    const float v[4] = {sv[i].x, sv[i].y, sv[i].z, sv[i].w};
#pragma unroll
    for (int c = 0; c < 4; ++c) m |= uint32_t(v[c] >= theta && v[c] > -INFINITY) << (4 * i + c);
  }
  int* slist = reinterpret_cast<int*>(dyn + kDynHist) + warp * kWarpSubCap;
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  int ns;
  int pos = warp_excl_scan(__popc(m), ns);
  bool over = ns > kWarpSubCap;
  if (!over)
    for (uint32_t b = m; b; b &= b - 1) {
      const int e = __ffs(b) - 1;
      slist[pos++] = 4 * (threadIdx.x + kSelThreads * (e >> 2)) + (e & 3);
    }
  __syncwarp();
  const float x_lo = q.p.temp == 1.0f    ? theta
                     : theta > -INFINITY ? __fmul_rd(nextafterf(theta, -INFINITY), q.p.temp)
                                         : -INFINITY;
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  const uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.output_stride;
  const uint32_t* pbits = a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride;
  auto tok = [](const uint4& w, int e) {
    const uint32_t x = (e & 4) ? ((e & 2) ? w.w : w.z) : ((e & 2) ? w.y : w.x);
    return __uint_as_float((e & 1) ? (x & 0xffff0000u) : (x << 16));
  };
  constexpr int kWarpSubBatch = 64;
  for (int b0 = 0; !over && b0 < ns; b0 += kWarpSubBatch) {
    constexpr int kU = kWarpSubBatch / 8;
    int t0[kU];
    uint4 raw[kU];
    uint32_t ow[kU], pw[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int si = b0 + 8 * u + (lane >> 2);
      t0[u] = si < ns ? slist[si] * kSub + (lane & 3) * 8 : a.vocab;
      const bool in = t0[u] < a.vocab;
      raw[u] = in ? *reinterpret_cast<const uint4*>(L + t0[u]) : make_uint4(0u, 0u, 0u, 0u);
      ow[u] = in && q.p.use_pen ? obits[t0[u] >> 5] : 0u;
      pw[u] = in && q.p.use_rep ? pbits[t0[u] >> 5] : 0u;
    }
    uint32_t om[kU], pm[kU], hit[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      om[u] = (ow[u] >> (t0[u] & 31)) & 0xFFu;
      pm[u] = (pw[u] >> (t0[u] & 31)) & 0xFFu;
    }
    for (int d = 0; d < j; ++d) {
      const int dv = q.drafts[d];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint32_t off = uint32_t(dv - t0[u]);
        if (off < 8) om[u] |= 1u << off;
      }
    }
    int cnt = 0;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      uint32_t pass = 0;
      if (t0[u] < a.vocab) {
        const uint32_t w[4] = {raw[u].x, raw[u].y, raw[u].z, raw[u].w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          pass |= (uint32_t(__uint_as_float(w[i] << 16) >= x_lo) |
                   (uint32_t(__uint_as_float(w[i] & 0xffff0000u) >= x_lo) << 1))
                  << (2 * i);
        pass |= om[u] | pm[u];
      }
      hit[u] = 0;
      for (uint32_t b = pass; b; b &= b - 1) {
        const int e = __ffs(b) - 1;
        const float v = process(tok(raw[u], e), (om[u] >> e) & 1u, (pm[u] >> e) & 1u, q.p);
        if (v >= theta && v > -INFINITY) hit[u] |= 1u << e;
      }
      cnt += __popc(hit[u]);
    }
    int tot;
    pos = warp_excl_scan(cnt, tot);
    int base = 0;
    if (lane == 0 && tot > 0) base = atomicAdd(&sh.count, tot);
    base = __shfl_sync(0xffffffffu, base, 0);
    over = base + tot > kDraftCandCap;
    if (over) break;
    pos += base;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      for (uint32_t b = hit[u]; b; b &= b - 1) {
        const int e = __ffs(b) - 1;
        cand[pos++] = key50(process(tok(raw[u], e), (om[u] >> e) & 1u, (pm[u] >> e) & 1u, q.p), t0[u] + e);
      }
    }
  }
  if (__syncthreads_or(over)) return false;
  if (warp != 0) {
    rider_copy(a, r);
    return true;
  }
  const int n = sh.count;
  for (int i = lane; i < n; i += 32) {
    const uint64_t key = cand[i];
    int rk = 0;
    for (int l = 0; l < n; ++l) rk += cand[l] > key;
    if (rk < k) sh.sorted[rk] = key;
  }
  __syncwarp();
  fast_topp(min(k, n), q.p.top_p, sh);
  __syncwarp();
  draft_emit(a, q, j, r, kFast, 0, sh.i0, sh);
  return true;
}

struct FinShared {
  float redv[kSelThreads / 32];
  int redi[kSelThreads / 32];
  int x;
  double z;
  int ipiv;
  float w[kMaxSlices], cw[kMaxSlices];
  float rn[kMaxSlices * kProp];
  uint64_t pk[kProp];
  double above[kProp];
};
static_assert(sizeof(FinShared) <= kSelDynSmem, "row scratch fits select's dynamic shared memory");
static_assert(kSelThreads / 32 == kProp, "proposal rounds: one proposal per warp");

__device__ void row_sample(const Args& a, const Req& q, int j, int np, int x0, FinShared& fs) {
  const int lane = threadIdx.x & 31, row = q.start + j;
  int x = x0;
  if (np > 0) {
    double acc[kProp + 1];
#pragma unroll
    for (int i = 0; i <= kProp; ++i) acc[i] = 0.0;
    for (int s = lane; s < a.nsl; s += 32) {
      const float* o = a.rsum + (int64_t(row) * a.nsl + s) * (kProp + 1);
#pragma unroll
      for (int i = 0; i <= kProp; ++i)
        if (i <= np) acc[i] += o[i];
    }
#pragma unroll
    for (int i = 0; i <= kProp; ++i)
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], o);
    const double target = double(q.p.top_p) * acc[0];
    const uint64_t* pk = a.prop + int64_t(row) * kProp;
    int pick = -1, ip = 0;
#pragma unroll
    for (int i = 0; i < kProp; ++i) {
      if (i < np && pick < 0 && acc[1 + i] < target) pick = i;
      if (i < np && pk[i] > pk[ip]) ip = i;
    }
    x = pick >= 0 ? key_id(pk[pick]) : -2;
    if (lane == 0) {
      fs.z = acc[0];
      fs.ipiv = ip;
    }
  }
  if (lane == 0) fs.x = x;
}

__device__ __noinline__ void topp_rounds(const Args& a, const Req& q, int j, float ref, int argmax, FinShared& fs) {
  const int row = q.start + j, nsl = a.nsl, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float it = inv_temp(q.p);
  const double target = double(q.p.top_p) * fs.z;
  uint64_t pivot = a.prop[int64_t(row) * kProp + fs.ipiv];
  for (int s = threadIdx.x; s < nsl; s += blockDim.x)
    fs.w[s] = a.rsum[(int64_t(row) * nsl + s) * (kProp + 1) + 1 + fs.ipiv];
  for (int round = 2;; ++round) {
    __syncthreads();
    if (threadIdx.x < 32) warp_prefix(fs.w, fs.cw, nsl);
    __syncthreads();
    const uint64_t key =
        draw_one(a, q, j, fs.w, fs.cw, nsl, pivot, ref, prop_uniform(q.p.seed, q.pos0 + j, uint32_t(round), warp));
    if (lane == 0) fs.pk[warp] = key;
    __syncthreads();
    for (int s = warp; s < nsl; s += kSelThreads / 32)
      topp_slice<kProp, false>(a, q, j, s, fs.pk, kProp, ref, it, fs.rn + s * kProp);
    __syncthreads();
    double sacc = 0.0;
    for (int s = lane; s < nsl; s += 32) sacc += fs.rn[s * kProp + warp];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sacc += __shfl_xor_sync(0xffffffffu, sacc, o);
    if (lane == 0) fs.above[warp] = sacc;
    __syncthreads();
    int pick = -1, im = 0;
    for (int i = 0; i < kProp; ++i) {
      if (pick < 0 && fs.pk[i] > pivot && fs.above[i] < target) pick = i;
      if (fs.pk[i] > fs.pk[im]) im = i;
    }

    if (pick >= 0 || round >= kMaxRounds) {
      if (threadIdx.x == 0) fs.x = pick >= 0 ? key_id(fs.pk[pick]) : argmax;
      __syncthreads();
      return;
    }
    if (fs.pk[im] > pivot) pivot = fs.pk[im];
    for (int s = threadIdx.x; s < nsl; s += blockDim.x) fs.w[s] = fs.rn[s * kProp + im];
  }
}

__device__ __noinline__ int row_x(const Args& a, const Req& q, int j, int nprop, int sample, float ref, int argmax,
                                  uint8_t* dyn) {
  FinShared& fs = *reinterpret_cast<FinShared*>(dyn);
  const int row = q.start + j;
  if (nprop > 0) {
    __syncthreads();
    const float it = inv_temp(q.p);
    const uint64_t* pk = a.prop + int64_t(row) * kProp;
    for (int s = threadIdx.x >> 5; s < a.nsl; s += blockDim.x / 32) {
      float* out = a.rsum + (int64_t(row) * a.nsl + s) * (kProp + 1);
      if (nprop <= 4)
        topp_slice<4, true>(a, q, j, s, pk, nprop, ref, it, out);
      else
        topp_slice<kProp, true>(a, q, j, s, pk, nprop, ref, it, out);
    }
    __syncthreads();
  }
  if (threadIdx.x < 32) row_sample(a, q, j, nprop, sample, fs);
  __syncthreads();
  if (fs.x == -2) topp_rounds(a, q, j, ref, argmax, fs);
  return fs.x;
}

__device__ int fast_residual(const Args& a, const Req& q, int j, int nsurv, bool in_sh, const SelShared& sh, float lse,
                             int n, int law_id, float law_lq, int excl) {
  const int lane = threadIdx.x & 31, row = q.start + j;
  const uint32_t hp = mm_prefix(q.p.seed, q.pos0 + j);
  float best = -INFINITY;
  int barg = INT_MAX;
  for (int b = 0; b < nsurv; b += 32) {
    const int i = b + lane;
    int id = -1;
    float v = -INFINITY;
    if (i < nsurv) {
      if (in_sh) {
        id = key_id(sh.sorted[i]);
        v = key_val(sh.sorted[i]);
      } else {
        id = a.surv_id[int64_t(row) * kExactK + i];
        v = a.surv_val[int64_t(row) * kExactK + i];
      }
    }
    for (int s = 0; s < n; ++s) {
      const int sid = __shfl_sync(0xffffffffu, law_id, s);
      const float slq = __shfl_sync(0xffffffffu, law_lq, s);
      if (sid == id) v = resid(v, lse, slq);
    }
    if (i < nsurv && id != excl && v != -INFINITY) {
      const float g = v + gumbel(hp, id);
      if (better(g, id, best, barg)) {
        best = g;
        barg = id;
      }
    }
  }
  warp_argmax(best, barg);
  return best > -INFINITY ? barg : -1;
}

__device__ __noinline__ int general_residual(const Args& a, const Req& q, int j, uint64_t thr, float lse, float rowmax,
                                             int argmax, int n, int excl, SelShared& sh) {
  const int row = q.start + j;

  auto in_s = [&](int id) {
    bool hit = false;
    for (int i = 0; i < n; ++i) hit |= sh.law_id[i] == id;
    return hit;
  };
  const float floor = (argmax < 0 || excl == argmax || in_s(argmax)) ? -INFINITY : rowmax - kGumbelSkip;
  const uint32_t hp = mm_prefix(q.p.seed, q.pos0 + j);
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  float best = -INFINITY;
  int barg = INT_MAX;
  for (int t0 = threadIdx.x * 8; t0 < a.vocab; t0 += blockDim.x * 8) {
    float x[8];
    load8(L + t0, x);
    uint32_t om, pm;
    bits8(a, q, j, t0, om, pm);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int id = t0 + e;
      const float v = process(x[e], (om >> e) & 1u, (pm >> e) & 1u, q.p);
      if (v == -INFINITY || v < floor || id == excl || key50(v, id) < thr) continue;
      const float g = v + gumbel(hp, id);
      if (better(g, id, best, barg) && !(n > 0 && in_s(id))) {
        best = g;
        barg = id;
      }
    }
  }
  if (int(threadIdx.x) < n) {
    const int id = sh.law_id[threadIdx.x];
    if (id >= 0 && id < a.vocab) {
      float v = process_one(a, q, j, id);
      if (v > -INFINITY && key50(v, id) >= thr) {
        v = resid(v, lse, sh.law_lq[threadIdx.x]);
        const float g = v + gumbel(hp, id);
        if (v > -INFINITY && better(g, id, best, barg)) {
          best = g;
          barg = id;
        }
      }
    }
  }
  block_argmax(best, barg, sh.redv, sh.redi);
  return best > -INFINITY ? barg : -1;
}

template <bool kDraft, int kMinBlocks, bool kQ36 = false, bool kRetry = false>
__global__ void __launch_bounds__(kSelThreads, kMinBlocks) select_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) uint8_t dyn[];
  __shared__ SelShared sh;
  constexpr bool draft = kDraft;
  span_start(a, 2);
  const SpanEnd span_end{a, 3};
  mark(a, 0);
  const int r = blockIdx.x, j = draft ? draft_pass_of(a) : int(blockIdx.y);

  Req q;
  const bool ok = load_req(a, r, q, draft ? j : -1);

  int law_n = 0, law_id = -1;
  float law_lq = 0.0f;
  if (!draft && ok && j < q.n - 1 && threadIdx.x < 32 && a.dq.n && j < a.dq.max_drafts &&
      q.slot < a.dq.num_slots) {
    const int64_t rec = int64_t(q.slot) * a.dq.max_drafts + j;
    const int n = __ldcg(a.dq.n + rec);
    const float lse = __ldcg(a.dq.lse + rec);
    const int id = __ldcg(a.dq.id + rec * kDraftK + threadIdx.x);
    const float val = __ldcg(a.dq.val + rec * kDraftK + threadIdx.x);
    if (n >= 1 && n <= kDraftK) {
      law_n = n;
      law_id = id;
      law_lq = ((q.p.temp != 0.0f && q.p.temp != 1.0f) ? __fdiv_rn(val, q.p.temp) : val) - lse;
    }
  }

  const bool prefill =
      !draft && ok && threadIdx.x == 0 && a.seq_lens && __ldcg(a.seq_lens + r) < __ldcg(a.prefill_len + q.slot);
  mark(a, 1);
  q36k::pdl_wait_trigger();
  mark(a, 2);
  if (!draft && !ok && j == 0 && threadIdx.x == 0) {
    a.num_out[r] = 0;
    if (a.num_rej) a.num_rej[r] = 0;
  }
  if (!ok || j >= q.n) {
    if (draft && threadIdx.x == 0) a.draft_out[int64_t(r) * a.ld_dout] = 0;
    if (draft && a.adv.step >= 0 && threadIdx.x < 32) adv_emit(a, r, 0);
    return;
  }
  if (draft) {
    if (q.p.mode != kFast) {
      if (threadIdx.x < 32) draft_greedy(a, q, j, r, sh);
      else rider_copy(a, r);
      return;
    }
    if constexpr (kMinBlocks == 1 && !kQ36 && !kRetry) {
      if (draft_topk_fast(a, q, j, r, sh, dyn)) return;
    } else {
      if (draft_topk<kQ36, kRetry>(a, q, j, r, sh, dyn)) return;
    }
  }
  const int row = q.start + j;
  int mode = q.p.mode;
  float rowmax = -INFINITY, rowmax_u = -INFINITY, lse = -INFINITY;
  int arg = -1;
  uint64_t thr = 0;
  int nsurv = 0, sample = -1, nprop = 0;
  bool surv_in_sh = false;
  if (mode == kFast) {
    const bool small = q.p.top_k <= kFastK;
    uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
    int nv = 0, n = 0;
    uint64_t K = 0;

    bool ok = small && !draft && q.p.top_k <= kDraftK && small_topk(a, q, j, sh, dyn, nv);
    if (!ok && small) ok = fast_topk(a, q, j, sh, dyn, nv);
    const bool sorted = ok;
    if (!ok) ok = exact_topk(a, q, j, sh, dyn, n, K, nv);
    if (ok && small) {
      surv_in_sh = true;
      if (!sorted) {
        compact_ge(cand, n, K, sh.sorted, sh);
        sort_cand(sh.sorted, nv, sh);
      }
      fast_topp(nv, q.p.top_p, sh);
      __syncthreads();
      nsurv = sh.i0;
      lse = sh.f0;
      thr = nsurv > 0 ? sh.sorted[nsurv - 1] : ~uint64_t(0);
      mark(a, 7);
      if (nsurv > 0) {
        rowmax = key_val(sh.sorted[0]);
        arg = key_id(sh.sorted[0]);
      }
    } else if (ok) {
      topp_large(a, row, cand, n, K, q.p.top_p, sh, dyn);
      nsurv = sh.i0;
      lse = sh.f0;
      thr = sh.cut;
      if (nsurv > 0) {
        rowmax = sh.theta;
        arg = sh.count;
      }
    } else {
      mode = kGeneral;
      float m = -INFINITY;
      int i0 = INT_MAX;
      for (int g = threadIdx.x; g < a.ngrp; g += blockDim.x) m = fmaxf(m, a.gmax[int64_t(row) * a.ngrp + g]);
      block_argmax(m, i0, sh.redv, sh.redi);
      rowmax = m;
    }
  } else {

    float m = -INFINITY;
    int i0 = INT_MAX;
    for (int s = threadIdx.x; s < a.nsl; s += blockDim.x) {
      const float v = a.wmax[int64_t(row) * a.nsl + s];
      const int i = a.warg[int64_t(row) * a.nsl + s];
      if (better(v, i, m, i0)) {
        m = v;
        i0 = i;
      }
    }
    block_argmax(m, i0, sh.redv, sh.redi);
    rowmax_u = m;
    rowmax = temper(m, q.p);
    arg = m > -INFINITY ? i0 : 0;
  }
  if (draft) {
    draft_emit(a, q, j, r, mode, arg, nsurv, sh);
    rider_copy(a, r);
    return;
  }
  if (mode == kGeneral) {
    const bool k_on = q.p.top_k > 0 && q.p.top_k < a.vocab;
    const Cut c = general_cut(a, q, j, k_on, q.p.top_k, q.p.top_p < 1.0f, q.p.top_p, rowmax, sh, dyn);
    thr = c.key;
    lse = c.mass_ge > 0 ? rowmax + float(log(double(c.mass_ge) / double(kMassScale))) : -INFINITY;
  } else if ((mode == kAll || mode == kTopP) && rowmax_u > -INFINITY) {

    float* w = reinterpret_cast<float*>(dyn);
    float* cw = w + kMaxSlices;
    const float it = inv_temp(q.p);
    for (int s = threadIdx.x; s < a.nsl; s += blockDim.x) {
      const float wm = a.wmax[int64_t(row) * a.nsl + s];
      w[s] = wm > -INFINITY ? a.wsum[int64_t(row) * a.nsl + s] * __expf((wm - rowmax_u) * it) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < 32) warp_prefix(w, cw, a.nsl);
    __syncthreads();
    nprop = mode == kAll ? 1 : (q.p.top_p >= 0.9f ? 4 : kProp);
    const int warp = threadIdx.x >> 5;
    if (warp < nprop) {
      const uint64_t key = draw_one(a, q, j, w, cw, a.nsl, 0, rowmax_u, prop_uniform(q.p.seed, q.pos0 + j, 1, warp));
      if ((threadIdx.x & 31) == 0) a.prop[int64_t(row) * kProp + warp] = key;
      if (mode == kAll) sample = key_id(key);
    }
    if (mode == kAll) nprop = 0;
  }

  const bool has_d = j < q.n - 1;
  const int d = has_d ? q.drafts[j] : -1;
  int acc = 0, qn = 0;
  if (threadIdx.x < 32 && has_d && (mode == kGreedy || mode == kFast || mode == kGeneral)) {
    const int lane = threadIdx.x;
    if (mode == kGreedy) {
      acc = arg == d;
    } else if (d >= 0 && d < a.vocab) {

      const unsigned hit = __ballot_sync(0xffffffffu, lane < law_n && law_id == d);
      float lqd = 0.0f;
      if (hit) {
        lqd = __shfl_sync(0xffffffffu, law_lq, 31 - __clz(hit));
        qn = law_n;
      }

      float v = -INFINITY;
      bool in = false;
      if (surv_in_sh) {
        int found = -1;
        for (int i = lane; i < nsurv; i += 32)
          if (key_id(sh.sorted[i]) == d) found = i;
        const unsigned fm = __ballot_sync(0xffffffffu, found >= 0);
        if (fm) {
          v = key_val(sh.sorted[__shfl_sync(0xffffffffu, found, __ffs(fm) - 1)]);
          in = true;
        }
      } else {
        v = process_one(a, q, j, d);
        in = v > -INFINITY && key50(v, d) >= thr;
      }
      if (in) {
        const float u = philox_uniform(q.p.seed, q.pos0 + j);
        acc = (v - lse) - lqd > logf(u) + 0.0f;
      }
    }
  }
  mark(a, 5);

  const int argmax = rowmax > -INFINITY ? arg : 0;
  int token = max(argmax, 0);
  if (mode == kAll || mode == kTopP) {
    const int x = row_x(a, q, j, nprop, sample, rowmax_u, max(argmax, 0), dyn);
    acc = has_d && x >= 0 && x == d;
    token = max(x, 0);
  } else if (mode == kFast) {
    if (threadIdx.x < 32 && !acc) {
      const int t = fast_residual(a, q, j, nsurv, surv_in_sh, sh, lse, qn, law_id, law_lq,
                                  has_d && qn == 0 ? d : -1);
      if (t >= 0) token = t;
    }
  } else if (mode == kGeneral) {
    if (threadIdx.x < 32) {
      sh.law_id[threadIdx.x] = int(threadIdx.x) < qn ? law_id : -1;
      sh.law_lq[threadIdx.x] = law_lq;
      if (threadIdx.x == 0) {
        sh.accept = acc;
        sh.i0 = qn;
      }
    }
    __syncthreads();
    if (!sh.accept) {
      const int n = sh.i0;
      const int t = general_residual(a, q, j, thr, lse, rowmax, argmax, n, has_d && n == 0 ? d : -1, sh);
      if (t >= 0) token = t;
    }
  }
  mark(a, 6);
  if (threadIdx.x == 0) {
    a.out_tokens[int64_t(r) * a.ld_out + j] = acc ? d : token;
    if (prefill) {
      if (j == 0) a.num_out[r] = 0;
    } else if (!acc) {
      atomicMin(a.num_out + r, j + 1);
      if (a.num_rej) atomicMax(a.num_rej + r, q.n - 1 - j);
    }
  }
}

template __global__ void select_kernel<true, 1>(const __grid_constant__ Args);
template __global__ void select_kernel<true, 2>(const __grid_constant__ Args);
template __global__ void select_kernel<true, 1, true>(const __grid_constant__ Args);
template __global__ void select_kernel<true, 2, false, true>(const __grid_constant__ Args);
template __global__ void select_kernel<false, 1>(const __grid_constant__ Args);
template __global__ void select_kernel<false, 2>(const __grid_constant__ Args);
template __global__ void select_kernel<false, 3>(const __grid_constant__ Args);
template __global__ void select_kernel<false, 4>(const __grid_constant__ Args);

struct WorkspaceLayout {
  size_t wmax, warg, wsum, submax, gmax, surv_val, surv_id, rsum, prop, total;
};

size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

WorkspaceLayout workspace_layout(int64_t rows, int vocab) {
  const int64_t nsl = (vocab + kSlice - 1) / kSlice;
  const int64_t nsub = (vocab + kSub - 1) / kSub;
  const int64_t ngrp = (vocab + kGrp - 1) / kGrp;
  WorkspaceLayout l{};
  size_t offset = 0;
  auto take = [&](size_t bytes) {
    const size_t at = offset;
    offset += align256(bytes);
    return at;
  };
  l.wmax = take(rows * nsl * 4);
  l.warg = take(rows * nsl * 4);
  l.wsum = take(rows * nsl * 4);
  l.submax = take(rows * nsub * 4);
  l.gmax = take(rows * ngrp * 4);
  l.surv_val = take(rows * kExactK * 4);
  l.surv_id = take(rows * kExactK * 4);
  l.rsum = take(rows * nsl * (kProp + 1) * 4);
  l.prop = take(rows * kProp * 8);
  l.total = offset;
  return l;
}

bool timing_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("Q36_SAMPLE_TIMING");
    return s != nullptr && s[0] == '1';
  }();
  return on;
}

Args base_args(const Q36SampleLaunchArgs& in, void* workspace) {
  const int rows = in.num_rows;
  const auto l = workspace_layout(rows, in.vocab);
  auto at = [&](size_t offset) { return static_cast<char*>(workspace) + offset; };
  Args a{};
  a.logits = static_cast<const __nv_bfloat16*>(in.logits);
  a.ld = in.logits_stride;
  a.vocab = in.vocab;
  a.num_reqs = in.num_reqs;
  a.num_rows = rows;
  a.max_rows = in.max_rows;
  a.nch = (in.vocab + kChunk - 1) / kChunk;
  a.nsl = (in.vocab + kSlice - 1) / kSlice;
  a.nsub = (in.vocab + kSub - 1) / kSub;
  a.ngrp = (in.vocab + kGrp - 1) / kGrp;
  a.cu_rows = in.cu_rows;
  a.row_slot = in.row_slot;
  a.row_pos = in.row_pos;
  a.slots = in.slots;
  a.kv_lens = in.positions;
  a.drafts = in.drafts;
  a.drafts32 = in.drafts32;
  a.ld_drafts = in.draft_stride;
  a.ld_dstep = in.draft_row_stride;
  a.draft = in.draft_step != nullptr;
  a.draft_step = in.draft_step;
  a.seq_lens = in.seq_lens;
  a.prefill_len = in.prefill_len;
  a.tok_ids = in.tok_ids;
  a.tok_pos = in.tok_pos;
  a.logit_idx = in.logit_idx;
  a.num_rej = in.num_rejected;
  a.dq = {in.q_n, in.q_ids, in.q_val, in.q_lse, in.q_num_steps, in.max_slots};
  a.st = {in.temperature, in.top_k, in.top_p, in.presence_penalty,
          in.repetition_penalty, reinterpret_cast<const uint64_t*>(in.seeds),
          reinterpret_cast<const uint32_t*>(in.prompt_bits), reinterpret_cast<const uint32_t*>(in.output_bits),
          in.prompt_stride, in.output_stride, in.max_slots, in.vocab};
  a.wmax = reinterpret_cast<float*>(at(l.wmax));
  a.warg = reinterpret_cast<int32_t*>(at(l.warg));
  a.wsum = reinterpret_cast<float*>(at(l.wsum));
  a.submax = reinterpret_cast<float*>(at(l.submax));
  a.gmax = reinterpret_cast<float*>(at(l.gmax));
  a.surv_val = reinterpret_cast<float*>(at(l.surv_val));
  a.surv_id = reinterpret_cast<int32_t*>(at(l.surv_id));
  a.rsum = reinterpret_cast<float*>(at(l.rsum));
  a.prop = reinterpret_cast<uint64_t*>(at(l.prop));
  a.out_tokens = in.sampled;
  a.ld_out = in.max_rows;
  a.num_out = in.num_sampled;
  a.draft_out = in.draft_out;
  a.ld_dout = in.draft_out_stride > 0 ? in.draft_out_stride : 1;
  a.rider_src = in.rider_src;
  a.rider_src_ld = in.rider_src_ld;
  a.rider_dst = in.rider_dst;
  a.rider_dst_ld = in.rider_dst_ld;
  a.rider_h = in.rider_h;
  a.rider_req = in.rider_req;
  a.rider_req_ld = in.rider_req_ld;
  a.timing = timing_enabled();
  a.adv = in.adv;
  if (!in.draft_step) a.adv.step = -1;
  return a;
}

void set_shared_limits() {
  static bool done = [] {
    for (const void* k : {reinterpret_cast<const void*>(select_kernel<true, 1>),
                          reinterpret_cast<const void*>(select_kernel<true, 2>),
                          reinterpret_cast<const void*>(select_kernel<true, 1, true>),
                          reinterpret_cast<const void*>(select_kernel<true, 2, false, true>),
                          reinterpret_cast<const void*>(select_kernel<false, 1>),
                          reinterpret_cast<const void*>(select_kernel<false, 2>),
                          reinterpret_cast<const void*>(select_kernel<false, 3>),
                          reinterpret_cast<const void*>(select_kernel<false, 4>)})
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSelDynSmem);
    return true;
  }();
  (void)done;
}

int sm_count() {
  static const int n = [] {
    int dev = 0, v = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
    return v;
  }();
  return n;
}

template <typename Kernel>
cudaError_t launch(Kernel kernel, dim3 grid, unsigned block, size_t smem, cudaStream_t stream, bool pdl,
                   const Args& a) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, kernel, a);
}

int prep_spl() {
  static const int spl = [] {
    const char* s = std::getenv("Q36_PREP_SPL");
    const int v = s ? std::atoi(s) : 2;
    return v == 1 || v == 4 ? v : 2;
  }();
  return spl;
}

constexpr int kPrepSplMaxRows = 32;

cudaError_t launch_prep(const Args& a, cudaStream_t stream, bool pdl, int prep_mode = 0, int force_spl = 0) {
  const int want = force_spl ? force_spl : a.num_rows <= kPrepSplMaxRows ? (prep_mode >> 4) & 0xF : 0;
  const int spl = want == 1 || want == 2 || want == 4 ? want : prep_spl();
  const bool ride = a.draft && (prep_mode & 1);
  const dim3 grid(std::max(a.num_rows, a.num_reqs), (a.nch + spl - 1) / spl);
  if (ride) {
    if (spl == 1) return launch(prep_kernel<1, true>, grid, kPrepThreads, 0, stream, pdl, a);
    if (spl == 4) return launch(prep_kernel<4, true>, grid, kPrepThreads, 0, stream, pdl, a);
    return launch(prep_kernel<2, true>, grid, kPrepThreads, 0, stream, pdl, a);
  }
  if (spl == 1) return launch(prep_kernel<1>, grid, kPrepThreads, 0, stream, pdl, a);
  if (spl == 4) return launch(prep_kernel<4>, grid, kPrepThreads, 0, stream, pdl, a);
  return launch(prep_kernel<2>, grid, kPrepThreads, 0, stream, pdl, a);
}
}

int q36_sample_kernel_info(Q36SampleKernelInfo* out, int max) {
  const std::pair<const char*, const void*> kernels[] = {
      {"prep_kernel<1>", reinterpret_cast<const void*>(prep_kernel<1>)},
      {"prep_kernel<2>", reinterpret_cast<const void*>(prep_kernel<2>)},
      {"prep_kernel<4>", reinterpret_cast<const void*>(prep_kernel<4>)},
      {"prep_kernel<1,ride>", reinterpret_cast<const void*>(prep_kernel<1, true>)},
      {"prep_kernel<2,ride>", reinterpret_cast<const void*>(prep_kernel<2, true>)},
      {"prep_kernel<4,ride>", reinterpret_cast<const void*>(prep_kernel<4, true>)},
      {"select_kernel<true,1>", reinterpret_cast<const void*>(select_kernel<true, 1>)},
      {"select_kernel<true,2>", reinterpret_cast<const void*>(select_kernel<true, 2>)},
      {"select_kernel<true,1,q36>", reinterpret_cast<const void*>(select_kernel<true, 1, true>)},
      {"select_kernel<true,2,retry>", reinterpret_cast<const void*>(select_kernel<true, 2, false, true>)},
      {"select_kernel<false,1>", reinterpret_cast<const void*>(select_kernel<false, 1>)},
      {"select_kernel<false,2>", reinterpret_cast<const void*>(select_kernel<false, 2>)},
      {"select_kernel<false,3>", reinterpret_cast<const void*>(select_kernel<false, 3>)},
      {"select_kernel<false,4>", reinterpret_cast<const void*>(select_kernel<false, 4>)},
  };
  int n = 0;
  for (const auto& [name, fn] : kernels) {
    if (n == max) break;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) return -1;
    out[n++] = {name, attr.numRegs, int(attr.localSizeBytes), int(attr.sharedSizeBytes)};
  }
  return n;
}

void q36_sample_timing_reset() {
  unsigned long long init[4][16];
  for (int k = 0; k < 4; ++k)
    for (int i = 0; i < 16; ++i) init[k][i] = (k >= 2 && i < 4 && i % 2 == 0) ? ~0ull : 0ull;
  cudaMemcpyToSymbol(q36k::timing, init, sizeof(init));
}

void q36_sample_timing_read(unsigned long long* out) {
  cudaMemcpyFromSymbol(out, q36k::timing, sizeof(unsigned long long) * 4 * 16);
}

size_t q36_sample_workspace_bytes(const Q36SampleLaunchArgs& in) {
  return workspace_layout(in.num_rows, in.vocab).total;
}

static bool lowb_select_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VLLM_Q36_SAMPLER_LOWB_SELECT");
    return s != nullptr && s[0] != '\0' && !(s[0] == '0' && s[1] == '\0');
  }();
  return on;
}

static bool r5_flag(const char* name) {
  const char* s = std::getenv(name);
  if (s == nullptr) return false;
  char v[8] = {0};
  for (int i = 0; i < 7 && s[i]; ++i) v[i] = static_cast<char>(s[i] >= 'A' && s[i] <= 'Z' ? s[i] - 'A' + 'a' : s[i]);
  return !std::strcmp(v, "1") || !std::strcmp(v, "true") || !std::strcmp(v, "yes") || !std::strcmp(v, "on");
}

constexpr int kR5VerifyMaxRows = 48;

static int verify_ctas_per_sm(int64_t ctas) {
  static const int forced = [] {
    const char* s = std::getenv("Q36_VERIFY_CTAS_PER_SM");
    const int v = s ? std::atoi(s) : 0;
    return v >= 1 && v <= 4 ? v : 0;
  }();
  if (forced) return forced;
  const int64_t sms = sm_count();
  if (lowb_select_enabled() && ctas <= sms) return 1;

  if (ctas <= kR5VerifyMaxRows && ctas <= sms && r5_flag("VLLM_Q36_R5_VERIFY_SELECT_ONE")) return 1;
  return ctas <= 2 * sms ? 2 : ctas <= 3 * sms ? 3 : 4;
}

cudaError_t q36_sample_verify_launch(const Q36SampleLaunchArgs& in, void* workspace, cudaStream_t stream) {
  if (in.num_reqs == 0) return cudaSuccess;
  set_shared_limits();
  const Args a = base_args(in, workspace);
  const int prep_mode = (lowb_select_enabled() && a.num_rows <= kPrepSplMaxRows) ? (1 << 4) : 0;
  const int force_spl = (a.num_rows <= kR5VerifyMaxRows && r5_flag("VLLM_Q36_R5_VERIFY_PREP_ONE")) ? 1 : 0;
  const cudaError_t rc = launch_prep(a, stream, in.pdl, prep_mode, force_spl);
  if (rc != cudaSuccess) return rc;
  const dim3 grid(in.num_reqs, in.max_rows);
  switch (verify_ctas_per_sm(int64_t(in.num_reqs) * in.max_rows)) {
    case 1: return launch(select_kernel<false, 1>, grid, kSelThreads, kSelDynSmem, stream, in.pdl, a);
    case 2: return launch(select_kernel<false, 2>, grid, kSelThreads, kSelDynSmem, stream, in.pdl, a);
    case 3: return launch(select_kernel<false, 3>, grid, kSelThreads, kSelDynSmem, stream, in.pdl, a);
    default: return launch(select_kernel<false, 4>, grid, kSelThreads, kSelDynSmem, stream, in.pdl, a);
  }
}

cudaError_t q36_sample_draft_launch(const Q36SampleLaunchArgs& in, void* workspace,
                                    cudaStream_t stream) {
  if (in.num_reqs == 0) return cudaSuccess;
  set_shared_limits();
  const Args a = base_args(in, workspace);

  cudaError_t rc = launch_prep(a, stream, in.pdl, in.prep_mode);
  if (rc != cudaSuccess) return rc;

  if (in.num_rows <= in.draft_q36_max_rows)
    return launch(select_kernel<true, 1, true>, dim3(in.num_reqs), kSelThreads, kSelDynSmem, stream, in.pdl, a);
  if (in.draft_q36_max_rows != 0)
    return launch(select_kernel<true, 2, false, true>, dim3(in.num_reqs), kSelThreads, kSelDynSmem, stream, in.pdl, a);

  if (lowb_select_enabled() && in.num_reqs <= sm_count()) {
    return launch(select_kernel<true, 1>, dim3(in.num_reqs), kSelThreads, kSelDynSmem, stream, in.pdl, a);
  }
  return launch(select_kernel<true, 2>, dim3(in.num_reqs), kSelThreads, kSelDynSmem, stream, in.pdl, a);
}

