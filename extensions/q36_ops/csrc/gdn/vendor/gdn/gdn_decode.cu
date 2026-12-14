#include <cooperative_groups.h>
#include <cuda.h>

#include <type_traits>

#include "../common/pdl.cuh"
#include "../gemm/mxfp8_device.cuh"
#include "gdn_common.cuh"

namespace q36k::gdn {
namespace {

namespace mx = q36k::mxfp8;

using q36k::bar_sync;
using q36k::bulk_load;
using q36k::evict_first_policy;
using q36k::mbar_arrive;
using q36k::mbar_arrive_tx;
using q36k::mbar_expect_tx;
using q36k::mbar_init;
using q36k::mbar_wait;

constexpr int kBaK = 2048;

struct DecodeParams {
  const __nv_bfloat16* qkvz;
  int64_t ld_qkvz;
  const __nv_bfloat16* ba;
  int64_t ld_ba;
  const __nv_bfloat16* xn;
  int64_t ld_xn;
  const __nv_bfloat16* w_ba;
  __nv_bfloat16* out;
  int64_t ld_out;
  uint8_t* xq;
  uint8_t* xsf;
  int64_t q_m;
  const uint8_t* par;
  q36k_gdn_state st;
  q36k_gdn_ckpt ck;
  q36k_gdn_batch b;
  const int32_t* n_commit;
  int32_t* ring_len;
  int nseq;
  int max_q;
  int commit;
  int pdl;
  int fold;
  const int32_t* nseq_dev;

  const int32_t* grid_dev;
};

template <int NP>
__device__ __forceinline__ int clamp_n(int n) {
  return n < 0 ? 0 : (n > NP ? NP : n);
}

__device__ __forceinline__ int ring_slot_of(const q36k_gdn_batch& b, int seq, int slot) {
  return b.rslots != nullptr ? b.rslots[seq] : slot;
}

__device__ __forceinline__ __nv_bfloat16* slot_ring_k(const q36k_gdn_state& st, int slot) {
  return reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(st.pend) + static_cast<int64_t>(slot) * st.pend_stride +
                                          kRingKOff);
}
__device__ __forceinline__ __nv_bfloat16* slot_ring_u(const q36k_gdn_state& st, int slot) {
  return reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(st.pend) + static_cast<int64_t>(slot) * st.pend_stride +
                                          kRingUOff);
}
__device__ __forceinline__ float* slot_ring_d(const q36k_gdn_state& st, int slot) {
  return reinterpret_cast<float*>(static_cast<uint8_t*>(st.pend) + static_cast<int64_t>(slot) * st.pend_stride +
                                  kRingDOff);
}

template <int QL>
__device__ __forceinline__ void quant4_store(const float (&v)[4], uint8_t* xq, uint8_t* xsf, int64_t row, int col) {
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  const uint32_t s = mx::float_to_ue8m0(amax * (1.0f / 448.0f));
  const float inv = mx::ue8m0_to_inv_scale(s);
  const __nv_fp8x2_storage_t lo =
      __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi =
      __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint32_t*>(xq + row * kHV * kD + col) =
      static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  if ((threadIdx.x & 7) == 0) xsf[mx::sf_offset<kL>(row, col / 32, kHV * kD / 32)] = static_cast<uint8_t>(s);
}

template <int QL>
__device__ __forceinline__ void zero_sf_pad(uint8_t* xsf, int64_t q_m, int tid, int nthreads, int block, int nblocks) {
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  constexpr int kKb = kHV * kD / 32;
  constexpr int kKw = kKb / 4;
  const int64_t pad = (QL == 1 ? (q_m + 7) / 8 * 8 : (q_m + 127) / 128 * 128) - q_m;
  for (int64_t i = static_cast<int64_t>(block) * nthreads + tid; i < pad * kKw;
       i += static_cast<int64_t>(nblocks) * nthreads) {
    *reinterpret_cast<uint32_t*>(xsf + mx::sf_offset<kL>(q_m + i / kKw, 4 * (i % kKw), kKb)) = 0u;
  }
}

__device__ __forceinline__ int chan_off(int kh, int s) {
  return s < 2 ? (s * kHK + kh) * kD : (2 * kHK + 2 * kh + s - 2) * kD;
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
      "%3, %4}], [%5], %6;" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* tm, int c0, int c1, int c2, uint32_t src,
                                             uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;" ::"l"(
          reinterpret_cast<uint64_t>(tm)),
      "r"(c0), "r"(c1), "r"(c2), "r"(src), "l"(pol)
      : "memory");
}

__device__ __forceinline__ uint32_t st_off(int r, int q) {
  return static_cast<uint32_t>((q >> 3) * 16384 + r * 128 + (((q & 7) ^ (r & 7)) << 4));
}

__device__ __forceinline__ void ba_load_w(const DecodeParams& p, int kh, int wg, int lane, uint2 (&wv)[16]) {
  const int g = lane >> 2, tq = lane & 3;
  const int wrow = (g & 2 ? kHV : 0) + 2 * kh + (g & 1);
  const __nv_bfloat16* const wa = p.w_ba + static_cast<int64_t>(wrow) * kBaK + 256 * wg + 4 * tq;
#pragma unroll
  for (int s = 0; s < 16; ++s) wv[s] = g < 4 ? __ldg(reinterpret_cast<const uint2*>(wa + 16 * s)) : make_uint2(0u, 0u);
}
__device__ __forceinline__ void ba_load_x(const DecodeParams& p, int bos, int T, int wg, int lane, uint2 (&xv)[16]) {
  const int g = lane >> 2, tq = lane & 3;
  const __nv_bfloat16* const xa = p.xn + static_cast<int64_t>(bos + g) * p.ld_xn + 256 * wg + 4 * tq;
#pragma unroll
  for (int s = 0; s < 16; ++s) xv[s] = g < T ? __ldcg(reinterpret_cast<const uint2*>(xa + 16 * s)) : make_uint2(0u, 0u);
}
__device__ __forceinline__ void ba_mma(const uint2 (&wv)[16], const uint2 (&xv)[16], int wg, int lane,
                                       float (&red)[8][4][8]) {
  const int g = lane >> 2, tq = lane & 3;
  float acc[2][4] = {};
#pragma unroll
  for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint2 a = wv[8 * kg + s], b = xv[8 * kg + s];
      mma_bf16(acc[kg], a.x, 0u, a.y, 0u, b.x, b.y);
    }
  }
  if (g < 4) {
    red[wg][g][2 * tq] = acc[0][0] + acc[1][0];
    red[wg][g][2 * tq + 1] = acc[0][1] + acc[1][1];
  }
}
__device__ __forceinline__ void ba_partials(const DecodeParams& p, int kh, int bos, int T, int wg, int lane,
                                            float (&red)[8][4][8]) {
  uint2 wv[16], xv[16];
  ba_load_w(p, kh, wg, lane, wv);
  ba_load_x(p, bos, T, wg, lane, xv);
  ba_mma(wv, xv, wg, lane, red);
}

constexpr int kGroups = 2;
constexpr int kCW = 8;
constexpr int kPW = 4;
constexpr int kPrepW0 = 1 + kGroups * kCW;
constexpr int kInWarp = kPrepW0 + kPW;
constexpr int kNT = 32 * (kInWarp + 1);
constexpr int kUnitCh = 4 * kD;
constexpr int kBarPrep = 1 + kGroups;
constexpr int kStageBytes = 32768;
constexpr int kStages = 3;
constexpr int kStCycle = kStages % kGroups == 0 ? kStages : kStages * kGroups;
constexpr int kInBuf = 2;
constexpr int kOS = 3;
constexpr int kTP = kD + 8;
constexpr int kOP = kD + 8;

static_assert(kCW % 4 == 0, "P1 conv groups");
static_assert(kParDtb == kParNegA + kHV * 4 && kParNegA % 16 == 0, "gate params");
static_assert(kReplayCap == 16, "ReplaySSM CAP=16 single-tile fast path");

struct RInHdr {
  int active, h, T, bos, slot, flush, dst_off, jb;
  int cdst, m_ckpt, n_com, pad;
};
static_assert(sizeof(RInHdr) <= 64, "RInHdr fits 64B");

template <int MQ>
struct Lay {
  static_assert(MQ >= 1 && MQ <= kMaxQ, "MQ range");
  static constexpr int kCap = kReplayCap;
  static constexpr int kTabRows = 8 + MQ;
  static constexpr int kTabBytes = kTabRows * kTP * 2;

  static constexpr int kInHdr = 0;
  static constexpr int kInX = 64;
  static constexpr int kInW = kInX + MQ * kUnitCh * 2;
  static constexpr int kInBa = kInW + 3 * kUnitCh * 2;
  static constexpr int kInGP = kInBa + MQ * Q36K_GDN_BA_DIM * 2;
  static constexpr int kInKRec = (kInGP + 2 * kHV * 4 + 15) / 16 * 16;
  static constexpr int kInDRec = kInKRec + kCap * kD * 2;
  static constexpr int kInBytes = (kInDRec + 2 * kCap * 4 + 15) / 16 * 16;

  static constexpr int kIV = 0;
  static constexpr int kIRk = kIV + MQ * kD * 2;
  static constexpr int kIRq = kIRk + 8 * kCap * 2;
  static constexpr int kIAQc = kIRq + 8 * kCap * 2;
  static constexpr int kIDh = kIAQc + 8 * 16 * 2;
  static constexpr int kIGamma = kIDh + 16;
  static constexpr int kIGamCk = kIGamma + kCap * 4;
  static constexpr int kIDNew = kIGamCk + kCap * 4;
  static constexpr int kIGNew = kIDNew + 32;
  static constexpr int kIBeta = kIGNew + 32;
  static constexpr int kItemBytes = (kIBeta + 32 + 15) / 16 * 16;

  static constexpr int kOHdr = 0;
  static constexpr int kOKRec = 64;
  static constexpr int kODRec = kOKRec + kCap * kD * 2;
  static constexpr int kOTab = (kODRec + 2 * kCap * 4 + 15) / 16 * 16;
  static constexpr int kOItems = (kOTab + kTabBytes + 15) / 16 * 16;
  static constexpr int kOutBytes = (kOItems + 2 * kItemBytes + 15) / 16 * 16;

  static constexpr int kUStageBytes = kCap * kD * 2;

  struct Scr {
    float gram_rn[kCap][16];
    float gram_nn[8][16];
    float bared[kGroups][kCW][4][8];
  };

  static constexpr int kSmSt = 0;
  static constexpr int kSmIn = kStages * kStageBytes;
  static constexpr int kSmOut = kSmIn + kInBuf * kInBytes;
  static constexpr int kSmURec = kSmOut + kOS * kOutBytes;
  static constexpr int kSmScr = kSmURec + kStages * kUStageBytes;
  static constexpr int kSmOSt = kSmScr + (static_cast<int>(sizeof(Scr)) + 15) / 16 * 16;
  static constexpr int kSmUSt = kSmOSt + kGroups * 2 * MQ * kOP * 2;
  static constexpr int kSmBar = (kSmUSt + kGroups * 2 * MQ * kD * 2 + 15) / 16 * 16;

  static constexpr int kBStFull = 0;
  static constexpr int kBStEmpty = kBStFull + 8 * kGroups * kStages;
  static constexpr int kBInFull = kBStEmpty + 8 * kStages;
  static constexpr int kBInEmpty = kBInFull + 8 * kInBuf;
  static constexpr int kBP1 = kBInEmpty + 8 * kInBuf;
  static constexpr int kBOutFull = kBP1 + 8 * kOS;
  static constexpr int kBOutFree = kBOutFull + 8 * kOS;
  static constexpr int kBGo = kBOutFree + 8 * kOS;
  static constexpr int kSmInfo = kSmBar + (kBGo + 8 + 15) / 16 * 16;
  static constexpr int kSmZero = kSmInfo + kStages * 16;
  static constexpr int kSmBytes = kSmZero + 256 + 1024;

  static_assert(kSmBytes <= 227 * 1024, "ReplaySSM smem budget");
};

template <bool kCkpt>
__device__ __forceinline__ void replay_fold_pass(const uint32_t (&ug)[4], float d_sc, uint32_t krec_s, int h,
                                                 uint32_t st0, uint32_t zero, int wg, int lane, __nv_bfloat16* dst) {
  const int arow = 16 * wg + (lane & 15);
  const int ktok = (lane & 7) + 8 * ((lane >> 3) & 1);
  const int r0 = 16 * wg + (lane >> 2), c0 = 2 * (lane & 3);
#pragma unroll
  for (int kt = 0; kt < kD / 16; ++kt) {
    const uint32_t soff = st0 + st_off(arow, 2 * kt + (lane >> 4));
    uint32_t s_bf[4];
    ldsm_x4(s_bf, soff);
    float s0[4] = {bf_lo(s_bf[0]) * d_sc, bf_hi(s_bf[0]) * d_sc, bf_lo(s_bf[1]) * d_sc, bf_hi(s_bf[1]) * d_sc};
    float s1[4] = {bf_lo(s_bf[2]) * d_sc, bf_hi(s_bf[2]) * d_sc, bf_lo(s_bf[3]) * d_sc, bf_hi(s_bf[3]) * d_sc};
    const int cq = 2 * kt + (lane >> 4);
    const int sq = (cq & 8) | ((cq & 7) ^ (ktok & 7));
    uint32_t kb[4];
    ldsm_x4_t(kb, ktok < h ? krec_s + (ktok * 16 + sq) * 16 : zero);
    mma16816(s0, ug, kb[0], kb[1]);
    mma16816(s1, ug, kb[2], kb[3]);
    const uint32_t r0w = pack_bf2(s0[0], s0[1]), r1w = pack_bf2(s0[2], s0[3]);
    const uint32_t r2w = pack_bf2(s1[0], s1[1]), r3w = pack_bf2(s1[2], s1[3]);
    if constexpr (kCkpt) {
      const int col0 = 16 * kt + c0, col1 = 16 * kt + 8 + c0;
      *reinterpret_cast<uint32_t*>(dst + r0 * kD + col0) = r0w;
      *reinterpret_cast<uint32_t*>(dst + (r0 + 8) * kD + col0) = r1w;
      *reinterpret_cast<uint32_t*>(dst + r0 * kD + col1) = r2w;
      *reinterpret_cast<uint32_t*>(dst + (r0 + 8) * kD + col1) = r3w;
    } else {
      stsm_x4(soff, r0w, r1w, r2w, r3w);
    }
  }
}

template <int QL, int MQ>
__global__ void __launch_bounds__(kNT, 1)
    decode_kernel(const __grid_constant__ CUtensorMap tm, const DecodeParams p) {
  using Ly = Lay<MQ>;
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sb = (raw + 1023u) & ~1023u;
  unsigned char* const sg = smem_raw + (sb - raw);
  const uint32_t bar = sb + Ly::kSmBar;
  const uint32_t zero = sb + Ly::kSmZero;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  const int nseq_eff = p.nseq_dev != nullptr ? min(max(*p.nseq_dev, 0), p.nseq) : p.nseq;

  const int total = nseq_eff * kHK;
  int G = static_cast<int>(gridDim.x);
  if (p.grid_dev != nullptr && static_cast<int>(blockIdx.x) < total) {
    const int cap = *p.grid_dev;
    if (cap > 0 && cap < G) G = cap;
  }
  const int nu = static_cast<int>(blockIdx.x) < G && total > static_cast<int>(blockIdx.x)
                     ? (total - 1 - static_cast<int>(blockIdx.x)) / G + 1
                     : 0;

  if (p.grid_dev != nullptr && nu == 0) return;

  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      for (int g = 0; g < kGroups; ++g) mbar_init(bar + Ly::kBStFull + 8 * (g * kStages + s), 1);
      mbar_init(bar + Ly::kBStEmpty + 8 * s, kCW);
    }
    for (int b = 0; b < kInBuf; ++b) {
      mbar_init(bar + Ly::kBInFull + 8 * b, 1);
      mbar_init(bar + Ly::kBInEmpty + 8 * b, kCW);
    }
    for (int o = 0; o < kOS; ++o) {
      mbar_init(bar + Ly::kBP1 + 8 * o, kCW);
      mbar_init(bar + Ly::kBOutFull + 8 * o, kPW);
      mbar_init(bar + Ly::kBOutFree + 8 * o, kGroups * kCW);
    }
    mbar_init(bar + Ly::kBGo, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 32 + 256 / 16) reinterpret_cast<uint4*>(sg + Ly::kSmZero)[tid - 32] = make_uint4(0, 0, 0, 0);
  __syncthreads();
  if (nu == 0) return;

  if (warp == 0 || warp == kInWarp) {
    if (warp == kInWarp) {
      q36k::pdl_wait();
      if (p.pdl != 2) q36k::pdl_trigger();
    }
    const uint64_t pol = evict_first_policy();
    int(*const info)[4] = reinterpret_cast<int(*)[4]>(sg + Ly::kSmInfo);

    int mslot = 0, mrslot = 0, mbos = 0, mT = 0, mn = 0, mhb = 0, mjb = 0, mcdst = -1;
    const auto fetch_meta = [&](int i0) {
      const int i = i0 + lane;
      if (i < nu) {
        const int seq = (static_cast<int>(blockIdx.x) + i * G) / kHK;
        mslot = p.b.slots[seq];
        mrslot = ring_slot_of(p.b, seq, mslot);
        int pos = 0;
        if (p.commit) {
          pos = p.b.positions[seq];
        } else {
          mbos = p.b.cu_seqlens[seq];
          mT = p.b.cu_seqlens[seq + 1] - mbos;
          if (mT >= 1 && mT <= p.max_q) pos = p.b.positions[mbos];
        }
        mn = clamp_n<kMaxQ>(p.n_commit[mrslot]);
        mhb = p.ring_len ? clamp_n<kReplayCap>(p.ring_len[mrslot]) : 0;
        if (p.commit && pos < 0) mn = mhb = 0;
        mjb = crossed_boundary(pos, mn);
        mcdst = mjb > 0 ? ckpt_dst_of(p.b, seq) : -1;
      }
    };

    if (warp == kInWarp) {
      for (int i = 0; i < nu; ++i) {
        if ((i & 31) == 0) fetch_meta(i);
        const int ml = i & 31;
        const int sl = __shfl_sync(0xffffffffu, mslot, ml), bos = __shfl_sync(0xffffffffu, mbos, ml);
        const int rsl = __shfl_sync(0xffffffffu, mrslot, ml);
        const int T = __shfl_sync(0xffffffffu, mT, ml), n = __shfl_sync(0xffffffffu, mn, ml);
        const int h_base = __shfl_sync(0xffffffffu, mhb, ml), jb = __shfl_sync(0xffffffffu, mjb, ml);
        const int cdst = __shfl_sync(0xffffffffu, mcdst, ml);
        const int kh = (static_cast<int>(blockIdx.x) + i * G) % kHK;
        const int h = min(h_base + n, kReplayCap);
        const bool active = p.commit ? (h > 0) : (T >= 1 && T <= p.max_q);
        const int Tn = (active && !p.commit) ? T : 0;
        const int m_ckpt = (active && cdst >= 0) ? min(h_base + jb, h) : 0;
        const bool do_flush = active && (p.commit ? (h > 0) : (h + Tn > kReplayCap));
        const int dst_off = do_flush ? 0 : h;

        const int ib = i & 1;
        if (i >= kInBuf) mbar_wait(bar + Ly::kBInEmpty + 8 * ib, ((i >> 1) - 1) & 1);
        const uint32_t in_s = sb + Ly::kSmIn + ib * Ly::kInBytes;
        const uint32_t bf_in = bar + Ly::kBInFull + 8 * ib;

        const int nrow = Tn > 0 ? (Tn + 3) : 0;
        const int n_qkv = 3 * nrow;
        const int n_ba = (p.fold || Tn == 0) ? 0 : Tn;
        const int n_gp = Tn > 0 ? 1 : 0;
        const int n_ring = (active && h > 0) ? 3 : 0;
        const int n_tot = n_qkv + n_ba + n_gp + n_ring;
        const uint32_t dr_bytes = (active && h > 0) ? static_cast<uint32_t>(((h * 4 + 15) / 16) * 16) : 0u;

        if (lane == 0) {
          RInHdr ih{active ? 1 : 0, h, T, bos, sl, do_flush ? 1 : 0, dst_off, jb, cdst, m_ckpt, n, rsl};
          *reinterpret_cast<RInHdr*>(sg + Ly::kSmIn + ib * Ly::kInBytes + Ly::kInHdr) = ih;
          const uint32_t bytes = static_cast<uint32_t>(nrow * kUnitCh * 2 + n_ba * Q36K_GDN_BA_DIM * 2 +
                                                       n_gp * 2 * kHV * 4 + (n_ring ? (h * kD * 2 + 2 * dr_bytes) : 0u));
          if (bytes) mbar_expect_tx(bf_in, bytes);
        }
        __syncwarp();
        if (n_tot > 0) {
          const __nv_bfloat16* const win =
              static_cast<const __nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(sl) * p.st.conv_stride;
          const __nv_bfloat16* const qkvz = p.qkvz + static_cast<int64_t>(bos) * p.ld_qkvz;
          const int cr0 = n > 0 ? n - 1 : 0;
          const __nv_bfloat16* const kr_base = slot_ring_k(p.st, rsl) + static_cast<int64_t>(kh) * kReplayCap * kD;
          const float* const dr_base = slot_ring_d(p.st, rsl) + static_cast<int64_t>(2 * kh) * kReplayCap;

          for (int k = lane; k < n_tot; k += 32) {
            if (k < n_qkv) {
              const int r = k / 3, g = k % 3;
              const uint32_t bytes_g = (g == 2) ? (2 * kD * 2) : (kD * 2);
              if (r < 3) {
                bulk_load(in_s + Ly::kInW + (r * kUnitCh + g * kD) * 2,
                          win + (cr0 + r) * kConvDim + chan_off(kh, g), bytes_g, bf_in, pol);
              } else {
                const int t = r - 3;
                bulk_load(in_s + Ly::kInX + (t * kUnitCh + g * kD) * 2,
                          qkvz + t * p.ld_qkvz + chan_off(kh, g), bytes_g, bf_in, pol);
              }
            } else if (k < n_qkv + n_ba) {
              const int t = k - n_qkv;
              bulk_load(in_s + Ly::kInBa + t * Q36K_GDN_BA_DIM * 2,
                        p.ba + static_cast<int64_t>(bos + t) * p.ld_ba, Q36K_GDN_BA_DIM * 2, bf_in, pol);
            } else if (k < n_qkv + n_ba + n_gp) {
              bulk_load(in_s + Ly::kInGP, p.par + kParNegA, 2 * kHV * 4, bf_in, pol);
            } else {
              const int rk = k - (n_qkv + n_ba + n_gp);
              if (rk == 0) {
                bulk_load(in_s + Ly::kInKRec, kr_base, static_cast<uint32_t>(h * kD * 2), bf_in, pol);
              } else {
                const int hv_l = rk - 1;
                bulk_load(in_s + Ly::kInDRec + hv_l * kReplayCap * 4, dr_base + hv_l * kReplayCap, dr_bytes, bf_in, pol);
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(bf_in);
          if (i == (nu > 1 ? 1 : 0)) mbar_arrive(bar + Ly::kBGo);
        }
      }
      return;
    }

    if (!p.pdl) mbar_wait(bar + Ly::kBGo, 0);
    int head = 0, tail = 0;
    const auto wait_and_store = [&]() {
      const int stage = tail % kStages;
      mbar_wait(bar + Ly::kBStEmpty + 8 * stage, (tail / kStages) & 1);
      if (info[stage][2] && lane == 0) {
        const int sl = info[stage][0], hv = info[stage][1];
        const uint32_t st = sb + stage * kStageBytes;
        tma_store_3d(&tm, 0, hv * kD, sl, st, pol);
        tma_store_3d(&tm, 64, hv * kD, sl, st + 16384, pol);
        asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      ++tail;
    };
    for (int i = 0; i < nu; ++i) {
      if ((i & 31) == 0) fetch_meta(i);
      const int ml = i & 31;
      const int sl = __shfl_sync(0xffffffffu, mslot, ml);
      const int rsl = __shfl_sync(0xffffffffu, mrslot, ml);
      const int T = __shfl_sync(0xffffffffu, mT, ml), n = __shfl_sync(0xffffffffu, mn, ml);
      const int h_base = __shfl_sync(0xffffffffu, mhb, ml);
      const int kh = (static_cast<int>(blockIdx.x) + i * G) % kHK;
      const int h = min(h_base + n, kReplayCap);
      const bool active = p.commit ? (h > 0) : (T >= 1 && T <= p.max_q);
      const int Tn = (active && !p.commit) ? T : 0;
      const bool do_flush = active && (p.commit ? (h > 0) : (h + Tn > kReplayCap));
      const __nv_bfloat16* const ur_slot = slot_ring_u(p.st, rsl);

      for (int g = 0; g < kGroups; ++g) {
        if (head - tail == kStages) wait_and_store();
        const int stage = head % kStages;
        const int hv = 2 * kh + g;
        if (lane == 0) {
          info[stage][0] = sl;
          info[stage][1] = hv;
          info[stage][2] = do_flush ? 1 : 0;
          info[stage][3] = active ? 1 : 0;
          const uint32_t bf = bar + Ly::kBStFull + 8 * (g * kStages + stage);
          if (active) {
            const uint32_t st = sb + stage * kStageBytes;
            const uint32_t u_bytes = static_cast<uint32_t>(h * kD * 2);
            mbar_arrive_tx(bf, 32768u + u_bytes);
            tma_load_3d(st, &tm, 0, hv * kD, sl, bf, pol);
            tma_load_3d(st + 16384, &tm, 64, hv * kD, sl, bf, pol);
            if (h > 0) {
              const uint32_t u_s = sb + Ly::kSmURec + stage * Ly::kUStageBytes;
              bulk_load(u_s, ur_slot + static_cast<int64_t>(hv) * kReplayCap * kD, u_bytes, bf, pol);
            }
          } else {
            mbar_arrive(bf);
          }
        }
        ++head;
      }
    }
    while (tail < head) wait_and_store();
    if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    return;
  }

  typename Ly::Scr& sc = *reinterpret_cast<typename Ly::Scr*>(sg + Ly::kSmScr);

  if (warp >= kPrepW0) {
    const int pt = tid - 32 * kPrepW0, pw = pt >> 5;
    q36k::pdl_wait();
    if constexpr (QL != 0) {
      zero_sf_pad<QL>(p.xsf, p.q_m, pt, 32 * kPW, blockIdx.x, gridDim.x);
    }
    for (int i = 0; i < nu; ++i) {
      const int ob = i % kOS;
      mbar_wait(bar + Ly::kBP1 + 8 * ob, (i / kOS) & 1);
      bar_sync(kBarPrep, 32 * kPW);
      unsigned char* const op = sg + Ly::kSmOut + ob * Ly::kOutBytes;
      const RInHdr ih = *reinterpret_cast<const RInHdr*>(op + Ly::kOHdr);
      if (!ih.active) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + Ly::kBOutFull + 8 * ob);
        continue;
      }
      const int h = ih.h, T = p.commit ? 0 : ih.T, m_ckpt = ih.m_ckpt;
      const uint32_t tab_s = sb + Ly::kSmOut + ob * Ly::kOutBytes + Ly::kOTab;
      const uint32_t krec_s = sb + Ly::kSmOut + ob * Ly::kOutBytes + Ly::kOKRec;

      if (T > 0) {
        const int g = lane >> 2, tq = lane & 3;
        if (pw < 2) {
          const int ct = pw;
          if (h > 0) {
            const int r_a = lane & 15;
            const int rb_row = 8 * ct + (lane & 7);
            const uint32_t tb = rb_row < Ly::kTabRows ? tab_s + (rb_row * kTP + 8 * ((lane >> 3) & 1)) * 2 : zero;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kt = 0; kt < kD / 16; ++kt) {
              const int cq = 2 * kt + (lane >> 4);
              const int sq = (cq & 8) | ((cq & 7) ^ (r_a & 7));
              uint32_t a[4], b[4];
              ldsm_x4(a, r_a < h ? krec_s + (r_a * 16 + sq) * 16 : zero);
              ldsm_x4(b, rb_row < Ly::kTabRows ? tb + kt * 32 : zero);
              mma16816(d, a, b[0], b[1]);
            }
            const int c0 = 8 * ct + 2 * tq;
            if (g < h) {
              sc.gram_rn[g][c0] = d[0];
              sc.gram_rn[g][c0 + 1] = d[1];
            }
            if (g + 8 < h) {
              sc.gram_rn[g + 8][c0] = d[2];
              sc.gram_rn[g + 8][c0 + 1] = d[3];
            }
          }
        } else {
          const int ct = pw - 2;
          const int r_a = lane & 15;
          const uint32_t ta = r_a < T ? tab_s + (r_a * kTP + 8 * (lane >> 4)) * 2 : zero;
          const int rb_row = 8 * ct + (lane & 7);
          const uint32_t tb = rb_row < Ly::kTabRows ? tab_s + (rb_row * kTP + 8 * ((lane >> 3) & 1)) * 2 : zero;
          float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kt = 0; kt < kD / 16; ++kt) {
            uint32_t a[4], b[4];
            ldsm_x4(a, r_a < T ? ta + kt * 32 : zero);
            ldsm_x4(b, rb_row < Ly::kTabRows ? tb + kt * 32 : zero);
            mma16816(d, a, b[0], b[1]);
          }
          const int c0 = 8 * ct + 2 * tq;
          if (g < 8) {
            sc.gram_nn[g][c0] = d[0];
            sc.gram_nn[g][c0 + 1] = d[1];
          }
        }
        bar_sync(kBarPrep, 32 * kPW);
      }

      const int hv_l = pw >> 1;
      unsigned char* const blk = op + Ly::kOItems + hv_l * Ly::kItemBytes;
      if ((pw & 1) == 0) {
        const float* const dr = reinterpret_cast<const float*>(op + Ly::kODRec + hv_l * kReplayCap * 4);
        float* const gam = reinterpret_cast<float*>(blk + Ly::kIGamma);
        float gv = 1.0f;
        if (lane < h) {
          for (int m = lane + 1; m < h; ++m) gv *= dr[m];
          gam[lane] = gv;
        } else if (lane < kReplayCap) {
          gam[lane] = 0.0f;
        }
        if (lane == 0) reinterpret_cast<float*>(blk + Ly::kIDh)[0] = (h > 0) ? (gv * dr[0]) : 1.0f;

        if (m_ckpt > 0) {
          float* const gck = reinterpret_cast<float*>(blk + Ly::kIGamCk);
          float gc = 1.0f;
          if (lane < m_ckpt) {
            for (int m = lane + 1; m < m_ckpt; ++m) gc *= dr[m];
            gck[lane] = gc;
          } else if (lane < kReplayCap) {
            gck[lane] = 0.0f;
          }
          if (lane == 0) reinterpret_cast<float*>(blk + Ly::kIDh)[1] = gc * dr[0];
        }

        if (T > 0 && lane < kReplayCap) {
          __nv_bfloat16* const rk = reinterpret_cast<__nv_bfloat16*>(blk + Ly::kIRk);
          __nv_bfloat16* const rq = reinterpret_cast<__nv_bfloat16*>(blk + Ly::kIRq);
          const int j = lane;
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            const float vk = (j < h && t < T) ? gv * sc.gram_rn[j][t] : 0.0f;
            const float vq = (j < h && t < T) ? gv * sc.gram_rn[j][8 + t] : 0.0f;
            rk[t * kReplayCap + j] = __float2bfloat16(vk);
            rq[t * kReplayCap + j] = __float2bfloat16(vq);
          }
        }
      } else if (T > 0) {
        const float* const dn = reinterpret_cast<const float*>(blk + Ly::kIDNew);
        const float* const bt = reinterpret_cast<const float*>(blk + Ly::kIBeta);
        float* const gn = reinterpret_cast<float*>(blk + Ly::kIGNew);
        float Gv[8];
        float prod = 1.0f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          prod = (t < T) ? (prod * dn[t]) : prod;
          Gv[t] = (t < T) ? prod : 0.0f;
        }
        if (lane < 8) gn[lane] = Gv[lane];

        __nv_bfloat16* const aqc = reinterpret_cast<__nv_bfloat16*>(blk + Ly::kIAQc);
        if (lane < 8) {
          const int j = lane;
          float x[8];
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float a = (t == j && t < T) ? 1.0f : 0.0f;
            if (t > j && t < T) {
              float acc = 0.0f;
              float rho_st = 1.0f;
              for (int s = t - 1; s >= j; --s) {
                rho_st *= dn[s + 1];
                acc = fmaf(rho_st * sc.gram_nn[s][t], x[s], acc);
              }
              a = fmaf(-bt[t], acc, a);
            }
            x[t] = a;
            aqc[t * 16 + j] = __float2bfloat16(a);
          }
        } else if (lane < 16) {
          const int t = lane - 8;
          float rho_st = 1.0f;
          for (int s = 7; s >= 0; --s) {
            float v = 0.0f;
            if (t < T && s <= t) {
              if (s < t) rho_st *= dn[s + 1];
              v = rho_st * sc.gram_nn[s][8 + t];
            }
            aqc[t * 16 + 8 + s] = __float2bfloat16(v);
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + Ly::kBOutFull + 8 * ob);
    }
    return;
  }

  const int cw = warp - 1, gi = cw / kCW, wg = cw % kCW, gt = 32 * wg + lane;
  constexpr int kGT = 32 * kCW;

  const auto ba_unit = [&](int i) {
    const int u = static_cast<int>(blockIdx.x) + i * G, seq = u / kHK, kh = u % kHK;
    const int bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
    if (T < 1 || T > p.max_q) return;
    float(&red)[kCW][4][8] = sc.bared[gi];
    ba_partials(p, kh, bos, T, wg, lane, red);
    bar_sync(1 + gi, kGT);
    if (gt < 4 * T) {
      const int r = gt & 3, t = gt >> 2;
      float v = red[0][r][t];
#pragma unroll
      for (int q = 1; q < kCW; ++q) v += red[q][r][t];
      __nv_bfloat16* const ba = reinterpret_cast<__nv_bfloat16*>(sg + Ly::kSmIn + (i & 1) * Ly::kInBytes + Ly::kInBa);
      ba[t * Q36K_GDN_BA_DIM + (r & 2 ? kHV : 0) + 2 * kh + (r & 1)] = __float2bfloat16(v);
    }
    bar_sync(1 + gi, kGT);
  };

  const auto p1 = [&](int i) {
    const int u = static_cast<int>(blockIdx.x) + i * G, kh = u % kHK;
    const int ib = i & 1, ob = i % kOS;
    uint2 tw[4] = {};
    if (!p.commit) {
      const __nv_bfloat16* const tp =
          reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW) + chan_off(kh, wg & 3) + 4 * lane;
#pragma unroll
      for (int j = 0; j < 4; ++j) tw[j] = __ldg(reinterpret_cast<const uint2*>(tp + j * kConvDim));
    }

    mbar_wait(bar + Ly::kBInFull + 8 * ib, (i >> 1) & 1);
    if (i >= kOS) mbar_wait(bar + Ly::kBOutFree + 8 * ob, ((i / kOS) - 1) & 1);
    const unsigned char* const in = sg + Ly::kSmIn + ib * Ly::kInBytes;
    const RInHdr ih = *reinterpret_cast<const RInHdr*>(in + Ly::kInHdr);
    unsigned char* const op = sg + Ly::kSmOut + ob * Ly::kOutBytes;
    if (gt == 0) *reinterpret_cast<RInHdr*>(op + Ly::kOHdr) = ih;

    if (!ih.active) {
      if (!p.commit && ih.T > p.max_q) {
        for (int k = gt; k < ih.T * 2 * kD; k += kGT) {
          const int64_t r = ih.bos + k / (2 * kD);
          const int c = 2 * kh * kD + k % (2 * kD);
          if (p.out) p.out[r * p.ld_out + c] = __float2bfloat16(0.0f);
          if constexpr (QL != 0) p.xq[r * kHV * kD + c] = 0;
        }
        if constexpr (QL != 0) {
          constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
          for (int k = gt; k < ih.T * 8; k += kGT)
            p.xsf[mx::sf_offset<kL>(ih.bos + k / 8, 8 * kh + k % 8, kHV * kD / 32)] = 0;
        }
      }
    } else {
      const int T = p.commit ? 0 : ih.T, sl = ih.slot, dst_off = ih.dst_off, h = ih.h;
      if (h > 0) {
        const int n_kr_u4 = h * 16;
        for (int q = gt; q < n_kr_u4; q += kGT) {
          const int r = q >> 4, cq = q & 15;
          const int sq = (cq & 8) | ((cq & 7) ^ (r & 7));
          reinterpret_cast<uint4*>(op + Ly::kOKRec)[(r << 4) | sq] =
              reinterpret_cast<const uint4*>(in + Ly::kInKRec)[q];
        }
        if (gt < 2 * kReplayCap) {
          reinterpret_cast<float*>(op + Ly::kODRec)[gt] = reinterpret_cast<const float*>(in + Ly::kInDRec)[gt];
        }
      }
      if (!p.commit) {
        __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(op + Ly::kOTab);
        __nv_bfloat16* const win =
            static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(sl) * p.st.conv_stride;
        __nv_bfloat16* const kr_dst = slot_ring_k(p.st, ih.pad) + static_cast<int64_t>(kh) * kReplayCap * kD;
        float* const dr_dst = slot_ring_d(p.st, ih.pad);

        if (ih.cdst >= 0) {
          __nv_bfloat16* const ck =
              static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(ih.cdst) * p.ck.conv_stride;
          for (int q = wg; q < 12; q += kCW) {
            const int o = (q >> 2) * kConvDim + chan_off(kh, q & 3) + 4 * lane;
            *reinterpret_cast<uint2*>(ck + o) = *reinterpret_cast<const uint2*>(win + (ih.jb - 1) * kConvDim + o);
          }
          bar_sync(1 + gi, kGT);
        }

        for (int q = wg; q < 4 * T; q += kCW) {
          const int g = q & 3, t = q >> 2;
          const int co = (g * kD + 4 * lane) * 2;
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int si = t + j;
            const uint2 wv = tw[j];
            const uint2 xv = *reinterpret_cast<const uint2*>(
                in + (si < 3 ? Ly::kInW + si * kUnitCh * 2 : Ly::kInX + (si - 3) * kUnitCh * 2) + co);
            acc[0] = fmaf(bf_lo(wv.x), bf_lo(xv.x), acc[0]);
            acc[1] = fmaf(bf_hi(wv.x), bf_hi(xv.x), acc[1]);
            acc[2] = fmaf(bf_lo(wv.y), bf_lo(xv.y), acc[2]);
            acc[3] = fmaf(bf_hi(wv.y), bf_hi(xv.y), acc[3]);
          }
          const uint2 cr =
              make_uint2(pack_bf2(silu_f(acc[0]), silu_f(acc[1])), pack_bf2(silu_f(acc[2]), silu_f(acc[3])));
          if (g >= 2) {
            const int hv_l = g - 2;
            *reinterpret_cast<uint2*>(op + Ly::kOItems + hv_l * Ly::kItemBytes + Ly::kIV + t * kD * 2 + lane * 8) = cr;
          } else {
            const float val[4] = {bf_lo(cr.x), bf_hi(cr.x), bf_lo(cr.y), bf_hi(cr.y)};
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss = fmaf(val[k], val[k], ss);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            const float s = (g == 0) ? (rsqrtf(ss + kEps) * kQScale) : rsqrtf(ss + kEps);
            const uint2 bf4 = make_uint2(pack_bf2(val[0] * s, val[1] * s), pack_bf2(val[2] * s, val[3] * s));
            const int row = (g == 0) ? (8 + t) : t;
            *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = bf4;
            if (g == 1) *reinterpret_cast<uint2*>(kr_dst + (dst_off + t) * kD + 4 * lane) = bf4;
          }
        }
        for (int q = wg; q < (8 - T) + (MQ - T); q += kCW) {
          const int row = (q < (8 - T)) ? (T + q) : (8 + T + (q - (8 - T)));
          *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = make_uint2(0u, 0u);
        }
        for (int q = wg; q < 4 * (T + 2); q += kCW) {
          const int g = q & 3, r = q >> 2;
          const unsigned char* const src =
              in + (r < 2 ? Ly::kInW + (1 + r) * kUnitCh * 2 : Ly::kInX + (r - 2) * kUnitCh * 2) +
              (g * kD + 4 * lane) * 2;
          *reinterpret_cast<uint2*>(win + r * kConvDim + chan_off(kh, g) + 4 * lane) =
              *reinterpret_cast<const uint2*>(src);
        }
        if (gt < 16) {
          const int hv_l = gt & 1, t = gt >> 1, hv = 2 * kh + hv_l;
          unsigned char* const blk = op + Ly::kOItems + hv_l * Ly::kItemBytes;
          if (t < T) {
            const __nv_bfloat16* const ba =
                reinterpret_cast<const __nv_bfloat16*>(in + Ly::kInBa + t * Q36K_GDN_BA_DIM * 2);
            const float* const gp = reinterpret_cast<const float*>(in + Ly::kInGP);
            const float b = __bfloat162float(ba[hv]);
            const float a = __bfloat162float(ba[kHV + hv]);
            const float d_val = expf(gp[hv] * softplus_f(a + gp[kHV + hv]));
            const float beta_val = sigmoid_f(b);
            reinterpret_cast<float*>(blk + Ly::kIDNew)[t] = d_val;
            reinterpret_cast<float*>(blk + Ly::kIBeta)[t] = beta_val;
            dr_dst[static_cast<int64_t>(hv) * kReplayCap + dst_off + t] = d_val;
          } else {
            reinterpret_cast<float*>(blk + Ly::kIDNew)[t] = 0.0f;
            reinterpret_cast<float*>(blk + Ly::kIBeta)[t] = 0.0f;
          }
        }
      }
    }
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(bar + Ly::kBInEmpty + 8 * ib);
      mbar_arrive(bar + Ly::kBP1 + 8 * ob);
    }
  };

  float4 nw = make_float4(0.f, 0.f, 0.f, 0.f);
  __nv_bfloat16* const ost = reinterpret_cast<__nv_bfloat16*>(sg + Ly::kSmOSt) + gi * 2 * MQ * kOP;
  __nv_bfloat16* const ust = reinterpret_cast<__nv_bfloat16*>(sg + Ly::kSmUSt) + gi * 2 * MQ * kD;
  const int g = lane >> 2, tq = lane & 3;
  const int arow = 16 * wg + (lane & 15);
  const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
  int ocnt = 0;

  for (int i = -1; i < nu; ++i) {
    const bool steady = i >= 1 && gi == (i & 1);
    const int pu = i < 0 ? gi : (steady ? i + 2 : (i == 1 ? 2 : nu));
    if (pu < nu && p.fold && !p.commit) ba_unit(pu);
    if (i < 0) {
      q36k::pdl_wait();
      if (!p.commit) nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
    }
    if (pu < nu) p1(pu);
    if (i < 0) continue;

    const int u = static_cast<int>(blockIdx.x) + i * G, kh = u % kHK, hv = 2 * kh + gi;
    const int item_j = 2 * i + gi;
    const int stage = item_j % kStages, ob = i % kOS;
    mbar_wait(bar + Ly::kBOutFull + 8 * ob, (i / kOS) & 1);
    unsigned char* const op = sg + Ly::kSmOut + ob * Ly::kOutBytes;
    const RInHdr ih = *reinterpret_cast<const RInHdr*>(op + Ly::kOHdr);

    mbar_wait(bar + Ly::kBStFull + 8 * (gi * kStages + stage), (item_j / kStCycle) & 1);

    const int T = p.commit ? 0 : ih.T;
    uint2 zv = make_uint2(0u, 0u);
    if (ih.active && T > 0 && wg < T) {
      zv = __ldg(reinterpret_cast<const uint2*>(
          p.qkvz + static_cast<int64_t>(ih.bos + wg) * p.ld_qkvz + kZCol + hv * kD + 4 * lane));
    }

    if (ih.active) {
      const int h = ih.h, sl = ih.slot, flush = ih.flush, dst_off = ih.dst_off, cdst = ih.cdst, m_ckpt = ih.m_ckpt;
      const uint32_t st0 = sb + stage * kStageBytes;
      const uint32_t op_s = sb + Ly::kSmOut + ob * Ly::kOutBytes;
      const uint32_t tab_s = op_s + Ly::kOTab;
      const uint32_t blk_s = op_s + Ly::kOItems + gi * Ly::kItemBytes;
      const uint32_t urec_s = sb + Ly::kSmURec + stage * Ly::kUStageBytes;
      const unsigned char* const blk = op + Ly::kOItems + gi * Ly::kItemBytes;
      const float d_h = reinterpret_cast<const float*>(blk + Ly::kIDh)[0];

      uint32_t uf_saved[4] = {0u, 0u, 0u, 0u};
      if (h > 0) ldsm_x4_t(uf_saved, btok < h ? urec_s + (btok * kD + 16 * wg + bcol) * 2 : zero);

      if (T > 0) {
        float c0[4] = {0.f, 0.f, 0.f, 0.f};
        float c1[4] = {0.f, 0.f, 0.f, 0.f};
        const int br = 8 * (lane >> 4) + (lane & 7);
        const uint32_t b_base = br < Ly::kTabRows ? tab_s + (br * kTP + 8 * ((lane >> 3) & 1)) * 2 : zero;
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) {
          uint32_t a[4], b[4];
          ldsm_x4(a, st0 + st_off(arow, 2 * kt + (lane >> 4)));
          ldsm_x4(b, br < Ly::kTabRows ? b_base + kt * 32 : zero);
          mma16816(c0, a, b[0], b[1]);
          mma16816(c1, a, b[2], b[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          c0[e] *= d_h;
          c1[e] *= d_h;
        }
        if (h > 0) {
          const int rb_off = ((lane & 7) * kReplayCap + 8 * ((lane >> 3) & 1)) * 2;
          uint32_t rb[4];
          ldsm_x4(rb, (lane < 16 ? (blk_s + Ly::kIRk) : (blk_s + Ly::kIRq)) + rb_off);
          mma16816(c0, uf_saved, rb[0], rb[1]);
          mma16816(c1, uf_saved, rb[2], rb[3]);
        }

        uint32_t vf[4];
        ldsm_x4_t(vf, btok < T ? blk_s + Ly::kIV + (btok * kD + 16 * wg + bcol) * 2 : zero);
        const float* const Gp = reinterpret_cast<const float*>(blk + Ly::kIGNew);
        const float* const Bp = reinterpret_cast<const float*>(blk + Ly::kIBeta);
        const bool v0 = (2 * tq) < T, v1 = (2 * tq + 1) < T;
        const float g0 = v0 ? Gp[2 * tq] : 0.0f, g1 = v1 ? Gp[2 * tq + 1] : 0.0f;
        const float b0 = v0 ? Bp[2 * tq] : 0.0f, b1 = v1 ? Bp[2 * tq + 1] : 0.0f;
        const float ur0 = v0 ? (b0 * fmaf(-g0, c0[0], bf_lo(vf[0]))) : 0.0f;
        const float ur1 = v1 ? (b1 * fmaf(-g1, c0[1], bf_hi(vf[0]))) : 0.0f;
        const float ur2 = v0 ? (b0 * fmaf(-g0, c0[2], bf_lo(vf[1]))) : 0.0f;
        const float ur3 = v1 ? (b1 * fmaf(-g1, c0[3], bf_hi(vf[1]))) : 0.0f;
        const uint32_t a_uraw[4] = {pack_bf2(ur0, ur1), pack_bf2(ur2, ur3), 0u, 0u};

        uint32_t aq_b[4];
        ldsm_x4(aq_b, blk_s + Ly::kIAQc + ((lane & 7) * 16 + 8 * (lane >> 4)) * 2);

        float unew[4] = {0.f, 0.f, 0.f, 0.f};
        mma16816(unew, a_uraw, aq_b[0], 0u);

        float o4[4] = {v0 ? g0 * c1[0] : 0.0f, v1 ? g1 * c1[1] : 0.0f, v0 ? g0 * c1[2] : 0.0f, v1 ? g1 * c1[3] : 0.0f};
        const uint32_t a_unew[4] = {pack_bf2(v0 ? unew[0] : 0.0f, v1 ? unew[1] : 0.0f),
                                    pack_bf2(v0 ? unew[2] : 0.0f, v1 ? unew[3] : 0.0f), 0u, 0u};
        mma16816(o4, a_unew, aq_b[2], 0u);

        __nv_bfloat16* const obuf = ost + (ocnt & 1) * MQ * kOP;
        __nv_bfloat16* const ubuf = ust + (ocnt & 1) * MQ * kD;
        const int r0 = 16 * wg + g;
        if (2 * tq < T) {
          obuf[2 * tq * kOP + r0] = __float2bfloat16(o4[0]);
          obuf[2 * tq * kOP + r0 + 8] = __float2bfloat16(o4[2]);
          ubuf[2 * tq * kD + r0] = __float2bfloat16(unew[0]);
          ubuf[2 * tq * kD + r0 + 8] = __float2bfloat16(unew[2]);
        }
        if (2 * tq + 1 < T) {
          obuf[(2 * tq + 1) * kOP + r0] = __float2bfloat16(o4[1]);
          obuf[(2 * tq + 1) * kOP + r0 + 8] = __float2bfloat16(o4[3]);
          ubuf[(2 * tq + 1) * kD + r0] = __float2bfloat16(unew[1]);
          ubuf[(2 * tq + 1) * kD + r0 + 8] = __float2bfloat16(unew[3]);
        }
      }

      if (cdst >= 0 && m_ckpt > 0) {
        const float d_ck = reinterpret_cast<const float*>(blk + Ly::kIDh)[1];
        const float* const gck = reinterpret_cast<const float*>(blk + Ly::kIGamCk);
        const float gm0 = gck[2 * tq], gm1 = gck[2 * tq + 1], gm2 = gck[8 + 2 * tq], gm3 = gck[8 + 2 * tq + 1];
        const uint32_t ug_ck[4] = {
            pack_bf2(bf_lo(uf_saved[0]) * gm0, bf_hi(uf_saved[0]) * gm1),
            pack_bf2(bf_lo(uf_saved[1]) * gm0, bf_hi(uf_saved[1]) * gm1),
            pack_bf2(bf_lo(uf_saved[2]) * gm2, bf_hi(uf_saved[2]) * gm3),
            pack_bf2(bf_lo(uf_saved[3]) * gm2, bf_hi(uf_saved[3]) * gm3),
        };
        __nv_bfloat16* const dst =
            static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(cdst) * p.ck.ssm_stride +
            static_cast<int64_t>(hv) * kD * kD;
        replay_fold_pass<true>(ug_ck, d_ck, op_s + Ly::kOKRec, m_ckpt, st0, zero, wg, lane, dst);
      }

      if (flush && h > 0) {
        const float* const gam = reinterpret_cast<const float*>(blk + Ly::kIGamma);
        const float gm0 = gam[2 * tq], gm1 = gam[2 * tq + 1], gm2 = gam[8 + 2 * tq], gm3 = gam[8 + 2 * tq + 1];
        const uint32_t ug[4] = {
            pack_bf2(bf_lo(uf_saved[0]) * gm0, bf_hi(uf_saved[0]) * gm1),
            pack_bf2(bf_lo(uf_saved[1]) * gm0, bf_hi(uf_saved[1]) * gm1),
            pack_bf2(bf_lo(uf_saved[2]) * gm2, bf_hi(uf_saved[2]) * gm3),
            pack_bf2(bf_lo(uf_saved[3]) * gm2, bf_hi(uf_saved[3]) * gm3),
        };
        replay_fold_pass<false>(ug, d_h, op_s + Ly::kOKRec, h, st0, zero, wg, lane, nullptr);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }

      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bar + Ly::kBStEmpty + 8 * stage);
        mbar_arrive(bar + Ly::kBOutFree + 8 * ob);
      }
      if (p.pdl == 2 && i == nu - 1) q36k::pdl_trigger();

      if (T > 0) {
        bar_sync(1 + gi, kGT);
        if (wg < T) {
          const int t = wg;
          __nv_bfloat16* const ur_dst =
              slot_ring_u(p.st, ih.pad) + static_cast<int64_t>(hv) * kReplayCap * kD + (dst_off + t) * kD;
          *reinterpret_cast<uint2*>(ur_dst + 4 * lane) =
              *reinterpret_cast<const uint2*>(ust + ((ocnt & 1) * MQ + t) * kD + 4 * lane);

          const uint2 ou = *reinterpret_cast<const uint2*>(ost + ((ocnt & 1) * MQ + t) * kOP + 4 * lane);
          const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
          float ss = 0.f;
#pragma unroll
          for (int k = 0; k < 4; ++k) ss = fmaf(ov[k], ov[k], ss);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
          const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
          const float ga[4] = {nw.x * silu_f(bf_lo(zv.x)), nw.y * silu_f(bf_hi(zv.x)), nw.z * silu_f(bf_lo(zv.y)),
                               nw.w * silu_f(bf_hi(zv.y))};
          const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                                     pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
          const int64_t row = ih.bos + t;
          if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
          if constexpr (QL != 0) {
            const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
            quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
          }
        }
        ++ocnt;
      }
    } else {
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bar + Ly::kBStEmpty + 8 * stage);
        mbar_arrive(bar + Ly::kBOutFree + 8 * ob);
      }
    }
  }
}

constexpr int kSmSplit = 4;
constexpr int kSmRows = kD / kSmSplit;
constexpr int kSmCl = 2 * kSmSplit;
constexpr int kSmNT = 8 * kSmRows;
static_assert(kSmRows == 32 && kSmNT / 32 == 8, "warps: 4 rows each");

constexpr uint64_t small_pairs(bool t_side) {
  uint64_t v = 0;
  int pi = 0;
  for (int t = 1; t < 7; ++t) {
    for (int s = 0; s < t; ++s, ++pi) v |= static_cast<uint64_t>(t_side ? t : s) << (3 * pi);
  }
  return v;
}

constexpr int kWinCh = 2 * kD + kSmRows;
constexpr int kWinChunks = kWinCh / 8;

template <int NQ>
struct SmallSm {
  static_assert(NQ >= 6 && NQ <= kMaxQ && NQ + 1 <= 8, "conv roles");
  alignas(16) __nv_bfloat16 kr[kReplayCap][kD];
  alignas(16) __nv_bfloat16 ur[kReplayCap][kSmRows];
  float dr[kReplayCap];
  float k[NQ][kD];
  float q[NQ][kD];
  float v[NQ][kSmRows];
  float dec[NQ], beta[NQ];
  float unew[NQ][kSmRows];
  alignas(16) float gk[NQ][8];
  alignas(16) float gq[NQ][8];
  float o[NQ][kSmRows];
  alignas(16) float part[NQ][kSmSplit * 8];
  float red[8][4][8];
  alignas(16) __nv_bfloat16 win[NQ + 2][kWinCh];
  __nv_bfloat16 taps[4][kWinCh];
  alignas(8) uint64_t part_bar;
  uint64_t gram_bar;
};

__device__ __forceinline__ int win_ch(int x, int kh, int h, int qr) {
  return x < 16 ? chan_off(kh, 0) + 8 * x
                : x < 32 ? chan_off(kh, 1) + 8 * (x - 16) : chan_off(kh, 2 + h) + kSmRows * qr + 8 * (x - 32);
}
__device__ __forceinline__ uint32_t cluster_addr(const void* p, int rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(q36k::smem_u32(p)), "r"(rank));
  return a;
}
__device__ __forceinline__ float ldcg_bf(const __nv_bfloat16* p) {
  return __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(p))));
}
__device__ __forceinline__ uint16_t bf_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }
__device__ __forceinline__ uint2 conv4(const uint2 (&w)[4], const uint2 (&e)[4]) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc[0] = fmaf(bf_lo(w[j].x), bf_lo(e[j].x), acc[0]);
    acc[1] = fmaf(bf_hi(w[j].x), bf_hi(e[j].x), acc[1]);
    acc[2] = fmaf(bf_lo(w[j].y), bf_lo(e[j].y), acc[2]);
    acc[3] = fmaf(bf_hi(w[j].y), bf_hi(e[j].y), acc[3]);
  }
  return make_uint2(pack_bf2(silu_f(acc[0]), silu_f(acc[1])), pack_bf2(silu_f(acc[2]), silu_f(acc[3])));
}
__device__ __forceinline__ void gate_vals(float b, float a, float neg_a, float dtb, float& dec, float& beta) {
  dec = expf(neg_a * softplus_f(a + dtb));
  beta = sigmoid_f(b);
}
__device__ __forceinline__ void cols8(const float* p, int j, float (&x)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(p + 4 * j), b = *reinterpret_cast<const float4*>(p + 64 + 4 * j);
  x[0] = a.x;
  x[1] = a.y;
  x[2] = a.z;
  x[3] = a.w;
  x[4] = b.x;
  x[5] = b.y;
  x[6] = b.z;
  x[7] = b.w;
}
__device__ __forceinline__ void ld8(const float* p, float (&x)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  x[0] = a.x;
  x[1] = a.y;
  x[2] = a.z;
  x[3] = a.w;
  x[4] = b.x;
  x[5] = b.y;
  x[6] = b.z;
  x[7] = b.w;
}
__device__ __forceinline__ float dot8(const float (&s)[8], const float (&x)[8]) {
  const float a = fmaf(s[3], x[3], fmaf(s[2], x[2], fmaf(s[1], x[1], s[0] * x[0])));
  const float b = fmaf(s[7], x[7], fmaf(s[6], x[6], fmaf(s[5], x[5], s[4] * x[4])));
  return a + b;
}
__device__ __forceinline__ void pack8(const float (&s)[8], uint2 (&o)[2]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) o[i] = make_uint2(pack_bf2(s[4 * i], s[4 * i + 1]), pack_bf2(s[4 * i + 2], s[4 * i + 3]));
}

template <int QL, int NQ>
__global__ void __launch_bounds__(kSmNT, 2) small_decode_kernel(const DecodeParams p) {
  constexpr int kVW = 8 - NQ, kVT = (NQ + kVW - 1) / kVW;
  __shared__ __align__(16) SmallSm<NQ> sm;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = static_cast<int>(blockIdx.x) % kSmCl, unit = static_cast<int>(blockIdx.x) / kSmCl;
  const int seq = unit / kHK, kh = unit % kHK, vh = rank / kSmSplit, qr = rank % kSmSplit, hv = 2 * kh + vh;
  const int jc = lane & 15, ra = 4 * warp + (lane >> 4), rr = ra + 2 * ((lane >> 3) & 1);
  const uint32_t part_bar = q36k::smem_u32(&sm.part_bar), gram_bar = q36k::smem_u32(&sm.gram_bar);
  if (tid == 0) {
    q36k::mbar_init(part_bar, 1);
    q36k::mbar_init(gram_bar, kSmNT / 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  const int slot = p.b.slots[seq], bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;
  const __nv_bfloat16* const taps = reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW);
  for (int c = tid; c < 4 * kWinChunks; c += kSmNT) {
    const int j = c / kWinChunks, x = c % kWinChunks;
    cp_async16(&sm.taps[j][8 * x], taps + j * kConvDim + win_ch(x, kh, vh, qr), true);
  }
  uint2 wv[16], xv[16];
  if (p.fold) ba_load_w(p, kh, warp, lane, wv);
  const float neg_a = reinterpret_cast<const float*>(p.par + kParNegA)[hv];
  const float dtb = reinterpret_cast<const float*>(p.par + kParDtb)[hv];
  const bool active = T >= 1 && T <= p.max_q;
  const int64_t srow = (static_cast<int64_t>(hv) * kD + kSmRows * qr + ra) * kD + 4 * jc;
  __nv_bfloat16* const ssm =
      static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride + srow;
  __nv_bfloat16* const win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
  const int rslot = ring_slot_of(p.b, seq, slot);
  __nv_bfloat16* const ring_k = slot_ring_k(p.st, rslot) + static_cast<int64_t>(kh) * kReplayCap * kD;
  __nv_bfloat16* const ring_u = slot_ring_u(p.st, rslot) + static_cast<int64_t>(hv) * kReplayCap * kD;
  float* const ring_d = slot_ring_d(p.st, rslot) + static_cast<int64_t>(hv) * kReplayCap;

  int ncm = 0, h_base = 0, pos0 = 0;
  uint2 sraw[2][2] = {};
  float nw = 0.0f;
  if (active) {
    ncm = p.n_commit[rslot];
    h_base = p.ring_len ? clamp_n<kReplayCap>(p.ring_len[rslot]) : 0;
    pos0 = p.b.positions[bos];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) sraw[r][i] = __ldcg(reinterpret_cast<const uint2*>(ssm + 2 * r * kD + 64 * i));
    }
    for (int c = tid; c < (NQ + 2) * kWinChunks; c += kSmNT) {
      const int r = c / kWinChunks, x = c % kWinChunks;
      cp_async16(&sm.win[r][8 * x], win + r * kConvDim + win_ch(x, kh, vh, qr), true);
    }
    const int n_tmp = clamp_n<NQ>(ncm);
    const int h_tmp = min(h_base + n_tmp, kReplayCap);
    for (int c = tid; c < h_tmp * (kD / 8); c += kSmNT) {
      cp_async16(&sm.kr[c >> 4][8 * (c & 15)], ring_k + 8 * c, true);
    }
    for (int c = tid; c < h_tmp * (kSmRows / 8); c += kSmNT) {
      const int u = c >> 2, q = c & 3;
      cp_async16(&sm.ur[u][8 * q], ring_u + u * kD + kSmRows * qr + 8 * q, true);
    }
    if (tid < h_tmp) sm.dr[tid] = __ldcg(ring_d + tid);
    if (warp < T) nw = reinterpret_cast<const float*>(p.par + kParNormW)[kSmRows * qr + lane];
    if (p.fold) ba_load_x(p, bos, T, warp, lane, xv);
    if (tid == 0) q36k::mbar_arrive_tx(part_bar, static_cast<uint32_t>(kSmSplit * 8 * T * 4));
  }
  int n = 0, h = 0, jb = 0, cdst = -1, m_ckpt = 0;
  if (active) {
    n = clamp_n<NQ>(ncm);
    h = min(h_base + n, kReplayCap);
    jb = crossed_boundary(pos0, n);
    cdst = jb > 0 && cks >= 0 ? p.b.ckpt_dst[cks] : -1;
    m_ckpt = cdst >= 0 ? min(h_base + jb, h) : 0;
    if (p.fold) {
      ba_mma(wv, xv, warp, lane, sm.red);
      __syncthreads();
      if (tid < T) {
        float b = sm.red[0][vh][tid], a = sm.red[0][2 + vh][tid];
#pragma unroll
        for (int q = 1; q < 8; ++q) {
          b += sm.red[q][vh][tid];
          a += sm.red[q][2 + vh][tid];
        }
        gate_vals(round_bf(b), round_bf(a), neg_a, dtb, sm.dec[tid], sm.beta[tid]);
      }
    }
  }
  cp_async_wait_all();
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  const int cr0 = n > 0 ? n - 1 : 0;
  const int t = warp, vb = kVT * (warp - NQ);
  const int chq = chan_off(kh, 0) + 4 * lane, chk = chan_off(kh, 1) + 4 * lane;
  const int chv = chan_off(kh, 2 + vh) + kSmRows * qr + lane;
  const bool qkduty = (lane >> 3) == qr;
  const int chd = vh == 0 ? chq : chk;
  const int cq = 4 * lane, ck = kD + 4 * lane, cv = 2 * kD + lane, cd = vh == 0 ? cq : ck;
  uint2 tq[4] = {}, tk[4] = {}, eq[4] = {}, ek[4] = {}, ckw[3] = {};
  float tv[4] = {}, ev[3 + kVT] = {}, ckv[3] = {};
  if (active) {
    if (warp < NQ) {
      if (t < T) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          tq[j] = *reinterpret_cast<const uint2*>(&sm.taps[j][cq]);
          tk[j] = *reinterpret_cast<const uint2*>(&sm.taps[j][ck]);
          if (t + j < 3) {
            eq[j] = *reinterpret_cast<const uint2*>(&sm.win[cr0 + t + j][cq]);
            ek[j] = *reinterpret_cast<const uint2*>(&sm.win[cr0 + t + j][ck]);
          }
        }
      }
      if (t == 0 && jb > 0 && qkduty) {
#pragma unroll
        for (int k = 0; k < 3; ++k) ckw[k] = *reinterpret_cast<const uint2*>(&sm.win[jb - 1 + k][cd]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) tv[j] = bf2f(sm.taps[j][cv]);
      if (vb == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) ev[j] = bf2f(sm.win[cr0 + j][cv]);
        if (jb > 0) {
#pragma unroll
          for (int k = 0; k < 3; ++k) ckv[k] = bf2f(sm.win[jb - 1 + k][cv]);
        }
      }
    }
  }

  float s[2][8];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      s[r][4 * i] = bf_lo(sraw[r][i].x);
      s[r][4 * i + 1] = bf_hi(sraw[r][i].x);
      s[r][4 * i + 2] = bf_lo(sraw[r][i].y);
      s[r][4 * i + 3] = bf_hi(sraw[r][i].y);
    }
  }
  uint2 sj[2][2] = {};
  for (int u = 0; u < h; ++u) {
    const uint2 ka = *reinterpret_cast<const uint2*>(&sm.kr[u][4 * jc]);
    const uint2 kb = *reinterpret_cast<const uint2*>(&sm.kr[u][64 + 4 * jc]);
    const float kr[8] = {bf_lo(ka.x), bf_hi(ka.x), bf_lo(ka.y), bf_hi(ka.y),
                         bf_lo(kb.x), bf_hi(kb.x), bf_lo(kb.y), bf_hi(kb.y)};
    const float al = sm.dr[u];
    const float u0 = bf2f(sm.ur[u][ra]), u1 = bf2f(sm.ur[u][ra + 2]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[0][i] = fmaf(u0, kr[i], al * s[0][i]);
      s[1][i] = fmaf(u1, kr[i], al * s[1][i]);
    }
    if (u + 1 == m_ckpt) {
      pack8(s[0], sj[0]);
      pack8(s[1], sj[1]);
    }
  }
  uint2 sn[2][2];
  pack8(s[0], sn[0]);
  pack8(s[1], sn[1]);
  q36k::pdl_wait();
  q36k::pdl_trigger();

  if constexpr (QL != 0) {
    zero_sf_pad<QL>(p.xsf, p.q_m, tid, kSmNT, blockIdx.x, gridDim.x);
  }
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  const int col = hv * kD + kSmRows * qr;
  if (!active) {
    if (T > p.max_q) {
      for (int k = tid; k < T * kSmRows; k += kSmNT) {
        const int64_t r = bos + k / kSmRows;
        if (p.out) p.out[r * p.ld_out + col + k % kSmRows] = __float2bfloat16(0.0f);
        if constexpr (QL != 0) p.xq[r * kHV * kD + col + k % kSmRows] = 0;
      }
      if constexpr (QL != 0) {
        for (int k = tid; k < T; k += kSmNT) p.xsf[mx::sf_offset<kL>(bos + k, col / 32, kHV * kD / 32)] = 0;
      }
    }
    return;
  }

  const unsigned short zraw = __ldcg(reinterpret_cast<const unsigned short*>(
      p.qkvz + static_cast<int64_t>(bos + min(warp, T - 1)) * p.ld_qkvz + kZCol + col + lane));
  if (!p.fold && tid < T) {
    const __nv_bfloat16* const bar_ = p.ba + static_cast<int64_t>(bos + tid) * p.ld_ba;
    gate_vals(ldcg_bf(bar_ + hv), ldcg_bf(bar_ + kHV + hv), neg_a, dtb, sm.dec[tid], sm.beta[tid]);
  }
  float4 kx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (warp < NQ) {
    if (t < T) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (t + j >= 3) {
          const __nv_bfloat16* const x = p.qkvz + static_cast<int64_t>(bos + t + j - 3) * p.ld_qkvz;
          eq[j] = __ldcg(reinterpret_cast<const uint2*>(x + chq));
          ek[j] = __ldcg(reinterpret_cast<const uint2*>(x + chk));
        }
      }
      const uint2 xq = conv4(tq, eq), xk = conv4(tk, ek);
      const float vq[4] = {bf_lo(xq.x), bf_hi(xq.x), bf_lo(xq.y), bf_hi(xq.y)};
      const float vk[4] = {bf_lo(xk.x), bf_hi(xk.x), bf_lo(xk.y), bf_hi(xk.y)};
      float ssq = 0.0f, ssk = 0.0f, sqk = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        ssq = fmaf(vq[e], vq[e], ssq);
        ssk = fmaf(vk[e], vk[e], ssk);
        sqk = fmaf(vq[e], vk[e], sqk);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        ssq += __shfl_xor_sync(0xffffffffu, ssq, off);
        ssk += __shfl_xor_sync(0xffffffffu, ssk, off);
        sqk += __shfl_xor_sync(0xffffffffu, sqk, off);
      }
      const float fq = rsqrtf(ssq + kEps) * kQScale, fk = rsqrtf(ssk + kEps);
      kx = make_float4(vk[0] * fk, vk[1] * fk, vk[2] * fk, vk[3] * fk);
      *reinterpret_cast<float4*>(&sm.k[t][4 * lane]) = kx;
      *reinterpret_cast<float4*>(&sm.q[t][4 * lane]) = make_float4(vq[0] * fq, vq[1] * fq, vq[2] * fq, vq[3] * fq);
      if (lane == 0) sm.gq[t][t] = sqk * fk * fq;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 3 + kVT; ++j) {
      if (vb + j >= 3 && vb + j - 3 < T)
        ev[j] = ldcg_bf(p.qkvz + static_cast<int64_t>(bos + vb + j - 3) * p.ld_qkvz + chv);
    }
#pragma unroll
    for (int tt = 0; tt < kVT; ++tt) {
      if (vb + tt < T) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc = fmaf(tv[j], ev[tt + j], acc);
        sm.v[vb + tt][lane] = round_bf(silu_f(acc));
      }
    }
  }
  if (h > 0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) *reinterpret_cast<uint2*>(ssm + 2 * r * kD + 64 * i) = sn[r][i];
    }
  }
  if (cdst >= 0 && m_ckpt > 0) {
    __nv_bfloat16* const ck =
        static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(cdst) * p.ck.ssm_stride + srow;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) *reinterpret_cast<uint2*>(ck + 2 * r * kD + 64 * i) = sj[r][i];
    }
  }
  __syncthreads();

  {
    constexpr uint64_t kPairS = small_pairs(false), kPairT = small_pairs(true);
    constexpr int kPairs = NQ * (NQ - 1) / 2, kJ = (2 * kPairs + 7) / 8;
    float gp[kJ];
    int gs[kJ], gt[kJ];
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
      const int pi = warp + 8 * j;
      const int pp = pi % kPairs, sh = 3 * pp;
      const int ss = static_cast<int>((kPairS >> sh) & 7u), tt = static_cast<int>((kPairT >> sh) & 7u);
      gs[j] = ss;
      gt[j] = pi < 2 * kPairs && tt < T ? tt : -1;
      const float4 a = *reinterpret_cast<const float4*>(&sm.k[ss][4 * lane]);
      const float4 b = *reinterpret_cast<const float4*>(pi < kPairs ? &sm.k[tt][4 * lane] : &sm.q[tt][4 * lane]);
      gp[j] = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (int j = 0; j < kJ; ++j) gp[j] += __shfl_xor_sync(0xffffffffu, gp[j], off);
    }
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < kJ; ++j) {
        if (gt[j] >= 0) (warp + 8 * j < kPairs ? sm.gk : sm.gq)[gt[j]][gs[j]] = gp[j];
      }
      q36k::mbar_arrive(gram_bar);
    }
  }

  float pq[2 * NQ];
  {
    float pa[2 * NQ], pb[2 * NQ];
#pragma unroll
    for (int u = 0; u < NQ; ++u) {
      float x[8];
      cols8(sm.k[u], jc, x);
      pa[2 * u] = dot8(s[0], x);
      pb[2 * u] = dot8(s[1], x);
      cols8(sm.q[u], jc, x);
      pa[2 * u + 1] = dot8(s[0], x);
      pb[2 * u + 1] = dot8(s[1], x);
    }
    const bool hi = (lane & 8) != 0;
#pragma unroll
    for (int i = 0; i < 2 * NQ; ++i) pq[i] = (hi ? pb[i] : pa[i]) + __shfl_xor_sync(0xffffffffu, hi ? pa[i] : pb[i], 8);
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
    for (int i = 0; i < 2 * NQ; ++i) pq[i] += __shfl_xor_sync(0xffffffffu, pq[i], off);
  }
  q36k::mbar_wait(gram_bar, 0);

  float o[NQ], un[NQ];
  {
    float w[NQ], A = 1.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) {
      float gku[8], gqu[8];
      ld8(sm.gk[u], gku);
      ld8(sm.gq[u], gqu);
      const float al = sm.dec[u];
      float cu = A * pq[2 * u], eu = A * pq[2 * u + 1];
#pragma unroll
      for (int s2 = 0; s2 < u; ++s2) {
        cu = fmaf(w[s2], gku[s2], cu);
        eu = fmaf(w[s2], gqu[s2], eu);
      }
      const float de = sm.beta[u] * (sm.v[u][rr] - al * cu);
      un[u] = u < T ? de : 0.0f;
      o[u] = u < T ? round_bf(fmaf(al, eu, de * gqu[u])) : 0.0f;
#pragma unroll
      for (int s2 = 0; s2 < u; ++s2) w[s2] *= al;
      w[u] = de;
      A *= al;
    }
  }
  const int lu = lane & 7;
  {
    float ov = 0.0f, uv = 0.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) {
      ov = lu == u ? o[u] : ov;
      uv = lu == u ? un[u] : uv;
    }
    if (lu < T) {
      sm.o[lu][rr] = ov;
      sm.unew[lu][rr] = uv;
    }
  }
#pragma unroll
  for (int u = 0; u < NQ; ++u) o[u] *= o[u];
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {
#pragma unroll
    for (int u = 0; u < NQ; ++u) o[u] += __shfl_xor_sync(0xffffffffu, o[u], off);
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (lu < T) {
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) ss = lu == u ? o[u] : ss;
    const int dr = kSmSplit * vh + (lane >> 3);
    const uint32_t dst = cluster_addr(&sm.part[lu][8 * qr + warp], dr), bar = cluster_addr(&sm.part_bar, dr);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(dst),
                 "r"(__float_as_uint(ss)), "r"(bar)
                 : "memory");
  }
  __syncthreads();
  if (warp < T) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}" ::"r"(part_bar)
        : "memory");
    const float ov = sm.o[warp][lane];
    float pc[kSmSplit];
#pragma unroll
    for (int c = 0; c < kSmSplit; ++c) {
      const float4 a = *reinterpret_cast<const float4*>(&sm.part[warp][8 * c]);
      const float4 b = *reinterpret_cast<const float4*>(&sm.part[warp][8 * c + 4]);
      pc[c] = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    }
    const float ss = ((pc[0] + pc[1]) + pc[2]) + pc[3];
    const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
    const float y = round_bf(ov * rstd * (nw * silu_f(bf2f(__ushort_as_bfloat16(zraw)))));
    const int64_t row = bos + warp;
    if (p.out) p.out[row * p.ld_out + col + lane] = __float2bfloat16(y);
    if constexpr (QL != 0) {
      const float amax = q36k::warp_max(fabsf(y));
      const uint32_t sc = mx::float_to_ue8m0(amax * (1.0f / 448.0f));
      const float inv = mx::ue8m0_to_inv_scale(sc);
      p.xq[row * kHV * kD + col + lane] = __nv_cvt_float_to_fp8(y * inv, __NV_SATFINITE, __NV_E4M3);
      if (lane == 0) p.xsf[mx::sf_offset<kL>(row, col / 32, kHV * kD / 32)] = static_cast<uint8_t>(sc);
    }
  }

  __nv_bfloat16* const ckc =
      cdst >= 0 ? static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride : nullptr;
  if (warp < NQ) {
    if (t < T) {
      if (qkduty) {
        *reinterpret_cast<uint2*>(win + (t + 2) * kConvDim + chd) = vh == 0 ? eq[3] : ek[3];
        if (t == 0) {
          *reinterpret_cast<uint2*>(win + chd) = vh == 0 ? eq[1] : ek[1];
          *reinterpret_cast<uint2*>(win + kConvDim + chd) = vh == 0 ? eq[2] : ek[2];
          if (ckc) {
#pragma unroll
            for (int k = 0; k < 3; ++k) *reinterpret_cast<uint2*>(ckc + k * kConvDim + chd) = ckw[k];
          }
        }
      }
      if ((lane >> 2) == rank) {
        reinterpret_cast<uint2*>(ring_k + t * kD)[lane] = make_uint2(pack_bf2(kx.x, kx.y), pack_bf2(kx.z, kx.w));
      }
    }
  } else {
    uint16_t* const wv = reinterpret_cast<uint16_t*>(win + chv);
    if (vb == 0) {
      wv[0] = bf_bits(ev[1]);
      wv[kConvDim] = bf_bits(ev[2]);
      if (ckc) {
#pragma unroll
        for (int k = 0; k < 3; ++k) reinterpret_cast<uint16_t*>(ckc + chv)[k * kConvDim] = bf_bits(ckv[k]);
      }
    }
#pragma unroll
    for (int tt = 0; tt < kVT; ++tt) {
      if (vb + tt < T) {
        wv[(vb + tt + 2) * kConvDim] = bf_bits(ev[3 + tt]);
        reinterpret_cast<uint16_t*>(ring_u + (vb + tt) * kD)[kSmRows * qr + lane] = bf_bits(sm.unew[vb + tt][lane]);
      }
    }
  }
  if (qr == 0 && tid < T) ring_d[tid] = sm.dec[tid];
}

[[maybe_unused]]
__global__ void __launch_bounds__(256) replay_advance_kernel(const DecodeParams p) {
  const int seq = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (seq >= p.nseq) return;
  const int bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  if (T < 1 || T > p.max_q) return;
  const int sl = ring_slot_of(p.b, seq, p.b.slots[seq]);
  const int h_base = clamp_n<kReplayCap>(p.ring_len[sl]);
  const int n = clamp_n<kMaxQ>(p.n_commit[sl]);
  const int h = min(h_base + n, kReplayCap);
  p.ring_len[sl] = (p.commit || (h + T > kReplayCap)) ? 0 : h;
}

constexpr int64_t kPfChunk = 16 << 10;
constexpr int kPfSsm = static_cast<int>((int64_t(Q36K_GDN_SSM_ELEMS) * 2 + kPfChunk - 1) / kPfChunk);
constexpr int kPfConv = static_cast<int>((int64_t(Q36K_GDN_CONV_ELEMS) * 2 + kPfChunk - 1) / kPfChunk);
constexpr int kPfPend = static_cast<int>((int64_t(Q36K_GDN_PEND_BYTES) + kPfChunk - 1) / kPfChunk);
constexpr int kPfSeqChunks = kPfSsm + kPfConv + kPfPend;
struct PfRegions {
  const char* p[2];
  int64_t bytes[2];
};

__device__ __forceinline__ void bulk_prefetch_l2(const char* base, int64_t total, int64_t k) {
  const int64_t off = k * kPfChunk;
  const uint32_t len = static_cast<uint32_t>(min(kPfChunk, total - off));
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + off), "r"(len) : "memory");
}

[[maybe_unused]]
__global__ void __launch_bounds__(32) prefetch_state_kernel(const q36k_gdn_state st, const int32_t* slots,
                                                             const int32_t* rslots,
                                                             int n, const PfRegions g) {
  const int64_t nseq = static_cast<int64_t>(n) * kPfSeqChunks;
  const int64_t ng0 = div_up(g.bytes[0], kPfChunk), total = nseq + ng0 + div_up(g.bytes[1], kPfChunk);
  for (int64_t c = int64_t(blockIdx.x) * 32 + threadIdx.x; c < total; c += int64_t(gridDim.x) * 32) {
    if (c < nseq) {
      const int i = static_cast<int>(c / kPfSeqChunks), k = static_cast<int>(c % kPfSeqChunks);
      const int64_t slot = __ldg(slots + i);
      if (k < kPfSsm) {
        bulk_prefetch_l2(static_cast<const char*>(st.ssm) + slot * st.ssm_stride * 2, int64_t(Q36K_GDN_SSM_ELEMS) * 2,
                         k);
      } else if (k < kPfSsm + kPfConv) {
        bulk_prefetch_l2(static_cast<const char*>(st.conv) + slot * st.conv_stride * 2,
                         int64_t(Q36K_GDN_CONV_ELEMS) * 2, k - kPfSsm);
      } else {
        const int64_t rslot = rslots != nullptr ? __ldg(rslots + i) : slot;
        bulk_prefetch_l2(static_cast<const char*>(st.pend) + rslot * st.pend_stride, Q36K_GDN_PEND_BYTES,
                         k - kPfSsm - kPfConv);
      }
    } else if (c < nseq + ng0) {
      bulk_prefetch_l2(g.p[0], g.bytes[0], c - nseq);
    } else {
      bulk_prefetch_l2(g.p[1], g.bytes[1], c - nseq - ng0);
    }
  }
}

[[maybe_unused]]
__global__ void __launch_bounds__(128) commit_conv_kernel(const DecodeParams p) {
  q36k::pdl_wait();
  const int seq = blockIdx.x;
  const int slot = p.b.slots[seq];
  if (p.b.positions[seq] < 0) return;
  int n = p.n_commit[ring_slot_of(p.b, seq, slot)];
  n = n < 0 ? 0 : (n > kMaxQ ? kMaxQ : n);
  if (n == 0) return;
  const int ch = (blockIdx.y * 128 + threadIdx.x) * 8;
  __nv_bfloat16* win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride + ch;
  const int jb = crossed_boundary(p.b.positions[seq], n);
  if (jb > 0) {
    const int dst = ckpt_dst_of(p.b, seq);
    if (dst >= 0) {
      __nv_bfloat16* cp = static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(dst) * p.ck.conv_stride + ch;
#pragma unroll
      for (int k = 0; k < 3; ++k)
        *reinterpret_cast<uint4*>(cp + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (jb - 1 + k) * kConvDim);
    }
  }
#pragma unroll
  for (int k = 0; k < 3; ++k)
    *reinterpret_cast<uint4*>(win + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (n - 1 + k) * kConvDim);
}

static_assert(kMaxQ == 7, "instantiations");
#define Q36K_GDN_DECODE_QL(QL)                                                                  \
  template __global__ void decode_kernel<QL, 5>(const __grid_constant__ CUtensorMap, const DecodeParams); \
  template __global__ void decode_kernel<QL, 6>(const __grid_constant__ CUtensorMap, const DecodeParams); \
  template __global__ void decode_kernel<QL, 7>(const __grid_constant__ CUtensorMap, const DecodeParams); \
  template __global__ void small_decode_kernel<QL, 6>(const DecodeParams);                      \
  template __global__ void small_decode_kernel<QL, 7>(const DecodeParams);
Q36K_GDN_DECODE_QL(0)
Q36K_GDN_DECODE_QL(1)
Q36K_GDN_DECODE_QL(2)
#undef Q36K_GDN_DECODE_QL
template __global__ void decode_kernel<0, 1>(const __grid_constant__ CUtensorMap, const DecodeParams);

}
}
