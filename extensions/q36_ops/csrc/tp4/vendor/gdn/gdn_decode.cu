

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
using q36k::mbar_expect_tx;
using q36k::mbar_init;
using q36k::mbar_wait;

constexpr int kTP = kD + 8;
constexpr int kTabRow = kTP * 2;
constexpr int kBaK = 2048;

struct ItemHdr {
  int active;
  int n, T, bos, jb, cdst, slot;
  float gn, gjb;
  int pad[7];
};
static_assert(sizeof(ItemHdr) == 64, "item header");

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
  const int32_t* pend_slots;
  int nseq;
  int max_q;
  int commit;
  int pdl;
  int fold;
};

template <int NP>
__device__ __forceinline__ int clamp_n(int n) {
  return n < 0 ? 0 : (n > NP ? NP : n);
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

__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
  hi = pack_bf2(x0, x1);
  lo = pack_bf2(x0 - bf_lo(hi), x1 - bf_hi(hi));
}
__device__ __forceinline__ void split1(float x, __nv_bfloat16& hi, __nv_bfloat16& lo) {
  hi = __float2bfloat16(x);
  lo = __float2bfloat16(x - __bfloat162float(hi));
}

__device__ __forceinline__ int chan_off(int kh, int s) {
  return s < 2 ? (s * kHK + kh) * kD : (2 * kHK + 2 * kh + s - 2) * kD;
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
constexpr int kOS = 3;
constexpr int kOP = kD + 8;
static_assert(kCW % 4 == 0, "P1: the conv channel group (q, k, v0, v1) of a consumer warp is wg % 4");
static_assert(kParDtb == kParNegA + kHV * 4 && kParNegA % 16 == 0, "gate params");

struct InHdr {
  int active, n, T, bos, jb, cdst, slot, pad;
};
struct UnitHdr {
  int active, n, T, bos, jb, cdst, slot, pad;
};

template <int MQ, int NP>
struct Lay {
  static constexpr int kMaxTok = NP + MQ;
  static constexpr int kCols = NP + 2 * MQ <= 16 ? 16 : 24;

  static constexpr bool kPacked = NP + 2 * MQ <= 20;
  static_assert(MQ >= 1 && MQ <= kMaxQ && NP <= kMaxQ && NP <= 8 && NP + 2 * MQ <= kCols && kMaxTok <= 16,
                "token table");
  static constexpr int kTabBytes = 2 * kCols * kTabRow;

  static constexpr int kItNb = 64;
  static constexpr int kItBeta = kItNb + 4 * kCols;
  static constexpr int kItMb = kItBeta + 4 * kCols;

  static constexpr int kItAb = kItMb + 2 * 8 * kCols * 2;

  static constexpr int kItV = kItAb + 2 * 2 * 8 * 16 * 2;
  static constexpr int kItemBytes = kItV + kMaxTok * kD * 2;

  static constexpr int kInX = 64;
  static constexpr int kInW = kInX + MQ * kUnitCh * 2;
  static constexpr int kInPK = kInW + 3 * kUnitCh * 2;
  static constexpr int kInPV = kInPK + NP * kD * 4;
  static constexpr int kInPG = kInPV + 2 * NP * kD * 2;

  static constexpr int kInBa = kInPG + 2 * 64;
  static constexpr int kInGP = kInBa + MQ * Q36K_GDN_BA_DIM * 2;
  static constexpr int kInBytes = kInGP + 2 * kHV * 4;

  static constexpr int kOutBytes = kTabBytes + 2 * kItemBytes;

  struct Scr {
    UnitHdr uh[kOS];
    float dec[kOS][2][kMaxTok], beta[kOS][2][kMaxTok];
    float gram[16][kCols + 1];
    float rho[2][kMaxTok + 1][kMaxTok + 2];
    float lc[2][kMaxTok][kMaxTok];
    float qc[2][kMaxTok][MQ];
    float bared[kGroups][kCW][4][8];
  };
  static constexpr int kSmIn = kStages * kStageBytes;
  static constexpr int kSmOut = kSmIn + 2 * kInBytes;
  static constexpr int kSmScr = kSmOut + kOS * kOutBytes;
  static constexpr int kSmOSt = kSmScr + (static_cast<int>(sizeof(Scr)) + 15) / 16 * 16;
  static constexpr int kSmBar = kSmOSt + kGroups * 2 * MQ * kOP * 2;

  static constexpr int kBStFull = 0, kBStEmpty = 8 * kGroups * kStages, kBInFull = kBStEmpty + 8 * kStages;
  static constexpr int kBInEmpty = kBInFull + 16;
  static constexpr int kBP1 = kBInEmpty + 16, kBOutFull = kBP1 + 8 * kOS, kBFree = kBOutFull + 8 * kOS;
  static constexpr int kBGo = kBFree + 8 * kOS;
  static constexpr int kSmInfo = kSmBar + (kBGo + 8 + 15) / 16 * 16;
  static constexpr int kSmZero = kSmInfo + kStages * 16;

  static constexpr int kSmBytes = kSmZero + 256 + 1024;
  static_assert(sizeof(InHdr) <= kInX && kInBytes % 16 == 0, "input slot");
  static_assert(kItMb % 16 == 0 && kItAb % 16 == 0 && kItV % 16 == 0 && kItemBytes % 16 == 0 && kTabBytes % 16 == 0,
                "item block");
  static_assert(kSmOut % 16 == 0 && kOutBytes % 16 == 0 && kSmScr % 16 == 0 && kSmBar % 8 == 0 && kSmZero % 16 == 0,
                "smem layout");
  static_assert(kSmBytes <= 227 * 1024, "smem budget");
};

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

template <bool kCkpt>
__device__ __forceinline__ void state_pass(const uint32_t (&a)[8][4], const uint32_t (&ad)[4], float gv, uint32_t kaddr,
                                           uint32_t st0, int wg, int lane, __nv_bfloat16* dst) {
  const int arow = 16 * wg + (lane & 15);
  const int r0 = 16 * wg + (lane >> 2), c0 = 2 * (lane & 3);
#pragma unroll
  for (int kt = 0; kt < kD / 16; ++kt) {
    uint32_t kb[4];
    ldsm_x4_t(kb, kaddr + kt * 32);
    uint32_t r[4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float cc[4] = {gv * bf_lo(a[kt][2 * hf]), gv * bf_hi(a[kt][2 * hf]), gv * bf_lo(a[kt][2 * hf + 1]),
                     gv * bf_hi(a[kt][2 * hf + 1])};
      mma16816(cc, ad, kb[2 * hf], kb[2 * hf]);
      mma16816(cc, ad, kb[2 * hf + 1], 0u);
      r[2 * hf] = pack_bf2(cc[0], cc[1]);
      r[2 * hf + 1] = pack_bf2(cc[2], cc[3]);
      if constexpr (kCkpt) {
        const int col = 16 * kt + 8 * hf + c0;
        *reinterpret_cast<uint32_t*>(dst + r0 * kD + col) = r[2 * hf];
        *reinterpret_cast<uint32_t*>(dst + (r0 + 8) * kD + col) = r[2 * hf + 1];
      }
    }
    if constexpr (!kCkpt) stsm_x4(st0 + st_off(arow, 2 * kt + (lane >> 4)), r[0], r[1], r[2], r[3]);
  }
}

__device__ __forceinline__ void state_pass_sn(const uint32_t (&ad)[4], float gv, uint32_t kaddr, uint32_t st0, int wg,
                                              int lane) {
  const int arow = 16 * wg + (lane & 15);
#pragma unroll 2
  for (int kt = 0; kt < kD / 16; ++kt) {
    uint32_t a[4], kb[4];
    ldsm_x4(a, st0 + st_off(arow, 2 * kt + (lane >> 4)));
    ldsm_x4_t(kb, kaddr + kt * 32);
    uint32_t r[4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float cc[4] = {gv * bf_lo(a[2 * hf]), gv * bf_hi(a[2 * hf]), gv * bf_lo(a[2 * hf + 1]),
                     gv * bf_hi(a[2 * hf + 1])};
      mma16816(cc, ad, kb[2 * hf], kb[2 * hf]);
      mma16816(cc, ad, kb[2 * hf + 1], 0u);
      r[2 * hf] = pack_bf2(cc[0], cc[1]);
      r[2 * hf + 1] = pack_bf2(cc[2], cc[3]);
    }
    stsm_x4(st0 + st_off(arow, 2 * kt + (lane >> 4)), r[0], r[1], r[2], r[3]);
  }
}

__device__ __forceinline__ void delta_frag(const uint32_t (&au)[4], uint32_t bm, int lane, uint32_t (&ad)[4]) {
  const int m = lane >> 3;
  uint32_t b[4];
  ldsm_x4(b, bm + (m >> 1) * 256 + (lane & 7) * 32 + (m & 1) * 16);
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma16816(d, au, b[0], b[1]);
  mma16816(d, au, b[2], b[3]);
  split2(d[0], d[1], ad[0], ad[2]);
  split2(d[2], d[3], ad[1], ad[3]);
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

struct InCopy {
  const void* src;
  uint32_t dst, bytes;
};
template <int MQ, int NP>
__device__ __forceinline__ InCopy in_copy(const DecodeParams& p, int k, int kh, int Tn, int bos, int slot, int pend_slot, int n) {
  using L = Lay<MQ, NP>;
  InCopy c;
  const int nrow = Tn > 0 ? Tn + 3 : 0;
  if (k < 3 * nrow) {
    const int r = k / 3, g = k % 3;
    const int off = g * kD;
    const int colg = g == 0 ? kh * kD : (g == 1 ? (kHK + kh) * kD : (2 * kHK + 2 * kh) * kD);
    c.bytes = g == 2 ? 2 * kD * 2 : kD * 2;
    if (r < Tn) {
      c.src = p.qkvz + static_cast<int64_t>(bos + r) * p.ld_qkvz + colg;
      c.dst = L::kInX + (r * kUnitCh + off) * 2;
    } else {
      const int w = r - Tn;
      c.src = static_cast<const __nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride +
              ((n > 0 ? n - 1 : 0) + w) * kConvDim + colg;
      c.dst = L::kInW + (w * kUnitCh + off) * 2;
    }
    return c;
  }
  k -= 3 * nrow;
  const int nba = p.fold ? 0 : Tn;
  if (k < nba) {
    c.src = p.ba + static_cast<int64_t>(bos + k) * p.ld_ba;
    c.dst = L::kInBa + k * Q36K_GDN_BA_DIM * 2;
    c.bytes = Q36K_GDN_BA_DIM * 2;
    return c;
  }
  k -= nba;
  if (Tn > 0 && k == 0) {
    c.src = p.par + kParNegA;
    c.dst = L::kInGP;
    c.bytes = 2 * kHV * 4;
    return c;
  }
  k -= Tn > 0 ? 1 : 0;
  const uint8_t* const pend0 = static_cast<const uint8_t*>(p.st.pend) + static_cast<int64_t>(pend_slot) * p.st.pend_stride +
                               static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
  if (k == 0) {
    c.src = pend0 + kPendK;
    c.dst = L::kInPK;
    c.bytes = n * kD * 4;
  } else if (k < 3) {
    c.src = pend0 + (k - 1) * Q36K_GDN_PEND_HEAD_BYTES + kPendV;
    c.dst = L::kInPV + (k - 1) * NP * kD * 2;
    c.bytes = n * kD * 2;
  } else {
    c.src = pend0 + (k - 3) * Q36K_GDN_PEND_HEAD_BYTES + kPendDec;
    c.dst = L::kInPG + (k - 3) * 64;
    c.bytes = 64;
  }
  return c;
}

template <int QL, int MQ, int NP, bool kSnC = false>
__global__ void __launch_bounds__(kNT, 1) decode_kernel(const __grid_constant__ CUtensorMap tm, const DecodeParams p) {
  using Ly = Lay<MQ, NP>;
  constexpr int kMaxTok = Ly::kMaxTok, kCols = Ly::kCols, kTabBytes = Ly::kTabBytes;
  constexpr int kItNb = Ly::kItNb, kItBeta = Ly::kItBeta, kItMb = Ly::kItMb, kItAb = Ly::kItAb, kItV = Ly::kItV;
  constexpr int kItemBytes = Ly::kItemBytes, kOutBytes = Ly::kOutBytes, kInBytes = Ly::kInBytes;
  constexpr int kInX = Ly::kInX, kInW = Ly::kInW, kInPK = Ly::kInPK, kInPV = Ly::kInPV, kInPG = Ly::kInPG;
  constexpr int kInBa = Ly::kInBa, kInGP = Ly::kInGP;
  constexpr int kSmIn = Ly::kSmIn, kSmOut = Ly::kSmOut, kSmScr = Ly::kSmScr, kSmOSt = Ly::kSmOSt;
  constexpr int kSmBar = Ly::kSmBar, kSmInfo = Ly::kSmInfo, kSmZero = Ly::kSmZero;
  constexpr int kBStFull = Ly::kBStFull, kBStEmpty = Ly::kBStEmpty, kBInFull = Ly::kBInFull;
  constexpr int kBInEmpty = Ly::kBInEmpty, kBP1 = Ly::kBP1, kBOutFull = Ly::kBOutFull, kBFree = Ly::kBFree;
  constexpr int kBGo = Ly::kBGo;
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sb = (raw + 1023u) & ~1023u;
  unsigned char* const sg = smem_raw + (sb - raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, units = p.nseq * kHK;
  const int nu = static_cast<int>(blockIdx.x) < units ? (units - 1 - static_cast<int>(blockIdx.x)) / G + 1 : 0;
  const uint32_t bar = sb + kSmBar;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) mbar_init(bar + kBStEmpty + 8 * s, kCW);
    for (int s = 0; s < kGroups * kStages; ++s) mbar_init(bar + kBStFull + 8 * s, 1);
    for (int b = 0; b < 2; ++b) {
      mbar_init(bar + kBInFull + 8 * b, 1);
      mbar_init(bar + kBInEmpty + 8 * b, kCW);
    }
    for (int b = 0; b < kOS; ++b) {
      mbar_init(bar + kBP1 + 8 * b, kCW);
      mbar_init(bar + kBOutFull + 8 * b, kPW);
      mbar_init(bar + kBFree + 8 * b, kGroups * kCW);
    }
    mbar_init(bar + kBGo, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 32 + 256 / 16) reinterpret_cast<uint4*>(sg + kSmZero)[tid - 32] = make_uint4(0, 0, 0, 0);
  __syncthreads();

  if (warp == 0 || warp == kInWarp) {

    if (warp == kInWarp) {
      q36k::pdl_wait();
      if (p.pdl) q36k::pdl_trigger();
    }

    const uint64_t pol = evict_first_policy();
    int* const info = reinterpret_cast<int*>(sg + kSmInfo);
    const auto store_stage = [&](int s) {
      if (info[4 * s + 2]) {
        const uint32_t st = sb + s * kStageBytes;
        tma_store_3d(&tm, 0, info[4 * s + 1] * kD, info[4 * s], st, pol);
        tma_store_3d(&tm, 64, info[4 * s + 1] * kD, info[4 * s], st + 16384, pol);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    };
    int mslot = 0, mbos = 0, mT = 0, mn = 0, mjb = 0, mcdst = -1;
    const auto fetch_meta = [&](int i0) {
      const int i = i0 + lane;
      if (i < nu) {
        const int seq = (static_cast<int>(blockIdx.x) + i * G) / kHK;
        mslot = p.b.slots[seq];
        int pos = 0;
        if (p.commit) {
          pos = p.b.positions[seq];
        } else {
          mbos = p.b.cu_seqlens[seq];
          mT = p.b.cu_seqlens[seq + 1] - mbos;
          if (mT >= 1 && mT <= p.max_q) pos = p.b.positions[mbos];
        }
        mn = 0;
        if (mslot > 0 && pos >= 0 && p.pend_slots[seq] >= 0)
          mn = clamp_n<NP>(p.n_commit[p.pend_slots[seq]]);
        mjb = crossed_boundary(pos, mn);
        mcdst = mjb > 0 ? ckpt_dst_of(p.b, seq) : -1;
      }
    };
    for (int i = 0; i < nu; ++i) {
      if ((i & 31) == 0) fetch_meta(i);
      const int ml = i & 31;
      const int slot = __shfl_sync(0xffffffffu, mslot, ml), bos = __shfl_sync(0xffffffffu, mbos, ml);
      const int T = __shfl_sync(0xffffffffu, mT, ml), n = __shfl_sync(0xffffffffu, mn, ml);
      const int jb = __shfl_sync(0xffffffffu, mjb, ml), cdst = __shfl_sync(0xffffffffu, mcdst, ml);
      const int kh = (static_cast<int>(blockIdx.x) + i * G) % kHK;
      const bool active = slot > 0 && (p.commit ? n > 0 :
          (p.pend_slots[(static_cast<int>(blockIdx.x) + i * G) / kHK] >= 0 && T >= 1 && T <= p.max_q));
      const int Tn = active && !p.commit ? T : 0;
      if (warp == kInWarp) {

        const int ib = i & 1;
        const uint32_t ins = sb + kSmIn + ib * kInBytes, inf = bar + kBInFull + 8 * ib;
        const int nrow = Tn > 0 ? Tn + 3 : 0;
        const int npend = active && n > 0 ? 5 : 0;
        const int nba = p.fold ? 0 : Tn;
        const int ncopy = 3 * nrow + nba + (Tn > 0 ? 1 : 0) + npend;
        const uint32_t bytes =
            nrow * kUnitCh * 2 + nba * Q36K_GDN_BA_DIM * 2 + (Tn > 0 ? 2 * kHV * 4 : 0) + (npend ? n * kD * 8 + 128 : 0);
        if (i >= 2) mbar_wait(bar + kBInEmpty + 8 * ib, ((i >> 1) - 1) & 1);
        if (lane == 0) {
          InHdr h;
          h.active = active;
          h.n = n;
          h.T = T;
          h.bos = bos;
          h.jb = jb;
          h.cdst = cdst;
          h.slot = slot;
          h.pad = 0;
          *reinterpret_cast<InHdr*>(sg + kSmIn + ib * kInBytes) = h;
          if (bytes) mbar_expect_tx(inf, bytes);
        }
        __syncwarp();
        for (int k = lane; k < ncopy; k += 32) {
          const InCopy cp = in_copy<MQ, NP>(p, k, kh, Tn, bos, slot,
              p.pend_slots[(static_cast<int>(blockIdx.x) + i * G) / kHK], n);
          bulk_load(ins + cp.dst, cp.src, cp.bytes, inf, pol);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(inf);
        if (lane == 0 && i == (nu > 1 ? 1 : 0)) mbar_arrive(bar + kBGo);
        continue;
      }

      if (lane == 0) {
        if (i == 0 && !p.pdl) mbar_wait(bar + kBGo, 0);
        for (int e = 0; e < 2; ++e) {
          const int j = 2 * i + e, s = j % kStages, hv = 2 * kh + e;
          if (j >= kStages) {
            mbar_wait(bar + kBStEmpty + 8 * s, ((j / kStages) - 1) & 1);
            if (info[4 * s + 2]) {
              store_stage(s);
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          }
          info[4 * s] = slot;
          info[4 * s + 1] = hv;
          info[4 * s + 2] = active && n > 0;
          const uint32_t st = sb + s * kStageBytes, full = bar + kBStFull + 8 * (e * kStages + s);
          if (active) {
            mbar_expect_tx(full, 32768);
            tma_load_3d(st, &tm, 0, hv * kD, slot, full, pol);
            tma_load_3d(st + 16384, &tm, 64, hv * kD, slot, full, pol);
          }
          mbar_arrive(full);
        }
      }
      __syncwarp();
    }
    if (warp == 0 && lane == 0) {
      for (int j = 2 * nu > kStages ? 2 * nu - kStages : 0; j < 2 * nu; ++j) {
        mbar_wait(bar + kBStEmpty + 8 * (j % kStages), (j / kStages) & 1);
        store_stage(j % kStages);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    return;
  }

  typename Ly::Scr& sc = *reinterpret_cast<typename Ly::Scr*>(sg + kSmScr);
  if (warp >= kPrepW0) {

    const int pt = tid - 32 * kPrepW0, pw = pt >> 5;
    q36k::pdl_wait();
    if constexpr (QL != 0) {
      zero_sf_pad<QL>(p.xsf, p.q_m, pt, 32 * kPW, blockIdx.x, gridDim.x);
    }
    for (int i = 0; i < nu; ++i) {
      const int ob = i % kOS;
      mbar_wait(bar + kBP1 + 8 * ob, (i / kOS) & 1);
      bar_sync(kBarPrep, 32 * kPW);
      const UnitHdr uh = sc.uh[ob];
      unsigned char* const out = sg + kSmOut + ob * kOutBytes;
      __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);
      unsigned char* const items = out + kTabBytes;
      if (!uh.active) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + kBOutFull + 8 * ob);
        continue;
      }
      const int n = uh.n, T = uh.T, NT = n + T, jb = uh.jb, cdst = uh.cdst;

      const auto gram_tile = [&](int ct) {
        const int g = lane >> 2, tq = lane & 3;
        const uint32_t ta = smem_u32(tab + (lane & 15) * kTP + 8 * (lane >> 4));
        const uint32_t tb = smem_u32(tab + ((lane >> 4) * kCols + 8 * ct + (lane & 7)) * kTP + 8 * ((lane >> 3) & 1));
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) {
          uint32_t ah[4], al[4], b[4];
          ldsm_x4(ah, ta + kt * 32);
          ldsm_x4(al, ta + kCols * kTabRow + kt * 32);
          ldsm_x4(b, tb + kt * 32);
          mma16816(d, ah, b[0], b[1]);
          mma16816(d, ah, b[2], b[3]);
          mma16816(d, al, b[0], b[1]);
        }
        const int c0 = 8 * ct + 2 * tq;
        sc.gram[g][c0] = d[0];
        sc.gram[g][c0 + 1] = d[1];
        sc.gram[g + 8][c0] = d[2];
        sc.gram[g + 8][c0 + 1] = d[3];
      };
      const auto rho_col = [&](int h, int c) {
        if (c > NT) return;
        const int t = c - 1;
        const float* const dec = sc.dec[ob][h];
        float x = 1.0f;
        sc.rho[h][t + 1][t + 1] = 1.0f;
        for (int s = t - 1; s >= -1; --s) {
          x *= dec[s + 1];
          sc.rho[h][s + 1][t + 1] = x;
        }
      };
      if constexpr (kCols == 16) {
        if (pw < 2) {
          gram_tile(pw);
        } else {
          rho_col(pw - 2, lane);
        }
      } else {
        static_assert(kCols == 24 && kMaxTok < 16, "P2 warp split");
        if (pw < 3) {
          if (8 * pw < NT + T) gram_tile(pw);
        } else {
          rho_col(lane >> 4, lane & 15);
        }
      }
      bar_sync(kBarPrep, 32 * kPW);

      constexpr int kLQ = kMaxTok * kMaxTok + kMaxTok * MQ;
      for (int e = pt; e < 2 * kLQ; e += 32 * kPW) {
        const int h = e / kLQ, f = e % kLQ;
        const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
        if (f < kMaxTok * kMaxTok) {
          const int t = f / kMaxTok, s = f % kMaxTok;
          if (s < t && t < NT) sc.lc[h][t][s] = R[s + 1][t + 1] * sc.gram[s][t];
        } else {
          const int s = (f - kMaxTok * kMaxTok) / MQ, u = (f - kMaxTok * kMaxTok) % MQ;
          if (u < T && s <= n + u) sc.qc[h][s][u] = R[s + 1][n + u + 1] * sc.gram[s][NT + u];
        }
      }
      bar_sync(kBarPrep, 32 * kPW);

      const int h = pw >> 1;
      const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
      const float* const beta = sc.beta[ob][h];
      unsigned char* const blk = items + h * kItemBytes;
      {

        const bool mrole = (pw & 1) == 0;
        const int j = mrole ? lane & 15 : lane & 7, half = lane >> 4;
        float x[kMaxTok];
#pragma unroll
        for (int t = 0; t < kMaxTok; ++t) {
          float a = t == j ? 1.0f : 0.0f;
          if (t < NT) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < t; ++s) acc = fmaf(sc.lc[h][t][s], x[s], acc);
            a = fmaf(-beta[t], acc, a);
          }
          x[t] = a;
        }
        if (mrole) {
          __nv_bfloat16* const mb = reinterpret_cast<__nv_bfloat16*>(blk + kItMb);
#pragma unroll
          for (int uu = 0; uu < 4; ++uu) {
            const int u = 4 * half + uu;
            float m = 0.0f;
            if (u < T) {
              if (j < NT) {
#pragma unroll
                for (int s = 0; s < kMaxTok; ++s)
                  if (s <= n + u) m = fmaf(x[s], sc.qc[h][s][u], m);
              } else if (j == NT + u) {
                m = R[0][n + u + 1];
              }
            }
            split1(m, mb[u * kCols + j], mb[8 * kCols + u * kCols + j]);
          }
          if constexpr (kCols > 16) {
            for (int e = lane; e < 8 * (kCols - 16); e += 32) {
              const int u = e / (kCols - 16), jj = 16 + e % (kCols - 16);
              const float m = u < T && jj == NT + u ? R[0][n + u + 1] : 0.0f;
              split1(m, mb[u * kCols + jj], mb[8 * kCols + u * kCols + jj]);
            }
          }
        } else {
          const int which = (lane >> 3) & 1;
          if (which == 0 || cdst >= 0) {
            __nv_bfloat16* const ab = reinterpret_cast<__nv_bfloat16*>(blk + kItAb);
            const int m = which ? jb : n;
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
              const int t = 4 * half + tt;
              const float xt = half ? x[4 + tt] : x[tt];
              const float a = (t < m && j <= t) ? R[t + 1][m] * xt : 0.0f;
              __nv_bfloat16 hi, lo;
              split1(a, hi, lo);
              __nv_bfloat16* const o = ab + which * 256 + t * 16;
              o[j] = hi;
              o[8 + j] = hi;
              o[128 + j] = lo;
              o[128 + 8 + j] = __float2bfloat16(0.0f);
            }
          }
          if (lane < kCols) {
            const int c = lane;
            reinterpret_cast<float*>(blk + kItNb)[c] = c < NT ? -beta[c] * R[0][c + 1] : (c < NT + T ? 1.0f : 0.0f);
            reinterpret_cast<float*>(blk + kItBeta)[c] = c < NT ? beta[c] : 0.0f;
            if (c < 16) {
              const int hw[7] = {1, n, T, uh.bos, jb, cdst, uh.slot};
              uint32_t v = 0;
#pragma unroll
              for (int k = 0; k < 7; ++k) v = c == k ? static_cast<uint32_t>(hw[k]) : v;
              v = c == 7 ? __float_as_uint(R[0][n]) : (c == 8 ? __float_as_uint(R[0][jb]) : v);
              reinterpret_cast<uint32_t*>(blk)[c] = v;
            }
          }
        }
      }
      static_assert(offsetof(ItemHdr, gn) == 28 && offsetof(ItemHdr, gjb) == 32, "header words");
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + kBOutFull + 8 * ob);
    }
    return;
  }

  const int cw = warp - 1, gi = cw / kCW, wg = cw % kCW, gt = 32 * wg + lane;
  constexpr int kGT = 32 * kCW;

  const auto ba_unit = [&](int i) {
    const int u = static_cast<int>(blockIdx.x) + i * G, seq = u / kHK, kh = u % kHK;
    const int bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
    if (p.b.slots[seq] <= 0 || T < 1 || T > p.max_q) return;
    float(&red)[kCW][4][8] = sc.bared[gi];
    ba_partials(p, kh, bos, T, wg, lane, red);
    bar_sync(1 + gi, kGT);
    if (gt < 4 * T) {
      const int r = gt & 3, t = gt >> 2;
      float v = red[0][r][t];
#pragma unroll
      for (int q = 1; q < kCW; ++q) v += red[q][r][t];
      __nv_bfloat16* const ba = reinterpret_cast<__nv_bfloat16*>(sg + kSmIn + (i & 1) * kInBytes + kInBa);
      ba[t * Q36K_GDN_BA_DIM + (r & 2 ? kHV : 0) + 2 * kh + (r & 1)] = __float2bfloat16(v);
    }
    bar_sync(1 + gi, kGT);
  };

  const auto p1 = [&](int i) {
    const int kh = (static_cast<int>(blockIdx.x) + i * G) % kHK, ib = i & 1, ob = i % kOS;

    uint2 tw[4] = {};
    if (!p.commit) {
      const __nv_bfloat16* const tp =
          reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW) + chan_off(kh, wg & 3) + 4 * lane;
#pragma unroll
      for (int j = 0; j < 4; ++j) tw[j] = __ldg(reinterpret_cast<const uint2*>(tp + j * kConvDim));
    }
    mbar_wait(bar + kBInFull + 8 * ib, (i >> 1) & 1);
    const unsigned char* const in = sg + kSmIn + ib * kInBytes;
    const InHdr ih = *reinterpret_cast<const InHdr*>(in);
    unsigned char* const out = sg + kSmOut + ob * kOutBytes;
    __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);
    unsigned char* const items = out + kTabBytes;
    const int T = p.commit ? 0 : ih.T;
    if (gt == 0) {
      UnitHdr u;
      u.active = ih.active;
      u.n = ih.n;
      u.T = T;
      u.bos = ih.bos;
      u.jb = ih.jb;
      u.cdst = ih.cdst;
      u.slot = ih.slot;
      u.pad = 0;
      sc.uh[ob] = u;
    }
    if (!ih.active) {
      if (!p.commit && (ih.slot <= 0 || ih.T > p.max_q)) {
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
      if (gt < 2) *reinterpret_cast<ItemHdr*>(items + gt * kItemBytes) = ItemHdr{};
    } else {
      const int n = ih.n, NT = n + T, jb = ih.jb, cdst = ih.cdst, slot = ih.slot;
      const int pend_slot = p.pend_slots[(static_cast<int>(blockIdx.x) + i * G) / kHK];
      uint8_t* const pend0 = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(pend_slot) * p.st.pend_stride +
                             static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
      if (!p.commit) {
        __nv_bfloat16* const win =
            static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
        if (cdst >= 0) {
          __nv_bfloat16* const ck =
              static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride;
          for (int q = wg; q < 12; q += kCW) {
            const int o = (q >> 2) * kConvDim + chan_off(kh, q & 3) + 4 * lane;
            *reinterpret_cast<uint2*>(ck + o) = *reinterpret_cast<const uint2*>(win + (jb - 1) * kConvDim + o);
          }
          bar_sync(1 + gi, kGT);
        }
        for (int q = wg; q < 4 * T; q += kCW) {
          const int g = q & 3, t = q >> 2;
          const int co = (g * kD + 4 * lane) * 2;
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int si = t + j;
            const uint2 wv = tw[j];
            const uint2 xv = *reinterpret_cast<const uint2*>(
                in + (si < 3 ? kInW + si * kUnitCh * 2 : kInX + (si - 3) * kUnitCh * 2) + co);
            acc[0] = fmaf(bf_lo(wv.x), bf_lo(xv.x), acc[0]);
            acc[1] = fmaf(bf_hi(wv.x), bf_hi(xv.x), acc[1]);
            acc[2] = fmaf(bf_lo(wv.y), bf_lo(xv.y), acc[2]);
            acc[3] = fmaf(bf_hi(wv.y), bf_hi(xv.y), acc[3]);
          }
          const uint2 cr =
              make_uint2(pack_bf2(silu_f(acc[0]), silu_f(acc[1])), pack_bf2(silu_f(acc[2]), silu_f(acc[3])));
          if (g >= 2) {
            const int h = g - 2;
            *reinterpret_cast<uint2*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + t * kD * 2 + lane * 8) = cr;
            *reinterpret_cast<uint2*>(items + h * kItemBytes + kItV + (n + t) * kD * 2 + lane * 8) = cr;
          } else {
            const float val[4] = {bf_lo(cr.x), bf_hi(cr.x), bf_lo(cr.y), bf_hi(cr.y)};
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss = fmaf(val[k], val[k], ss);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            const float s = g == 0 ? rsqrtf(ss + kEps) * kQScale : rsqrtf(ss + kEps);
            const float4 x = make_float4(val[0] * s, val[1] * s, val[2] * s, val[3] * s);
            uint2 hi, lo;
            split2(x.x, x.y, hi.x, lo.x);
            split2(x.z, x.w, hi.y, lo.y);
            const int row = g == 0 ? NT + t : n + t;
            *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = hi;
            *reinterpret_cast<uint2*>(tab + (kCols + row) * kTP + 4 * lane) = lo;
            if (g == 1) *reinterpret_cast<float4*>(pend0 + kPendK + t * kD * 4 + lane * 16) = x;
          }
        }

        for (int q = wg; q < 4 * (T + 2); q += kCW) {
          const int g = q & 3, r = q >> 2;
          const unsigned char* const src =
              r < 2 ? in + kInW + (1 + r) * kUnitCh * 2 : in + kInX + (r - 2) * kUnitCh * 2;
          *reinterpret_cast<uint2*>(win + r * kConvDim + chan_off(kh, g) + 4 * lane) =
              *reinterpret_cast<const uint2*>(src + (g * kD + 4 * lane) * 2);
        }
      }

      for (int k = gt; k < n * 32; k += kGT) {
        const int t = k >> 5, l = k & 31;
        const float4 x = *reinterpret_cast<const float4*>(in + kInPK + (t * kD + 4 * l) * 4);
        uint2 hi, lo;
        split2(x.x, x.y, hi.x, lo.x);
        split2(x.z, x.w, hi.y, lo.y);
        *reinterpret_cast<uint2*>(tab + t * kTP + 4 * l) = hi;
        *reinterpret_cast<uint2*>(tab + (kCols + t) * kTP + 4 * l) = lo;
      }
      for (int k = gt; k < 2 * n * 16; k += kGT) {
        const int h = k / (n * 16), r = k % (n * 16);
        *reinterpret_cast<uint4*>(items + h * kItemBytes + kItV + r * 16) =
            *reinterpret_cast<const uint4*>(in + kInPV + h * NP * kD * 2 + r * 16);
      }

      if (gt < 2 * kMaxTok) {
        const int h = gt / kMaxTok, t = gt % kMaxTok;
        if (t < n) {
          sc.dec[ob][h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[t];
          sc.beta[ob][h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[8 + t];
        }
      }
      if (gt >= 32 && gt < 32 + 2 * T) {
        const int u = (gt - 32) >> 1, h = gt & 1, hv = 2 * kh + h;
        const __nv_bfloat16* const bar_ = reinterpret_cast<const __nv_bfloat16*>(in + kInBa) + u * Q36K_GDN_BA_DIM;
        const float* const gp = reinterpret_cast<const float*>(in + kInGP);
        const float gdec = expf(gp[hv] * softplus_f(bf2f(bar_[kHV + hv]) + gp[kHV + hv]));
        const float gbeta = sigmoid_f(bf2f(bar_[hv]));
        sc.dec[ob][h][n + u] = gdec;
        sc.beta[ob][h][n + u] = gbeta;
        reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendDec)[u] = gdec;
        reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendBeta)[u] = gbeta;
      }
    }
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(bar + kBInEmpty + 8 * ib);
      mbar_arrive(bar + kBP1 + 8 * ob);
    }
  };

  const int g = lane >> 2, tq = lane & 3;
  float4 nw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int arow = 16 * wg + (lane & 15);
  const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
  const uint32_t zero = sb + kSmZero;
  __nv_bfloat16* const ost = reinterpret_cast<__nv_bfloat16*>(sg + kSmOSt) + gi * 2 * MQ * kOP;
  int ocnt = 0;

  for (int i = -1; i < nu; ++i) {
    const bool steady = i >= 1 && gi == (i & 1);
    const int pu = i < 0 ? gi : (steady ? i + 2 : (i == 1 ? 2 : nu));
    if (pu < nu) {
      if (steady) mbar_wait(bar + kBFree + 8 * (pu % kOS), ((i - 1) / kOS) & 1);
      if (p.fold) ba_unit(pu);
    }
    if (i < 0) {
      q36k::pdl_wait();
      if (!p.commit) nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
    }
    if (pu < nu) p1(pu);
    if (i < 0) continue;
    const int j = 2 * i + gi, s = j % kStages, ob = i % kOS;
    const uint32_t st0 = sb + s * kStageBytes;
    const uint32_t ot = sb + kSmOut + ob * kOutBytes;
    const uint32_t oi = ot + kTabBytes + gi * kItemBytes;
    const unsigned char* const oip = sg + kSmOut + ob * kOutBytes + kTabBytes + gi * kItemBytes;
    mbar_wait(bar + kBOutFull + 8 * ob, (i / kOS) & 1);
    mbar_wait(bar + kBStFull + 8 * (gi * kStages + s), (j / kStCycle) & 1);
    const ItemHdr& h = *reinterpret_cast<const ItemHdr*>(oip);
    const int active = h.active, n = h.n, T = h.T;
    if (!active) {
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bar + kBStEmpty + 8 * s);
        mbar_arrive(bar + kBFree + 8 * ob);
      }
      continue;
    }
    const int NT = n + T, NC = NT + T;
    const int hv = 2 * ((static_cast<int>(blockIdx.x) + i * G) % kHK) + gi;
    uint2 zv = make_uint2(0, 0);
    if (wg < T)
      zv = __ldg(reinterpret_cast<const uint2*>(p.qkvz + static_cast<int64_t>(h.bos + wg) * p.ld_qkvz + kZCol +
                                                hv * kD + 4 * lane));

    uint32_t a[8][4];
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool three = kCols > 16 && NC > 16;
    {
      float c0l[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const bool two = NC > 8;
      const uint32_t tbh = btok < NC ? ot + (btok * kTP + bcol) * 2 : zero + bcol * 2;
      const uint32_t tbl = btok < NC ? tbh + kCols * kTabRow : tbh;
#pragma unroll
      for (int kt = 0; kt < kD / 16; ++kt) {
        ldsm_x4(a[kt], st0 + st_off(arow, 2 * kt + (lane >> 4)));
        uint32_t bh[4], bl[4];
        ldsm_x4(bh, tbh + kt * 32);
        ldsm_x4(bl, tbl + kt * 32);
        mma16816(c0, a[kt], bh[0], bh[1]);
        mma16816(c0l, a[kt], bl[0], bl[1]);
        if (two) {
          mma16816(c1, a[kt], bh[2], bh[3]);
          mma16816(c1l, a[kt], bl[2], bl[3]);
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        c0[e] += c0l[e];
        c1[e] += c1l[e];
      }
    }

    uint32_t wh[4], wl[4];
    {

      const uint32_t va = btok < NT ? oi + kItV + (btok * kD + 16 * wg + bcol) * 2 : zero;
      uint32_t vf[4];
      ldsm_x4_t(vf, va);
      const float* const nbp = reinterpret_cast<const float*>(oip + kItNb);
      const float* const bep = reinterpret_cast<const float*>(oip + kItBeta);
      const float2 nb0 = *reinterpret_cast<const float2*>(nbp + 2 * tq);
      const float2 nb1 = *reinterpret_cast<const float2*>(nbp + 8 + 2 * tq);
      const float2 be0 = *reinterpret_cast<const float2*>(bep + 2 * tq);
      const float2 be1 = *reinterpret_cast<const float2*>(bep + 8 + 2 * tq);
      const float w[8] = {fmaf(nb0.x, c0[0], be0.x * bf_lo(vf[0])), fmaf(nb0.y, c0[1], be0.y * bf_hi(vf[0])),
                          fmaf(nb0.x, c0[2], be0.x * bf_lo(vf[1])), fmaf(nb0.y, c0[3], be0.y * bf_hi(vf[1])),
                          fmaf(nb1.x, c1[0], be1.x * bf_lo(vf[2])), fmaf(nb1.y, c1[1], be1.y * bf_hi(vf[2])),
                          fmaf(nb1.x, c1[2], be1.x * bf_lo(vf[3])), fmaf(nb1.y, c1[3], be1.y * bf_hi(vf[3]))};
#pragma unroll
      for (int q = 0; q < 4; ++q) split2(w[2 * q], w[2 * q + 1], wh[q], wl[q]);
    }
    if (T > 0) {
      const int m = lane >> 3;
      uint32_t mb[4];
      ldsm_x4(mb, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + (m & 1) * 16);
      float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma16816(o4, wh, mb[0], mb[1]);
      mma16816(o4, wl, mb[0], mb[1]);
      mma16816(o4, wh, mb[2], mb[3]);
      if constexpr (kCols > 16) {
        if (three) {

          const int rr = lane & 7;
          float s2[4];
          if constexpr (Ly::kPacked) {
            const int coff = bcol + 16 * (lane >> 4);
            const uint32_t tb2 =
                16 + (rr & 3) < NC ? ot + (((rr < 4 ? 0 : kCols) + 16 + (rr & 3)) * kTP + coff) * 2 : zero + coff * 2;
            float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kp = 0; kp < kD / 32; ++kp) {
              uint32_t b2[4];
              ldsm_x4(b2, tb2 + kp * 64);
              mma16816(c2, a[2 * kp], b2[0], b2[1]);
              mma16816(c2b, a[2 * kp + 1], b2[2], b2[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              c2[e] += c2b[e];
              s2[e] = c2[e] + __shfl_down_sync(0xffffffffu, c2[e], 2);
            }
          } else {
            const uint32_t tb2 =
                16 + rr < NC ? ot + (((lane >> 4) * kCols + 16 + rr) * kTP + bcol) * 2 : zero + bcol * 2;
            float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kt = 0; kt < kD / 16; ++kt) {
              uint32_t b2[4];
              ldsm_x4(b2, tb2 + kt * 32);
              mma16816(c2, a[kt], b2[0], b2[1]);
              mma16816(c2l, a[kt], b2[2], b2[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) s2[e] = c2[e] + c2l[e];
          }
          constexpr int kW2 = Ly::kPacked ? 2 : 4;
          uint32_t ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
          if (tq < kW2) {
            const float2 nb2 =
                *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(oip + kItNb) + 16 + 2 * tq);
            split2(nb2.x * s2[0], nb2.y * s2[1], ah[0], al[0]);
            split2(nb2.x * s2[2], nb2.y * s2[3], ah[1], al[1]);
          }
          uint32_t mb2[4];
          ldsm_x4(mb2, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + 32);
          mma16816(o4, ah, mb2[0], 0u);
          mma16816(o4, al, mb2[0], 0u);
          mma16816(o4, ah, mb2[2], 0u);
        }
      }
      __nv_bfloat16* const obuf = ost + (ocnt & 1) * MQ * kOP;
      const int r0 = 16 * wg + g;
      if (2 * tq < T) {
        obuf[2 * tq * kOP + r0] = __float2bfloat16(o4[0]);
        obuf[2 * tq * kOP + r0 + 8] = __float2bfloat16(o4[2]);
      }
      if (2 * tq + 1 < T) {
        obuf[(2 * tq + 1) * kOP + r0] = __float2bfloat16(o4[1]);
        obuf[(2 * tq + 1) * kOP + r0 + 8] = __float2bfloat16(o4[3]);
      }
    }
    if (n > 0) {
      const uint32_t au[4] = {wh[0], wh[1], wl[0], wl[1]};
      const int m = lane >> 3, kr = lane & 7;
      const uint32_t kaddr = kr < NC ? ot + (((m & 1) * kCols + kr) * kTP + 8 * (m >> 1)) * 2 : zero + 8 * (m >> 1) * 2;
      const int cdst = h.cdst;
      if (cdst >= 0) {
        uint32_t ad[4];
        delta_frag(au, oi + kItAb + 512, lane, ad);
        __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(p.ck.ssm) +
                                   static_cast<int64_t>(cdst) * p.ck.ssm_stride + static_cast<int64_t>(hv) * kD * kD;
        state_pass<true>(a, ad, h.gjb, kaddr, st0, wg, lane, dst);
      }
      uint32_t ad[4];
      delta_frag(au, oi + kItAb, lane, ad);
      if constexpr (kSnC) {
        state_pass_sn(ad, h.gn, kaddr, st0, wg, lane);
      } else {
        state_pass<false>(a, ad, h.gn, kaddr, st0, wg, lane, nullptr);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    const int bos = h.bos;
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(bar + kBStEmpty + 8 * s);
      mbar_arrive(bar + kBFree + 8 * ob);
    }

    if (T > 0) {
      bar_sync(1 + gi, kCW * 32);
      if (wg < T) {
        const int t = wg;
        const uint2 ou = *reinterpret_cast<const uint2*>(ost + ((ocnt & 1) * MQ + t) * kOP + 4 * lane);
        const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) ss = fmaf(ov[k], ov[k], ss);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
        const float ga[4] = {
            nw.x * silu_f(bf_lo(zv.x)),
            nw.y * silu_f(bf_hi(zv.x)),
            nw.z * silu_f(bf_lo(zv.y)),
            nw.w * silu_f(bf_hi(zv.y))};
        const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                                   pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
        const int64_t row = bos + t;
        if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
        if constexpr (QL != 0) {
          const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
          quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
        }
      }
      ++ocnt;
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
  static_assert(NQ >= 6 && NQ <= kMaxQ && NQ + 1 <= 8, "conv roles: q / k warps, at least one value warp");
  float k[2 * NQ][kD];
  float q[NQ][kD];
  float v[2 * NQ][kSmRows];
  float dec[2 * NQ], beta[2 * NQ];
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
  return x < 16 ? chan_off(kh, 0) + 8 * x : x < 32 ? chan_off(kh, 1) + 8 * (x - 16) : chan_off(kh, 2 + h) + kSmRows * qr + 8 * (x - 32);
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

template <bool STOCK = false>
__device__ __forceinline__ uint2 conv4(const uint2 (&w)[4], const uint2 (&e)[4]) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if constexpr (STOCK) {
      acc[0] = conv_acc_stock(acc[0], bf_lo(w[j].x), bf_lo(e[j].x));
      acc[1] = conv_acc_stock(acc[1], bf_hi(w[j].x), bf_hi(e[j].x));
      acc[2] = conv_acc_stock(acc[2], bf_lo(w[j].y), bf_lo(e[j].y));
      acc[3] = conv_acc_stock(acc[3], bf_hi(w[j].y), bf_hi(e[j].y));
    } else {
      acc[0] = fmaf(bf_lo(w[j].x), bf_lo(e[j].x), acc[0]);
      acc[1] = fmaf(bf_hi(w[j].x), bf_hi(e[j].x), acc[1]);
      acc[2] = fmaf(bf_lo(w[j].y), bf_lo(e[j].y), acc[2]);
      acc[3] = fmaf(bf_hi(w[j].y), bf_hi(e[j].y), acc[3]);
    }
  }
  if constexpr (STOCK) {
    return make_uint2(pack_bf2(conv_silu_stock(acc[0]), conv_silu_stock(acc[1])),
                      pack_bf2(conv_silu_stock(acc[2]), conv_silu_stock(acc[3])));
  }
  return make_uint2(pack_bf2(silu_f(acc[0]), silu_f(acc[1])),
                    pack_bf2(silu_f(acc[2]), silu_f(acc[3])));
}

template <bool STOCK = false>
__device__ __forceinline__ void gate_vals(float b, float a, float neg_a, float dtb, float& dec, float& beta) {
  if constexpr (STOCK) {
    dec = __expf(neg_a * softplus_stock(a + dtb));
    beta = sigmoid_stock(b);
  } else {
    dec = expf(neg_a * softplus_f(a + dtb));
    beta = sigmoid_f(b);
  }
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

__device__ __forceinline__ float exact_dot8(const float (&s)[8], const float (&x)[8]) {
  float lo = 0.0f, hi = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    lo = fmaf(s[i], x[i], lo);
    hi = fmaf(s[i + 4], x[i + 4], hi);
  }

  float sum = lo + hi;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  return sum;
}

__device__ __forceinline__ void exact_decay8(float (&s)[8], float decay) {
#pragma unroll
  for (int i = 0; i < 8; ++i) s[i] *= decay;
}

__device__ __forceinline__ void exact_rank1_8(float (&s)[8], const float (&k)[8], float delta) {
#pragma unroll
  for (int i = 0; i < 8; ++i) s[i] = fmaf(k[i], delta, s[i]);
}

__device__ __forceinline__ float stock_reduce16(const float (&p)[8], int lane) {
  float k4[4];
  const bool u8 = lane & 8, u4 = lane & 4, u2 = lane & 2;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float keep = u8 ? p[4 + i] : p[i], send = u8 ? p[i] : p[4 + i];
    k4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  float k2[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float keep = u4 ? k4[2 + i] : k4[i], send = u4 ? k4[i] : k4[2 + i];
    k2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
  float sum = (u2 ? k2[1] : k2[0]) + __shfl_xor_sync(0xffffffffu, u2 ? k2[0] : k2[1], 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  return sum;
}

__device__ __forceinline__ void exact_commit_unit(const DecodeParams& p, int seq, int kh, int n) {
  const int tid = threadIdx.x, gi = tid >> 8, local_tid = tid & 255;
  const int lane = tid & 31, group = local_tid >> 4, sub = lane & 15;
  const int hv = 2 * kh + gi;
  const int slot = p.b.slots[seq], pend_slot = p.pend_slots[seq];
  const int pos0 = p.b.positions[seq], jb = crossed_boundary(pos0, n);
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;
  const int cdst = jb > 0 && cks >= 0 ? p.b.ckpt_dst[cks] : -1;
  auto* pend = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(pend_slot) * p.st.pend_stride;
  auto* ph = pend + static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
  auto* vh = pend + static_cast<int64_t>(hv) * Q36K_GDN_PEND_HEAD_BYTES;
  const int k_start = sub * 8, lane_row = (lane >> 2) & 3;
  for (int pass = 0; pass < 2; ++pass) {
    const int row_base = group * 8 + pass * 4;
    float2 h[4][4];
    auto* source = static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride + hv * kD * kD;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      auto* sp = source + (row_base + r) * kD + k_start;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(sp + i);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(sp + i + 4);
        h[r][i] = make_float2(__bfloat162float(a.x), __bfloat162float(b.x));
      }
    }
    for (int tok = 0; tok < n; ++tok) {
      float part[8];
      const float decay = reinterpret_cast<const float*>(vh + kPendDec)[tok];
      const float beta = reinterpret_cast<const float*>(vh + kPendBeta)[tok];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float2 dot = make_float2(0.0f, 0.0f);
        const float4 a = *reinterpret_cast<const float4*>(ph + kPendK + (tok * kD + k_start) * 4);
        const float4 b = *reinterpret_cast<const float4*>(ph + kPendK + (tok * kD + k_start + 4) * 4);
        const float keys[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[r][i].x = __fmul_rn(h[r][i].x, decay); h[r][i].y = __fmul_rn(h[r][i].y, decay);
          dot.x = __fmaf_rn(h[r][i].x, keys[i], dot.x); dot.y = __fmaf_rn(h[r][i].y, keys[i + 4], dot.y);
        }
        part[2 * r] = dot.x; part[2 * r + 1] = dot.y;
      }
      const int lane_value = row_base + lane_row;
      const float value = bf2f(*reinterpret_cast<const __nv_bfloat16*>(vh + kPendV + (tok * kD + lane_value) * 2));
      const float lane_delta = (value - stock_reduce16(part, lane)) * beta;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float delta = __shfl_sync(0xffffffffu, lane_delta, (lane & 16) + r * 4);
        const float4 a = *reinterpret_cast<const float4*>(ph + kPendK + (tok * kD + k_start) * 4);
        const float4 b = *reinterpret_cast<const float4*>(ph + kPendK + (tok * kD + k_start + 4) * 4);
        const float keys[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[r][i].x = __fmaf_rn(keys[i], delta, h[r][i].x);
          h[r][i].y = __fmaf_rn(keys[i + 4], delta, h[r][i].y);
        }
      }
      if (cdst >= 0 && tok + 1 == jb) {
        auto* ck = static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(cdst) * p.ck.ssm_stride + hv * kD * kD;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          auto* dst = ck + (row_base + r) * kD + k_start;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dst[i] = __float2bfloat16(h[r][i].x); dst[i + 4] = __float2bfloat16(h[r][i].y);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      auto* dst = source + (row_base + r) * kD + k_start;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst[i] = __float2bfloat16(h[r][i].x); dst[i + 4] = __float2bfloat16(h[r][i].y);
      }
    }
  }
}

__device__ __forceinline__ void pack8(const float (&s)[8], uint2 (&o)[2]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) o[i] = make_uint2(pack_bf2(s[4 * i], s[4 * i + 1]), pack_bf2(s[4 * i + 2], s[4 * i + 3]));
}

template <int QL, int NQ, bool EXACT = false>
__global__ void __launch_bounds__(kSmNT, 2) small_decode_kernel(const DecodeParams p) {

  constexpr int kVW = 8 - NQ, kVT = (NQ + kVW - 1) / kVW;
  __shared__ __align__(16) SmallSm<NQ> sm;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = static_cast<int>(blockIdx.x) % kSmCl, unit = static_cast<int>(blockIdx.x) / kSmCl;
  const int seq = unit / kHK, kh = unit % kHK, h = rank / kSmSplit, qr = rank % kSmSplit, hv = 2 * kh + h;

  const int jc = lane & 15, ra = 4 * warp + (lane >> 4), rr = ra + 2 * ((lane >> 3) & 1);
  const uint32_t part_bar = q36k::smem_u32(&sm.part_bar), gram_bar = q36k::smem_u32(&sm.gram_bar);
  if (tid == 0) {
    q36k::mbar_init(part_bar, 1);
    q36k::mbar_init(gram_bar, kSmNT / 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  const int slot = p.b.slots[seq], pend_slot = p.pend_slots[seq];
  const int bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;
  const __nv_bfloat16* const taps = reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW);
  for (int c = tid; c < 4 * kWinChunks; c += kSmNT) {
    const int j = c / kWinChunks, x = c % kWinChunks;
    cp_async16(&sm.taps[j][8 * x], taps + j * kConvDim + win_ch(x, kh, h, qr), true);
  }
  uint2 wv[16], xv[16];
  if (p.fold) ba_load_w(p, kh, warp, lane, wv);
  const float neg_a = reinterpret_cast<const float*>(p.par + kParNegA)[hv];
  const float dtb = reinterpret_cast<const float*>(p.par + kParDtb)[hv];
  const bool active = slot > 0 && pend_slot >= 0 && T >= 1 && T <= p.max_q;
  const int64_t srow = (static_cast<int64_t>(hv) * kD + kSmRows * qr + ra) * kD + 4 * jc;
  __nv_bfloat16* const ssm =
      static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride + srow;
  __nv_bfloat16* const win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
  uint8_t* const pend = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(pend_slot) * p.st.pend_stride;
  uint8_t* const ph = pend + static_cast<int64_t>(hv) * Q36K_GDN_PEND_HEAD_BYTES;
  int ncm = 0, pos0 = 0;
  uint2 sraw[2][2] = {};
  float pv = 0.0f, pdec = 0.0f, pbeta = 0.0f, nw = 0.0f;
  if (active) {
    ncm = p.n_commit[pend_slot];
    pos0 = p.b.positions[bos];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) sraw[r][i] = __ldcg(reinterpret_cast<const uint2*>(ssm + 2 * r * kD + 64 * i));
    }
    for (int c = tid; c < (NQ + 2) * kWinChunks; c += kSmNT) {
      const int r = c / kWinChunks, x = c % kWinChunks;
      cp_async16(&sm.win[r][8 * x], win + r * kConvDim + win_ch(x, kh, h, qr), true);
    }

    if (tid < NQ * (kD / 4))
      cp_async16(&sm.k[0][4 * tid], pend + static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES + kPendK + 16 * tid,
                 true);
    if (tid < NQ * kSmRows)
      pv = ldcg_bf(reinterpret_cast<const __nv_bfloat16*>(ph + kPendV) + tid / kSmRows * kD + kSmRows * qr +
                   tid % kSmRows);
    if (tid < NQ) {
      pdec = __ldcg(reinterpret_cast<const float*>(ph + kPendDec) + tid);
      pbeta = __ldcg(reinterpret_cast<const float*>(ph + kPendBeta) + tid);
    }
    if (warp < T) nw = reinterpret_cast<const float*>(p.par + kParNormW)[kSmRows * qr + lane];
    if (p.fold) ba_load_x(p, bos, T, warp, lane, xv);

    if (tid == 0) q36k::mbar_arrive_tx(part_bar, static_cast<uint32_t>(kSmSplit * 8 * T * 4));
  }
  int n = 0, jb = 0, cdst = -1;
  if (active) {
    n = clamp_n<NQ>(ncm);
    jb = crossed_boundary(pos0, n);
    cdst = jb > 0 && cks >= 0 ? p.b.ckpt_dst[cks] : -1;
    if (tid < n * kSmRows) sm.v[tid / kSmRows][tid % kSmRows] = pv;
    if (tid < n) {
      sm.dec[tid] = pdec;
      sm.beta[tid] = pbeta;
    }
    if (p.fold) {
      ba_mma(wv, xv, warp, lane, sm.red);
      __syncthreads();
      if (tid < T) {
        float b = sm.red[0][h][tid], a = sm.red[0][2 + h][tid];
#pragma unroll
        for (int q = 1; q < 8; ++q) {
          b += sm.red[q][h][tid];
          a += sm.red[q][2 + h][tid];
        }
        gate_vals<EXACT>(round_bf(b), round_bf(a), neg_a, dtb, sm.dec[n + tid], sm.beta[n + tid]);
      }
    }
  }
  cp_async_wait_all();
  __syncthreads();

  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int cr0 = n > 0 ? n - 1 : 0;

  const int t = warp, vb = kVT * (warp - NQ);
  const int chq = chan_off(kh, 0) + 4 * lane, chk = chan_off(kh, 1) + 4 * lane;
  const int chv = chan_off(kh, 2 + h) + kSmRows * qr + lane;
  const bool qkduty = (lane >> 3) == qr;
  const int chd = h == 0 ? chq : chk;
  const int cq = 4 * lane, ck = kD + 4 * lane, cv = 2 * kD + lane, cd = h == 0 ? cq : ck;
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
  for (int u = 0; u < n; ++u) {
    float kr[8];
    cols8(sm.k[u], jc, kr);
    const float al = sm.dec[u], be = sm.beta[u];
    float de0, de1;
    if constexpr (EXACT) {
      exact_decay8(s[0], al);
      exact_decay8(s[1], al);
      de0 = be * (sm.v[u][ra] - exact_dot8(s[0], kr));
      de1 = be * (sm.v[u][ra + 2] - exact_dot8(s[1], kr));
      exact_rank1_8(s[0], kr, de0);
      exact_rank1_8(s[1], kr, de1);
    } else {
      float d0 = dot8(s[0], kr), d1 = dot8(s[1], kr);
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
      }
      de0 = be * (sm.v[u][ra] - al * d0);
      de1 = be * (sm.v[u][ra + 2] - al * d1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[0][i] = fmaf(de0, kr[i], al * s[0][i]);
        s[1][i] = fmaf(de1, kr[i], al * s[1][i]);
      }
    }
    if (u + 1 == jb) {
      pack8(s[0], sj[0]);
      pack8(s[1], sj[1]);
    }
  }
  uint2 sn[2][2];
  pack8(s[0], sn[0]);
  pack8(s[1], sn[1]);
  q36k::pdl_wait();
  if (p.pdl) q36k::pdl_trigger();

  if constexpr (QL != 0) {
    zero_sf_pad<QL>(p.xsf, p.q_m, tid, kSmNT, blockIdx.x, gridDim.x);
  }
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  const int col = hv * kD + kSmRows * qr;
  if (!active) {
    if (slot <= 0 || T > p.max_q) {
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
    gate_vals<EXACT>(ldcg_bf(bar_ + hv), ldcg_bf(bar_ + kHV + hv), neg_a, dtb, sm.dec[n + tid], sm.beta[n + tid]);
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
      const uint2 xq = conv4<EXACT>(tq, eq), xk = conv4<EXACT>(tk, ek);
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
      *reinterpret_cast<float4*>(&sm.k[n + t][4 * lane]) = kx;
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
        for (int j = 0; j < 4; ++j)
          acc = EXACT ? conv_acc_stock(acc, tv[j], ev[tt + j]) : fmaf(tv[j], ev[tt + j], acc);
        sm.v[n + vb + tt][lane] = round_bf(EXACT ? conv_silu_stock(acc) : silu_f(acc));
      }
    }
  }
  if (n > 0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) *reinterpret_cast<uint2*>(ssm + 2 * r * kD + 64 * i) = sn[r][i];
    }
  }
  if (cdst >= 0) {
    __nv_bfloat16* const ck =
        static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(cdst) * p.ck.ssm_stride + srow;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) *reinterpret_cast<uint2*>(ck + 2 * r * kD + 64 * i) = sj[r][i];
    }
  }
  __syncthreads();

  float o[NQ];
  if constexpr (EXACT) {
#pragma unroll
    for (int u = 0; u < NQ; ++u) {
      float kr[8], qr[8];
      cols8(sm.k[n + u], jc, kr);
      cols8(sm.q[u], jc, qr);
      const float al = sm.dec[n + u], be = sm.beta[n + u];
      exact_decay8(s[0], al);
      exact_decay8(s[1], al);
      const float de0 = be * (sm.v[n + u][ra] - exact_dot8(s[0], kr));
      const float de1 = be * (sm.v[n + u][ra + 2] - exact_dot8(s[1], kr));
      exact_rank1_8(s[0], kr, de0);
      exact_rank1_8(s[1], kr, de1);
      const float hq0 = exact_dot8(s[0], qr), hq1 = exact_dot8(s[1], qr);
      const float hq = (lane & 8) ? hq1 : hq0;
      o[u] = u < T ? round_bf(hq) : 0.0f;
    }
  } else {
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
      const float4 a = *reinterpret_cast<const float4*>(&sm.k[n + ss][4 * lane]);
      const float4 b = *reinterpret_cast<const float4*>(pi < kPairs ? &sm.k[n + tt][4 * lane] : &sm.q[tt][4 * lane]);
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
      cols8(sm.k[n + u], jc, x);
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

  {
    float w[NQ], A = 1.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) {
      const int tok = n + u;
      float gku[8], gqu[8];
      ld8(sm.gk[u], gku);
      ld8(sm.gq[u], gqu);
      const float al = sm.dec[tok];
      float cu = A * pq[2 * u], eu = A * pq[2 * u + 1];
#pragma unroll
      for (int s2 = 0; s2 < u; ++s2) {
        cu = fmaf(w[s2], gku[s2], cu);
        eu = fmaf(w[s2], gqu[s2], eu);
      }
      const float de = sm.beta[tok] * (sm.v[tok][rr] - al * cu);
      o[u] = u < T ? round_bf(fmaf(al, eu, de * gqu[u])) : 0.0f;
#pragma unroll
      for (int s2 = 0; s2 < u; ++s2) w[s2] *= al;
      w[u] = de;
      A *= al;
    }
  }
  }

  const int lu = lane & 7;
  {
    float ov = 0.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) ov = lu == u ? o[u] : ov;
    if (lu < T) sm.o[lu][rr] = ov;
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
    const int dr = kSmSplit * h + (lane >> 3);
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
    const float y = round_bf(ov * rstd * nw *
        (EXACT ? gate_silu_stock(bf2f(__ushort_as_bfloat16(zraw)))
               : silu_f(bf2f(__ushort_as_bfloat16(zraw)))));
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
        *reinterpret_cast<uint2*>(win + (t + 2) * kConvDim + chd) = h == 0 ? eq[3] : ek[3];
        if (t == 0) {
          *reinterpret_cast<uint2*>(win + chd) = h == 0 ? eq[1] : ek[1];
          *reinterpret_cast<uint2*>(win + kConvDim + chd) = h == 0 ? eq[2] : ek[2];
          if (ckc) {
#pragma unroll
            for (int k = 0; k < 3; ++k) *reinterpret_cast<uint2*>(ckc + k * kConvDim + chd) = ckw[k];
          }
        }
      }
      if ((lane >> 2) == rank)
        reinterpret_cast<float4*>(pend + static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES +
                                  kPendK)[t * 32 + lane] = kx;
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
        reinterpret_cast<uint16_t*>(ph + kPendV)[(vb + tt) * kD + kSmRows * qr + lane] =
            bf_bits(sm.v[n + vb + tt][lane]);
      }
    }
  }
  if (qr == 0 && tid < T) {
    reinterpret_cast<float*>(ph + kPendDec)[tid] = sm.dec[n + tid];
    reinterpret_cast<float*>(ph + kPendBeta)[tid] = sm.beta[n + tid];
  }
}

constexpr int kMidW = 16;
constexpr int kMidNT = 32 * kMidW;

__device__ __forceinline__ void mid_p2_arrive() { asm volatile("bar.arrive 1, 256;" ::: "memory"); }
__device__ __forceinline__ void mid_p2_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void mid_rho_arrive() { asm volatile("bar.arrive 4, 128;" ::: "memory"); }
__device__ __forceinline__ void mid_rho_sync() { asm volatile("bar.sync 4, 128;" ::: "memory"); }
__device__ __forceinline__ void mid_group_sync(int gi) {
  if (gi == 0) {
    asm volatile("bar.sync 2, 256;" ::: "memory");
  } else {
    asm volatile("bar.sync 3, 256;" ::: "memory");
  }
}

__device__ __forceinline__ float f4_at(const float4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

template <int kMaxTok>
__device__ __forceinline__ void rho_chain(const float* dec, int c, float (&rho)[kMaxTok + 1][kMaxTok + 2]) {
  float dv[kMaxTok];
#pragma unroll
  for (int i = 0; i < kMaxTok; ++i) dv[i] = dec[i];
  const int t = c - 1;
  float x = 1.0f;
  rho[t + 1][t + 1] = 1.0f;
#pragma unroll
  for (int s = kMaxTok - 2; s >= -1; --s) {
    if (s < t) {
      x *= dv[s + 1];
      rho[s + 1][t + 1] = x;
    }
  }
}

template <int MQ, int NP>
struct MidLay {
  using L = Lay<MQ, NP>;
  static constexpr int kLP = (L::kMaxTok + 3) / 4 * 4;
  struct Scr {
    float rho[2][L::kMaxTok + 1][L::kMaxTok + 2];
    alignas(16) float lc[2][L::kMaxTok][kLP];
    alignas(16) float qc[2][8][kLP];
  };
  static constexpr int kOut = 2 * kStageBytes;
  static constexpr int kIn = kOut + L::kOutBytes;
  static constexpr int kOSt = kIn + (static_cast<int>(sizeof(Scr)) + 15) / 16 * 16;
  static constexpr int kGate = kIn + L::kInBytes;
  static constexpr int kZero = kGate + (16 * L::kMaxTok + 15) / 16 * 16;
  static constexpr int kBar = kZero + 256;
  static constexpr int kSmBytes = kBar + 16 + 1024;
  static_assert(kOSt + 2 * MQ * kOP * 2 <= kGate, "P2 scratch and o staging inside the input slot");
  static_assert(8 * 4 * 8 * 4 <= L::kTabBytes, "ba partials inside the token table");
  static_assert(kSmBytes <= 112 * 1024, "two CTAs per SM");
};

constexpr int kBaChunks = Q36K_GDN_BA_DIM / 8;
constexpr int kGpChunks = (2 * kHV * 4) / 16;
constexpr int kMidPre = 3 * 64 + kGpChunks;
__device__ __forceinline__ int unit_ch(int kh, int x) {
  return chan_off(kh, x >> 4) + 8 * (x & 15);
}
template <int MQ, int NP>
__device__ __forceinline__ void mid_chunk(const DecodeParams& p, unsigned char* in, bool post, int c, int kh, int bos,
                                          int T, int slot, int pend_slot, int n) {
  using L = Lay<MQ, NP>;
  const void* src;
  int dst;
  if (post) {
    if (c < 64 * T) {
      src = p.qkvz + static_cast<int64_t>(bos + c / 64) * p.ld_qkvz + unit_ch(kh, c % 64);
      dst = L::kInX + (c / 64) * kUnitCh * 2 + (c % 64) * 16;
    } else {
      c -= 64 * T;
      src = p.ba + static_cast<int64_t>(bos + c / kBaChunks) * p.ld_ba + 8 * (c % kBaChunks);
      dst = L::kInBa + c * 16;
    }
  } else if (c < 192) {
    src = static_cast<const __nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride +
          ((n > 0 ? n - 1 : 0) + c / 64) * kConvDim + unit_ch(kh, c % 64);
    dst = L::kInW + (c / 64) * kUnitCh * 2 + (c % 64) * 16;
  } else if (c < kMidPre) {
    src = p.par + kParNegA + 16 * (c - 192);
    dst = L::kInGP + 16 * (c - 192);
  } else {
    c -= kMidPre;
    const uint8_t* const pend0 = static_cast<const uint8_t*>(p.st.pend) +
                                 static_cast<int64_t>(pend_slot) * p.st.pend_stride +
                                 static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
    if (c < 32 * n) {
      src = pend0 + kPendK + 16 * c;
      dst = L::kInPK + 16 * c;
    } else if (c < 64 * n) {
      c -= 32 * n;
      const int h = c / (16 * n), k = c % (16 * n);
      src = pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + 16 * k;
      dst = L::kInPV + h * NP * kD * 2 + 16 * k;
    } else {
      c -= 64 * n;
      src = pend0 + (c / 4) * Q36K_GDN_PEND_HEAD_BYTES + kPendDec + 16 * (c % 4);
      dst = L::kInPG + (c / 4) * 64 + 16 * (c % 4);
    }
  }
  cp_async16(in + dst, src, true);
}

template <int QL, int MQ, int NP, bool EXACT = false>
__global__ void __launch_bounds__(kMidNT, 2)
    mid_decode_kernel(const __grid_constant__ CUtensorMap tm, const DecodeParams p) {
  using Ly = Lay<MQ, NP>;
  using ML = MidLay<MQ, NP>;
  constexpr int kMaxTok = Ly::kMaxTok, kCols = Ly::kCols, kTabBytes = Ly::kTabBytes;
  constexpr int kItNb = Ly::kItNb, kItBeta = Ly::kItBeta, kItMb = Ly::kItMb, kItAb = Ly::kItAb, kItV = Ly::kItV;
  constexpr int kItemBytes = Ly::kItemBytes;
  constexpr int kInX = Ly::kInX, kInW = Ly::kInW, kInPK = Ly::kInPK, kInPV = Ly::kInPV, kInPG = Ly::kInPG;
  constexpr int kInBa = Ly::kInBa, kInGP = Ly::kInGP;
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sb = (raw + 1023u) & ~1023u;
  unsigned char* const sg = smem_raw + (sb - raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gi = warp >> 3, wg = warp & 7;
  const int seq = static_cast<int>(blockIdx.x) / kHK, kh = static_cast<int>(blockIdx.x) % kHK;
  const uint32_t bar = sb + ML::kBar;
  unsigned char* const in = sg + ML::kIn;
  unsigned char* const out = sg + ML::kOut;
  __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);
  unsigned char* const items = out + kTabBytes;
  float(&gdec)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate);
  float(&gbeta)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate + 8 * kMaxTok);
  if (tid == 0) {
    for (int b = 0; b < 2; ++b) mbar_init(bar + 8 * b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 32 + 256 / 16) reinterpret_cast<uint4*>(sg + ML::kZero)[tid - 32] = make_uint4(0, 0, 0, 0);
  __syncthreads();

  const int slot = p.b.slots[seq], pend_slot = p.pend_slots[seq];
  const int bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;
  const bool active = slot > 0 && pend_slot >= 0 && T >= 1 && T <= p.max_q;
  if (active && tid == 0) {
    const uint64_t pol = evict_first_policy();
    for (int e = 0; e < 2; ++e) {
      const uint32_t full = bar + 8 * e, st = sb + e * kStageBytes;
      mbar_expect_tx(full, kStageBytes);
      tma_load_3d(st, &tm, 0, (2 * kh + e) * kD, slot, full, pol);
      tma_load_3d(st + 16384, &tm, 64, (2 * kh + e) * kD, slot, full, pol);
      mbar_arrive(full);
    }
  }

  uint2 tw[4];
  {
    const __nv_bfloat16* const tp =
        reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW) + chan_off(kh, warp & 3) + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) tw[j] = __ldg(reinterpret_cast<const uint2*>(tp + j * kConvDim));
  }
  int n = 0, jb = 0, cdst = -1;
  if (active) {
    n = clamp_n<NP>(p.n_commit[pend_slot]);
    jb = crossed_boundary(p.b.positions[bos], n);
    if (jb > 0 && cks >= 0) cdst = p.b.ckpt_dst[cks];
    const int npre = kMidPre + (n > 0 ? 64 * n + 8 : 0);
    for (int c = tid; c < npre; c += kMidNT)
      mid_chunk<MQ, NP>(p, in, false, c, kh, bos, T, slot, pend_slot, n);
  }
  if (p.fold && gi == 1 && active) {

    float(&red)[kCW][4][8] = *reinterpret_cast<float(*)[kCW][4][8]>(out);
    ba_partials(p, kh, bos, T, wg, lane, red);
    mid_group_sync(1);
    const int gt = 32 * wg + lane;
    if (gt < 4 * T) {
      const int r = gt & 3, t = gt >> 2;
      float v = red[0][r][t];
#pragma unroll
      for (int q = 1; q < kCW; ++q) v += red[q][r][t];
      reinterpret_cast<__nv_bfloat16*>(in + kInBa)[t * Q36K_GDN_BA_DIM + (r & 2 ? kHV : 0) + 2 * kh + (r & 1)] =
          __float2bfloat16(v);
    }
  }
  q36k::pdl_wait();
  if (p.pdl) q36k::pdl_trigger();
  if constexpr (QL != 0) {
    zero_sf_pad<QL>(p.xsf, p.q_m, tid, kMidNT, blockIdx.x, gridDim.x);
  }
  if (active) {
    const int npost = p.fold ? 64 * T : (64 + kBaChunks) * T;
    for (int c = tid; c < npost; c += kMidNT)
      mid_chunk<MQ, NP>(p, in, true, c, kh, bos, T, slot, pend_slot, n);
  }
  cp_async_wait_all();
  __syncthreads();
  if (!active) {
    if (slot <= 0 || T > p.max_q) {
      for (int k = tid; k < T * 2 * kD; k += kMidNT) {
        const int64_t r = bos + k / (2 * kD);
        const int c = 2 * kh * kD + k % (2 * kD);
        if (p.out) p.out[r * p.ld_out + c] = __float2bfloat16(0.0f);
        if constexpr (QL != 0) p.xq[r * kHV * kD + c] = 0;
      }
      if constexpr (QL != 0) {
        constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
        for (int k = tid; k < T * 8; k += kMidNT)
          p.xsf[mx::sf_offset<kL>(bos + k / 8, 8 * kh + k % 8, kHV * kD / 32)] = 0;
      }
    }
    return;
  }
  const int NT = n + T, NC = NT + T;

  {
    uint8_t* const pend0 = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(pend_slot) * p.st.pend_stride +
                           static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
    __nv_bfloat16* const win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
    if (cdst >= 0) {
      __nv_bfloat16* const ck = static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride;
      if (warp < 12) {
        const int o = (warp >> 2) * kConvDim + chan_off(kh, warp & 3) + 4 * lane;
        *reinterpret_cast<uint2*>(ck + o) = *reinterpret_cast<const uint2*>(win + (jb - 1) * kConvDim + o);
      }
      __syncthreads();
    }
    {

      const int g = warp & 3, t0 = warp >> 2;
      const int co = (g * kD + 4 * lane) * 2;
      const int tk[2] = {t0, t0 + 4 < T ? t0 + 4 : t0};
      float acc[2][4] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint2 wv = tw[j];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int si = tk[e] + j;
          const uint2 xv = *reinterpret_cast<const uint2*>(
              in + (si < 3 ? kInW + si * kUnitCh * 2 : kInX + (si - 3) * kUnitCh * 2) + co);
          acc[e][0] = fmaf(bf_lo(wv.x), bf_lo(xv.x), acc[e][0]);
          acc[e][1] = fmaf(bf_hi(wv.x), bf_hi(xv.x), acc[e][1]);
          acc[e][2] = fmaf(bf_lo(wv.y), bf_lo(xv.y), acc[e][2]);
          acc[e][3] = fmaf(bf_hi(wv.y), bf_hi(xv.y), acc[e][3]);
        }
      }
      uint2 cr[2];
#pragma unroll
      for (int e = 0; e < 2; ++e)
        cr[e] = make_uint2(pack_bf2(silu_f(acc[e][0]), silu_f(acc[e][1])),
                           pack_bf2(silu_f(acc[e][2]), silu_f(acc[e][3])));
      const bool st[2] = {t0 < T, t0 + 4 < T};
      if (g >= 2) {
        const int h = g - 2;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (st[e]) {
            *reinterpret_cast<uint2*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + tk[e] * kD * 2 + lane * 8) =
                cr[e];
            *reinterpret_cast<uint2*>(items + h * kItemBytes + kItV + (n + tk[e]) * kD * 2 + lane * 8) = cr[e];
          }
        }
      } else {
        float val[2][4], ss[2] = {0.0f, 0.0f};
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          val[e][0] = bf_lo(cr[e].x);
          val[e][1] = bf_hi(cr[e].x);
          val[e][2] = bf_lo(cr[e].y);
          val[e][3] = bf_hi(cr[e].y);
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[e] = fmaf(val[e][k], val[e][k], ss[e]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
          for (int e = 0; e < 2; ++e) ss[e] += __shfl_xor_sync(0xffffffffu, ss[e], off);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float s = g == 0 ? rsqrtf(ss[e] + kEps) * kQScale : rsqrtf(ss[e] + kEps);
          const float4 x = make_float4(val[e][0] * s, val[e][1] * s, val[e][2] * s, val[e][3] * s);
          uint2 hi, lo;
          split2(x.x, x.y, hi.x, lo.x);
          split2(x.z, x.w, hi.y, lo.y);
          if (st[e]) {
            const int row = g == 0 ? NT + tk[e] : n + tk[e];
            *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = hi;
            *reinterpret_cast<uint2*>(tab + (kCols + row) * kTP + 4 * lane) = lo;
            if (g == 1) *reinterpret_cast<float4*>(pend0 + kPendK + tk[e] * kD * 4 + lane * 16) = x;
          }
        }
      }
    }

    for (int q = warp; q < 4 * (T + 2); q += kMidW) {
      const int g = q & 3, r = q >> 2;
      const unsigned char* const src = r < 2 ? in + kInW + (1 + r) * kUnitCh * 2 : in + kInX + (r - 2) * kUnitCh * 2;
      *reinterpret_cast<uint2*>(win + r * kConvDim + chan_off(kh, g) + 4 * lane) =
          *reinterpret_cast<const uint2*>(src + (g * kD + 4 * lane) * 2);
    }

    for (int k = tid; k < n * 32; k += kMidNT) {
      const int t = k >> 5, l = k & 31;
      const float4 x = *reinterpret_cast<const float4*>(in + kInPK + (t * kD + 4 * l) * 4);
      uint2 hi, lo;
      split2(x.x, x.y, hi.x, lo.x);
      split2(x.z, x.w, hi.y, lo.y);
      *reinterpret_cast<uint2*>(tab + t * kTP + 4 * l) = hi;
      *reinterpret_cast<uint2*>(tab + (kCols + t) * kTP + 4 * l) = lo;
    }
    for (int k = tid; k < 2 * n * 16; k += kMidNT) {
      const int h = k / (n * 16), r = k % (n * 16);
      *reinterpret_cast<uint4*>(items + h * kItemBytes + kItV + r * 16) =
          *reinterpret_cast<const uint4*>(in + kInPV + h * NP * kD * 2 + r * 16);
    }

    if (tid < 2 * kMaxTok) {
      const int h = tid / kMaxTok, t = tid % kMaxTok;
      if (t < n) {
        gdec[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[t];
        gbeta[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[8 + t];
      }
    }
    if (tid >= 32 && tid < 32 + 2 * T) {
      const int u = (tid - 32) >> 1, h = tid & 1, hv = 2 * kh + h;
      const __nv_bfloat16* const bar_ = reinterpret_cast<const __nv_bfloat16*>(in + kInBa) + u * Q36K_GDN_BA_DIM;
      const float* const gp = reinterpret_cast<const float*>(in + kInGP);
      if constexpr (EXACT) {
        gdec[h][n + u] = __expf(gp[hv] * softplus_stock(bf2f(bar_[kHV + hv]) + gp[kHV + hv]));
        gbeta[h][n + u] = sigmoid_stock(bf2f(bar_[hv]));
      } else {
        gdec[h][n + u] = expf(gp[hv] * softplus_f(bf2f(bar_[kHV + hv]) + gp[kHV + hv]));
        gbeta[h][n + u] = sigmoid_f(bf2f(bar_[hv]));
      }
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendDec)[u] = gdec[h][n + u];
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendBeta)[u] = gbeta[h][n + u];
    }
  }
  __syncthreads();
  if constexpr (EXACT) {
    const int hv = 2 * kh + gi;
    const int local_tid = 32 * (wg & 7) + lane;
    const int group = local_tid >> 4, sub = lane & 15, k_start = sub * 8;
    const int lane_row = (lane >> 2) & 3;
    auto* tab = sg + ML::kOut;
    auto* items = tab + kTabBytes;
    auto* ost = reinterpret_cast<__nv_bfloat16*>(sg + ML::kOSt) + gi * MQ * kOP;
    auto load_direct = [&](int tok, int col, float (&x)[8]) {
      const float4 a = *reinterpret_cast<const float4*>(in + kInPK + (tok * kD + col) * 4);
      const float4 b = *reinterpret_cast<const float4*>(in + kInPK + (tok * kD + col + 4) * 4);
      x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
      x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    };
    auto load_query = [&](int tok, int col, float (&x)[8]) {
      const int row = n + T + tok - n;
      const uint32_t offs[2] = {(row * kTP + 2 * col) * 2, ((kCols + row) * kTP + 2 * col) * 2};
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint2 hi = *reinterpret_cast<const uint2*>(tab + offs[0] + 8 * half);
        const uint2 lo = *reinterpret_cast<const uint2*>(tab + offs[1] + 8 * half);
        const uint32_t hw[2] = {hi.x, hi.y}, lw[2] = {lo.x, lo.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          x[4 * half + 2 * j] = bf_lo(hw[j]) + bf_lo(lw[j]);
          x[4 * half + 2 * j + 1] = bf_hi(hw[j]) + bf_hi(lw[j]);
        }
      }
    };
    auto* pend = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(p.pend_slots[seq]) * p.st.pend_stride;
    auto load_new_key = [&](int tok, int col, float (&x)[8]) {
      auto* pk = pend + static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES + kPendK + (tok - n) * kD * 4 + col * 4;
      const float4 a = *reinterpret_cast<const float4*>(pk), b = *reinterpret_cast<const float4*>(pk + 16);
      x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
      x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    };
    auto value_at = [&](int tok, int row) {
      const unsigned char* base = tok < n ? in + kInPV + gi * NP * kD * 2 : items + gi * kItemBytes + kItV + (tok - n) * kD * 2;
      return bf2f(*reinterpret_cast<const __nv_bfloat16*>(base + row * 2));
    };
    for (int pass = 0; pass < 2; ++pass) {
      const int row_base = group * 8 + pass * 4;
      float2 h[4][4];
      auto* source = static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride + hv * kD * kD;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        auto* sp = source + (row_base + r) * kD + k_start;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(sp + i);
          const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(sp + i + 4);
          h[r][i] = make_float2(__bfloat162float(a.x), __bfloat162float(b.x));
        }
      }
      for (int tok = 0; tok < n + T; ++tok) {
        float keys[8];
        if (tok < n) load_direct(tok, k_start, keys);
        else load_new_key(tok, k_start, keys);
        const float decay = gdec[gi][tok], beta = gbeta[gi][tok];
        float part[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float2 dot = make_float2(0.0f, 0.0f);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            h[r][i].x = __fmul_rn(h[r][i].x, decay); h[r][i].y = __fmul_rn(h[r][i].y, decay);
            dot.x = __fmaf_rn(h[r][i].x, keys[i], dot.x); dot.y = __fmaf_rn(h[r][i].y, keys[i + 4], dot.y);
          }
          part[2 * r] = dot.x; part[2 * r + 1] = dot.y;
        }
        const int lane_value = row_base + lane_row;
        const float lane_delta = (value_at(tok, lane_value) - stock_reduce16(part, lane)) * beta;
        float queries[8];
        if (tok >= n) load_query(tok, k_start, queries);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float delta = __shfl_sync(0xffffffffu, lane_delta, (lane & 16) + r * 4);
          float2 dot = make_float2(0.0f, 0.0f);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            h[r][i].x = __fmaf_rn(keys[i], delta, h[r][i].x); h[r][i].y = __fmaf_rn(keys[i + 4], delta, h[r][i].y);
            if (tok >= n) {
              dot.x = __fmaf_rn(h[r][i].x, queries[i], dot.x); dot.y = __fmaf_rn(h[r][i].y, queries[i + 4], dot.y);
            }
          }
          part[2 * r] = dot.x; part[2 * r + 1] = dot.y;
        }
        if (tok >= n && (lane & 3) == 0) {
          ost[(tok - n) * kOP + lane_value] = __float2bfloat16(stock_reduce16(part, lane));
        }
        if (n > 0 && tok == n - 1) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            auto* dst = source + (row_base + r) * kD + k_start;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              dst[i] = __float2bfloat16(h[r][i].x);
              dst[i + 4] = __float2bfloat16(h[r][i].y);
            }
          }
        }
      }
    }
    mid_group_sync(gi);
    if (wg < T) {
      const float4 nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
      const uint2 ou = *reinterpret_cast<const uint2*>(ost + wg * kOP + 4 * lane);
      const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) ss = fmaf(ov[i], ov[i], ss);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
      const int row = bos + wg;
      const uint2 gate = *reinterpret_cast<const uint2*>(p.qkvz + row * p.ld_qkvz + kZCol + hv * kD + 4 * lane);
      const float ga[4] = {
          nw.x * (EXACT ? gate_silu_stock(bf_lo(gate.x)) : silu_f(bf_lo(gate.x))),
          nw.y * (EXACT ? gate_silu_stock(bf_hi(gate.x)) : silu_f(bf_hi(gate.x))),
          nw.z * (EXACT ? gate_silu_stock(bf_lo(gate.y)) : silu_f(bf_lo(gate.y))),
          nw.w * (EXACT ? gate_silu_stock(bf_hi(gate.y)) : silu_f(bf_hi(gate.y)))};
      const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                                 pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
      if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
      if constexpr (QL != 0) {
        const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
        quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
      }
    }
    return;
  }

  const int g = lane >> 2, tq = lane & 3;
  const int arow = 16 * wg + (lane & 15);
  const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
  const uint32_t zero = sb + ML::kZero;
  const uint32_t st0 = sb + gi * kStageBytes;
  const uint32_t ot = sb + ML::kOut;
  const uint32_t oi = ot + kTabBytes + gi * kItemBytes;
  const unsigned char* const oip = items + gi * kItemBytes;

  float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const auto c_pass = [&]() {
    mbar_wait(bar + 8 * gi, 0);
    float c0l[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool two = NC > 8;
    const uint32_t tbh = btok < NC ? ot + (btok * kTP + bcol) * 2 : zero + bcol * 2;
    const uint32_t tbl = btok < NC ? tbh + kCols * kTabRow : tbh;
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) {
      uint32_t a[4], bh[4], bl[4];
      ldsm_x4(a, st0 + st_off(arow, 2 * kt + (lane >> 4)));
      ldsm_x4(bh, tbh + kt * 32);
      ldsm_x4(bl, tbl + kt * 32);
      mma16816(c0, a, bh[0], bh[1]);
      mma16816(c0l, a, bl[0], bl[1]);
      if (two) {
        mma16816(c1, a, bh[2], bh[3]);
        mma16816(c1l, a, bl[2], bl[3]);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      c0[e] += c0l[e];
      c1[e] += c1l[e];
    }
  };

  typename ML::Scr& sc = *reinterpret_cast<typename ML::Scr*>(in);
  if (wg == 2 || wg == 3) {
    if (gi == 0 || wg == 2) {

      const int ct = gi == 0 ? wg - 2 : 2;
      const bool tile = kCols == 16 ? ct < 2 : 8 * ct < NC;
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (tile) {
        const uint32_t ta = smem_u32(tab + (lane & 15) * kTP + 8 * (lane >> 4));
        const uint32_t tb = smem_u32(tab + ((lane >> 4) * kCols + 8 * ct + (lane & 7)) * kTP + 8 * ((lane >> 3) & 1));
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) {
          uint32_t ah[4], al[4], b[4];
          ldsm_x4(ah, ta + kt * 32);
          ldsm_x4(al, ta + kCols * kTabRow + kt * 32);
          ldsm_x4(b, tb + kt * 32);
          mma16816(d, ah, b[0], b[1]);
          mma16816(d, ah, b[2], b[3]);
          mma16816(d, al, b[0], b[1]);
        }
      }
      mid_rho_sync();
      if (tile) {

#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int s = g + 8 * (e >> 1), jj = 8 * ct + 2 * tq + (e & 1);
          if (jj < NT) {
            if (s < jj) {
              sc.lc[0][jj][s] = sc.rho[0][s + 1][jj + 1] * d[e];
              sc.lc[1][jj][s] = sc.rho[1][s + 1][jj + 1] * d[e];
            }
          } else if (jj < NC && s <= jj - T) {
            sc.qc[0][jj - NT][s] = sc.rho[0][s + 1][jj - T + 1] * d[e];
            sc.qc[1][jj - NT][s] = sc.rho[1][s + 1][jj - T + 1] * d[e];
          }
        }
      }
    } else {

      static_assert(kMaxTok < 16, "rho: c = lane % 16 <= NT");
      const int h = lane >> 4, c = lane & 15;
      if (c <= NT) rho_chain<kMaxTok>(gdec[h], c, sc.rho[h]);
      mid_rho_arrive();
    }
    mid_p2_arrive();
    c_pass();
  } else {
    c_pass();
  }
  if (wg < 2) {
    mid_p2_sync();

    const int h = gi;
    const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
    const float* const beta = gbeta[h];
    unsigned char* const blk = items + h * kItemBytes;
    {

      const bool mrole = wg == 0;
      const int j = mrole ? lane & 15 : lane & 7, half = lane >> 4;
      float x[kMaxTok];
#pragma unroll
      for (int t = 0; t < kMaxTok; ++t) {
        const float4* const lr = reinterpret_cast<const float4*>(sc.lc[h][t]);
        float4 l[ML::kLP / 4];
#pragma unroll
        for (int q = 0; q < (t + 3) / 4; ++q) l[q] = lr[q];
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < t; ++s) acc = fmaf(f4_at(l[s / 4], s % 4), x[s], acc);
        x[t] = fmaf(-beta[t], acc, t == j ? 1.0f : 0.0f);
      }
      if (mrole) {
        __nv_bfloat16* const mb = reinterpret_cast<__nv_bfloat16*>(blk + kItMb);
#pragma unroll
        for (int uu = 0; uu < 4; ++uu) {
          const int u = 4 * half + uu;
          const float4* const qr = reinterpret_cast<const float4*>(sc.qc[h][u]);
          float4 q4[ML::kLP / 4];
#pragma unroll
          for (int q = 0; q < ML::kLP / 4; ++q) q4[q] = qr[q];
          float m = 0.0f;
#pragma unroll
          for (int s = 0; s < kMaxTok; ++s)
            if (s <= n + u) m = fmaf(x[s], f4_at(q4[s / 4], s % 4), m);
          if (u >= T || j >= NT) m = u < T && j == NT + u ? R[0][n + u + 1] : 0.0f;
          split1(m, mb[u * kCols + j], mb[8 * kCols + u * kCols + j]);
        }
        if constexpr (kCols > 16) {
          for (int e = lane; e < 8 * (kCols - 16); e += 32) {
            const int u = e / (kCols - 16), jj = 16 + e % (kCols - 16);
            const float m = u < T && jj == NT + u ? R[0][n + u + 1] : 0.0f;
            split1(m, mb[u * kCols + jj], mb[8 * kCols + u * kCols + jj]);
          }
        }
      } else {
        const int which = (lane >> 3) & 1;
        if (which == 0 || cdst >= 0) {
          __nv_bfloat16* const ab = reinterpret_cast<__nv_bfloat16*>(blk + kItAb);
          const int m = which ? jb : n;
#pragma unroll
          for (int tt = 0; tt < 4; ++tt) {
            const int t = 4 * half + tt;
            const float xt = half ? x[4 + tt] : x[tt];
            const float a = (t < m && j <= t) ? R[t + 1][m] * xt : 0.0f;
            __nv_bfloat16 hi, lo;
            split1(a, hi, lo);
            __nv_bfloat16* const o = ab + which * 256 + t * 16;
            o[j] = hi;
            o[8 + j] = hi;
            o[128 + j] = lo;
            o[128 + 8 + j] = __float2bfloat16(0.0f);
          }
        }
        if (lane < kCols) {
          const int c = lane;
          reinterpret_cast<float*>(blk + kItNb)[c] = c < NT ? -beta[c] * R[0][c + 1] : (c < NT + T ? 1.0f : 0.0f);
          reinterpret_cast<float*>(blk + kItBeta)[c] = c < NT ? beta[c] : 0.0f;
          if (c == 7) reinterpret_cast<float*>(blk)[7] = R[0][n];
          if (c == 8) reinterpret_cast<float*>(blk)[8] = R[0][jb];
        }
      }
    }
  }
  mid_group_sync(gi);

  const int hv = 2 * kh + gi;
  uint2 zv = make_uint2(0, 0);
  if (wg < T)
    zv = __ldg(reinterpret_cast<const uint2*>(p.qkvz + static_cast<int64_t>(bos + wg) * p.ld_qkvz + kZCol + hv * kD +
                                              4 * lane));
  const ItemHdr& ihd = *reinterpret_cast<const ItemHdr*>(oip);

  uint32_t wh[4], wl[4];
  {

    const uint32_t va = btok < NT ? oi + kItV + (btok * kD + 16 * wg + bcol) * 2 : zero;
    uint32_t vf[4];
    ldsm_x4_t(vf, va);
    const float* const nbp = reinterpret_cast<const float*>(oip + kItNb);
    const float* const bep = reinterpret_cast<const float*>(oip + kItBeta);
    const float2 nb0 = *reinterpret_cast<const float2*>(nbp + 2 * tq);
    const float2 nb1 = *reinterpret_cast<const float2*>(nbp + 8 + 2 * tq);
    const float2 be0 = *reinterpret_cast<const float2*>(bep + 2 * tq);
    const float2 be1 = *reinterpret_cast<const float2*>(bep + 8 + 2 * tq);
    const float w[8] = {fmaf(nb0.x, c0[0], be0.x * bf_lo(vf[0])), fmaf(nb0.y, c0[1], be0.y * bf_hi(vf[0])),
                        fmaf(nb0.x, c0[2], be0.x * bf_lo(vf[1])), fmaf(nb0.y, c0[3], be0.y * bf_hi(vf[1])),
                        fmaf(nb1.x, c1[0], be1.x * bf_lo(vf[2])), fmaf(nb1.y, c1[1], be1.y * bf_hi(vf[2])),
                        fmaf(nb1.x, c1[2], be1.x * bf_lo(vf[3])), fmaf(nb1.y, c1[3], be1.y * bf_hi(vf[3]))};
#pragma unroll
    for (int q = 0; q < 4; ++q) split2(w[2 * q], w[2 * q + 1], wh[q], wl[q]);
  }
  __nv_bfloat16* const ost = reinterpret_cast<__nv_bfloat16*>(sg + ML::kOSt) + gi * MQ * kOP;
  {
    const int m = lane >> 3;
    uint32_t mb[4];
    ldsm_x4(mb, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + (m & 1) * 16);
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma16816(o4, wh, mb[0], mb[1]);
    mma16816(o4, wl, mb[0], mb[1]);
    mma16816(o4, wh, mb[2], mb[3]);
    if constexpr (kCols > 16) {
      if (NC > 16) {

        const int rr = lane & 7;
        float s2[4];
        if constexpr (Ly::kPacked) {
          const int coff = bcol + 16 * (lane >> 4);
          const uint32_t tb2 =
              16 + (rr & 3) < NC ? ot + (((rr < 4 ? 0 : kCols) + 16 + (rr & 3)) * kTP + coff) * 2 : zero + coff * 2;
          float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int kp = 0; kp < kD / 32; ++kp) {
            uint32_t b2[4], a0[4], a1[4];
            ldsm_x4(b2, tb2 + kp * 64);
            ldsm_x4(a0, st0 + st_off(arow, 4 * kp + (lane >> 4)));
            ldsm_x4(a1, st0 + st_off(arow, 4 * kp + 2 + (lane >> 4)));
            mma16816(c2, a0, b2[0], b2[1]);
            mma16816(c2b, a1, b2[2], b2[3]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            c2[e] += c2b[e];
            s2[e] = c2[e] + __shfl_down_sync(0xffffffffu, c2[e], 2);
          }
        } else {
          const uint32_t tb2 = 16 + rr < NC ? ot + (((lane >> 4) * kCols + 16 + rr) * kTP + bcol) * 2 : zero + bcol * 2;
          float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int kt = 0; kt < kD / 16; ++kt) {
            uint32_t b2[4], a0[4];
            ldsm_x4(b2, tb2 + kt * 32);
            ldsm_x4(a0, st0 + st_off(arow, 2 * kt + (lane >> 4)));
            mma16816(c2, a0, b2[0], b2[1]);
            mma16816(c2l, a0, b2[2], b2[3]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) s2[e] = c2[e] + c2l[e];
        }
        constexpr int kW2 = Ly::kPacked ? 2 : 4;
        uint32_t ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
        if (tq < kW2) {
          const float2 nb2 =
              *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(oip + kItNb) + 16 + 2 * tq);
          split2(nb2.x * s2[0], nb2.y * s2[1], ah[0], al[0]);
          split2(nb2.x * s2[2], nb2.y * s2[3], ah[1], al[1]);
        }
        uint32_t mb2[4];
        ldsm_x4(mb2, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + 32);
        mma16816(o4, ah, mb2[0], 0u);
        mma16816(o4, al, mb2[0], 0u);
        mma16816(o4, ah, mb2[2], 0u);
      }
    }
    const int r0 = 16 * wg + g;
    if (2 * tq < T) {
      ost[2 * tq * kOP + r0] = __float2bfloat16(o4[0]);
      ost[2 * tq * kOP + r0 + 8] = __float2bfloat16(o4[2]);
    }
    if (2 * tq + 1 < T) {
      ost[(2 * tq + 1) * kOP + r0] = __float2bfloat16(o4[1]);
      ost[(2 * tq + 1) * kOP + r0 + 8] = __float2bfloat16(o4[3]);
    }
  }
  if (n > 0) {
    const uint32_t au[4] = {wh[0], wh[1], wl[0], wl[1]};
    const int m = lane >> 3, kr = lane & 7;
    const uint32_t kaddr = kr < NC ? ot + (((m & 1) * kCols + kr) * kTP + 8 * (m >> 1)) * 2 : zero + 8 * (m >> 1) * 2;
    uint32_t a[8][4];
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) ldsm_x4(a[kt], st0 + st_off(arow, 2 * kt + (lane >> 4)));
    if (cdst >= 0) {
      uint32_t ad[4];
      delta_frag(au, oi + kItAb + 512, lane, ad);
      __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(cdst) * p.ck.ssm_stride +
                                 static_cast<int64_t>(hv) * kD * kD;
      state_pass<true>(a, ad, ihd.gjb, kaddr, st0, wg, lane, dst);
    }
    uint32_t ad[4];
    delta_frag(au, oi + kItAb, lane, ad);
    state_pass<false>(a, ad, ihd.gn, kaddr, st0, wg, lane, nullptr);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  mid_group_sync(gi);
  const bool storer = wg == kCW - 1 && lane == 0 && n > 0;
  if (storer) {
    const uint64_t pol = evict_first_policy();
    tma_store_3d(&tm, 0, hv * kD, slot, st0, pol);
    tma_store_3d(&tm, 64, hv * kD, slot, st0 + 16384, pol);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
  if (wg < T) {
    const int t = wg;
    const float4 nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
    const uint2 ou = *reinterpret_cast<const uint2*>(ost + t * kOP + 4 * lane);
    const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(ov[k], ov[k], ss);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
        const float ga[4] = {
            nw.x * (EXACT ? gate_silu_stock(bf_lo(zv.x)) : silu_f(bf_lo(zv.x))),
            nw.y * (EXACT ? gate_silu_stock(bf_hi(zv.x)) : silu_f(bf_hi(zv.x))),
            nw.z * (EXACT ? gate_silu_stock(bf_lo(zv.y)) : silu_f(bf_lo(zv.y))),
            nw.w * (EXACT ? gate_silu_stock(bf_hi(zv.y)) : silu_f(bf_hi(zv.y)))};
        const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                                   pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
    const int64_t row = bos + t;
    if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
    if constexpr (QL != 0) {
      const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
      quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
    }
  }
  if (storer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

constexpr int kM3W = 8;
constexpr int kM3NT = 32 * kM3W;
__device__ __forceinline__ void m3_p2_arrive() { asm volatile("bar.arrive 1, 256;" ::: "memory"); }
__device__ __forceinline__ void m3_p2_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void m3_rho_arrive() { asm volatile("bar.arrive 2, 128;" ::: "memory"); }
__device__ __forceinline__ void m3_rho_sync() { asm volatile("bar.sync 2, 128;" ::: "memory"); }

template <int MQ, int NP>
struct Mid3Lay {
  using L = Lay<MQ, NP>;
  using Scr = typename MidLay<MQ, NP>::Scr;
  static constexpr int kOut = kStageBytes;
  static constexpr int kIn = kOut + L::kOutBytes;
  static constexpr int kOSt = kIn + (static_cast<int>(sizeof(Scr)) + 15) / 16 * 16;
  static constexpr int kGate = kIn + L::kInBytes;
  static constexpr int kZero = kGate + (16 * L::kMaxTok + 15) / 16 * 16;
  static constexpr int kBar = kZero + 256;
  static constexpr int kSmBytes = kBar + 16 + 1024;
  static_assert(kOSt + 2 * MQ * kOP * 2 <= kGate, "P2 scratch and o staging inside the input slot");
  static_assert(8 * 4 * 8 * 4 <= L::kTabBytes, "ba partials inside the token table");
  static_assert(3 * (kSmBytes + 1024) <= 228 * 1024, "three CTAs per SM (1 KB reserved per CTA)");
};

__device__ __forceinline__ void m3_state_load(const __nv_bfloat16* head, int w, int lane, uint32_t (&a)[8][4]) {
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const __nv_bfloat16* const row = head + (16 * w + g + 8 * rh) * kD;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = __ldcs(reinterpret_cast<const uint4*>(row + 8 * (4 * j + tq)));
      a[2 * j][rh] = v.x;
      a[2 * j][2 + rh] = v.y;
      a[2 * j + 1][rh] = v.z;
      a[2 * j + 1][2 + rh] = v.w;
    }
  }
}

__device__ __forceinline__ void quad_t(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3, int tq) {
  const bool b1 = tq & 2, b0 = tq & 1;
  {
    uint32_t s0 = b1 ? x0 : x2, s1 = b1 ? x1 : x3;
    s0 = __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    if (b1) {
      x0 = s0;
      x1 = s1;
    } else {
      x2 = s0;
      x3 = s1;
    }
  }
  {
    uint32_t s0 = b0 ? x0 : x1, s1 = b0 ? x2 : x3;
    s0 = __shfl_xor_sync(0xffffffffu, s0, 1);
    s1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    if (b0) {
      x0 = s0;
      x2 = s1;
    } else {
      x1 = s0;
      x3 = s1;
    }
  }
}

__device__ __forceinline__ void m3_state_frag(int lane, uint32_t (&a)[8][4]) {
  const int tq = lane & 3;
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
    for (int j = 0; j < 4; ++j) quad_t(a[2 * j][rh], a[2 * j][2 + rh], a[2 * j + 1][rh], a[2 * j + 1][2 + rh], tq);
  }
}

__device__ __forceinline__ void m3_state_pass(const uint32_t (&a)[8][4], const uint32_t (&ad)[4], float gv,
                                              uint32_t kaddr, int w, int lane, __nv_bfloat16* dst) {
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t r[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int kt = 2 * j + kk;
      uint32_t kb[4];
      ldsm_x4_t(kb, kaddr + kt * 32);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float cc[4] = {gv * bf_lo(a[kt][2 * hf]), gv * bf_hi(a[kt][2 * hf]), gv * bf_lo(a[kt][2 * hf + 1]),
                       gv * bf_hi(a[kt][2 * hf + 1])};
        mma16816(cc, ad, kb[2 * hf], kb[2 * hf]);
        mma16816(cc, ad, kb[2 * hf + 1], 0u);
        r[kk][2 * hf] = pack_bf2(cc[0], cc[1]);
        r[kk][2 * hf + 1] = pack_bf2(cc[2], cc[3]);
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      quad_t(r[0][rh], r[0][2 + rh], r[1][rh], r[1][2 + rh], tq);
      *reinterpret_cast<uint4*>(dst + (16 * w + g + 8 * rh) * kD + 8 * (4 * j + tq)) =
          make_uint4(r[0][rh], r[0][2 + rh], r[1][rh], r[1][2 + rh]);
    }
  }
}

__device__ __forceinline__ void ba_partials_2r(const DecodeParams& p, int kh, int bos, int T, int wg, int lane,
                                               float (&red)[8][4][8]) {
  const int g = lane >> 2, tq = lane & 3;
  const int wrow = (g & 2 ? kHV : 0) + 2 * kh + (g & 1);
  const __nv_bfloat16* const wa = p.w_ba + static_cast<int64_t>(wrow) * kBaK + 256 * wg + 4 * tq;
  const __nv_bfloat16* const xa = p.xn + static_cast<int64_t>(bos + g) * p.ld_xn + 256 * wg + 4 * tq;
  float acc[2][4] = {};
#pragma unroll
  for (int kg = 0; kg < 2; ++kg) {
    uint2 wv[8], xv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      wv[s] = g < 4 ? __ldg(reinterpret_cast<const uint2*>(wa + 16 * (8 * kg + s))) : make_uint2(0u, 0u);
      xv[s] = g < T ? __ldcg(reinterpret_cast<const uint2*>(xa + 16 * (8 * kg + s))) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) mma_bf16(acc[kg], wv[s].x, 0u, wv[s].y, 0u, xv[s].x, xv[s].y);
  }
  if (g < 4) {
    red[wg][g][2 * tq] = acc[0][0] + acc[1][0];
    red[wg][g][2 * tq + 1] = acc[0][1] + acc[1][1];
  }
}

template <int QL, int MQ, int NP>
__global__ void __launch_bounds__(kM3NT, 3)
    mid3_decode_kernel(const __grid_constant__ CUtensorMap tm, const DecodeParams p) {
  using Ly = Lay<MQ, NP>;
  using ML = Mid3Lay<MQ, NP>;
  constexpr int kMaxTok = Ly::kMaxTok, kCols = Ly::kCols, kTabBytes = Ly::kTabBytes;
  constexpr int kItNb = Ly::kItNb, kItBeta = Ly::kItBeta, kItMb = Ly::kItMb, kItAb = Ly::kItAb, kItV = Ly::kItV;
  constexpr int kItemBytes = Ly::kItemBytes;
  constexpr int kInX = Ly::kInX, kInW = Ly::kInW, kInPK = Ly::kInPK, kInPV = Ly::kInPV, kInPG = Ly::kInPG;
  constexpr int kInBa = Ly::kInBa, kInGP = Ly::kInGP;
  static_assert(kCols == 16 || Ly::kPacked, "third column tile: packed form only");
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sb = (raw + 1023u) & ~1023u;
  unsigned char* const sg = smem_raw + (sb - raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int seq = static_cast<int>(blockIdx.x) / kHK, kh = static_cast<int>(blockIdx.x) % kHK;
  const uint32_t bar = sb + ML::kBar;
  unsigned char* const in = sg + ML::kIn;
  unsigned char* const out = sg + ML::kOut;
  __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);
  unsigned char* const items = out + kTabBytes;
  float(&gdec)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate);
  float(&gbeta)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate + 8 * kMaxTok);
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 32 + 256 / 16) reinterpret_cast<uint4*>(sg + ML::kZero)[tid - 32] = make_uint4(0, 0, 0, 0);
  __syncthreads();
  const int slot = p.b.slots[seq], pend_slot = p.pend_slots[seq];
  const int bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;
  const bool active = slot > 0 && pend_slot >= 0 && T >= 1 && T <= p.max_q;
  __nv_bfloat16* const head1 = static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride +
                               static_cast<int64_t>(2 * kh + 1) * kD * kD;
  uint32_t a1[8][4];
  if (active) {
    if (tid == 0) {
      const uint64_t pol = evict_first_policy();
      mbar_expect_tx(bar, kStageBytes);
      tma_load_3d(sb, &tm, 0, 2 * kh * kD, slot, bar, pol);
      tma_load_3d(sb + 16384, &tm, 64, 2 * kh * kD, slot, bar, pol);
      mbar_arrive(bar);
    }
    m3_state_load(head1, warp, lane, a1);
  }
  uint2 tw[4];
  {
    const __nv_bfloat16* const tp =
        reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW) + chan_off(kh, warp & 3) + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) tw[j] = __ldg(reinterpret_cast<const uint2*>(tp + j * kConvDim));
  }
  int n = 0, jb = 0, cdst = -1;
  if (active) {
    n = clamp_n<NP>(p.n_commit[pend_slot]);
    jb = crossed_boundary(p.b.positions[bos], n);
    if (jb > 0 && cks >= 0) cdst = p.b.ckpt_dst[cks];
    const int npre = kMidPre + (n > 0 ? 64 * n + 8 : 0);
    for (int c = tid; c < npre; c += kM3NT)
      mid_chunk<MQ, NP>(p, in, false, c, kh, bos, T, slot, pend_slot, n);
  }
  if (p.fold && active) {
    float(&red)[kCW][4][8] = *reinterpret_cast<float(*)[kCW][4][8]>(out);
    ba_partials_2r(p, kh, bos, T, warp, lane, red);
    __syncthreads();
    if (tid < 4 * T) {
      const int r = tid & 3, t = tid >> 2;
      float v = red[0][r][t];
#pragma unroll
      for (int q = 1; q < kCW; ++q) v += red[q][r][t];
      reinterpret_cast<__nv_bfloat16*>(in + kInBa)[t * Q36K_GDN_BA_DIM + (r & 2 ? kHV : 0) + 2 * kh + (r & 1)] =
          __float2bfloat16(v);
    }
  }
  q36k::pdl_wait();
  if (p.pdl) q36k::pdl_trigger();
  if constexpr (QL != 0) {
    zero_sf_pad<QL>(p.xsf, p.q_m, tid, kM3NT, blockIdx.x, gridDim.x);
  }
  if (active) {
    const int npost = p.fold ? 64 * T : (64 + kBaChunks) * T;
    for (int c = tid; c < npost; c += kM3NT)
      mid_chunk<MQ, NP>(p, in, true, c, kh, bos, T, slot, pend_slot, n);
  }
  cp_async_wait_all();
  __syncthreads();
  if (!active) {
    if (slot <= 0 || T > p.max_q) {
      for (int k = tid; k < T * 2 * kD; k += kM3NT) {
        const int64_t r = bos + k / (2 * kD);
        const int c = 2 * kh * kD + k % (2 * kD);
        if (p.out) p.out[r * p.ld_out + c] = __float2bfloat16(0.0f);
        if constexpr (QL != 0) p.xq[r * kHV * kD + c] = 0;
      }
      if constexpr (QL != 0) {
        constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
        for (int k = tid; k < T * 8; k += kM3NT)
          p.xsf[mx::sf_offset<kL>(bos + k / 8, 8 * kh + k % 8, kHV * kD / 32)] = 0;
      }
    }
    return;
  }
  const int NT = n + T, NC = NT + T;

  {
    uint8_t* const pend0 = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(pend_slot) * p.st.pend_stride +
                           static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
    __nv_bfloat16* const win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
    if (cdst >= 0) {
      __nv_bfloat16* const ck = static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride;
      for (int q = warp; q < 12; q += kM3W) {
        const int o = (q >> 2) * kConvDim + chan_off(kh, q & 3) + 4 * lane;
        *reinterpret_cast<uint2*>(ck + o) = *reinterpret_cast<const uint2*>(win + (jb - 1) * kConvDim + o);
      }
      __syncthreads();
    }

    static_assert(MQ <= 6, "P1: three tokens per warp");
    constexpr int kTk = 3;
    const int g = warp & 3, t0 = warp >> 2;
    const int co = (g * kD + 4 * lane) * 2;
    if (t0 < T) {
      int tk[kTk];
      bool st[kTk];
#pragma unroll
      for (int e = 0; e < kTk; ++e) {
        st[e] = t0 + 2 * e < T;
        tk[e] = st[e] ? t0 + 2 * e : t0;
      }
      float acc[kTk][4] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint2 wv = tw[j];
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          const int si = tk[e] + j;
          const uint2 xv = *reinterpret_cast<const uint2*>(
              in + (si < 3 ? kInW + si * kUnitCh * 2 : kInX + (si - 3) * kUnitCh * 2) + co);
          acc[e][0] = fmaf(bf_lo(wv.x), bf_lo(xv.x), acc[e][0]);
          acc[e][1] = fmaf(bf_hi(wv.x), bf_hi(xv.x), acc[e][1]);
          acc[e][2] = fmaf(bf_lo(wv.y), bf_lo(xv.y), acc[e][2]);
          acc[e][3] = fmaf(bf_hi(wv.y), bf_hi(xv.y), acc[e][3]);
        }
      }
      uint2 cr[kTk];
#pragma unroll
      for (int e = 0; e < kTk; ++e)
        cr[e] = make_uint2(pack_bf2(silu_f(acc[e][0]), silu_f(acc[e][1])),
                           pack_bf2(silu_f(acc[e][2]), silu_f(acc[e][3])));
      if (g >= 2) {
        const int h = g - 2;
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          if (st[e]) {
            *reinterpret_cast<uint2*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + tk[e] * kD * 2 + lane * 8) =
                cr[e];
            *reinterpret_cast<uint2*>(items + h * kItemBytes + kItV + (n + tk[e]) * kD * 2 + lane * 8) = cr[e];
          }
        }
      } else {
        float val[kTk][4], ss[kTk] = {};
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          val[e][0] = bf_lo(cr[e].x);
          val[e][1] = bf_hi(cr[e].x);
          val[e][2] = bf_lo(cr[e].y);
          val[e][3] = bf_hi(cr[e].y);
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[e] = fmaf(val[e][k], val[e][k], ss[e]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
          for (int e = 0; e < kTk; ++e) ss[e] += __shfl_xor_sync(0xffffffffu, ss[e], off);
        }
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          const float s = g == 0 ? rsqrtf(ss[e] + kEps) * kQScale : rsqrtf(ss[e] + kEps);
          const float4 x = make_float4(val[e][0] * s, val[e][1] * s, val[e][2] * s, val[e][3] * s);
          uint2 hi, lo;
          split2(x.x, x.y, hi.x, lo.x);
          split2(x.z, x.w, hi.y, lo.y);
          if (st[e]) {
            const int row = g == 0 ? NT + tk[e] : n + tk[e];
            *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = hi;
            *reinterpret_cast<uint2*>(tab + (kCols + row) * kTP + 4 * lane) = lo;
            if (g == 1) *reinterpret_cast<float4*>(pend0 + kPendK + tk[e] * kD * 4 + lane * 16) = x;
          }
        }
      }
    }
    for (int q = warp; q < 4 * (T + 2); q += kM3W) {
      const int gg = q & 3, r = q >> 2;
      const unsigned char* const src = r < 2 ? in + kInW + (1 + r) * kUnitCh * 2 : in + kInX + (r - 2) * kUnitCh * 2;
      *reinterpret_cast<uint2*>(win + r * kConvDim + chan_off(kh, gg) + 4 * lane) =
          *reinterpret_cast<const uint2*>(src + (gg * kD + 4 * lane) * 2);
    }
    for (int k = tid; k < n * 32; k += kM3NT) {
      const int t = k >> 5, l = k & 31;
      const float4 x = *reinterpret_cast<const float4*>(in + kInPK + (t * kD + 4 * l) * 4);
      uint2 hi, lo;
      split2(x.x, x.y, hi.x, lo.x);
      split2(x.z, x.w, hi.y, lo.y);
      *reinterpret_cast<uint2*>(tab + t * kTP + 4 * l) = hi;
      *reinterpret_cast<uint2*>(tab + (kCols + t) * kTP + 4 * l) = lo;
    }
    for (int k = tid; k < 2 * n * 16; k += kM3NT) {
      const int h = k / (n * 16), r = k % (n * 16);
      *reinterpret_cast<uint4*>(items + h * kItemBytes + kItV + r * 16) =
          *reinterpret_cast<const uint4*>(in + kInPV + h * NP * kD * 2 + r * 16);
    }
    if (tid < 2 * kMaxTok) {
      const int h = tid / kMaxTok, t = tid % kMaxTok;
      if (t < n) {
        gdec[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[t];
        gbeta[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[8 + t];
      }
    }
    if (tid >= 32 && tid < 32 + 2 * T) {
      const int u = (tid - 32) >> 1, h = tid & 1, hv = 2 * kh + h;
      const __nv_bfloat16* const bar_ = reinterpret_cast<const __nv_bfloat16*>(in + kInBa) + u * Q36K_GDN_BA_DIM;
      const float* const gp = reinterpret_cast<const float*>(in + kInGP);
      const float dv = expf(gp[hv] * softplus_f(bf2f(bar_[kHV + hv]) + gp[kHV + hv]));
      const float bv = sigmoid_f(bf2f(bar_[hv]));
      gdec[h][n + u] = dv;
      gbeta[h][n + u] = bv;
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendDec)[u] = dv;
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendBeta)[u] = bv;
    }
  }
  __syncthreads();

  const int g = lane >> 2, tq = lane & 3;
  const int arow = 16 * warp + (lane & 15);
  const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
  const uint32_t zero = sb + ML::kZero;
  const uint32_t ot = sb + ML::kOut;

  const auto a_st = [&](int kt, uint32_t(&a)[4]) { ldsm_x4(a, sb + st_off(arow, 2 * kt + (lane >> 4))); };
  const auto a_rg = [&](int kt, uint32_t(&a)[4]) {
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = a1[kt][e];
  };

  const auto c_pass = [&](const auto& afrag, float(&c0)[4], float(&c1)[4]) {
    float c0l[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool two = NC > 8;
    const uint32_t tbh = btok < NC ? ot + (btok * kTP + bcol) * 2 : zero + bcol * 2;
    const uint32_t tbl = btok < NC ? tbh + kCols * kTabRow : tbh;
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) {
      uint32_t a[4], bh[4], bl[4];
      afrag(kt, a);
      ldsm_x4(bh, tbh + kt * 32);
      ldsm_x4(bl, tbl + kt * 32);
      mma16816(c0, a, bh[0], bh[1]);
      mma16816(c0l, a, bl[0], bl[1]);
      if (two) {
        mma16816(c1, a, bh[2], bh[3]);
        mma16816(c1l, a, bl[2], bl[3]);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      c0[e] += c0l[e];
      c1[e] += c1l[e];
    }
  };
  float c0[2][4] = {}, c1[2][4] = {};
  const auto c_passes = [&]() {
    m3_state_frag(lane, a1);
    c_pass(a_rg, c0[1], c1[1]);
    mbar_wait(bar, 0);
    c_pass(a_st, c0[0], c1[0]);
  };

  typename ML::Scr& sc = *reinterpret_cast<typename ML::Scr*>(in);
  if (warp >= 2 && warp <= 5) {
    if (warp < 5) {
      const int ct = warp - 2;
      const bool tile = kCols == 16 ? ct < 2 : 8 * ct < NC;
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (tile) {
        const uint32_t ta = smem_u32(tab + (lane & 15) * kTP + 8 * (lane >> 4));
        const uint32_t tb = smem_u32(tab + ((lane >> 4) * kCols + 8 * ct + (lane & 7)) * kTP + 8 * ((lane >> 3) & 1));
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) {
          uint32_t ah[4], al[4], b[4];
          ldsm_x4(ah, ta + kt * 32);
          ldsm_x4(al, ta + kCols * kTabRow + kt * 32);
          ldsm_x4(b, tb + kt * 32);
          mma16816(d, ah, b[0], b[1]);
          mma16816(d, ah, b[2], b[3]);
          mma16816(d, al, b[0], b[1]);
        }
      }
      m3_rho_sync();
      if (tile) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int s = g + 8 * (e >> 1), jj = 8 * ct + 2 * tq + (e & 1);
          if (jj < NT) {
            if (s < jj) {
              sc.lc[0][jj][s] = sc.rho[0][s + 1][jj + 1] * d[e];
              sc.lc[1][jj][s] = sc.rho[1][s + 1][jj + 1] * d[e];
            }
          } else if (jj < NC && s <= jj - T) {
            sc.qc[0][jj - NT][s] = sc.rho[0][s + 1][jj - T + 1] * d[e];
            sc.qc[1][jj - NT][s] = sc.rho[1][s + 1][jj - T + 1] * d[e];
          }
        }
      }
    } else {
      static_assert(kMaxTok < 16, "rho: c = lane % 16 <= NT");
      const int h = lane >> 4, c = lane & 15;
      if (c <= NT) rho_chain<kMaxTok>(gdec[h], c, sc.rho[h]);
      m3_rho_arrive();
    }
    m3_p2_arrive();
    c_passes();
  } else {
    c_passes();
    m3_p2_sync();

    const int h = warp >= 6 ? 1 : 0;
    const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
    const float* const beta = gbeta[h];
    unsigned char* const blk = items + h * kItemBytes;
    const bool mrole = (warp & 1) == 0;
    const int j = mrole ? lane & 15 : lane & 7, half = lane >> 4;
    float x[kMaxTok];
#pragma unroll
    for (int t = 0; t < kMaxTok; ++t) {
      const float4* const lr = reinterpret_cast<const float4*>(sc.lc[h][t]);
      float4 l[MidLay<MQ, NP>::kLP / 4];
#pragma unroll
      for (int q = 0; q < (t + 3) / 4; ++q) l[q] = lr[q];
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < t; ++s) acc = fmaf(f4_at(l[s / 4], s % 4), x[s], acc);
      x[t] = fmaf(-beta[t], acc, t == j ? 1.0f : 0.0f);
    }
    if (mrole) {
      __nv_bfloat16* const mb = reinterpret_cast<__nv_bfloat16*>(blk + kItMb);
#pragma unroll
      for (int uu = 0; uu < 4; ++uu) {
        const int u = 4 * half + uu;
        const float4* const qr = reinterpret_cast<const float4*>(sc.qc[h][u]);
        float4 q4[MidLay<MQ, NP>::kLP / 4];
#pragma unroll
        for (int q = 0; q < MidLay<MQ, NP>::kLP / 4; ++q) q4[q] = qr[q];
        float m = 0.0f;
#pragma unroll
        for (int s = 0; s < kMaxTok; ++s)
          if (s <= n + u) m = fmaf(x[s], f4_at(q4[s / 4], s % 4), m);
        if (u >= T || j >= NT) m = u < T && j == NT + u ? R[0][n + u + 1] : 0.0f;
        split1(m, mb[u * kCols + j], mb[8 * kCols + u * kCols + j]);
      }
      if constexpr (kCols > 16) {
        for (int e = lane; e < 8 * (kCols - 16); e += 32) {
          const int u = e / (kCols - 16), jj = 16 + e % (kCols - 16);
          const float m = u < T && jj == NT + u ? R[0][n + u + 1] : 0.0f;
          split1(m, mb[u * kCols + jj], mb[8 * kCols + u * kCols + jj]);
        }
      }
    } else {
      const int which = (lane >> 3) & 1;
      if (which == 0 || cdst >= 0) {
        __nv_bfloat16* const ab = reinterpret_cast<__nv_bfloat16*>(blk + kItAb);
        const int m = which ? jb : n;
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          const int t = 4 * half + tt;
          const float xt = half ? x[4 + tt] : x[tt];
          const float a = (t < m && j <= t) ? R[t + 1][m] * xt : 0.0f;
          __nv_bfloat16 hi, lo;
          split1(a, hi, lo);
          __nv_bfloat16* const o = ab + which * 256 + t * 16;
          o[j] = hi;
          o[8 + j] = hi;
          o[128 + j] = lo;
          o[128 + 8 + j] = __float2bfloat16(0.0f);
        }
      }
      if (lane < kCols) {
        const int c = lane;
        reinterpret_cast<float*>(blk + kItNb)[c] = c < NT ? -beta[c] * R[0][c + 1] : (c < NT + T ? 1.0f : 0.0f);
        reinterpret_cast<float*>(blk + kItBeta)[c] = c < NT ? beta[c] : 0.0f;
        if (c == 7) reinterpret_cast<float*>(blk)[7] = R[0][n];
        if (c == 8) reinterpret_cast<float*>(blk)[8] = R[0][jb];
      }
    }
  }

  uint2 zv[2] = {make_uint2(0, 0), make_uint2(0, 0)};
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int q = warp + kM3W * e;
    if (q < 2 * T) {
      const int h = q >= T, t = q - h * T;
      zv[e] = __ldg(reinterpret_cast<const uint2*>(p.qkvz + static_cast<int64_t>(bos + t) * p.ld_qkvz + kZCol +
                                                   (2 * kh + h) * kD + 4 * lane));
    }
  }
  __syncthreads();

  __nv_bfloat16* const ost0 = reinterpret_cast<__nv_bfloat16*>(sg + ML::kOSt);
  const auto consume = [&](auto item) {
    constexpr int h = decltype(item)::value;
    const int hv = 2 * kh + h;
    const uint32_t oi = ot + kTabBytes + h * kItemBytes;
    const unsigned char* const oip = items + h * kItemBytes;
    const ItemHdr& ihd = *reinterpret_cast<const ItemHdr*>(oip);
    const auto afrag = [&](int kt, uint32_t(&a)[4]) {
      if constexpr (h == 1) {
        a_rg(kt, a);
      } else {
        a_st(kt, a);
      }
    };
    uint32_t wh[4], wl[4];
    {
      const uint32_t va = btok < NT ? oi + kItV + (btok * kD + 16 * warp + bcol) * 2 : zero;
      uint32_t vf[4];
      ldsm_x4_t(vf, va);
      const float* const nbp = reinterpret_cast<const float*>(oip + kItNb);
      const float* const bep = reinterpret_cast<const float*>(oip + kItBeta);
      const float2 nb0 = *reinterpret_cast<const float2*>(nbp + 2 * tq);
      const float2 nb1 = *reinterpret_cast<const float2*>(nbp + 8 + 2 * tq);
      const float2 be0 = *reinterpret_cast<const float2*>(bep + 2 * tq);
      const float2 be1 = *reinterpret_cast<const float2*>(bep + 8 + 2 * tq);
      const float(&cc0)[4] = c0[h];
      const float(&cc1)[4] = c1[h];
      const float w[8] = {fmaf(nb0.x, cc0[0], be0.x * bf_lo(vf[0])), fmaf(nb0.y, cc0[1], be0.y * bf_hi(vf[0])),
                          fmaf(nb0.x, cc0[2], be0.x * bf_lo(vf[1])), fmaf(nb0.y, cc0[3], be0.y * bf_hi(vf[1])),
                          fmaf(nb1.x, cc1[0], be1.x * bf_lo(vf[2])), fmaf(nb1.y, cc1[1], be1.y * bf_hi(vf[2])),
                          fmaf(nb1.x, cc1[2], be1.x * bf_lo(vf[3])), fmaf(nb1.y, cc1[3], be1.y * bf_hi(vf[3]))};
#pragma unroll
      for (int q = 0; q < 4; ++q) split2(w[2 * q], w[2 * q + 1], wh[q], wl[q]);
    }
    __nv_bfloat16* const ost = ost0 + h * MQ * kOP;
    {
      const int m = lane >> 3;
      uint32_t mb[4];
      ldsm_x4(mb, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + (m & 1) * 16);
      float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma16816(o4, wh, mb[0], mb[1]);
      mma16816(o4, wl, mb[0], mb[1]);
      mma16816(o4, wh, mb[2], mb[3]);
      if constexpr (kCols > 16) {
        if (NC > 16) {
          const int rr = lane & 7;
          float s2[4];
          const int coff = bcol + 16 * (lane >> 4);
          const uint32_t tb2 =
              16 + (rr & 3) < NC ? ot + (((rr < 4 ? 0 : kCols) + 16 + (rr & 3)) * kTP + coff) * 2 : zero + coff * 2;
          float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int kp = 0; kp < kD / 32; ++kp) {
            uint32_t b2[4], a0[4], a1f[4];
            ldsm_x4(b2, tb2 + kp * 64);
            afrag(2 * kp, a0);
            afrag(2 * kp + 1, a1f);
            mma16816(c2, a0, b2[0], b2[1]);
            mma16816(c2b, a1f, b2[2], b2[3]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            c2[e] += c2b[e];
            s2[e] = c2[e] + __shfl_down_sync(0xffffffffu, c2[e], 2);
          }
          uint32_t ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
          if (tq < 2) {
            const float2 nb2 =
                *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(oip + kItNb) + 16 + 2 * tq);
            split2(nb2.x * s2[0], nb2.y * s2[1], ah[0], al[0]);
            split2(nb2.x * s2[2], nb2.y * s2[3], ah[1], al[1]);
          }
          uint32_t mb2[4];
          ldsm_x4(mb2, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + 32);
          mma16816(o4, ah, mb2[0], 0u);
          mma16816(o4, al, mb2[0], 0u);
          mma16816(o4, ah, mb2[2], 0u);
        }
      }
      const int r0 = 16 * warp + g;
      if (2 * tq < T) {
        ost[2 * tq * kOP + r0] = __float2bfloat16(o4[0]);
        ost[2 * tq * kOP + r0 + 8] = __float2bfloat16(o4[2]);
      }
      if (2 * tq + 1 < T) {
        ost[(2 * tq + 1) * kOP + r0] = __float2bfloat16(o4[1]);
        ost[(2 * tq + 1) * kOP + r0 + 8] = __float2bfloat16(o4[3]);
      }
    }
    if (n > 0) {
      const uint32_t au[4] = {wh[0], wh[1], wl[0], wl[1]};
      const int m = lane >> 3, kr = lane & 7;
      const uint32_t kaddr = kr < NC ? ot + (((m & 1) * kCols + kr) * kTP + 8 * (m >> 1)) * 2 : zero + 8 * (m >> 1) * 2;
      __nv_bfloat16* const ckd = cdst >= 0 ? static_cast<__nv_bfloat16*>(p.ck.ssm) +
                                                 static_cast<int64_t>(cdst) * p.ck.ssm_stride +
                                                 static_cast<int64_t>(hv) * kD * kD
                                           : nullptr;
      if constexpr (h == 1) {
        if (cdst >= 0) {
          uint32_t ad[4];
          delta_frag(au, oi + kItAb + 512, lane, ad);
          m3_state_pass(a1, ad, ihd.gjb, kaddr, warp, lane, ckd);
        }
        uint32_t ad[4];
        delta_frag(au, oi + kItAb, lane, ad);
        m3_state_pass(a1, ad, ihd.gn, kaddr, warp, lane, head1);
      } else {
        uint32_t a[8][4];
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) a_st(kt, a[kt]);
        if (cdst >= 0) {
          uint32_t ad[4];
          delta_frag(au, oi + kItAb + 512, lane, ad);
          state_pass<true>(a, ad, ihd.gjb, kaddr, sb, warp, lane, ckd);
        }
        uint32_t ad[4];
        delta_frag(au, oi + kItAb, lane, ad);
        state_pass<false>(a, ad, ihd.gn, kaddr, sb, warp, lane, nullptr);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
    }
  };
  consume(std::integral_constant<int, 1>{});
  consume(std::integral_constant<int, 0>{});
  __syncthreads();
  const bool storer = warp == kM3W - 1 && lane == 0 && n > 0;
  if (storer) {
    const uint64_t pol = evict_first_policy();
    tma_store_3d(&tm, 0, 2 * kh * kD, slot, sb, pol);
    tma_store_3d(&tm, 64, 2 * kh * kD, slot, sb + 16384, pol);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
  const float4 nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int q = warp + kM3W * e;
    if (q < 2 * T) {
      const int h = q >= T, t = q - h * T, hv = 2 * kh + h;
      const uint2 ou = *reinterpret_cast<const uint2*>(ost0 + (h * MQ + t) * kOP + 4 * lane);
      const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
      float ss = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) ss = fmaf(ov[k], ov[k], ss);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
      const uint2 z = zv[e];
      const float ga[4] = {
          nw.x * silu_f(bf_lo(z.x)), nw.y * silu_f(bf_hi(z.x)),
          nw.z * silu_f(bf_lo(z.y)), nw.w * silu_f(bf_hi(z.y))};
      const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                                 pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
      const int64_t row = bos + t;
      if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
      if constexpr (QL != 0) {
        const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
        quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
      }
    }
  }
  if (storer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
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
__global__ void __launch_bounds__(32) prefetch_state_kernel(
    const q36k_gdn_state st, const int32_t* slots,
    const int32_t* pend_slots, int n, const PfRegions g) {
  const int64_t nseq = static_cast<int64_t>(n) * kPfSeqChunks;
  const int64_t ng0 = div_up(g.bytes[0], kPfChunk), total = nseq + ng0 + div_up(g.bytes[1], kPfChunk);
  for (int64_t c = int64_t(blockIdx.x) * 32 + threadIdx.x; c < total; c += int64_t(gridDim.x) * 32) {
    if (c < nseq) {
      const int i = static_cast<int>(c / kPfSeqChunks), k = static_cast<int>(c % kPfSeqChunks);
      const int64_t slot = __ldg(slots + i);
      if (slot <= 0) continue;
      if (k < kPfSsm) {
        bulk_prefetch_l2(static_cast<const char*>(st.ssm) + slot * st.ssm_stride * 2, int64_t(Q36K_GDN_SSM_ELEMS) * 2,
                         k);
      } else if (k < kPfSsm + kPfConv) {
        bulk_prefetch_l2(static_cast<const char*>(st.conv) + slot * st.conv_stride * 2,
                         int64_t(Q36K_GDN_CONV_ELEMS) * 2, k - kPfSsm);
      } else {
        bulk_prefetch_l2(static_cast<const char*>(st.pend) + pend_slots[i] * st.pend_stride, Q36K_GDN_PEND_BYTES,
                         k - kPfSsm - kPfConv);
      }
    } else if (c < nseq + ng0) {
      bulk_prefetch_l2(g.p[0], g.bytes[0], c - nseq);
    } else {
      bulk_prefetch_l2(g.p[1], g.bytes[1], c - nseq - ng0);
    }
  }
}

__device__ __forceinline__ void commit_conv_unit(const DecodeParams& p, int seq, int n, int ch) {
  const int slot = p.b.slots[seq];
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

struct CommitLayer {
  void* ssm;
  void* conv;
  void* pend;
  int64_t ssm_stride;
  int64_t conv_stride;
  int64_t pend_stride;
};
constexpr int kMaxCommitLayers = 64;
constexpr int kCommitThreads = 512;

struct CommitArgs {
  CommitLayer layer[kMaxCommitLayers];
  const int32_t* n_commit;
  int64_t n_commit_stride;
  q36k_gdn_batch b;
  const int32_t* pend_slots;
  int nseq;
};

__global__ void __launch_bounds__(kCommitThreads, 2) commit_layers_kernel(const __grid_constant__ CommitArgs a) {
  __shared__ int list[kCommitThreads];
  __shared__ int warp_base[kCommitThreads / 32];
  __shared__ int listed;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const CommitLayer& L = a.layer[blockIdx.y];
  DecodeParams p{};
  p.st.ssm = L.ssm;
  p.st.ssm_stride = L.ssm_stride;
  p.st.conv = L.conv;
  p.st.conv_stride = L.conv_stride;
  p.st.pend = L.pend;
  p.st.pend_stride = L.pend_stride;
  p.ck.ssm = L.ssm;
  p.ck.ssm_stride = L.ssm_stride;
  p.ck.conv = L.conv;
  p.ck.conv_stride = L.conv_stride;
  p.b = a.b;
  p.n_commit = a.n_commit + static_cast<int64_t>(blockIdx.y) * a.n_commit_stride;
  p.pend_slots = a.pend_slots;
  p.nseq = a.nseq;
  p.commit = 1;
  for (int base = 0; base < a.nseq; base += kCommitThreads) {
    const int seq = base + tid;
    int n = 0;
    if (seq < a.nseq) {
      const int slot = a.b.slots[seq], ps = a.pend_slots[seq];
      if (slot > 0 && ps >= 0 && a.b.positions[seq] >= 0) n = clamp_n<kMaxQ>(p.n_commit[ps]);
    }
    const unsigned mask = __ballot_sync(0xffffffffu, n > 0);
    if (lane == 0) warp_base[warp] = __popc(mask);
    __syncthreads();
    if (tid == 0) {
      int total = 0;
      for (int w = 0; w < kCommitThreads / 32; ++w) {
        const int c = warp_base[w];
        warp_base[w] = total;
        total += c;
      }
      listed = total;
    }
    __syncthreads();
    if (n > 0) list[warp_base[warp] + __popc(mask & ((1u << lane) - 1u))] = (seq << 3) | n;
    __syncthreads();
    for (int k = blockIdx.z; k < listed; k += gridDim.z) {
      const int s = list[k] >> 3, cn = list[k] & 7;
      if (blockIdx.x < kHK) {
        exact_commit_unit(p, s, blockIdx.x, cn);
      } else {
        for (int ch = tid * 8; ch < kConvDim; ch += kCommitThreads * 8) commit_conv_unit(p, s, cn, ch);
      }
    }
    __syncthreads();
  }
}

static_assert(kMaxQ == 6, "vLLM five-draft instantiations");

}
}
