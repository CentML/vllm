#include <type_traits>

#include "gdn_common.cuh"

namespace q36k::gdn {
namespace {

constexpr int kC = 64;
constexpr int kLdT = 136;
constexpr int kLdC = 72;
constexpr int kLdA = 68;

[[maybe_unused]] constexpr int kFiMaxSeqs = 16;

constexpr int kFiGap = kCkptEvery - 1;
struct FiMeta {
  int32_t* ck;
  int32_t* omap;
  int32_t* bounds;
  int32_t* sidx;
};

constexpr int kCpMaxSeg = 6;
constexpr float kCpIdScale = 64.0f;
constexpr int64_t kCpSlot = static_cast<int64_t>(kHV) * kD * kD;
[[maybe_unused]] constexpr int kCpSlots = 4 + 3 * (kCpMaxSeg - 2);
__host__ __device__ constexpr int cp_slot_z(int s) { return 4 + 2 * (s - 1); }
__host__ __device__ constexpr int cp_slot_p(int s) { return 5 + 2 * (s - 1); }
__host__ __device__ constexpr int cp_slot_s(int s, int m) { return s == 1 ? 3 : 4 + 2 * (m - 2) + (s - 2); }
struct CpMeta {
  int m;
  __nv_bfloat16* pool;
  int32_t* bA;
  int32_t* sA;
  int32_t* ckA;
  int32_t* bC;
  int32_t* sC;
  int32_t* ckC;
};

struct PrefillParams {
  const __nv_bfloat16* qkvz;
  int64_t ld_qkvz;
  const __nv_bfloat16* ba;
  int64_t ld_ba;
  __nv_bfloat16* out;
  int64_t ld_out;
  const uint8_t* par;
  q36k_gdn_state st;
  q36k_gdn_ckpt ck;
  q36k_gdn_batch b;
  int32_t* n_commit;
  int n;
  int64_t row0;
  int64_t rows;
  FiMeta fm;
  CpMeta cp;

  __nv_bfloat16* wq;
  __nv_bfloat16* wk;
  __nv_bfloat16* wv;
  float* wg;
  float* wb;
  float* wa;
  __nv_bfloat16* cT;
  __nv_bfloat16* cA;
  float* cgc;
  float* cbeta;
};

__device__ __forceinline__ void ld8(float (&f)[8], const uint4& u) {
  f[0] = bf_lo(u.x);
  f[1] = bf_hi(u.x);
  f[2] = bf_lo(u.y);
  f[3] = bf_hi(u.y);
  f[4] = bf_lo(u.z);
  f[5] = bf_hi(u.z);
  f[6] = bf_lo(u.w);
  f[7] = bf_hi(u.w);
}

__device__ __forceinline__ int seq_win(const PrefillParams& p, int i, int* s0p = nullptr, int* lenp = nullptr,
                                       int* pos0p = nullptr) {
  const int s0 = p.b.cu_seqlens[i];
  const int len = p.b.cu_seqlens[i + 1] - s0;
  const int pos0 = len > 0 ? p.b.positions[s0] : 0;
  const int nc = len > 0 ? (pos0 + len + kC - 1) / kC - pos0 / kC : 0;
  if (s0p) *s0p = s0;
  if (lenp) *lenp = len;
  if (pos0p) *pos0p = pos0;
  return nc;
}

__device__ __forceinline__ int64_t wrow(const PrefillParams& p, int s0, int local) {
  return static_cast<int64_t>(s0) - p.row0 + local;
}

__device__ __forceinline__ int64_t fi_block(const PrefillParams& p, int seq, int s0) {
  return static_cast<int64_t>(s0 - p.b.cu_seqlens[0]) + static_cast<int64_t>(kFiGap) * seq;
}
__device__ __forceinline__ int fi_ck_off(const PrefillParams& p, int seq, int s0) {
  return (s0 - p.b.cu_seqlens[0]) / kCkptEvery + seq;
}

template <typename F>
__device__ __forceinline__ int find_unit(int pid, int n, F units, int& unit) {
  const int lane = threadIdx.x & 31;
  int base = 0;
  for (int i0 = 0; i0 < n; i0 += 32) {
    const int i = i0 + lane;
    const int nb = i < n ? units(i) : 0;
    int inc = nb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += y;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, i < n && pid < base + inc);
    if (hit) {
      const int src = __ffs(hit) - 1;
      unit = pid - base - __shfl_sync(0xffffffffu, inc - nb, src);
      return i0 + src;
    }
    base += __shfl_sync(0xffffffffu, inc, 31);
  }
  return -1;
}

constexpr int kConvThreads = 128;

constexpr int kConvMinBlocks = 5;
constexpr int kConvCh = kConvThreads * 8;
constexpr int kConvBlocks = kConvDim / kConvCh;
constexpr int kConvMaxTileLog = 6;
static_assert(kConvDim % kConvCh == 0 && (2 * kHK * kD) % kConvCh == 0 && (kHK * kD) % (32 * 8) == 0,
              "conv channel blocks: value blocks apart, the q / k split warp-uniform");

template <int S>
constexpr size_t conv_smem_bytes() {
  return static_cast<size_t>(S + 6) * kConvThreads * 16;
}

__device__ __forceinline__ void cp_async16_s(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ float2 unpack_bf2(uint32_t w) { return make_float2(bf_lo(w), bf_hi(w)); }
__device__ __forceinline__ float ex2_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcp_ftz(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float2 silu2(float2 x) {
  const float2 t = __fmul2_rn(x, make_float2(-1.44269502f, -1.44269502f));
  const float2 d = __fadd2_rn(make_float2(ex2_ftz(t.x), ex2_ftz(t.y)), make_float2(1.0f, 1.0f));
  return __fmul2_rn(x, make_float2(rcp_ftz(d.x), rcp_ftz(d.y)));
}

template <bool FI>
__device__ __forceinline__ void conv_gates(const PrefillParams& p, int seq, int s0, int s1, int64_t w0, int pad,
                                           int pos0, int a, int cnt, int tile, int ntiles, int slot) {
  constexpr int kRows = kConvThreads / kHV;
  constexpr int kJ = (1 << kConvMaxTileLog) / kRows;
  const int tid = threadIdx.x, hv = tid % kHV, j0 = tid / kHV;
  const float neg_a = reinterpret_cast<const float*>(p.par + kParNegA)[hv];
  const float dtb = reinterpret_cast<const float*>(p.par + kParDtb)[hv];
  float bv[kJ], av[kJ];
#pragma unroll
  for (int i = 0; i < kJ; ++i) {
    const int j = j0 + i * kRows;
    if (j < cnt) {
      bv[i] = bf2f(p.ba[static_cast<int64_t>(a + j) * p.ld_ba + hv]);
      av[i] = bf2f(p.ba[static_cast<int64_t>(a + j) * p.ld_ba + kHV + hv]);
    }
  }
#pragma unroll
  for (int i = 0; i < kJ; ++i) {
    const int j = j0 + i * kRows;
    if (j < cnt) {
      const int t = a + j;
      const float g = neg_a * softplus_f(av[i] + dtb);
      const int64_t wr = w0 + (t - s0);
      p.wg[wr * kHV + hv] = g;
      p.wa[wr * kHV + hv] = expf(g);
      p.wb[wr * kHV + hv] = sigmoid_f(bv[i]);
      if (FI && hv == 0) p.fm.omap[t - p.row0] = static_cast<int32_t>(wr);
    }
  }
  if (tile == 0 && tid == 0 && p.n_commit) p.n_commit[slot] = 0;
  if (FI) {

    const int64_t pb = w0 - pad;
    for (int r = tile * kRows + j0; r < pad; r += ntiles * kRows) {
      p.wg[(pb + r) * kHV + hv] = 0.0f;
      p.wa[(pb + r) * kHV + hv] = 1.0f;
      p.wb[(pb + r) * kHV + hv] = 0.0f;
    }
    if (tile == 0) {
      const int ck0 = p.n + fi_ck_off(p, seq, s0);
      if (tid == 0) {
        p.fm.bounds[seq] = static_cast<int32_t>(pb);
        p.fm.bounds[p.n + seq] = static_cast<int32_t>(w0 + (s1 - s0));
        p.fm.sidx[seq] = p.fm.sidx[p.n + seq] = slot;
        p.fm.ck[seq] = ck0;
      }
      if (p.b.ckpt_dst) {
        const int nb = (pos0 + s1 - s0) / kCkptEvery - pos0 / kCkptEvery, src = p.b.ckpt_start[seq];
        for (int k = tid; k < nb; k += kConvThreads) p.fm.ck[ck0 + k] = p.b.ckpt_dst[src + k];
      }
    }
  }
}

__device__ __forceinline__ void fi_meta_rest(const PrefillParams& p) {
  const int tid = threadIdx.x;
  for (int i = tid; i < p.n; i += kConvThreads) {
    const int s0 = p.b.cu_seqlens[i];
    if (p.b.cu_seqlens[i + 1] > s0) continue;
    const int32_t blk = static_cast<int32_t>(fi_block(p, i, s0));
    p.fm.bounds[i] = p.fm.bounds[p.n + i] = blk;
    p.fm.sidx[i] = p.fm.sidx[p.n + i] = p.b.slots[i];
    p.fm.ck[i] = p.n + fi_ck_off(p, i, s0);
  }
  const int64_t lo = p.b.cu_seqlens[0] - p.row0, hi = p.b.cu_seqlens[p.n] - p.row0;
  for (int64_t r = tid; r < lo; r += kConvThreads) p.fm.omap[r] = 0;
  for (int64_t r = hi + tid; r < p.rows; r += kConvThreads) p.fm.omap[r] = 0;
}

template <bool FI, int kConvStages>
__global__ void __launch_bounds__(kConvThreads, kConvMinBlocks)
    prefill_conv_kernel(const PrefillParams p, const int rlog) {
  static_assert(kConvStages >= 6, "conv ring");
  extern __shared__ __align__(16) uint4 ring_raw[];
  uint4(*ring)[kConvThreads] = reinterpret_cast<uint4(*)[kConvThreads]>(ring_raw);
  const int tid = threadIdx.x;
  const int cb = static_cast<int>(blockIdx.y) - 1;
  const int ch = cb * kConvCh + tid * 8;

  float2 w[4][4];
  if (cb >= 0) {
    const __nv_bfloat16* cw = reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(cw + j * kConvDim + ch));
      w[j][0] = unpack_bf2(u.x);
      w[j][1] = unpack_bf2(u.y);
      w[j][2] = unpack_bf2(u.z);
      w[j][3] = unpack_bf2(u.w);
    }
  }
  int tile = 0;
  const int seq = find_unit(
      blockIdx.x, p.n,
      [&](int i) {
        const int len = p.b.cu_seqlens[i + 1] - p.b.cu_seqlens[i];
        return len > 0 ? ((len - 1) >> rlog) + 1 : 0;
      },
      tile);
  if (FI && blockIdx.x == 0 && cb < 0) fi_meta_rest(p);
  if (seq < 0) return;
  const int s0 = p.b.cu_seqlens[seq], s1 = p.b.cu_seqlens[seq + 1];
  const int ntiles = ((s1 - s0 - 1) >> rlog) + 1;
  const int lo = tile << rlog;
  const int a = s0 + lo;
  const int cnt = min(1 << rlog, s1 - a);
  const int slot = p.b.slots[seq];
  const int pos0 = FI || cb >= 0 ? p.b.positions[s0] : 0;
  const int pad = FI ? pos0 % kCkptEvery : 0;
  const int64_t w0 = FI ? fi_block(p, seq, s0) + pad : static_cast<int64_t>(s0) - p.row0;
  if (cb < 0) {
    conv_gates<FI>(p, seq, s0, s1, w0, pad, pos0, a, cnt, tile, ntiles, slot);
    return;
  }
  const bool use_state = pos0 > 0;
  const int64_t ld = p.ld_qkvz;
  const __nv_bfloat16* row_a = p.qkvz + static_cast<int64_t>(a) * ld + ch;
  const __nv_bfloat16* hist =
      static_cast<const __nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride + ch;
  constexpr uint32_t kSlotBytes = kConvThreads * 16;
  const uint32_t sbase = smem_u32(&ring[0][tid]);

  const auto cp_row = [&](int i, int tau, int end) {
    const void* src = row_a;
    uint32_t bytes = 0;
    if (tau >= s0 && tau < end) {
      src = p.qkvz + static_cast<int64_t>(tau) * ld + ch;
      bytes = 16;
    } else if (tau < s0 && tau >= s0 - 3 && use_state) {
      src = hist + (tau - s0 + 3) * kConvDim;
      bytes = 16;
    }
    cp_async16_s(sbase + i * kSlotBytes, src, bytes);
  };

  const int end = a + cnt;
#pragma unroll
  for (int q = 0; q < kConvStages; ++q) {
    if (q < 3)
      cp_row(q, a - 3 + q, end);
    else
      cp_async16_s(sbase + q * kSlotBytes, q - 3 < cnt ? row_a + (q - 3) * ld : row_a, q - 3 < cnt ? 16 : 0);
    if (q < kConvStages - 1) cp_async_commit();
  }

  const int bm = (pos0 + lo + kCkptEvery) / kCkptEvery * kCkptEvery;
  const int ckdst = bm <= pos0 + lo + cnt ? ckpt_dst_of(p.b, seq, bm / kCkptEvery - pos0 / kCkptEvery - 1) : -1;
  if (ckdst >= 0) {
#pragma unroll
    for (int rr = 0; rr < 3; ++rr) cp_row(kConvStages + rr, s0 + (bm - pos0) - 3 + rr, s1);
  }
  if (tile == 0) {
#pragma unroll
    for (int rr = 0; rr < 3; ++rr) cp_row(kConvStages + 3 + rr, s1 - 3 + rr, s1);
  }
  cp_async_commit();

  const bool is_v = cb >= 2 * kHK * kD / kConvCh;
  const bool is_k = !is_v && ch >= kHK * kD;
  __nv_bfloat16* outp;
  int64_t orow;
  if (is_v) {
    outp = p.wv + (ch - 2 * kHK * kD);
    orow = kHV * kD;
  } else {
    outp = (is_k ? p.wk + (ch - kHK * kD) : p.wq + ch);
    orow = kHK * kD;
  }
  if (FI) {

    const int64_t pb = w0 - pad;
    for (int r = tile; r < pad; r += ntiles) *reinterpret_cast<uint4*>(outp + (pb + r) * orow) = make_uint4(0, 0, 0, 0);
    if (!use_state) {
      for (int hv = tile * kConvBlocks + cb; hv < kHV; hv += ntiles * kConvBlocks) {
        uint4* z =
            reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(p.st.ssm) +
                                     static_cast<int64_t>(slot) * p.st.ssm_stride + static_cast<int64_t>(hv) * kD * kD);
        for (int i = tid; i < kD * kD / 8; i += kConvThreads) z[i] = make_uint4(0, 0, 0, 0);
      }
    }
  }

  uint32_t rs = 0;
  const __nv_bfloat16* nxt = row_a + static_cast<int64_t>(kConvStages - 3) * ld;
  int tau_n = a - 3 + kConvStages;
  const auto slot_at = [&](int g) {
    const uint32_t s = rs + g * kSlotBytes;
    return s >= kConvStages * kSlotBytes ? s - kConvStages * kSlotBytes : s;
  };
  const auto read3 = [&](uint4(&u)[3]) {
    cp_async_wait<kConvStages - 3>();
#pragma unroll
    for (int g = 0; g < 3; ++g)
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(u[g].x), "=r"(u[g].y), "=r"(u[g].z), "=r"(u[g].w)
                   : "r"(sbase + slot_at(g))
                   : "memory");
  };
  const auto refill3 = [&]() {
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      cp_async16_s(sbase + slot_at(g), tau_n < end ? nxt : row_a, tau_n < end ? 16 : 0);
      cp_async_commit();
      nxt += ld;
      ++tau_n;
    }
    rs = slot_at(3);
  };
  const auto unpack4 = [](float2(&x)[4], const uint4& u) {
    x[0] = unpack_bf2(u.x);
    x[1] = unpack_bf2(u.y);
    x[2] = unpack_bf2(u.z);
    x[3] = unpack_bf2(u.w);
  };
  float2 x0[4], x1[4], x2[4];
  {
    uint4 u[3];
    read3(u);
    unpack4(x0, u[0]);
    unpack4(x1, u[1]);
    unpack4(x2, u[2]);
    refill3();
  }
  __nv_bfloat16* op = outp + (w0 + lo) * orow;
  const float qk_scale = is_k ? 1.0f : kQScale;

  const auto conv = [&](float2(&acc)[4], float2(&xa)[4], const float2(&xb)[4], const float2(&xc)[4], const uint4& u) {
    float2 xn[4];
    unpack4(xn, u);
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] = __ffma2_rn(w[0][e], xa[e], make_float2(0.0f, 0.0f));
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] = __ffma2_rn(w[1][e], xb[e], acc[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] = __ffma2_rn(w[2][e], xc[e], acc[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] = __ffma2_rn(w[3][e], xn[e], acc[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) xa[e] = xn[e];
  };

  const auto run = [&](auto v_tag) {
    for (int k = 0; k < cnt; k += 3) {
      uint4 u[3];
      read3(u);
      float2 acc[3][4];
      conv(acc[0], x0, x1, x2, u[0]);
      conv(acc[1], x1, x2, x0, u[1]);
      conv(acc[2], x2, x0, x1, u[2]);
      refill3();
      uint32_t yb[3][4];
#pragma unroll
      for (int g = 0; g < 3; ++g) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 s = silu2(acc[g][e]);
          yb[g][e] = pack_bf2(s.x, s.y);
        }
      }
      uint4 o[3];
      if constexpr (decltype(v_tag)::value) {
#pragma unroll
        for (int g = 0; g < 3; ++g) o[g] = make_uint4(yb[g][0], yb[g][1], yb[g][2], yb[g][3]);
      } else {
        float2 y[3][4];
        float ss[3];
#pragma unroll
        for (int g = 0; g < 3; ++g) {
          ss[g] = 0.0f;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            y[g][e] = unpack_bf2(yb[g][e]);
            ss[g] = fmaf(y[g][e].x, y[g][e].x, ss[g]);
            ss[g] = fmaf(y[g][e].y, y[g][e].y, ss[g]);
          }
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
          for (int g = 0; g < 3; ++g) ss[g] += __shfl_xor_sync(0xffffffffu, ss[g], off);
        }
#pragma unroll
        for (int g = 0; g < 3; ++g) {
          const float sc = rsqrtf(ss[g] + kEps) * qk_scale;
          uint32_t ob[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 m = __fmul2_rn(y[g][e], make_float2(sc, sc));
            ob[e] = pack_bf2(m.x, m.y);
          }
          o[g] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
        }
      }
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        if (k + g < cnt) *reinterpret_cast<uint4*>(op) = o[g];
        op += orow;
      }
    }
  };
  if (is_v)
    run(std::true_type{});
  else
    run(std::false_type{});

  cp_async_wait<0>();
  if (ckdst >= 0) {
#pragma unroll
    for (int rr = 0; rr < 3; ++rr)
      *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(p.ck.conv) +
                                static_cast<int64_t>(ckdst) * p.ck.conv_stride + rr * kConvDim + ch) =
          ring[kConvStages + rr][tid];
  }
  if (tile == 0) {

#pragma unroll
    for (int rr = 0; rr < 3; ++rr)
      *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride +
                                rr * kConvDim + ch) = ring[kConvStages + 3 + rr][tid];
  }
}

struct PrepSmem {
  __nv_bfloat16 k[kC * kLdT];
  __nv_bfloat16 q[kC * kLdT];
  float a[2][kC * kLdA];
  __nv_bfloat16 t[2][kC * kLdC];
  __nv_bfloat16 an[2][kC * kLdC];
  __nv_bfloat16 y[2][16 * kLdC];
  float gc[2][kC];
  float beta[2][kC];
  float g[2][kC];
};

[[maybe_unused]]
__global__ void __launch_bounds__(128) chunk_prep_kernel(const PrefillParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  PrepSmem& sm = *reinterpret_cast<PrepSmem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kh = blockIdx.y;
  const int cs = blockIdx.x;
  int c = 0;
  const int seq = find_unit(cs, p.n, [&](int i) { return seq_win(p, i); }, c);
  if (seq < 0) return;
  int s0, len, pos0;
  seq_win(p, seq, &s0, &len, &pos0);
  const int a0 = (pos0 / kC + c) * kC;
  const int lo = max(pos0 - a0, 0), hi = min(pos0 + len - a0, kC);
  const int lb = a0 - pos0;

#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int idx = tid + 128 * m, row = idx >> 4, ck = idx & 15;
    const bool ok = row >= lo && row < hi;
    const int64_t wr = ok ? wrow(p, s0, lb + row) : 0;
    cp_async16(&sm.q[row * kLdT + ck * 8], p.wq + wr * (kHK * kD) + kh * kD + ck * 8, ok);
    cp_async16(&sm.k[row * kLdT + ck * 8], p.wk + wr * (kHK * kD) + kh * kD + ck * 8, ok);
  }
  {
    const int h = tid >> 6, r = tid & 63, hv = 2 * kh + h;
    const bool ok = r >= lo && r < hi;
    const int64_t wr = ok ? wrow(p, s0, lb + r) : 0;
    sm.g[h][r] = ok ? p.wg[wr * kHV + hv] : 0.0f;
    sm.beta[h][r] = ok ? p.wb[wr * kHV + hv] : 0.0f;
  }
  __syncthreads();
  if (warp < 2) {
    const int h = warp;
    const float g0 = sm.g[h][2 * lane], g1 = sm.g[h][2 * lane + 1];
    float s = g0 + g1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    const float ex = s - (g0 + g1);
    sm.gc[h][2 * lane] = ex + g0;
    sm.gc[h][2 * lane + 1] = ex + g0 + g1;
  }
  cp_async_wait_all();
  __syncthreads();

  {
    float kk[8][4], qk[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) kk[i][e] = qk[i][e] = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) {
      uint32_t ak[4], aq[4];
      const int ar = 16 * warp + (lane & 15), ac = kt * 16 + (lane >> 4) * 8;
      ldsm_x4(ak, &sm.k[ar * kLdT + ac]);
      ldsm_x4(aq, &sm.q[ar * kLdT + ac]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bk[4];
        ldsm_x4(bk, &sm.k[(np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLdT + kt * 16 + ((lane >> 3) & 1) * 8]);
        mma16816(kk[2 * np], ak, bk[0], bk[1]);
        mma16816(kk[2 * np + 1], ak, bk[2], bk[3]);
        mma16816(qk[2 * np], aq, bk[0], bk[1]);
        mma16816(qk[2 * np + 1], aq, bk[2], bk[3]);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      __nv_bfloat16* gq = p.cA + (static_cast<int64_t>(cs) * kHV + 2 * kh + h) * kC * kC;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int i = 16 * warp + (lane >> 2) + 8 * hf;
          const int j = nt * 8 + (lane & 3) * 2;
          const float gi = sm.gc[h][i], bi = sm.beta[h][i];
          float av[2], qv[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float dec = j + e <= i ? expf(gi - sm.gc[h][j + e]) : 0.0f;
            av[e] = j + e < i ? bi * kk[nt][2 * hf + e] * dec : 0.0f;
            qv[e] = qk[nt][2 * hf + e] * dec;
          }
          *reinterpret_cast<float2*>(&sm.a[h][i * kLdA + j]) = make_float2(av[0], av[1]);
          *reinterpret_cast<uint32_t*>(gq + i * kC + j) = pack_bf2(qv[0], qv[1]);
        }
      }
    }
  }
  __syncthreads();

  {
    const int h = tid >> 6, blk = (tid >> 4) & 3, cc = tid & 15;
    const float* ab = &sm.a[h][(16 * blk) * kLdA + 16 * blk];
    float x[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float s = 0.0f;
#pragma unroll
      for (int jj = 0; jj < i; ++jj) s = fmaf(ab[i * kLdA + jj], x[jj], s);
      x[i] = i == cc ? 1.0f : -s;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) sm.t[h][(16 * blk + i) * kLdC + 16 * blk + cc] = __float2bfloat16(x[i]);
    for (int idx = tid & 63; idx < 6 * 256; idx += 64) {
      const int b = idx >> 8, e = idx & 255;
      const int I = b < 1 ? 1 : (b < 3 ? 2 : 3);
      const int J = b - (I * (I - 1)) / 2;
      const int r = 16 * I + (e >> 4), col = 16 * J + (e & 15);
      sm.an[h][r * kLdC + col] = __float2bfloat16(-sm.a[h][r * kLdA + col]);
    }
  }
  __syncthreads();

  if (warp < 2) {
    const int h = warp;
    const int brow = ((lane >> 3) & 1) * 8 + (lane & 7), bcol = (lane >> 4) * 8;
#pragma unroll
    for (int I = 1; I < 4; ++I) {
      float y[6][4];
#pragma unroll
      for (int i = 0; i < 6; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) y[i][e] = 0.0f;
#pragma unroll
      for (int K = 0; K < I; ++K) {
        uint32_t a[4];
        ldsm_x4(a, &sm.an[h][(16 * I + (lane & 15)) * kLdC + 16 * K + (lane >> 4) * 8]);
#pragma unroll
        for (int J = 0; J <= K; ++J) {
          uint32_t bb[4];
          ldsm_x4_t(bb, &sm.t[h][(16 * K + brow) * kLdC + 16 * J + bcol]);
          mma16816(y[2 * J], a, bb[0], bb[1]);
          mma16816(y[2 * J + 1], a, bb[2], bb[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2 * I; ++nt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
          *reinterpret_cast<uint32_t*>(&sm.y[h][((lane >> 2) + 8 * hf) * kLdC + nt * 8 + (lane & 3) * 2]) =
              pack_bf2(y[nt][2 * hf], y[nt][2 * hf + 1]);
      __syncwarp();
      float z[6][4];
#pragma unroll
      for (int i = 0; i < 6; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) z[i][e] = 0.0f;
      uint32_t a[4];
      ldsm_x4(a, &sm.t[h][(16 * I + (lane & 15)) * kLdC + 16 * I + (lane >> 4) * 8]);
#pragma unroll
      for (int J = 0; J < I; ++J) {
        uint32_t bb[4];
        ldsm_x4_t(bb, &sm.y[h][brow * kLdC + 16 * J + bcol]);
        mma16816(z[2 * J], a, bb[0], bb[1]);
        mma16816(z[2 * J + 1], a, bb[2], bb[3]);
      }
#pragma unroll
      for (int nt = 0; nt < 2 * I; ++nt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
          *reinterpret_cast<uint32_t*>(&sm.t[h][(16 * I + (lane >> 2) + 8 * hf) * kLdC + nt * 8 + (lane & 3) * 2]) =
              pack_bf2(z[nt][2 * hf], z[nt][2 * hf + 1]);
      __syncwarp();
    }
  }
  __syncthreads();

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int64_t cb = static_cast<int64_t>(cs) * kHV + 2 * kh + h;
    __nv_bfloat16* ct = p.cT + cb * kC * kC;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int idx = tid + 128 * m, row = idx >> 3, ck = idx & 7;
      uint4 v = make_uint4(0, 0, 0, 0);
      if ((ck >> 1) <= (row >> 4)) v = *reinterpret_cast<const uint4*>(&sm.t[h][row * kLdC + ck * 8]);
      *reinterpret_cast<uint4*>(ct + row * kC + ck * 8) = v;
    }
  }
  {
    const int h = tid >> 6, r = tid & 63;
    const int64_t cb = static_cast<int64_t>(cs) * kHV + 2 * kh + h;
    p.cgc[cb * kC + r] = sm.gc[h][r];
    p.cbeta[cb * kC + r] = sm.beta[h][r];
  }
}

template <int BV, int NA>
struct StateSmem {
  __nv_bfloat16 t[NA][kC * kLdC];
  __nv_bfloat16 q[NA][kC * kLdT];
  __nv_bfloat16 k[2][kC * kLdT];
  __nv_bfloat16 aq[2][kC * kLdC];
  __nv_bfloat16 v[NA][kC * (BV + 8)];
  __nv_bfloat16 y[kC * (BV + 8)];
  __nv_bfloat16 vn[kC * (BV + 8)];
  __nv_bfloat16 vd[kC * (BV + 8)];
  __nv_bfloat16 s[BV * kLdT];
  float gc[NA][kC];
  float beta[NA][kC];
  int base;
};

template <int BV, int NA>
__global__ void __launch_bounds__(128) chunk_state_kernel(const PrefillParams p) {
  constexpr int kLdV = BV + 8;
  constexpr int kMt = BV / 16;
  constexpr int kNp = BV / 16;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  StateSmem<BV, NA>& sm = *reinterpret_cast<StateSmem<BV, NA>*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int seq = blockIdx.x, hv = blockIdx.y, vb = blockIdx.z;
  const int kh = hv / (kHV / kHK);
  int s0, len, pos0;
  const int nc = seq_win(p, seq, &s0, &len, &pos0);
  if (nc == 0) return;
  if (warp == 0) {
    int acc = 0;
    for (int i = lane; i < seq; i += 32) acc += seq_win(p, i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) sm.base = acc;
  }
  const int slot = p.b.slots[seq];
  const int64_t head = static_cast<int64_t>(hv) * kD * kD + static_cast<int64_t>(vb) * BV * kD;
  __nv_bfloat16* const sp = static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride + head;
  const int brow = ((lane >> 3) & 1) * 8 + (lane & 7), bcol = (lane >> 4) * 8;

  float S[kMt][4][4];
  const bool init = pos0 > 0;
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int v = mt * 16 + (lane >> 2) + 8 * hf, d = 32 * warp + nt * 8 + (lane & 3) * 2;
        uint32_t u = 0;
        if (init) u = *reinterpret_cast<const uint32_t*>(sp + v * kD + d);
        S[mt][nt][2 * hf] = bf_lo(u);
        S[mt][nt][2 * hf + 1] = bf_hi(u);
        *reinterpret_cast<uint32_t*>(&sm.s[v * kLdT + d]) = u;
      }
  __syncthreads();
  const int base = sm.base;
  const auto store_state = [&](__nv_bfloat16* dp) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int v = mt * 16 + (lane >> 2) + 8 * hf, d = 32 * warp + nt * 8 + (lane & 3) * 2;
          *reinterpret_cast<uint32_t*>(dp + v * kD + d) = pack_bf2(S[mt][nt][2 * hf], S[mt][nt][2 * hf + 1]);
        }
  };

  const auto issue = [&](int c, bool part_a) {
    const int a0 = (pos0 / kC + c) * kC;
    const int lo = max(pos0 - a0, 0), hi = min(pos0 + len - a0, kC);
    const int lb = a0 - pos0;
    const int64_t cb = static_cast<int64_t>(base + c) * kHV + hv;
    const int ia = NA == 2 ? (c & 1) : 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int idx = tid + 128 * m, row = idx >> 4, ck = idx & 15;
      const bool ok = row >= lo && row < hi;
      const int64_t wr = ok ? wrow(p, s0, lb + row) : 0;
      if (part_a)
        cp_async16(&sm.q[ia][row * kLdT + ck * 8], p.wq + wr * (kHK * kD) + kh * kD + ck * 8, ok);
      else
        cp_async16(&sm.k[c & 1][row * kLdT + ck * 8], p.wk + wr * (kHK * kD) + kh * kD + ck * 8, ok);
    }
    if (part_a) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int idx = tid + 128 * m, row = idx >> 3, ck = idx & 7;
        cp_async16(&sm.t[ia][row * kLdC + ck * 8], p.cT + (cb * kC + row) * kC + ck * 8, true);
      }
      for (int idx = tid; idx < kC * BV / 8; idx += 128) {
        const int row = idx / (BV / 8), ck = idx % (BV / 8);
        const bool ok = row >= lo && row < hi;
        const int64_t wr = ok ? wrow(p, s0, lb + row) : 0;
        cp_async16(&sm.v[ia][row * kLdV + ck * 8], p.wv + wr * (kHV * kD) + hv * kD + vb * BV + ck * 8, ok);
      }
      if (tid < kC / 4)
        cp_async16(&sm.gc[ia][tid * 4], p.cgc + cb * kC + tid * 4, true);
      else if (tid < kC / 2) {
        cp_async16(&sm.beta[ia][(tid - kC / 4) * 4], p.cbeta + cb * kC + (tid - kC / 4) * 4, true);
      }
    } else {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int idx = tid + 128 * m, row = idx >> 3, ck = idx & 7;
        cp_async16(&sm.aq[c & 1][row * kLdC + ck * 8], p.cA + (cb * kC + row) * kC + ck * 8, true);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  issue(0, true);
  issue(0, false);

  for (int c = 0; c < nc; ++c) {
    const int a0 = (pos0 / kC + c) * kC;
    const int lo = max(pos0 - a0, 0), hi = min(pos0 + len - a0, kC);
    const int64_t r0 = static_cast<int64_t>(s0) + a0 - pos0;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (c + 1 < nc) {
      if (NA == 2) issue(c + 1, true);
      issue(c + 1, false);
    }
    const int ia = NA == 2 ? (c & 1) : 0;
    const __nv_bfloat16* const kb = sm.k[c & 1];
    const __nv_bfloat16* const ab = sm.aq[c & 1];
    const __nv_bfloat16* const tb = sm.t[ia];
    const __nv_bfloat16* const qb = sm.q[ia];
    const __nv_bfloat16* const vbuf = sm.v[ia];
    const float* const gcb = sm.gc[ia];
    const float* const btb = sm.beta[ia];
    const float gl = gcb[kC - 1];

    float x[2 * kNp][4], o[2 * kNp][4];
#pragma unroll
    for (int i = 0; i < 2 * kNp; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) x[i][e] = o[i][e] = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) {
      uint32_t ak[4], aqf[4];
      const int ar = 16 * warp + (lane & 15), ac = kt * 16 + (lane >> 4) * 8;
      ldsm_x4(ak, &kb[ar * kLdT + ac]);
      ldsm_x4(aqf, &qb[ar * kLdT + ac]);
#pragma unroll
      for (int np = 0; np < kNp; ++np) {
        uint32_t bs[4];
        ldsm_x4(bs, &sm.s[(np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLdT + kt * 16 + ((lane >> 3) & 1) * 8]);
        mma16816(x[2 * np], ak, bs[0], bs[1]);
        mma16816(x[2 * np + 1], ak, bs[2], bs[3]);
        mma16816(o[2 * np], aqf, bs[0], bs[1]);
        mma16816(o[2 * np + 1], aqf, bs[2], bs[3]);
      }
    }

    float di[2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int i = 16 * warp + (lane >> 2) + 8 * hf;
      const float ei = expf(gcb[i]), bi = btb[i];
      di[hf] = expf(gl - gcb[i]);
#pragma unroll
      for (int nt = 0; nt < 2 * kNp; ++nt) {
        const int v = nt * 8 + (lane & 3) * 2;
        const uint32_t vv = *reinterpret_cast<const uint32_t*>(&vbuf[i * kLdV + v]);
        *reinterpret_cast<uint32_t*>(&sm.y[i * kLdV + v]) =
            pack_bf2(bi * (bf_lo(vv) - ei * x[nt][2 * hf]), bi * (bf_hi(vv) - ei * x[nt][2 * hf + 1]));
        o[nt][2 * hf] *= ei;
        o[nt][2 * hf + 1] *= ei;
      }
    }
    __syncthreads();

    float vn[2 * kNp][4];
#pragma unroll
    for (int i = 0; i < 2 * kNp; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) vn[i][e] = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kC / 16; ++kt) {
      uint32_t a[4];
      ldsm_x4(a, &tb[(16 * warp + (lane & 15)) * kLdC + kt * 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int np = 0; np < kNp; ++np) {
        uint32_t bb[4];
        ldsm_x4_t(bb, &sm.y[(kt * 16 + brow) * kLdV + np * 16 + bcol]);
        mma16816(vn[2 * np], a, bb[0], bb[1]);
        mma16816(vn[2 * np + 1], a, bb[2], bb[3]);
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int i = 16 * warp + (lane >> 2) + 8 * hf;
#pragma unroll
      for (int nt = 0; nt < 2 * kNp; ++nt) {
        const int v = nt * 8 + (lane & 3) * 2;
        const float x0 = vn[nt][2 * hf], x1 = vn[nt][2 * hf + 1];
        *reinterpret_cast<uint32_t*>(&sm.vn[i * kLdV + v]) = pack_bf2(x0, x1);
        *reinterpret_cast<uint32_t*>(&sm.vd[i * kLdV + v]) = pack_bf2(x0 * di[hf], x1 * di[hf]);
      }
    }
    __syncthreads();
    if (NA == 1 && c + 1 < nc) issue(c + 1, true);

#pragma unroll
    for (int kt = 0; kt < kC / 16; ++kt) {
      uint32_t a[4];
      ldsm_x4(a, &ab[(16 * warp + (lane & 15)) * kLdC + kt * 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int np = 0; np < kNp; ++np) {
        uint32_t bb[4];
        ldsm_x4_t(bb, &sm.vn[(kt * 16 + brow) * kLdV + np * 16 + bcol]);
        mma16816(o[2 * np], a, bb[0], bb[1]);
        mma16816(o[2 * np + 1], a, bb[2], bb[3]);
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int i = 16 * warp + (lane >> 2) + 8 * hf;
      if (i >= lo && i < hi) {
        const int64_t orow_i = r0 + i;
        __nv_bfloat16* orow = p.out + orow_i * p.ld_out + hv * kD + vb * BV;
#pragma unroll
        for (int nt = 0; nt < 2 * kNp; ++nt)
          *reinterpret_cast<uint32_t*>(orow + nt * 8 + (lane & 3) * 2) = pack_bf2(o[nt][2 * hf], o[nt][2 * hf + 1]);
      }
    }

    const float eg = expf(gl);
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) S[mt][nt][e] *= eg;
#pragma unroll
    for (int kt = 0; kt < kC / 16; ++kt) {
      uint32_t a[kMt][4];
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt)
        ldsm_x4_t(a[mt], &sm.vd[(kt * 16 + (lane >> 4) * 8 + (lane & 7)) * kLdV + mt * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bb[4];
        ldsm_x4_t(bb, &kb[(kt * 16 + brow) * kLdT + 32 * warp + np * 16 + bcol]);
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          mma16816(S[mt][2 * np], a[mt], bb[0], bb[1]);
          mma16816(S[mt][2 * np + 1], a[mt], bb[2], bb[3]);
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int v = mt * 16 + (lane >> 2) + 8 * hf, d = 32 * warp + nt * 8 + (lane & 3) * 2;
          *reinterpret_cast<uint32_t*>(&sm.s[v * kLdT + d]) = pack_bf2(S[mt][nt][2 * hf], S[mt][nt][2 * hf + 1]);
        }

    const int e = min(a0 + kC, pos0 + len);
    if (e % kCkptEvery == 0 && e > pos0) {
      const int dst = ckpt_dst_of(p.b, seq, e / kCkptEvery - pos0 / kCkptEvery - 1);
      if (dst >= 0) {
        store_state(static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(dst) * p.ck.ssm_stride + head);
      }
    }
    __syncthreads();
  }
  store_state(sp);
}

constexpr int kCpPrepThreads = 256;
constexpr int kCpPrepParts = kD * kD / 8 / kCpPrepThreads;
[[maybe_unused]]
__global__ void __launch_bounds__(kCpPrepThreads) cp_prep_kernel(const PrefillParams p) {
  const int tid = threadIdx.x;
  if (blockIdx.x < 3 * kHV * kCpPrepParts) {
    const int kind = blockIdx.x / (kHV * kCpPrepParts), h = blockIdx.x / kCpPrepParts % kHV;
    const int i = (blockIdx.x % kCpPrepParts) * kCpPrepThreads + tid;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (kind == 2) {
      v = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(p.st.ssm) +
                                         static_cast<int64_t>(p.b.slots[0]) * p.st.ssm_stride +
                                         static_cast<int64_t>(h) * kD * kD)[i];
    } else if (kind == 1) {
      const int row = i / (kD / 8), col = (i % (kD / 8)) * 8;
      if (row >= col && row < col + 8) {
        const int e = row - col;
        const uint32_t w = e & 1 ? pack_bf2(0.0f, kCpIdScale) : pack_bf2(kCpIdScale, 0.0f);
        if (e < 2)
          v.x = w;
        else if (e < 4)
          v.y = w;
        else if (e < 6)
          v.z = w;
        else
          v.w = w;
      }
    }
    reinterpret_cast<uint4*>(p.cp.pool + kind * kCpSlot + static_cast<int64_t>(h) * kD * kD)[i] = v;
    return;
  }
  const int m = p.cp.m, nA = 1 + 2 * (m - 2), nC = m - 1;
  const int s0 = p.b.cu_seqlens[0], len = p.b.cu_seqlens[1] - s0;
  const int pos0 = p.b.positions[s0];
  const int P = pos0 % kCkptEvery + len;
  const int nblk = (P + kCkptEvery - 1) / kCkptEvery;
  const int nb = (pos0 + len) / kCkptEvery - pos0 / kCkptEvery;
  const auto r = [&](int s) { return s >= m ? P : kCkptEvery * (s * nblk / m); };
  const auto orig = [&](int j) { return p.b.ckpt_dst ? p.b.ckpt_dst[p.b.ckpt_start[0] + j] : -1; };
  if (tid == 0) {
    p.cp.bA[0] = 0;
    p.cp.bA[nA] = r(1);
    p.cp.sA[0] = 2;
    p.cp.sA[nA] = cp_slot_s(1, m);
    p.cp.ckA[0] = nA;
    for (int s = 1; s <= m - 2; ++s) {
      const int i = 1 + 2 * (s - 1);
      p.cp.bA[i] = p.cp.bA[i + 1] = r(s);
      p.cp.bA[nA + i] = p.cp.bA[nA + i + 1] = r(s + 1);
      p.cp.sA[i] = 0;
      p.cp.sA[i + 1] = 1;
      p.cp.sA[nA + i] = cp_slot_z(s);
      p.cp.sA[nA + i + 1] = cp_slot_p(s);
      p.cp.ckA[i] = p.cp.ckA[i + 1] = nA + nb;
    }
    for (int s = 1; s < m; ++s) {
      p.cp.bC[s - 1] = r(s);
      p.cp.bC[nC + s - 1] = r(s + 1);
      p.cp.sC[s - 1] = cp_slot_s(s, m);
      p.cp.sC[nC + s - 1] = s == m - 1 ? p.b.slots[0] : -1;
      p.cp.ckC[s - 1] = nC + r(s) / kCkptEvery;
    }
  }
  for (int j = tid; j < nb; j += kCpPrepThreads) p.cp.ckA[nA + j] = p.cp.ckC[nC + j] = orig(j);
  for (int j = tid; j < nblk; j += kCpPrepThreads) p.cp.ckA[nA + nb + j] = -1;
}

constexpr int kCpRows = 16;
[[maybe_unused]] constexpr size_t kCpCombineSmem = (static_cast<size_t>(kD) * kD + kCpRows * kD) * sizeof(float);
[[maybe_unused]]
__global__ void __launch_bounds__(256) cp_combine_kernel(const PrefillParams p) {
  extern __shared__ float4 cps4[];
  float* P = reinterpret_cast<float*>(cps4);
  float* S = P + kD * kD;
  const int tid = threadIdx.x, j = tid & (kD - 1), rh = tid >> 7;
  const int h = blockIdx.y, v0 = blockIdx.x * kCpRows, m = p.cp.m;
  const int64_t ho = static_cast<int64_t>(h) * kD * kD;
  {
    const uint4 u = reinterpret_cast<const uint4*>(p.cp.pool + cp_slot_s(1, m) * kCpSlot + ho +
                                                   static_cast<int64_t>(v0) * kD)[tid];
    float f[8];
    ld8(f, u);
    reinterpret_cast<float4*>(S)[2 * tid] = make_float4(f[0], f[1], f[2], f[3]);
    reinterpret_cast<float4*>(S)[2 * tid + 1] = make_float4(f[4], f[5], f[6], f[7]);
  }
  const float inv_c = 1.0f / kCpIdScale;
  for (int s = 1; s <= m - 2; ++s) {
    const uint4* pz = reinterpret_cast<const uint4*>(p.cp.pool + cp_slot_z(s) * kCpSlot + ho);
    const uint4* pp = reinterpret_cast<const uint4*>(p.cp.pool + cp_slot_p(s) * kCpSlot + ho);
    const __nv_bfloat16* zr = p.cp.pool + cp_slot_z(s) * kCpSlot + ho + static_cast<int64_t>(v0 + 8 * rh) * kD + j;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = bf2f(zr[r * kD]);
    __syncthreads();
#pragma unroll 4
    for (int i = tid; i < kD * kD / 8; i += 256) {
      float z[8], q[8];
      ld8(z, pz[i]);
      ld8(q, pp[i]);
      reinterpret_cast<float4*>(P)[2 * i] =
          make_float4((q[0] - z[0]) * inv_c, (q[1] - z[1]) * inv_c, (q[2] - z[2]) * inv_c, (q[3] - z[3]) * inv_c);
      reinterpret_cast<float4*>(P)[2 * i + 1] =
          make_float4((q[4] - z[4]) * inv_c, (q[5] - z[5]) * inv_c, (q[6] - z[6]) * inv_c, (q[7] - z[7]) * inv_c);
    }
    __syncthreads();
    const float* sr = S + 8 * rh * kD;
#pragma unroll 2
    for (int a = 0; a < kD; a += 4) {
      const float p0 = P[a * kD + j], p1 = P[(a + 1) * kD + j], p2 = P[(a + 2) * kD + j], p3 = P[(a + 3) * kD + j];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float4 sv = *reinterpret_cast<const float4*>(sr + r * kD + a);
        acc[r] = fmaf(sv.x, p0, fmaf(sv.y, p1, fmaf(sv.z, p2, fmaf(sv.w, p3, acc[r]))));
      }
    }
    __syncthreads();
    __nv_bfloat16* out = p.cp.pool + cp_slot_s(s + 1, m) * kCpSlot + ho + static_cast<int64_t>(v0 + 8 * rh) * kD + j;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      S[(8 * rh + r) * kD + j] = acc[r];
      out[r * kD] = __float2bfloat16(acc[r]);
    }
  }
}

template __global__ void prefill_conv_kernel<false, 6>(const PrefillParams, const int);
template __global__ void prefill_conv_kernel<false, 12>(const PrefillParams, const int);
template __global__ void prefill_conv_kernel<true, 6>(const PrefillParams, const int);
template __global__ void prefill_conv_kernel<true, 12>(const PrefillParams, const int);
template __global__ void chunk_state_kernel<32, 1>(const PrefillParams);
template __global__ void chunk_state_kernel<32, 2>(const PrefillParams);

}
}
