// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace q36k::gdn {
namespace {

struct CommitEntry {
  int32_t rslot;
  int32_t n;
  int32_t h_base;
  int32_t pos;
  int32_t run_col;
  int32_t ck_col;
  int32_t pad0, pad1;
};
static_assert(sizeof(CommitEntry) == 32, "CommitEntry");

struct LayerDesc {
  int64_t ssm, ssm_stride, conv, conv_stride, pend, pend_stride, group, unused;
};

struct GroupDesc {
  int64_t bt, bt_stride;
};

__device__ __forceinline__ int crossed_block(int p, int n, int block) {
  if (n <= 0 || block <= 0) return 0;
  const int b = p - (p % block);
  return b > p - n ? b - (p - n) : 0;
}

__global__ void __launch_bounds__(256) step_advance_kernel(const int32_t* __restrict__ cu, const int32_t* rslots,
                                                           const int32_t* __restrict__ n_commit,
                                                           int32_t* __restrict__ ring_len, int32_t* decoded, int nseq,
                                                           int max_q, int flush_all,
                                                           const int32_t* nseq_dev  ) {
  const int seq = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (seq >= nseq) return;
  if (nseq_dev != nullptr && seq >= *nseq_dev) return;
  const int T = cu[seq + 1] - cu[seq];
  if (T < 1 || T > max_q) return;
  const int sl = rslots[seq];
  const int h_base = clamp_n<kReplayCap>(ring_len[sl]);
  const int n = clamp_n<kMaxQ>(n_commit[sl]);
  const int h = min(h_base + n, kReplayCap);
  ring_len[sl] = (flush_all || (h + T > kReplayCap)) ? 0 : h;
  decoded[sl] = 1;
}

__global__ void __launch_bounds__(256) publish_kernel(int32_t* __restrict__ n_commit, int32_t* __restrict__ ring_len,
                                                      int32_t* __restrict__ decoded,
                                                      const int32_t* __restrict__ idx_mapping,
                                                      const int32_t* __restrict__ num_sampled, int num_sampled_scalar,
                                                      const int32_t* __restrict__ num_computed,
                                                      const int32_t* __restrict__ state_col, CommitEntry* table,
                                                      int32_t* count, int num_rows, int block) {
  const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (b >= num_rows) return;
  const int r = idx_mapping[b];
  if (r < 0 || decoded[r] == 0) return;
  decoded[r] = 0;

  const int n = max(clamp_n<kMaxQ>(num_sampled != nullptr ? num_sampled[b] : num_sampled_scalar), 1);
  if (block > 0) {
    const int pos = num_computed[r];
    if (crossed_block(pos, n, block) > 0) {
      const int i = atomicAdd(count, 1);
      CommitEntry e{};
      e.rslot = r;
      e.n = n;
      e.h_base = clamp_n<kReplayCap>(ring_len[r]);
      e.pos = pos;
      e.run_col = state_col[r];
      e.ck_col = pos / block - 1;
      table[i] = e;
      n_commit[r] = 0;
      ring_len[r] = 0;
      return;
    }
  }
  n_commit[r] = n;
}

constexpr int kCaThreads = 256;
struct CommitAllSm {
  alignas(1024) unsigned char st[kStageBytes];
  alignas(128) unsigned char krec[kReplayCap * kD * 2];
  alignas(128) unsigned char urec[kReplayCap * kD * 2];
  alignas(16) unsigned char zero[256];
  float d[kReplayCap];
  float gam[kReplayCap];
  float gck[kReplayCap];
  float dh[2];
};

__global__ void __launch_bounds__(kCaThreads) commit_all_kernel(const LayerDesc* __restrict__ layers,
                                                                const GroupDesc* __restrict__ groups,
                                                                const CommitEntry* __restrict__ table,
                                                                int32_t* count, int32_t* done, int num_layers,
                                                                int block) {
  extern __shared__ unsigned char ca_raw[];
  CommitAllSm& sm = *reinterpret_cast<CommitAllSm*>(
      reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(ca_raw) + 1023) & ~uintptr_t{1023}));
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wg = tid >> 5;
  const int ne = *reinterpret_cast<volatile int32_t*>(count);
  if (tid < 16) reinterpret_cast<uint4*>(sm.zero)[tid] = make_uint4(0, 0, 0, 0);
  const int64_t ssm_units = static_cast<int64_t>(ne) * num_layers * kHV;
  const int64_t conv_units = static_cast<int64_t>(ne) * num_layers * (kConvDim / (kCaThreads * 8));
  const uint32_t st0 = smem_u32(sm.st), krec_s = smem_u32(sm.krec), urec_s = smem_u32(sm.urec);
  const uint32_t zero = smem_u32(sm.zero);
  for (int64_t u = blockIdx.x; u < ssm_units + conv_units; u += gridDim.x) {
    if (u >= ssm_units) {
      const int64_t cu_ = u - ssm_units;
      const int chunks = kConvDim / (kCaThreads * 8);
      const int ch = static_cast<int>(cu_ % chunks) * kCaThreads * 8 + tid * 8;
      const int64_t le = cu_ / chunks;
      const int l = static_cast<int>(le % num_layers);
      const CommitEntry e = table[le / num_layers];
      const LayerDesc L = layers[l];
      const GroupDesc g = groups[L.group];
      const int32_t* bt = reinterpret_cast<const int32_t*>(g.bt) + static_cast<int64_t>(e.rslot) * g.bt_stride;
      const int n = clamp_n<kMaxQ>(e.n);
      if (n == 0) continue;
      __nv_bfloat16* win = reinterpret_cast<__nv_bfloat16*>(L.conv) + static_cast<int64_t>(bt[e.run_col]) *
                                                                           L.conv_stride + ch;
      const int jb = crossed_block(e.pos, n, block);

      if (jb > 0 && e.ck_col >= 0 && bt[e.ck_col] != bt[e.run_col]) {
        __nv_bfloat16* cp =
            reinterpret_cast<__nv_bfloat16*>(L.conv) + static_cast<int64_t>(bt[e.ck_col]) * L.conv_stride + ch;
#pragma unroll
        for (int k = 0; k < 3; ++k)
          *reinterpret_cast<uint4*>(cp + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (jb - 1 + k) * kConvDim);
      }
#pragma unroll
      for (int k = 0; k < 3; ++k)
        *reinterpret_cast<uint4*>(win + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (n - 1 + k) * kConvDim);
      continue;
    }
    const int hv = static_cast<int>(u % kHV), kh = hv >> 1;
    const int64_t le = u / kHV;
    const int l = static_cast<int>(le % num_layers);
    const CommitEntry e = table[le / num_layers];
    const int n = clamp_n<kMaxQ>(e.n);
    const int h = min(clamp_n<kReplayCap>(e.h_base) + n, kReplayCap);
    if (h == 0) continue;
    const int jb = crossed_block(e.pos, n, block);
    const LayerDesc L = layers[l];
    const GroupDesc g = groups[L.group];
    const int32_t* bt = reinterpret_cast<const int32_t*>(g.bt) + static_cast<int64_t>(e.rslot) * g.bt_stride;

    const int m_ckpt = (jb > 0 && e.ck_col >= 0 && bt[e.ck_col] != bt[e.run_col])
                           ? min(clamp_n<kReplayCap>(e.h_base) + jb, h)
                           : 0;
    __nv_bfloat16* const S = reinterpret_cast<__nv_bfloat16*>(L.ssm) +
                             static_cast<int64_t>(bt[e.run_col]) * L.ssm_stride + static_cast<int64_t>(hv) * kD * kD;
    const unsigned char* const pend = reinterpret_cast<const unsigned char*>(L.pend) + e.rslot * L.pend_stride;

    for (int q = tid; q < kD * 16; q += kCaThreads) {
      const int r = q >> 4, c = q & 15;
      *reinterpret_cast<uint4*>(sm.st + st_off(r, c)) = *reinterpret_cast<const uint4*>(S + r * kD + c * 8);
    }
    const __nv_bfloat16* const kr = reinterpret_cast<const __nv_bfloat16*>(pend + kRingKOff) +
                                    static_cast<int64_t>(kh) * kReplayCap * kD;
    const __nv_bfloat16* const ur = reinterpret_cast<const __nv_bfloat16*>(pend + kRingUOff) +
                                    static_cast<int64_t>(hv) * kReplayCap * kD;
    for (int q = tid; q < h * 16; q += kCaThreads) {
      const int r = q >> 4, cq = q & 15;
      const int sq = (cq & 8) | ((cq & 7) ^ (r & 7));
      reinterpret_cast<uint4*>(sm.krec)[(r << 4) | sq] = reinterpret_cast<const uint4*>(kr)[q];
      reinterpret_cast<uint4*>(sm.urec)[q] = reinterpret_cast<const uint4*>(ur)[q];
    }
    if (tid < kReplayCap) {
      sm.d[tid] = tid < h ? reinterpret_cast<const float*>(pend + kRingDOff)[hv * kReplayCap + tid] : 0.0f;
    }
    __syncthreads();
    if (tid < 32) {
      const float* dr = sm.d;
      float gv = 1.0f;
      if (lane < h) {
        for (int m = lane + 1; m < h; ++m) gv *= dr[m];
        sm.gam[lane] = gv;
      } else if (lane < kReplayCap) {
        sm.gam[lane] = 0.0f;
      }
      if (lane == 0) sm.dh[0] = gv * dr[0];
      if (m_ckpt > 0) {
        float gc = 1.0f;
        if (lane < m_ckpt) {
          for (int m = lane + 1; m < m_ckpt; ++m) gc *= dr[m];
          sm.gck[lane] = gc;
        } else if (lane < kReplayCap) {
          sm.gck[lane] = 0.0f;
        }
        if (lane == 0) sm.dh[1] = gc * dr[0];
      }
    }
    __syncthreads();
    const int tq = lane & 3;
    const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
    uint32_t uf[4];
    ldsm_x4_t(uf, btok < h ? urec_s + (btok * kD + 16 * wg + bcol) * 2 : zero);
    if (m_ckpt > 0) {
      const float* gck = sm.gck;
      const float gm0 = gck[2 * tq], gm1 = gck[2 * tq + 1], gm2 = gck[8 + 2 * tq], gm3 = gck[8 + 2 * tq + 1];
      const uint32_t ug_ck[4] = {
          pack_bf2(bf_lo(uf[0]) * gm0, bf_hi(uf[0]) * gm1),
          pack_bf2(bf_lo(uf[1]) * gm0, bf_hi(uf[1]) * gm1),
          pack_bf2(bf_lo(uf[2]) * gm2, bf_hi(uf[2]) * gm3),
          pack_bf2(bf_lo(uf[3]) * gm2, bf_hi(uf[3]) * gm3),
      };
      __nv_bfloat16* const dst = reinterpret_cast<__nv_bfloat16*>(L.ssm) +
                                 static_cast<int64_t>(bt[e.ck_col]) * L.ssm_stride +
                                 static_cast<int64_t>(hv) * kD * kD;
      replay_fold_pass<true>(ug_ck, sm.dh[1], krec_s, m_ckpt, st0, zero, wg, lane, dst);
    }
    {
      const float* gam = sm.gam;
      const float gm0 = gam[2 * tq], gm1 = gam[2 * tq + 1], gm2 = gam[8 + 2 * tq], gm3 = gam[8 + 2 * tq + 1];
      const uint32_t ug[4] = {
          pack_bf2(bf_lo(uf[0]) * gm0, bf_hi(uf[0]) * gm1),
          pack_bf2(bf_lo(uf[1]) * gm0, bf_hi(uf[1]) * gm1),
          pack_bf2(bf_lo(uf[2]) * gm2, bf_hi(uf[2]) * gm3),
          pack_bf2(bf_lo(uf[3]) * gm2, bf_hi(uf[3]) * gm3),
      };
      replay_fold_pass<false>(ug, sm.dh[0], krec_s, h, st0, zero, wg, lane, nullptr);
    }
    __syncthreads();
    for (int q = tid; q < kD * 16; q += kCaThreads) {
      const int r = q >> 4, c = q & 15;
      *reinterpret_cast<uint4*>(S + r * kD + c * 8) = *reinterpret_cast<const uint4*>(sm.st + st_off(r, c));
    }
    __syncthreads();
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(done, 1) == static_cast<int>(gridDim.x) - 1) {
      *reinterpret_cast<volatile int32_t*>(count) = 0;
      *reinterpret_cast<volatile int32_t*>(done) = 0;
      __threadfence();
    }
  }
}

__global__ void reset_slots_kernel(int32_t* n_commit, int32_t* ring_len, int32_t* decoded, const int32_t* rslots,
                                   int n) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  const int r = rslots[i];
  if (r < 0) return;
  n_commit[r] = 0;
  ring_len[r] = 0;
  decoded[r] = 0;
}

}
}
