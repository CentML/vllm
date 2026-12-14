// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace q36k::gdn {
namespace {

struct CommitEntry030 {
  int32_t rslot, n, h_base, pos, run_col, ck_col, pad0, pad1;
};
static_assert(sizeof(CommitEntry030) == 32, "CommitEntry");
struct LayerDesc030 {
  int64_t ssm, ssm_stride, conv, conv_stride, pend, pend_stride, group, unused;
};
struct GroupDesc030 {
  int64_t bt, bt_stride;
};

__device__ __forceinline__ int crossed_block030(int p, int n, int block) {
  if (n <= 0 || block <= 0) return 0;
  const int b = p - (p % block);
  return b > p - n ? b - (p - n) : 0;
}

__device__ __forceinline__ void fold_unit030(__nv_bfloat16* ssm, int64_t ssm_stride, const uint8_t* pend, int slot,
                                             int kh, int n, int jb, int ckslot) {
  const int tid = threadIdx.x, gi = tid >> 8, local_tid = tid & 255;
  const int lane = tid & 31, group = local_tid >> 4, sub = lane & 15;
  const int hv = 2 * kh + gi;
  const uint8_t* ph = pend + static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
  const uint8_t* vh = pend + static_cast<int64_t>(hv) * Q36K_GDN_PEND_HEAD_BYTES;
  const int k_start = sub * 8, lane_row = (lane >> 2) & 3;
  __nv_bfloat16* const source = ssm + static_cast<int64_t>(slot) * ssm_stride + hv * kD * kD;
  for (int pass = 0; pass < 2; ++pass) {
    const int row_base = group * 8 + pass * 4;
    float2 h[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const __nv_bfloat16* sp = source + (row_base + r) * kD + k_start;
#pragma unroll
      for (int i = 0; i < 4; ++i) h[r][i] = make_float2(__bfloat162float(sp[i]), __bfloat162float(sp[i + 4]));
    }
    for (int tok = 0; tok < n; ++tok) {
      float part[8];
      const float decay = reinterpret_cast<const float*>(vh + kPendDec)[tok];
      const float beta = reinterpret_cast<const float*>(vh + kPendBeta)[tok];
      const float4 a = *reinterpret_cast<const float4*>(ph + kPendK + (tok * kD + k_start) * 4);
      const float4 b = *reinterpret_cast<const float4*>(ph + kPendK + (tok * kD + k_start + 4) * 4);
      const float keys[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float2 dot = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[r][i].x = __fmul_rn(h[r][i].x, decay);
          h[r][i].y = __fmul_rn(h[r][i].y, decay);
          dot.x = __fmaf_rn(h[r][i].x, keys[i], dot.x);
          dot.y = __fmaf_rn(h[r][i].y, keys[i + 4], dot.y);
        }
        part[2 * r] = dot.x;
        part[2 * r + 1] = dot.y;
      }
      const int lane_value = row_base + lane_row;
      const float value = bf2f(*reinterpret_cast<const __nv_bfloat16*>(vh + kPendV + (tok * kD + lane_value) * 2));
      const float lane_delta = (value - stock_reduce16(part, lane)) * beta;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float delta = __shfl_sync(0xffffffffu, lane_delta, (lane & 16) + r * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[r][i].x = __fmaf_rn(keys[i], delta, h[r][i].x);
          h[r][i].y = __fmaf_rn(keys[i + 4], delta, h[r][i].y);
        }
      }
      if (ckslot >= 0 && tok + 1 == jb) {
        __nv_bfloat16* const ck = ssm + static_cast<int64_t>(ckslot) * ssm_stride + hv * kD * kD;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          __nv_bfloat16* dst = ck + (row_base + r) * kD + k_start;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dst[i] = __float2bfloat16(h[r][i].x);
            dst[i + 4] = __float2bfloat16(h[r][i].y);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      __nv_bfloat16* dst = source + (row_base + r) * kD + k_start;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst[i] = __float2bfloat16(h[r][i].x);
        dst[i + 4] = __float2bfloat16(h[r][i].y);
      }
    }
  }
}

constexpr int kCa030Threads = 512;

__global__ void __launch_bounds__(kCa030Threads) commit_all030_kernel(const LayerDesc030* __restrict__ layers,
                                                                     const GroupDesc030* __restrict__ groups,
                                                                     const CommitEntry030* __restrict__ table,
                                                                     int32_t* count, const int32_t* proto,
                                                                     int num_layers, int block, int reset) {
  const int tid = static_cast<int>(threadIdx.x);
  const int ne = *reinterpret_cast<volatile int32_t*>(count);
  const int64_t units = static_cast<int64_t>(ne) * num_layers * (kHK + 1);
  for (int64_t u = blockIdx.x; u < units; u += gridDim.x) {
    const int part = static_cast<int>(u % (kHK + 1));
    const int64_t le = u / (kHK + 1);
    const int l = static_cast<int>(le % num_layers);
    const CommitEntry030 e = table[le / num_layers];
    const int n = clamp_n<kMaxQ>(e.n);
    if (n == 0 || (proto != nullptr && proto[e.rslot] != 1)) continue;
    const LayerDesc030 L = layers[l];
    const GroupDesc030 g = groups[L.group];
    const int32_t* bt = reinterpret_cast<const int32_t*>(g.bt) + static_cast<int64_t>(e.rslot) * g.bt_stride;
    const int slot = bt[e.run_col];
    if (slot <= 0) continue;
    const int jb = crossed_block030(e.pos, n, block);

    const int ck = (jb > 0 && e.ck_col >= 0 && bt[e.ck_col] != slot) ? bt[e.ck_col] : -1;
    if (part < kHK) {
      const uint8_t* pend = reinterpret_cast<const uint8_t*>(L.pend) + static_cast<int64_t>(e.rslot) * L.pend_stride;
      fold_unit030(reinterpret_cast<__nv_bfloat16*>(L.ssm), L.ssm_stride, pend, slot, part, n, jb, ck);
    } else {
      __nv_bfloat16* const conv = reinterpret_cast<__nv_bfloat16*>(L.conv);
      for (int ch = tid * 8; ch < kConvDim; ch += kCa030Threads * 8) {
        __nv_bfloat16* win = conv + static_cast<int64_t>(slot) * L.conv_stride + ch;
        if (ck >= 0) {
          __nv_bfloat16* cp = conv + static_cast<int64_t>(ck) * L.conv_stride + ch;
#pragma unroll
          for (int k = 0; k < 3; ++k)
            *reinterpret_cast<uint4*>(cp + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (jb - 1 + k) * kConvDim);
        }
#pragma unroll
        for (int k = 0; k < 3; ++k)
          *reinterpret_cast<uint4*>(win + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (n - 1 + k) * kConvDim);
      }
    }
  }
  if (reset) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      if (atomicAdd(count + 1, 1) == static_cast<int>(gridDim.x) - 1) {
        *reinterpret_cast<volatile int32_t*>(count) = 0;
        *reinterpret_cast<volatile int32_t*>(count + 1) = 0;
        __threadfence();
      }
    }
  }
}

__global__ void mark_done030_kernel(CommitEntry030* table, const int32_t* count, const int32_t* proto) {
  const int ne = *count;
  for (int i = static_cast<int>(threadIdx.x); i < ne; i += static_cast<int>(blockDim.x))
    if (proto[table[i].rslot] == 1) table[i].n = 0;
}

constexpr int kMaxGroups030 = 8;
struct GroupSlots030 {
  const int32_t* s[kMaxGroups030];
};
__global__ void __launch_bounds__(256) handover030_kernel(const int32_t* __restrict__ rslots, GroupSlots030 gs,
                                                          int num_groups, int32_t* proto, int32_t* n_commit,
                                                          int32_t* ring_len, int32_t* bt_h, int bt_rows,
                                                          CommitEntry030* table, int32_t* count, int nseq,
                                                          int step_proto) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= nseq) return;
  const int r = rslots[i];
  if (r < 0 || r >= bt_rows || gs.s[0][i] <= 0) return;
  if (proto[r] == step_proto) return;
  const int nc = clamp_n<kMaxQ>(n_commit[r]);
  const int rl = step_proto == 1 ? ring_len[r] : 0;
  if (nc + rl > 0) {
    for (int g = 0; g < num_groups; ++g) bt_h[static_cast<int64_t>(g) * bt_rows + r] = gs.s[g][i];
    const int k = atomicAdd(count, 1);
    CommitEntry030 e{};
    e.rslot = r;
    e.n = nc;
    e.h_base = rl;
    e.pos = 0;
    e.run_col = 0;
    e.ck_col = -1;
    table[k] = e;
  }
  n_commit[r] = 0;
  if (ring_len != nullptr) ring_len[r] = 0;
  proto[r] = step_proto;
}

}
}
