

#include <cuda_bf16.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "q36k/comm.cuh"
#include "q36k/comm.h"

namespace q36k::comm {
namespace {

struct ArParams {
  __nv_bfloat16* out;
  const __nv_bfloat16* x;
  int64_t ld_out;
  int64_t ld_x;
  uint32_t rows;
  uint32_t cols;
  q36k_comm_t c;
};

__global__ void init_channel_kernel(q36k_comm_t c) {
  q36k::pdl_wait_trigger();
  uint4* d = reinterpret_cast<uint4*>(peer_base(c, c.rank));
  const size_t n = static_cast<size_t>(kSlots) * kWorld * c.slot_bytes / 16;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) d[i] = sentinel16();
  uint32_t* ctr = counters(c);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < c.max_rows; i += stride) ctr[i] = 0;
}

__global__ void init_bulk_channel_kernel(q36k_comm_t c) {
  q36k::pdl_wait_trigger();
  const BulkLayout L = bulk_layout(c.max_rows, c.slot_bytes / c.max_rows);
  uint4* d = reinterpret_cast<uint4*>(peer_base(c, c.rank));
  const size_t nv = L.bytes / 16;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 s = sentinel16();
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nv; i += stride) d[i] = s;
  uint32_t* ctr = counters(c);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < kBulkMaxCtas; i += stride) ctr[i] = 0;
}

__global__ void __launch_bounds__(256) bulk_allreduce_kernel(ArParams p, uint32_t ctas) {
  q36k::pdl_wait_trigger();
  const q36k_comm_t& c = p.c;
  const BulkCall k = bulk_begin(c, p.rows, ctas);
  const uint32_t vpr = p.cols / 8;
  bulk_push<4>(c, k, vpr, [&](uint32_t r, uint32_t v) {
    return __ldcg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(r) * p.ld_x) + v);
  });
  bulk_reduce(c, k, vpr);
  uint32_t r0, r1;
  bulk_rows(k, r0, r1);
  constexpr int U = 4;
  for (uint32_t r = r0; r < r1; r += U) {
    for (uint32_t v = threadIdx.x; v < vpr; v += blockDim.x) {
      uint4 x[U];
      bulk_take(c, k, r, r1, v, x);
#pragma unroll
      for (int u = 0; u < U; ++u)
        if (r + u < r1) reinterpret_cast<uint4*>(p.out + static_cast<size_t>(r + u) * p.ld_out)[v] = x[u];
    }
  }
  bulk_end(c, k);
}

template <int kThreads, int kVec, bool kSleep, int kParts>
__global__ void __launch_bounds__(kThreads) allreduce_kernel(ArParams p) {
  q36k::pdl_wait();
  const q36k_comm_t& c = p.c;
  const uint32_t b = blockIdx.x / kParts, part = blockIdx.x % kParts, t = threadIdx.x, vpr = p.cols / 8;
  uint32_t* ctr = counters(c);
  uint32_t k = ld_volatile_u32(ctr + b);
  if constexpr (kParts > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  bool triggered = false;
  for (uint32_t row = b; row < p.rows; row += c.max_rows, ++k) {
    if (row != b) lamport_fence();
    const LamportRow L = lamport_row(c, b, k);
    const uint4* xr = reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(row) * p.ld_x);
    uint4* orow = reinterpret_cast<uint4*>(p.out + static_cast<size_t>(row) * p.ld_out);
    for (uint32_t v0 = part * kThreads; v0 < vpr; v0 += kParts * kThreads * kVec) {
      uint32_t off[kVec];
      bool valid[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const uint32_t v = v0 + t + i * kParts * kThreads;
        valid[i] = v < vpr;
        off[i] = v * 16;
        if (valid[i]) lamport_push(L, off[i], lamport_fix(xr[v]));
      }
      if (!triggered) {
        q36k::pdl_trigger();
        triggered = true;
      }
      uint4 w[kVec][kWorld];
      lamport_poll<kVec, kSleep>(L, off, valid, w);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        if (valid[i]) {
          orow[off[i] / 16] = lamport_reduce(w[i]);
          lamport_repoison(L, off[i]);
        }
      }
    }
  }
  if (!triggered) q36k::pdl_trigger();
  if constexpr (kParts > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else {
    __syncthreads();
  }
  if (t == 0 && part == 0) ctr[b] = k;
}

template __global__ void allreduce_kernel<128, 2, false, 1>(ArParams);
template __global__ void allreduce_kernel<128, 2, true, 1>(ArParams);
template __global__ void allreduce_kernel<256, 1, false, 1>(ArParams);
template __global__ void allreduce_kernel<256, 1, true, 1>(ArParams);
template __global__ void allreduce_kernel<64, 4, true, 1>(ArParams);
template __global__ void allreduce_kernel<128, 1, true, 2>(ArParams);
template __global__ void allreduce_kernel<128, 1, false, 2>(ArParams);
template __global__ void allreduce_kernel<64, 1, true, 4>(ArParams);
template __global__ void allreduce_kernel<32, 1, true, 8>(ArParams);

}
}
