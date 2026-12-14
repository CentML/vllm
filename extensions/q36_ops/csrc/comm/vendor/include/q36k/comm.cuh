#pragma once

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

#include "q36k/comm.h"

namespace q36k::comm {

constexpr int kWorld = Q36K_COMM_WORLD;
constexpr int kSlots = Q36K_COMM_SLOTS;
constexpr uint32_t kSent2 = (Q36K_COMM_SENTINEL << 16) | Q36K_COMM_SENTINEL;

#ifdef __CUDACC__

__device__ __forceinline__ uint4 ld_volatile16(const void* a) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}
__device__ __forceinline__ void st_volatile16(void* a, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* a) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* a) { return __ldcg(a); }
__device__ __forceinline__ void st_volatile_u64(void* a, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_volatile_u64(const void* a) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_volatile_2u64(void* a, uint64_t v0, uint64_t v1) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" ::"l"(a), "l"(v0), "l"(v1) : "memory");
}
__device__ __forceinline__ void ld_volatile_2u64(const void* a, uint64_t& v0, uint64_t& v1) {
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(v0), "=l"(v1) : "l"(a) : "memory");
}

__device__ __forceinline__ void lamport_fence() { __threadfence_system(); }

__device__ __forceinline__ bool word_has_sentinel(uint32_t w) {
  return (w & 0xffffu) == Q36K_COMM_SENTINEL || (w >> 16) == Q36K_COMM_SENTINEL;
}
__device__ __forceinline__ bool has_sentinel(uint4 v) {
  return word_has_sentinel(v.x) | word_has_sentinel(v.y) | word_has_sentinel(v.z) | word_has_sentinel(v.w);
}
__device__ __forceinline__ uint32_t word_fix(uint32_t w) {
  if ((w & 0xffffu) == Q36K_COMM_SENTINEL) w &= 0xffff0000u;
  if ((w >> 16) == Q36K_COMM_SENTINEL) w &= 0x0000ffffu;
  return w;
}

__device__ __forceinline__ uint4 lamport_fix(uint4 v) {
  return make_uint4(word_fix(v.x), word_fix(v.y), word_fix(v.z), word_fix(v.w));
}
__device__ __forceinline__ uint4 sentinel16() { return make_uint4(kSent2, kSent2, kSent2, kSent2); }

__device__ __forceinline__ void acc8(float* a, uint4 v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    a[2 * i] += __uint_as_float(w[i] << 16);
    a[2 * i + 1] += __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ void lamport_sum(const uint4 (&w)[kWorld], float (&a)[8]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) a[j] = 0.f;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) acc8(a, w[r]);
}
__device__ __forceinline__ uint4 pack_bf16x8(const float (&a)[8]) {
  uint4 o;
  uint32_t* w = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
    w[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  return o;
}

__device__ __forceinline__ uint4 lamport_reduce(const uint4 (&w)[kWorld]) {
  float a[8];
  lamport_sum(w, a);
  return pack_bf16x8(a);
}

struct LamportRow {
  uint8_t* dst[kWorld];
  uint8_t* mine;
  uint8_t* old;
  size_t src_stride;
};

__device__ __forceinline__ uint32_t row_bytes(const q36k_comm_t& c) { return c.slot_bytes / c.max_rows; }

__device__ __forceinline__ uint8_t* peer_base(const q36k_comm_t& c, uint32_t i) {
  const uint64_t p = i == 0 ? c.peer[0] : i == 1 ? c.peer[1] : i == 2 ? c.peer[2] : c.peer[3];
  return reinterpret_cast<uint8_t*>(p);
}

__device__ __forceinline__ LamportRow lamport_row(const q36k_comm_t& c, uint32_t row, uint32_t k) {
  LamportRow L;
  const size_t sb = c.slot_bytes;
  const size_t cur = static_cast<size_t>(k % kSlots) * kWorld * sb;
  const size_t old = static_cast<size_t>((k + 2) % kSlots) * kWorld * sb;
  const size_t roff = static_cast<size_t>(row) * row_bytes(c);
#pragma unroll
  for (int i = 0; i < kWorld; ++i) L.dst[i] = peer_base(c, (c.rank + i) % kWorld) + cur + c.rank * sb + roff;
  L.mine = peer_base(c, c.rank) + cur + roff;
  L.old = peer_base(c, c.rank) + old + roff;
  L.src_stride = sb;
  return L;
}

__device__ __forceinline__ void lamport_push(const LamportRow& L, uint32_t off, uint4 v) {
#pragma unroll
  for (int i = 0; i < kWorld; ++i) st_volatile16(L.dst[i] + off, v);
}

__device__ __forceinline__ void lamport_push4(const LamportRow& L, uint32_t off, uint32_t w) {
#pragma unroll
  for (int i = 0; i < kWorld; ++i)
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(L.dst[i] + off), "r"(w) : "memory");
}

template <int N, bool kSleep = false>
__device__ __forceinline__ void lamport_poll(const LamportRow& L, const uint32_t (&off)[N], const bool (&valid)[N],
                                             uint4 (&w)[N][kWorld]) {
  bool pending;
  do {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      if (valid[i]) {
#pragma unroll
        for (int r = 0; r < kWorld; ++r) w[i][r] = ld_volatile16(L.mine + r * L.src_stride + off[i]);
      }
    }
    pending = false;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      if (valid[i]) {
#pragma unroll
        for (int r = 0; r < kWorld; ++r) pending |= has_sentinel(w[i][r]);
      }
    }
    if (kSleep && pending) __nanosleep(32);
  } while (pending);
}

template <bool kSleep = false>
__device__ __forceinline__ void lamport_poll1(const LamportRow& L, uint32_t off, uint4 (&w)[kWorld]) {
  uint32_t rem = (1u << kWorld) - 1u;
  do {
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      if (rem & (1u << r)) w[r] = ld_volatile16(L.mine + r * L.src_stride + off);
    }
    uint32_t next = 0u;
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      if ((rem & (1u << r)) && has_sentinel(w[r])) next |= (1u << r);
    }
    rem = next;
    if (kSleep && rem) __nanosleep(32);
  } while (rem);
}

__device__ __forceinline__ void lamport_repoison(const LamportRow& L, uint32_t off) {
  const uint4 s = sentinel16();
#pragma unroll
  for (int r = 0; r < kWorld; ++r) *reinterpret_cast<uint4*>(L.old + r * L.src_stride + off) = s;
}

__device__ __forceinline__ uint32_t* counters(const q36k_comm_t& c) { return reinterpret_cast<uint32_t*>(c.counter); }

__device__ __forceinline__ uint8_t* ag_packet(const q36k_comm_t& c, uint32_t dst, uint32_t epoch, uint32_t src,
                                              uint32_t idx) {
  const size_t sb = c.slot_bytes;
  return peer_base(c, dst) + (static_cast<size_t>(epoch % kSlots) * kWorld + src) * sb + static_cast<size_t>(idx) * 8;
}
__device__ __forceinline__ uint64_t ag_pack(uint32_t word, uint32_t epoch) {
  return static_cast<uint64_t>(word) | (static_cast<uint64_t>(epoch) << 32);
}

__device__ __forceinline__ void ag_push(const q36k_comm_t& c, uint32_t epoch, uint32_t idx, uint32_t word) {
  const uint64_t p = ag_pack(word, epoch);
#pragma unroll
  for (int i = 0; i < kWorld; ++i) st_volatile_u64(ag_packet(c, (c.rank + i) % kWorld, epoch, c.rank, idx), p);
}

__device__ __forceinline__ void ag_push2(const q36k_comm_t& c, uint32_t epoch, uint32_t idx, uint32_t w0, uint32_t w1) {
  const uint64_t p0 = ag_pack(w0, epoch), p1 = ag_pack(w1, epoch);
#pragma unroll
  for (int i = 0; i < kWorld; ++i) st_volatile_2u64(ag_packet(c, (c.rank + i) % kWorld, epoch, c.rank, idx), p0, p1);
}

__device__ __forceinline__ uint32_t ag_wait(const q36k_comm_t& c, uint32_t epoch, uint32_t src, uint32_t idx) {
  const uint8_t* a = ag_packet(c, c.rank, epoch, src, idx);
  uint64_t p;
  do {
    p = ld_volatile_u64(a);
  } while (static_cast<uint32_t>(p >> 32) != epoch);
  return static_cast<uint32_t>(p);
}

__device__ __forceinline__ void ag_wait2(const q36k_comm_t& c, uint32_t epoch, uint32_t src, uint32_t idx, uint32_t& w0,
                                         uint32_t& w1) {
  const uint8_t* a = ag_packet(c, c.rank, epoch, src, idx);
  uint64_t p0, p1;
  do {
    ld_volatile_2u64(a, p0, p1);
  } while (static_cast<uint32_t>(p0 >> 32) != epoch || static_cast<uint32_t>(p1 >> 32) != epoch);
  w0 = static_cast<uint32_t>(p0);
  w1 = static_cast<uint32_t>(p1);
}

constexpr uint32_t kBulkMaxCtas = Q36K_COMM_BULK_MAX_CTAS;

struct BulkLayout {
  size_t rs, ag, bytes;
  uint32_t cap4, rb;
};
__host__ __device__ inline BulkLayout bulk_layout(uint32_t cap, uint32_t rb) {
  BulkLayout L;
  L.cap4 = (cap + 3) / 4;
  L.rb = rb;
  L.rs = 0;
  L.ag = L.rs + static_cast<size_t>(2) * kWorld * L.cap4 * rb;
  L.bytes = L.ag + static_cast<size_t>(2) * cap * rb;
  return L;
}

__device__ __forceinline__ uint32_t part_begin(uint32_t i, uint32_t n, uint32_t parts) {
  return static_cast<uint32_t>(static_cast<uint64_t>(i) * n / parts);
}

struct BulkCall {
  BulkLayout L;
  uint32_t rows, ctas, b, call, par, rank;
};

__device__ __forceinline__ uint32_t bulk_qb(const BulkCall& k, uint32_t j) { return part_begin(j, k.rows, kWorld); }

__device__ __forceinline__ BulkCall bulk_begin(const q36k_comm_t& c, uint32_t rows, uint32_t ctas) {
  BulkCall k;
  k.L = bulk_layout(c.max_rows, c.slot_bytes / c.max_rows);
  k.rows = rows;
  k.ctas = ctas;
  k.b = blockIdx.x;
  k.call = ld_volatile_u32(counters(c) + blockIdx.x) + 1;
  k.par = k.call & 1;
  k.rank = c.rank;
  return k;
}
__device__ __forceinline__ uint32_t bulk_owner(const BulkCall& k, uint32_t r) {
  uint32_t j = 0;
#pragma unroll
  for (int i = 1; i < kWorld; ++i) j += r >= bulk_qb(k, i) ? 1u : 0u;
  return j;
}

__device__ __forceinline__ uint4* bulk_rs(const q36k_comm_t& c, const BulkCall& k, uint32_t dst, uint32_t src,
                                          uint32_t rl, uint32_t v) {
  return reinterpret_cast<uint4*>(peer_base(c, dst) + k.L.rs +
                                  ((static_cast<size_t>(k.par) * kWorld + src) * k.L.cap4 + rl) * k.L.rb) +
         v;
}

__device__ __forceinline__ uint4* bulk_ag(const q36k_comm_t& c, const BulkCall& k, uint32_t dst, uint32_t r,
                                          uint32_t v) {
  return reinterpret_cast<uint4*>(peer_base(c, dst) + k.L.ag + (static_cast<size_t>(k.par) * c.max_rows + r) * k.L.rb) +
         v;
}

template <int U, class Partial>
__device__ __forceinline__ void bulk_push(const q36k_comm_t& c, const BulkCall& k, uint32_t vpr, Partial&& partial) {
  const uint32_t r0 = part_begin(k.b, k.rows, k.ctas), r1 = part_begin(k.b + 1, k.rows, k.ctas);
  for (uint32_t r = r0; r < r1; r += U) {
    for (uint32_t v = threadIdx.x; v < vpr; v += blockDim.x) {
      uint4 val[U];
#pragma unroll
      for (int u = 0; u < U; ++u)
        if (r + u < r1) val[u] = partial(r + u, v);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if (r + u < r1) {
          const uint32_t j = bulk_owner(k, r + u);
          __stcg(bulk_rs(c, k, j, k.rank, r + u - bulk_qb(k, j), v), lamport_fix(val[u]));
        }
      }
    }
  }
}

template <int U = 2>
__device__ __forceinline__ void bulk_reduce(const q36k_comm_t& c, const BulkCall& k, uint32_t vpr) {
  const uint32_t q0 = bulk_qb(k, k.rank), qn = bulk_qb(k, k.rank + 1) - q0;
  const uint32_t s0 = part_begin(k.b, qn, k.ctas), s1 = part_begin(k.b + 1, qn, k.ctas);
  const uint4 sent = sentinel16();
  for (uint32_t rl = s0; rl < s1; rl += U) {
    for (uint32_t v = threadIdx.x; v < vpr; v += blockDim.x) {
      uint4 w[U][kWorld];
      bool pending;
      do {
#pragma unroll
        for (int u = 0; u < U; ++u)
          if (rl + u < s1) {
#pragma unroll
            for (int s = 0; s < kWorld; ++s) w[u][s] = ld_volatile16(bulk_rs(c, k, k.rank, s, rl + u, v));
          }
        pending = false;
#pragma unroll
        for (int u = 0; u < U; ++u)
          if (rl + u < s1) {
#pragma unroll
            for (int s = 0; s < kWorld; ++s) pending |= has_sentinel(w[u][s]);
          }
      } while (pending);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if (rl + u < s1) {
#pragma unroll
          for (int s = 0; s < kWorld; ++s) __stcg(bulk_rs(c, k, k.rank, s, rl + u, v), sent);
          const uint4 x = lamport_fix(lamport_reduce(w[u]));
#pragma unroll
          for (int i = 0; i < kWorld; ++i) __stcg(bulk_ag(c, k, (k.rank + i) % kWorld, q0 + rl + u, v), x);
        }
      }
    }
  }
}

__device__ __forceinline__ void bulk_rows(const BulkCall& k, uint32_t& r0, uint32_t& r1) {
  r0 = part_begin(k.b, k.rows, k.ctas);
  r1 = part_begin(k.b + 1, k.rows, k.ctas);
}

template <int U>
__device__ __forceinline__ void bulk_take(const q36k_comm_t& c, const BulkCall& k, uint32_t r, uint32_t r1, uint32_t v,
                                          uint4 (&x)[U]) {
  bool pending;
  do {
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (r + u < r1) x[u] = ld_volatile16(bulk_ag(c, k, k.rank, r + u, v));
    pending = false;
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (r + u < r1) pending |= has_sentinel(x[u]);
  } while (pending);
  const uint4 sent = sentinel16();
#pragma unroll
  for (int u = 0; u < U; ++u)
    if (r + u < r1) __stcg(bulk_ag(c, k, k.rank, r + u, v), sent);
}

__device__ __forceinline__ void bulk_end(const q36k_comm_t& c, const BulkCall& k) {
  __syncthreads();
  if (threadIdx.x == 0) counters(c)[k.b] = k.call;
}

#endif

}
