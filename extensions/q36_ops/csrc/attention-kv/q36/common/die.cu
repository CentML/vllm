

#include "q36k/die.h"

#include <cuda_runtime.h>

#include <cstdint>

#include "die.cuh"
#include "ptx.cuh"

namespace {

constexpr int kChain = 48;
constexpr int kReps = 5;
constexpr int kGroup = 8;
constexpr int kLineBytes = 256;

__device__ __forceinline__ uint32_t ld_volatile(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

[[maybe_unused]]
__global__ void die_probe_kernel(const uint8_t* __restrict__ pool, uint64_t bytes_per_die, uint64_t line_mask,
                                 uint32_t* counters, uint8_t* __restrict__ sm_die, float* __restrict__ lat) {
  if (threadIdx.x != 0) return;
  const uint32_t sm = q36k::sm_id();
  const uint32_t ticket = atomicAdd(&counters[0], 1u);
  const uint32_t start = ticket / kGroup * kGroup;
  while (ld_volatile(&counters[1]) < start) __nanosleep(1000);
  long long cyc[2][kReps];
  uint32_t v = 0;
  for (int rep = -1; rep < kReps; ++rep) {
    for (int k = 0; k < 2; ++k) {
      const int dom = (rep & 1) ? 1 - k : k;
      const uint8_t* const base = pool + static_cast<uint64_t>(dom) * bytes_per_die;
      const uint32_t seed = sm * 0x9E3779B1u + static_cast<uint32_t>(2 * rep + 2 + dom) * 0x85EBCA6Bu;

      uint32_t h = seed;
      for (int i = 0; i < kChain; ++i) {
        h = h * 1664525u + 1013904223u;
        const uint64_t line = static_cast<uint64_t>(h & ~1u) & line_mask;
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(base + line * kLineBytes) : "memory");
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(base + (line + 1) * kLineBytes) : "memory");
      }
      h = seed;
      long long t0, t1;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0)::"memory");
      for (int i = 0; i < kChain; ++i) {
        h = h * 1664525u + 1013904223u;

        const uint64_t line = static_cast<uint64_t>((h & ~1u) | (v & 1u)) & line_mask;
        v = ld_volatile(reinterpret_cast<const uint32_t*>(base + line * kLineBytes));
      }
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1)::"memory");
      if (rep >= 0) cyc[dom][rep] = t1 - t0;
    }
  }
  __threadfence();
  atomicAdd(&counters[1], 1u);
  float med[2];
  for (int d = 0; d < 2; ++d) {
    for (int i = 0; i <= kReps / 2; ++i) {
      for (int j = i + 1; j < kReps; ++j) {
        if (cyc[d][j] < cyc[d][i]) {
          const long long t = cyc[d][i];
          cyc[d][i] = cyc[d][j];
          cyc[d][j] = t;
        }
      }
    }
    med[d] = static_cast<float>(cyc[d][kReps / 2]) / kChain;
  }
  if (sm >= Q36K_DIE_MAX_SMS) return;
  sm_die[sm] = med[1] < med[0] ? 1 : 0;
  if (lat) {
    lat[2 * sm] = med[0];
    lat[2 * sm + 1] = med[1];
  }
}

}
