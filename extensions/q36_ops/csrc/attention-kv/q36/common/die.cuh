#pragma once

#include <cstdint>

#include "q36k/die.h"

namespace q36k {

__device__ __forceinline__ uint32_t sm_id() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
  return r;
}

__device__ __forceinline__ int die_of_sm(const uint8_t* sm_die) {
  if (!sm_die) return 0;
  const uint32_t s = sm_id();
  const uint32_t d = s < Q36K_DIE_MAX_SMS ? sm_die[s] : 0u;
  return d == 1u ? 1 : 0;
}

}
