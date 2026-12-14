#pragma once

#include <cuda_bf16.h>

#include <cstdint>

#include "../common/ptx.cuh"

namespace q36k::mxfp8 {

enum class SfLayout { Linear, R8c4, R128c4 };

struct MoeCombineSrc {
  const __nv_bfloat16* fc2;
  const int32_t* exp2perm;
  const __nv_bfloat16* expw;
  uint32_t top_k;

  const __nv_bfloat16* shared;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w_gate;
};

}
