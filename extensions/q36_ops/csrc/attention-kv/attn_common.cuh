// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include "q36_ops/common.h"

namespace q36_attn {

template <typename... KArgs, typename... Args>
inline cudaError_t launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl,
                          Args&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  if (pdl) {
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

#define Q36_MAX_SMEM_ONCE(kernel, bytes)                                                                     \
  do {                                                                                                       \
    static const cudaError_t q36_rc_ =                                                                       \
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)); \
    TORCH_CHECK(q36_rc_ == cudaSuccess, "cudaFuncSetAttribute(MaxDynamicSharedMemorySize): ",              \
                cudaGetErrorString(q36_rc_));                                                                \
  } while (0)

inline const uint8_t* u8(const at::Tensor& t) { return reinterpret_cast<const uint8_t*>(t.data_ptr()); }
inline uint8_t* u8m(const at::Tensor& t) { return reinterpret_cast<uint8_t*>(t.data_ptr()); }
inline int64_t byte_stride(const at::Tensor& t, int d) { return t.stride(d) * static_cast<int64_t>(t.element_size()); }

}
