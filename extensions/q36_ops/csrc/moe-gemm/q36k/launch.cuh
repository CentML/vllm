// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <mutex>
#include <unordered_map>
#include <utility>

#include "q36_ops/common.h"

namespace q36_ops::mg {

struct LaunchCfg {
  dim3 grid;
  dim3 block;
  size_t smem = 0;
  cudaStream_t stream = nullptr;
  bool pdl = false;
  unsigned cluster = 1;
};

template <typename... KArgs, typename... Args>
inline void launch(void (*kernel)(KArgs...), const LaunchCfg& c, Args&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = c.grid;
  cfg.blockDim = c.block;
  cfg.dynamicSmemBytes = c.smem;
  cfg.stream = c.stream;
  cudaLaunchAttribute attrs[2];
  unsigned n = 0;
  if (c.pdl) {
    attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[n].val.programmaticStreamSerializationAllowed = 1;
    ++n;
  }
  if (c.cluster > 1) {
    attrs[n].id = cudaLaunchAttributeClusterDimension;
    attrs[n].val.clusterDim.x = c.cluster;
    attrs[n].val.clusterDim.y = 1;
    attrs[n].val.clusterDim.z = 1;
    ++n;
  }
  cfg.attrs = attrs;
  cfg.numAttrs = n;
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
}

template <typename... KArgs>
inline void set_attrs(void (*kernel)(KArgs...), int smem, bool non_portable_cluster = false) {
  if (smem > 0)
    Q36_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (non_portable_cluster)
    Q36_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
}

template <typename... KArgs>
inline void ensure_attrs(void (*kernel)(KArgs...), int smem, bool non_portable_cluster = false) {
  static std::mutex mu;
  static std::unordered_map<const void*, int> done[64];
  int dev = 0;
  Q36_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  auto& m = done[dev & 63];
  const void* key = reinterpret_cast<const void*>(kernel);
  auto it = m.find(key);
  if (it != m.end() && it->second >= smem) return;
  set_attrs(kernel, smem, non_portable_cluster);
  m[key] = smem;
}

}
