// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "q36_ops/common.h"
#include "q36k/comm.h"

namespace q36_ops::comm {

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
  if (smem > 0) {
    Q36_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  if (non_portable_cluster) {
    Q36_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  }
  m[key] = smem;
}

inline q36k_comm_t make_comm(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                             int64_t slot_bytes, int64_t max_rows) {
  TORCH_CHECK(peer.size() == Q36K_COMM_WORLD, "comm: peer must have ", Q36K_COMM_WORLD, " addresses");
  TORCH_CHECK(world == Q36K_COMM_WORLD && rank >= 0 && rank < world, "comm: invalid rank/world");
  TORCH_CHECK(max_rows > 0 && slot_bytes > 0 && counter != 0, "comm: invalid channel geometry");
  q36k_comm_t c{};
  for (int i = 0; i < Q36K_COMM_WORLD; ++i) {
    TORCH_CHECK(peer[i] != 0, "comm: null peer address at rank ", i);
    c.peer[i] = static_cast<uint64_t>(peer[i]);
  }
  c.counter = static_cast<uint64_t>(counter);
  c.rank = static_cast<uint32_t>(rank);
  c.world = static_cast<uint32_t>(world);
  c.slot_bytes = static_cast<uint32_t>(slot_bytes);
  c.max_rows = static_cast<uint32_t>(max_rows);
  return c;
}

inline uint32_t pad_rows_of(int64_t m, int64_t sf_layout) {
  if (sf_layout == 1) return static_cast<uint32_t>(((m + 7) & ~7LL) - m);
  if (sf_layout == 2) return static_cast<uint32_t>(((m + 127) & ~127LL) - m);
  return 0;
}

}
