// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <utility>

namespace q36_ops {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait_trigger() {
  pdl_wait();
  pdl_trigger();
}

namespace detail {
inline bool env_true(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr) return false;
  return std::strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "yes") == 0 ||
         strcasecmp(v, "on") == 0;
}

inline int& pdl_override_slot() {
  static int v = -1;
  return v;
}
}

inline bool pdl_enabled() {
  static const bool from_env = detail::env_true("VLLM_Q36_PDL");
  const int o = detail::pdl_override_slot();
  return o < 0 ? from_env : o != 0;
}

inline void set_pdl_override(int v) { detail::pdl_override_slot() = v; }

class Launch {
 public:
  static constexpr int kMaxAttrs = 8;

  static Launch plain(dim3 grid, dim3 block, size_t smem, cudaStream_t stream) {
    return Launch(grid, block, smem, stream);
  }
  static Launch pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t stream) {
    return pdl_if(true, grid, block, smem, stream);
  }
  static Launch pdl_if(bool enabled, dim3 grid, dim3 block, size_t smem, cudaStream_t stream) {
    Launch l(grid, block, smem, stream);
    cudaLaunchAttribute& a = l.next();
    a.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a.val.programmaticStreamSerializationAllowed = (enabled && pdl_enabled()) ? 1 : 0;
    return l;
  }

  Launch& cluster(dim3 dims) {
    cudaLaunchAttribute& a = next();
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim.x = dims.x;
    a.val.clusterDim.y = dims.y;
    a.val.clusterDim.z = dims.z;
    return *this;
  }
  Launch& priority(int p) {
    cudaLaunchAttribute& a = next();
    a.id = cudaLaunchAttributePriority;
    a.val.priority = p;
    return *this;
  }
  Launch& cooperative(bool on = true) {
    cudaLaunchAttribute& a = next();
    a.id = cudaLaunchAttributeCooperative;
    a.val.cooperative = on ? 1 : 0;
    return *this;
  }
  Launch& attr(const cudaLaunchAttribute& raw) {
    next() = raw;
    return *this;
  }

  bool pdl_attr() const {
    for (int i = 0; i < n_; ++i)
      if (attrs_[i].id == cudaLaunchAttributeProgrammaticStreamSerialization)
        return attrs_[i].val.programmaticStreamSerializationAllowed != 0;
    return false;
  }

  template <typename... KArgs, typename... Args>
  cudaError_t operator()(void (*kernel)(KArgs...), Args&&... args) const {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid_;
    cfg.blockDim = block_;
    cfg.dynamicSmemBytes = smem_;
    cfg.stream = stream_;
    cfg.attrs = const_cast<cudaLaunchAttribute*>(attrs_);
    cfg.numAttrs = static_cast<unsigned int>(n_);
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
  }

 private:
  Launch(dim3 grid, dim3 block, size_t smem, cudaStream_t stream)
      : grid_(grid), block_(block), smem_(smem), stream_(stream) {}
  cudaLaunchAttribute& next() {
    if (n_ >= kMaxAttrs) __builtin_trap();
    attrs_[n_] = cudaLaunchAttribute{};
    return attrs_[n_++];
  }

  dim3 grid_, block_;
  size_t smem_;
  cudaStream_t stream_;
  cudaLaunchAttribute attrs_[kMaxAttrs]{};
  int n_ = 0;
};

}
