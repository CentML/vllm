// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include "q36_ops/common.h"

namespace q36_ops::gdn030 {
namespace {

#define Q36_CU_CHECK(expr)                                                       \
  do {                                                                           \
    CUresult q36_r_ = (expr);                                                    \
    if (q36_r_ != CUDA_SUCCESS) {                                                \
      const char* q36_s_ = nullptr;                                              \
      cuGetErrorString(q36_r_, &q36_s_);                                         \
      TORCH_CHECK(false, #expr ": ", q36_s_ ? q36_s_ : "unknown CUresult");      \
    }                                                                            \
  } while (0)

CUfunction cubin_function(const std::string& path, const std::string& symbol, int smem, bool carveout) {
  static std::mutex mu;
  static std::unordered_map<std::string, CUmodule> modules;
  static std::unordered_map<std::string, CUfunction> functions;
  int dev = 0;
  Q36_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lock(mu);
  const std::string mkey = std::to_string(dev) + "|" + path;
  const std::string fkey = mkey + "|" + symbol;
  auto fit = functions.find(fkey);
  if (fit != functions.end()) return fit->second;
  Q36_CUDA_CHECK(cudaFree(nullptr));
  auto mit = modules.find(mkey);
  if (mit == modules.end()) {
    CUmodule m = nullptr;
    Q36_CU_CHECK(cuModuleLoad(&m, path.c_str()));
    mit = modules.emplace(mkey, m).first;
  }
  CUfunction f = nullptr;
  Q36_CU_CHECK(cuModuleGetFunction(&f, mit->second, symbol.c_str()));
  if (smem > 0) Q36_CU_CHECK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
  if (carveout) Q36_CU_CHECK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100));
  functions.emplace(fkey, f);
  return f;
}

CUtensorMap cubin_state_map(void* ssm, int64_t ssm_stride) {
  constexpr uint64_t kSlots = 1ull << 20;
  const cuuint64_t dims[3] = {128, 32 * 128, kSlots};
  const cuuint64_t strides[2] = {128 * 2, static_cast<cuuint64_t>(ssm_stride) * 2};
  const cuuint32_t box[3] = {64, 128, 1};
  const cuuint32_t es[3] = {1, 1, 1};
  CUtensorMap tm{};
  Q36_CU_CHECK(cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ssm, dims, strides, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tm;
}

void gdn030_cubin_decode(const std::string& cubin, const std::string& symbol, const at::Tensor& params,
                         const std::optional<at::Tensor>& map_ssm, const at::Tensor& like, int64_t grid,
                         int64_t block, int64_t smem, int64_t cluster, bool carveout, bool pdl) {
  TORCH_CHECK(params.device().is_cpu() && params.scalar_type() == at::kByte && params.numel() == 256 &&
                  params.is_contiguous(),
              "params: CPU u8 [256]");
  const at::cuda::OptionalCUDAGuard guard(like.device());
  CUfunction f = cubin_function(cubin, symbol, static_cast<int>(smem), carveout);
  alignas(64) CUtensorMap tm{};
  alignas(16) unsigned char blob[256];
  std::memcpy(blob, params.data_ptr(), 256);
  void* args[2];
  int nargs = 0;
  if (map_ssm.has_value()) {
    tm = cubin_state_map(map_ssm->data_ptr(), map_ssm->stride(0));
    args[nargs++] = &tm;
  }
  args[nargs++] = blob;
  CUlaunchAttribute attrs[2]{};
  int na = 0;
  if (pdl) {
    attrs[na].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attrs[na].value.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (cluster > 1) {
    attrs[na].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attrs[na].value.clusterDim.x = static_cast<unsigned>(cluster);
    attrs[na].value.clusterDim.y = 1;
    attrs[na].value.clusterDim.z = 1;
    ++na;
  }
  CUlaunchConfig cfg{};
  cfg.gridDimX = static_cast<unsigned>(grid);
  cfg.gridDimY = 1;
  cfg.gridDimZ = 1;
  cfg.blockDimX = static_cast<unsigned>(block);
  cfg.blockDimY = 1;
  cfg.blockDimZ = 1;
  cfg.sharedMemBytes = static_cast<unsigned>(smem);
  cfg.hStream = reinterpret_cast<CUstream>(q36_ops::stream_for(like));
  cfg.attrs = attrs;
  cfg.numAttrs = na;
  Q36_CU_CHECK(cuLaunchKernelEx(&cfg, f, args, nullptr));
}

}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("gdn030_cubin_decode", &q36_ops::gdn030::gdn030_cubin_decode); }
