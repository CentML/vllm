// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "q36_ops/common.h"

namespace {

#define HC_CU_CHECK(expr)                                                   \
  do {                                                                      \
    CUresult hc_r_ = (expr);                                                \
    if (hc_r_ != CUDA_SUCCESS) {                                            \
      const char* hc_s_ = nullptr;                                          \
      cuGetErrorString(hc_r_, &hc_s_);                                      \
      TORCH_CHECK(false, #expr ": ", hc_s_ ? hc_s_ : "unknown CUresult");   \
    }                                                                       \
  } while (0)

constexpr int kPage = 128, kKvHeads = 2;
constexpr int64_t kV4PageBytes = 33792;
constexpr size_t kCtrOffset030 = 3702784 - 32768;
constexpr size_t kScratchOffset030 = 4u << 20;

struct Params030 {
  void* out;
  const void* q;
  const int32_t* page_table;
  int64_t pt_stride;
  const int32_t* kv_lens;
  const int32_t* cu_q;
  const uint8_t* sm_die;
  float* part;
  uint32_t* ctr;
  uint64_t* trace;
  float scale_log2;
  int num_seqs;
  int chunks_per_sm;
  int steal;
  int die_split;
  const void* rk_pages;
  const void* slots;
  const void* win_pt;
};
static_assert(sizeof(Params030) == 128, "abi.tsv Params is 128 B");
static_assert(offsetof(Params030, scale_log2) == 80 && offsetof(Params030, die_split) == 96 &&
                  offsetof(Params030, rk_pages) == 104,
              "abi.tsv offsets");

CUfunction cubin_function(const std::string& path, const std::string& symbol, int smem) {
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
    HC_CU_CHECK(cuModuleLoad(&m, path.c_str()));
    mit = modules.emplace(mkey, m).first;
  }
  CUfunction f = nullptr;
  HC_CU_CHECK(cuModuleGetFunction(&f, mit->second, symbol.c_str()));
  HC_CU_CHECK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
  functions.emplace(fkey, f);
  return f;
}

CUtensorMap pool_map(const at::Tensor& cache, int row_chunks) {
  TORCH_CHECK(cache.dim() == 4 && cache.size(1) == kKvHeads && cache.size(2) == kPage &&
                  cache.size(3) * cache.element_size() == 128 * row_chunks && cache.is_contiguous(),
              "kv cache [pages, 2, 128, ", 128 * row_chunks, " B] dense");
  CUtensorMap map{};
  const int64_t row = 128 * row_chunks;
  const cuuint64_t dims[5] = {128, static_cast<cuuint64_t>(kPage), static_cast<cuuint64_t>(row_chunks),
                              static_cast<cuuint64_t>(kKvHeads), static_cast<cuuint64_t>(cache.size(0))};
  const cuuint64_t strides[4] = {static_cast<cuuint64_t>(row), 128, static_cast<cuuint64_t>(row * kPage),
                                 static_cast<cuuint64_t>(row * kPage * kKvHeads)};
  const cuuint32_t box[5] = {128, static_cast<cuuint32_t>(kPage), 2, 1, 1};
  const cuuint32_t es[5] = {1, 1, 1, 1, 1};
  HC_CU_CHECK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, cache.data_ptr(), dims, strides, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

void hc_dl030(const std::string& cubin, const std::string& symbol, const at::Tensor& out, const at::Tensor& q,
              const at::Tensor& kv_cache, const at::Tensor& v4, const at::Tensor& page_table, const at::Tensor& kv_lens,
              const at::Tensor& cu_q, const std::optional<at::Tensor>& sm_die, const at::Tensor& workspace,
              int64_t num_seqs, int64_t threads, int64_t smem, int64_t chunks_per_sm, bool steal, double softmax_scale,
              bool k_only, bool pdl) {
  if (num_seqs <= 0) return;
  TORCH_CHECK(q.element_size() == 1 && q.is_contiguous(), "q e4m3 [T, 16, 256]");
  TORCH_CHECK(page_table.scalar_type() == at::kInt && page_table.stride(-1) == 1, "page_table int32 rows");
  TORCH_CHECK(v4.is_contiguous() && v4.size(-1) * v4.element_size() == kV4PageBytes, "v4 dense [pages, 33792] u8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 256 == 0, "workspace 256-B aligned");
  const at::cuda::OptionalCUDAGuard guard(q.device());
  int sms = 0;
  Q36_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, q.device().index()));
  const CUtensorMap map = pool_map(kv_cache, k_only ? 2 : 4);
  Params030 prm{};
  prm.out = out.data_ptr();
  prm.q = q.data_ptr();
  prm.page_table = page_table.data_ptr<int32_t>();
  prm.pt_stride = page_table.stride(0);
  prm.kv_lens = kv_lens.data_ptr<int32_t>();
  prm.cu_q = cu_q.data_ptr<int32_t>();
  prm.sm_die = sm_die ? sm_die->data_ptr<uint8_t>() : nullptr;
  prm.part = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.data_ptr()) + kScratchOffset030);
  prm.ctr = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(workspace.data_ptr()) + kCtrOffset030);
  prm.trace = nullptr;
  prm.scale_log2 = static_cast<float>(softmax_scale) * 1.4426950408889634f;
  prm.num_seqs = static_cast<int>(num_seqs);
  prm.chunks_per_sm = static_cast<int>(chunks_per_sm);
  prm.steal = steal ? 1 : 0;
  prm.die_split = 0;
  prm.rk_pages = v4.data_ptr();
  CUfunction f = cubin_function(cubin, symbol, static_cast<int>(smem));
  alignas(64) CUtensorMap m0 = map, m1 = map, m2 = map;
  alignas(16) Params030 p = prm;
  void* args[4] = {&m0, &m1, &m2, &p};
  CUlaunchConfig cfg{};
  cfg.gridDimX = sms;
  cfg.gridDimY = cfg.gridDimZ = 1;
  cfg.blockDimX = static_cast<unsigned>(threads);
  cfg.blockDimY = cfg.blockDimZ = 1;
  cfg.sharedMemBytes = static_cast<unsigned>(smem);
  cfg.hStream = at::cuda::getCurrentCUDAStream().stream();
  CUlaunchAttribute attr[1];
  if (pdl) {
    attr[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr[0].value.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  HC_CU_CHECK(cuLaunchKernelEx(&cfg, f, args, nullptr));
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "hc_dl030(str cubin, str symbol, Tensor(a!) out, Tensor q, Tensor kv_cache, Tensor v4, Tensor page_table, "
      "Tensor kv_lens, Tensor cu_q, Tensor? sm_die, Tensor(b!) workspace, int num_seqs, int threads, int smem, "
      "int chunks_per_sm, bool steal, float softmax_scale, bool k_only, bool pdl) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("hc_dl030", &hc_dl030); }
