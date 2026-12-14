// SPDX-License-Identifier: Apache-2.0

#include <mutex>
#include <unordered_map>

#include "attn_common.cuh"
#include "vendor/attn/attn_kv4.cu"

namespace q36_ops::tp4_kv4 {
namespace {

constexpr int64_t kMergeKernelMaxSeqs = 16;

int64_t kv4_partial_bytes(int sms) { return 2LL * sms * kPartFloats * 4; }

void ensure_smem(const void* kern, int smem) {
  static std::mutex mu;
  static std::unordered_map<const void*, int> done[64];
  int dev = 0;
  Q36_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  auto& m = done[dev & 63];
  if (m[kern] >= smem) return;
  Q36_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  m[kern] = smem;
}

template <int G>
void launch_merge(cudaStream_t st, int num_seqs, int max_items, __nv_bfloat16* out, const float* part,
                  const int32_t* unit_info, const int32_t* rows) {
  const size_t smem = 4 * (2 * ((static_cast<size_t>(max_items) + 1) / 2 * 2) + 2 * kMergeStage);
  Q36_CUDA_CHECK(q36_attn::launch(attn_kv4_merge_kernel<G>, dim3(num_seqs, kNumKvHeads * kGroup, G),
                                  dim3(kMergeThreads), smem, st,  true, out, part, unit_info, rows, max_items));
}

void tp4_attn_decode_kv4(const at::Tensor& out, const at::Tensor& q, const at::Tensor& kv_cache, int64_t page_bytes,
                         const at::Tensor& page_table, const at::Tensor& kv_lens, const at::Tensor& rows,
                         int64_t num_seqs, const at::Tensor& workspace, bool pdl) {
  if (num_seqs <= 0) return;
  TORCH_CHECK(num_seqs <= Q36K_ATTN_MAX_SEQS, "at most ", Q36K_ATTN_MAX_SEQS, " sequences");
  TORCH_CHECK(page_bytes >= (kNumKvHeads * Q36K_ATTN_KV4_HEAD_BYTES) && page_bytes % 16 == 0,
              "page_bytes >= ", kNumKvHeads * Q36K_ATTN_KV4_HEAD_BYTES, ", 16-B multiple");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && q.element_size() == 1 && q.is_contiguous(), "out bf16, q e4m3");
  TORCH_CHECK(out.dim() == 2 ? out.stride(0) == Q36K_ATTN_OUT_DIM && out.stride(1) == 1 : out.is_contiguous(),
              "out [T, 1024] dense");
  const at::cuda::OptionalCUDAGuard guard(q.device());
  const int sms = q36_ops::sm_count(q);
  TORCH_CHECK(sms <= kMaxSms, "at most ", kMaxSms, " SMs");
  const int64_t need = static_cast<int64_t>(kScratchOffset) + kv4_partial_bytes(sms) + kUnitInfoBytes;
  TORCH_CHECK(workspace.nbytes() >= static_cast<size_t>(need), "tp4_attn_decode_kv4 workspace: ", need, " B needed");
  uint8_t* ws = q36_attn::u8m(workspace);
  int groups = 0;
  if (num_seqs <= kMergeKernelMaxSeqs) {
    for (int g = 1; g <= 8; g *= 2) {
      groups = g;
      if (num_seqs * kNumKvHeads * kGroup * g >= sms) break;
    }
  }
  float* part = reinterpret_cast<float*>(ws + kScratchOffset);
  int32_t* ctr = reinterpret_cast<int32_t*>(ws + Q36K_ATTN_KV4_COUNTER_OFFSET);
  int32_t* unit_info = groups ? reinterpret_cast<int32_t*>(ws + kScratchOffset + kv4_partial_bytes(sms)) : nullptr;
  auto* out_p = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const cudaStream_t st = q36_ops::stream_for(q);
  ensure_smem(reinterpret_cast<const void*>(attn_kv4_decode_kernel), static_cast<int>(kSmBytes));
  Q36_CUDA_CHECK(q36_attn::launch(attn_kv4_decode_kernel, dim3(sms), dim3(kThreads), kSmBytes, st, pdl, out_p, part,
                                  ctr, unit_info, q36_attn::u8(q), q36_attn::u8(kv_cache), page_bytes,
                                  page_table.data_ptr<int32_t>(), page_table.stride(0), kv_lens.data_ptr<int32_t>(),
                                  rows.data_ptr<int32_t>(), static_cast<int>(num_seqs)));
  if (!groups) return;
  const int max_items = sms + 1;
  const int ns = static_cast<int>(num_seqs);
  const int32_t* r = rows.data_ptr<int32_t>();
  switch (groups) {
    case 1: launch_merge<1>(st, ns, max_items, out_p, part, unit_info, r); break;
    case 2: launch_merge<2>(st, ns, max_items, out_p, part, unit_info, r); break;
    case 4: launch_merge<4>(st, ns, max_items, out_p, part, unit_info, r); break;
    default: launch_merge<8>(st, ns, max_items, out_p, part, unit_info, r); break;
  }
}

}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("tp4_attn_decode_kv4", &q36_ops::tp4_kv4::tp4_attn_decode_kv4); }
