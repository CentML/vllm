// SPDX-License-Identifier: Apache-2.0

#include "attn_common.cuh"
#include <mutex>
#include "dl_internal.cuh"
#include "attn/attn_dl.cu"

namespace {

CUtensorMap pool_map(const at::Tensor& cache, int row_chunks, int box_chunks) {
  const void* ptr = cache.data_ptr();
  const int64_t pages = cache.size(0);
  const int64_t s0 = q36_attn::byte_stride(cache, 0);
  const int64_t s1 = q36_attn::byte_stride(cache, 1);
  struct Entry {
    const void* ptr;
    int64_t pages, s0, s1;
    int row_chunks, box_chunks;
    CUtensorMap map;
  };
  static constexpr int kCap = 64;
  static Entry cache_tbl[kCap];
  static int cache_len = 0;
  static std::mutex cache_mu;
  {
    std::lock_guard<std::mutex> lk(cache_mu);
    for (int i = 0; i < cache_len; ++i) {
      const auto& e = cache_tbl[i];
      if (e.ptr == ptr && e.pages == pages && e.s0 == s0 && e.s1 == s1 && e.row_chunks == row_chunks &&
          e.box_chunks == box_chunks) {
        return e.map;
      }
    }
  }
  TORCH_CHECK(cache.dim() == 4 && cache.size(1) == kNumKvHeads && cache.size(2) == kPageSize &&
                  cache.size(3) * cache.element_size() == 128 * row_chunks && cache.stride(3) == 1,
              "kv cache [pages, 2, 128, ", 128 * row_chunks, " B]");
  const int64_t row_bytes = q36_attn::byte_stride(cache, 2);
  TORCH_CHECK(row_bytes == 128 * row_chunks, "token rows must be dense");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % 128 == 0, "kv cache 128-B aligned");
  CUtensorMap map{};
  const cuuint64_t dims[5] = {128, static_cast<cuuint64_t>(kPageSize), static_cast<cuuint64_t>(row_chunks),
                              static_cast<cuuint64_t>(kNumKvHeads), static_cast<cuuint64_t>(pages)};
  const cuuint64_t strides[4] = {static_cast<cuuint64_t>(row_bytes), 128, static_cast<cuuint64_t>(s1),
                                 static_cast<cuuint64_t>(s0)};
  const cuuint32_t box[5] = {128, static_cast<cuuint32_t>(kPageSize), static_cast<cuuint32_t>(box_chunks), 1, 1};
  const cuuint32_t es[5] = {1, 1, 1, 1, 1};
  const CUresult rc = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, const_cast<void*>(ptr), dims,
                                             strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "cuTensorMapEncodeTiled(kv pool): ", static_cast<int>(rc));
  {
    std::lock_guard<std::mutex> lk(cache_mu);
    for (int i = 0; i < cache_len; ++i) {
      const auto& e = cache_tbl[i];
      if (e.ptr == ptr && e.pages == pages && e.s0 == s0 && e.s1 == s1 && e.row_chunks == row_chunks &&
          e.box_chunks == box_chunks) {
        return e.map;
      }
    }
    if (cache_len < kCap) {
      cache_tbl[cache_len++] = Entry{ptr, pages, s0, s1, row_chunks, box_chunks, map};
    }
  }
  return map;
}

int64_t dl_partial_bytes(int64_t num_seqs, int64_t chunks_per_sm, int64_t sms) {
  return (chunks_per_sm * sms + 4 * num_seqs) * static_cast<int64_t>(kSlotFloats) * 4;
}

void attn_decode_dl(const at::Tensor& out, const at::Tensor& q, const at::Tensor& kv_cache,
                    const std::optional<at::Tensor>& v4, const at::Tensor& page_table, const at::Tensor& kv_lens,
                    const at::Tensor& cu_q, const std::optional<at::Tensor>& sm_die, const at::Tensor& workspace,
                    int64_t num_seqs, int64_t max_q_len, int64_t die_split, int64_t stripe, int64_t chunks_per_sm,
                    bool steal, double softmax_scale, bool k_only, int64_t v4_page_bytes, bool pdl,
                    bool const_stripe) {
  if (num_seqs <= 0) return;
  TORCH_CHECK(num_seqs <= Q36K_ATTN_MAX_SEQS, "at most ", Q36K_ATTN_MAX_SEQS, " sequences");
  TORCH_CHECK(max_q_len >= 1 && max_q_len <= kMaxQ, "max_q_len in 1..", kMaxQ);
  TORCH_CHECK(chunks_per_sm >= 1 && chunks_per_sm <= 4 && stripe >= 1 && die_split >= 0, "chunks/stripe/die_split");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.stride(-1) == 1, "out bf16 rows");
  TORCH_CHECK(out.dim() == 2 ? out.stride(0) == Q36K_ATTN_OUT_DIM : out.is_contiguous(), "out [T, 4096] dense");
  TORCH_CHECK(q.element_size() == 1 && q.is_contiguous(), "q e4m3 [T, 16, 256]");
  TORCH_CHECK(page_table.scalar_type() == at::kInt && page_table.stride(-1) == 1, "page_table int32 rows");
  TORCH_CHECK(kv_lens.scalar_type() == at::kInt && cu_q.scalar_type() == at::kInt, "kv_lens / cu_q int32");
  TORCH_CHECK(!(k_only && !v4), "k_only (single store) needs the side pool v4");
  const at::cuda::OptionalCUDAGuard guard(q.device());
  const int sms = q36_ops::sm_count(q);
  TORCH_CHECK(sms <= Q36K_DIE_MAX_SMS, "at most ", Q36K_DIE_MAX_SMS, " SMs");
  const int64_t need = static_cast<int64_t>(kScratchOffset) + dl_partial_bytes(num_seqs, chunks_per_sm, sms);
  TORCH_CHECK(workspace.nbytes() >= static_cast<size_t>(need), "decode_dl workspace: ", need, " bytes needed");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 256 == 0, "workspace 256-B aligned");
  if (v4) TORCH_CHECK(reinterpret_cast<uintptr_t>(v4->data_ptr()) % 128 == 0, "v4 128-B aligned");
  if (v4_page_bytes <= 0) v4_page_bytes = Q36K_ATTN_V4PT_PAGE_BYTES;
  TORCH_CHECK(v4_page_bytes >= Q36K_ATTN_V4PT_PAGE_BYTES && v4_page_bytes % 128 == 0,
              "FP4-V pages >= 33792 B, 128-B multiple");

  const CUtensorMap map = pool_map(kv_cache, k_only ? 2 : 4, 2);
  Params prm{};
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.q = q36_attn::u8(q);
  prm.page_table = page_table.data_ptr<int32_t>();
  prm.pt_stride = page_table.stride(0);
  prm.kv_lens = kv_lens.data_ptr<int32_t>();
  prm.cu_q = cu_q.data_ptr<int32_t>();
  prm.sm_die = sm_die ? q36_attn::u8(*sm_die) : nullptr;
  prm.part = reinterpret_cast<float*>(q36_attn::u8m(workspace) + kScratchOffset);
  prm.ctr = reinterpret_cast<uint32_t*>(q36_attn::u8m(workspace) + kCtrOffset);
  prm.trace = nullptr;
  prm.scale_log2 = static_cast<float>(softmax_scale) * 1.4426950408889634f;
  prm.num_seqs = static_cast<int>(num_seqs);
  prm.chunks_per_sm = static_cast<int>(chunks_per_sm);
  prm.steal = steal ? 1 : 0;
  prm.die_split = static_cast<int>(die_split);
  prm.v4 = v4 ? q36_attn::u8(*v4) : nullptr;
  prm.slots = nullptr;
  prm.win_pt = nullptr;
  prm.stripe = static_cast<int>(stripe);
  prm.v4_page_bytes = v4_page_bytes;
  const cudaStream_t st = q36_ops::stream_for(q);

  const int w = const_stripe ? static_cast<int>(stripe) : 0;
  if (v4) {
    auto* k = w == 12 ? attn_dl_kernel<false, false, true, 12>
              : w == 9 ? attn_dl_kernel<false, false, true, 9>
              : w == 1 ? attn_dl_kernel<false, false, true, 1>
                       : attn_dl_kernel<false, false, true, 0>;
    if (w == 12) Q36_MAX_SMEM_ONCE((attn_dl_kernel<false, false, true, 12>), kSmBytesV4);
    else if (w == 9) Q36_MAX_SMEM_ONCE((attn_dl_kernel<false, false, true, 9>), kSmBytesV4);
    else if (w == 1) Q36_MAX_SMEM_ONCE((attn_dl_kernel<false, false, true, 1>), kSmBytesV4);
    else Q36_MAX_SMEM_ONCE((attn_dl_kernel<false, false, true, 0>), kSmBytesV4);
    Q36_CUDA_CHECK(q36_attn::launch(k, dim3(sms), dim3(kThreadsV4), kSmBytesV4, st, pdl, map, map, map, prm));
  } else {
    auto* k = w == 9 ? attn_dl_kernel<false, false, false, 9>
              : w == 1 ? attn_dl_kernel<false, false, false, 1>
                       : attn_dl_kernel<false, false, false, 0>;
    if (w == 9) Q36_MAX_SMEM_ONCE((attn_dl_kernel<false, false, false, 9>), kSmBytes);
    else if (w == 1) Q36_MAX_SMEM_ONCE((attn_dl_kernel<false, false, false, 1>), kSmBytes);
    else Q36_MAX_SMEM_ONCE((attn_dl_kernel<false, false, false, 0>), kSmBytes);
    Q36_CUDA_CHECK(q36_attn::launch(k, dim3(sms), dim3(kThreads), kSmBytes, st, pdl, map, map, map, prm));
  }
}

}

namespace q36_attn {
void launch_decode_dl_impl(const at::Tensor& out, const at::Tensor& q, const at::Tensor& kv_cache,
                           const std::optional<at::Tensor>& v4, const at::Tensor& page_table,
                           const at::Tensor& kv_lens, const at::Tensor& cu_q,
                           const std::optional<at::Tensor>& sm_die, const at::Tensor& workspace, int64_t num_seqs,
                           int64_t max_q_len, int64_t die_split, int64_t stripe, int64_t chunks_per_sm, bool steal,
                           double softmax_scale, bool k_only, int64_t v4_page_bytes, bool pdl, bool const_stripe) {
  attn_decode_dl(out, q, kv_cache, v4, page_table, kv_lens, cu_q, sm_die, workspace, num_seqs, max_q_len, die_split,
                 stripe, chunks_per_sm, steal, softmax_scale, k_only, v4_page_bytes, pdl, const_stripe);
}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("attn_decode_dl", &attn_decode_dl); }
