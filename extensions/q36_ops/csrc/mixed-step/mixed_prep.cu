// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"

namespace {

constexpr int64_t kPadSlot = -1;
constexpr int kMaxGroups = 64;
constexpr int kThreads = 256;

struct MixedPrepArgs {

  const int64_t* idx;
  const int32_t* qsl;
  const int32_t* cu;
  int n;
  int num_bt_rows;
  int num_tokens;
  int num_tokens_padded;
  int max_num_reqs;
  int64_t max_num_tokens;
  int has_prefill;

  const int32_t* num_computed;
  const int32_t* prefill_len;
  const int32_t* all_tokens;
  int64_t all_tokens_stride;
  const int64_t* last_sampled;
  int64_t last_sampled_stride;
  const int64_t* draft_tokens;
  int64_t draft_stride;
  int32_t* next_prefill;
  int64_t next_prefill_stride;
  int num_lookahead;

  int32_t* query_start_loc;
  int64_t* positions;
  int32_t* seq_lens;
  int32_t* input_ids;
  bool* is_padding;
  int64_t* expanded_idx;
  int32_t* expanded_pos;
  int64_t* logits_indices;

  int num_groups;
  const uint64_t* src_bt;
  const uint64_t* dst_bt;
  const int64_t* bt_strides;
  const int32_t* num_blocks;
  int64_t num_blocks_stride;
  const int32_t* block_sizes;
  const bool* slot_enabled;
  int64_t* slot_mappings;
  int64_t slot_stride;

  int64_t* rope_positions;
  int64_t rope_stride;
  int rope_dims;
  const int32_t* rope_prefill_positions;
  int64_t rope_prefill_stride0;
  int64_t rope_prefill_stride1;
  const int32_t* rope_delta;
  const int32_t* rope_text_only;
};

__device__ __forceinline__ int find_row(const int32_t* qsl, int n, int t) {

  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (qsl[mid] <= t) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

__device__ __forceinline__ void token_work(const MixedPrepArgs& a, int t) {
  const int i = find_row(a.qsl, a.n, t);
  const int q0 = a.qsl[i];
  const int q1 = a.qsl[i + 1];
  const int j = t - q0;
  const int qlen = q1 - q0;
  const int64_t r = a.idx[i];
  const int32_t nc = a.num_computed[r];
  const int32_t prefill = a.prefill_len[r];
  const int64_t pos = static_cast<int64_t>(nc) + j;
  a.positions[t] = pos;

  const int nlog = a.cu[i + 1] - a.cu[i];
  const int ndraft = nlog - 1;
  const int32_t seq_len = nc + qlen;
  bool write = false;
  int32_t v = 0;
  if (a.has_prefill && nc < prefill) {
    v = a.all_tokens[r * a.all_tokens_stride + pos];
    write = true;
  }
  if (seq_len > prefill) {
    if (ndraft > 0 && j >= qlen - ndraft) {
      v = static_cast<int32_t>(a.draft_tokens[r * a.draft_stride + (j - (qlen - ndraft))]);
      write = true;
    } else if (j == qlen - nlog && seq_len - nlog >= prefill) {
      v = static_cast<int32_t>(a.last_sampled[r * a.last_sampled_stride]);
      write = true;
    }
  }
  if (write) a.input_ids[t] = v;

  for (int g = 0; g < a.num_groups; ++g) {
    const int64_t bs = a.block_sizes[g];
    int64_t slot = kPadSlot;
    if (a.slot_enabled[g] && r >= 0) {
      const int32_t* src = reinterpret_cast<const int32_t*>(a.src_bt[g]) + r * a.bt_strides[g];
      slot = static_cast<int64_t>(src[pos / bs]) * bs + pos % bs;
    }
    a.slot_mappings[g * a.slot_stride + t] = slot;
  }

  if (a.rope_positions != nullptr) {
    bool is_prefill = nc < prefill;
    if (a.rope_text_only != nullptr) is_prefill = is_prefill && a.rope_text_only[r] == 0;
    const int32_t delta = a.rope_delta[r];
    for (int d = 0; d < a.rope_dims; ++d) {
      const int64_t p =
          is_prefill
              ? static_cast<int64_t>(a.rope_prefill_positions[r * a.rope_prefill_stride0 + d * a.rope_prefill_stride1 + pos])
              : pos + delta;
      a.rope_positions[d * a.rope_stride + t] = p;
    }
  }
  (void)qlen;
}

__device__ __forceinline__ void row_work(const MixedPrepArgs& a, int i) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;
  if (i >= a.n) {
    for (int g = 0; g < a.num_groups; ++g) {
      int32_t* dst = reinterpret_cast<int32_t*>(a.dst_bt[g]) + static_cast<int64_t>(i) * a.bt_strides[g];
      for (int64_t c = tid; c < a.bt_strides[g]; c += blockDim.x) dst[c] = 0;
    }
    return;
  }
  const int64_t r = a.idx[i];
  if (warp == 0) {
    const int32_t nc = a.num_computed[r];
    const int q0 = a.qsl[i];
    const int q1 = a.qsl[i + 1];
    const int qlen = q1 - q0;
    const int c0 = a.cu[i];
    const int nlog = a.cu[i + 1] - c0;
    if (lane == 0) {
      a.seq_lens[i] = nc + qlen;
      a.query_start_loc[i] = q0;
      if (i == a.n - 1) a.query_start_loc[a.n] = q1;
    }
    for (int l = lane; l < nlog; l += 32) {
      a.logits_indices[c0 + l] = static_cast<int64_t>(q1 - nlog + l);
      if (a.expanded_idx != nullptr) {
        a.expanded_idx[c0 + l] = r;
        a.expanded_pos[c0 + l] = l;
      }
    }
  } else if (warp == 1) {

    const int32_t nc = a.num_computed[r];
    const int32_t prefill = a.prefill_len[r];
    if (a.has_prefill && nc < prefill) {
      const int qlen = a.qsl[i + 1] - a.qsl[i];
      for (int la = lane; la < a.num_lookahead; la += 32) {
        const int64_t p = static_cast<int64_t>(nc) + qlen + la;
        a.next_prefill[la * a.next_prefill_stride + r] = p < prefill ? a.all_tokens[r * a.all_tokens_stride + p] : 0;
      }
    }
  } else {

    for (int g = warp - 2; g < a.num_groups; g += nwarps - 2) {
      const int64_t stride = a.bt_strides[g];
      const int32_t nb = a.num_blocks[g * a.num_blocks_stride + r];
      const int32_t* src = reinterpret_cast<const int32_t*>(a.src_bt[g]) + r * stride;
      int32_t* dst = reinterpret_cast<int32_t*>(a.dst_bt[g]) + static_cast<int64_t>(i) * stride;
      for (int c = lane; c < nb; c += 32) dst[c] = src[c];
    }
  }
}

__device__ __forceinline__ void tail_work(const MixedPrepArgs& a, int b, int tail_blocks) {
  const int tid = threadIdx.x;
  const int ntok = a.num_tokens;
  if (b == 0) {
    for (int i = a.n + tid; i < a.max_num_reqs; i += blockDim.x) {
      a.seq_lens[i] = 0;
      a.query_start_loc[i + 1] = ntok;
    }
    if (a.is_padding != nullptr) {
      for (int i = tid; i < a.num_tokens_padded; i += blockDim.x) a.is_padding[i] = i >= ntok;
    }
  }
  const int per_group = tail_blocks / a.num_groups;
  const int g = b % a.num_groups;
  const int c = b / a.num_groups;
  const int64_t tail = a.max_num_tokens - ntok;
  const int64_t chunk = (tail + per_group - 1) / per_group;
  const int64_t lo = ntok + c * chunk;
  const int64_t hi = min(lo + chunk, a.max_num_tokens);
  int64_t* row = a.slot_mappings + g * a.slot_stride;
  for (int64_t i = lo + tid; i < hi; i += blockDim.x) row[i] = kPadSlot;
}

__global__ void __launch_bounds__(kThreads) mixed_prep_kernel(const MixedPrepArgs a, int tok_blocks, int row_blocks) {
  const int b = blockIdx.x;
  if (b < tok_blocks) {
    const int t = b * kThreads + threadIdx.x;
    if (t < a.num_tokens) token_work(a, t);
  } else if (b < tok_blocks + row_blocks) {
    row_work(a, b - tok_blocks);
  } else {
    tail_work(a, b - tok_blocks - row_blocks, gridDim.x - tok_blocks - row_blocks);
  }
}

void host_mixed_prep(const at::Tensor& idx, const at::Tensor& qsl, const at::Tensor& cu, int64_t n, int64_t num_bt_rows,
                     int64_t num_tokens, int64_t num_tokens_padded, bool has_prefill, const at::Tensor& num_computed,
                     const at::Tensor& prefill_len, const at::Tensor& all_tokens, const at::Tensor& last_sampled,
                     const at::Tensor& draft_tokens, at::Tensor& next_prefill, at::Tensor& query_start_loc,
                     at::Tensor& positions, at::Tensor& seq_lens, at::Tensor& input_ids,
                     const std::optional<at::Tensor>& is_padding, const std::optional<at::Tensor>& expanded_idx,
                     const std::optional<at::Tensor>& expanded_pos, at::Tensor& logits_indices,
                     const at::Tensor& src_bt_ptrs, const at::Tensor& dst_bt_ptrs, const at::Tensor& bt_strides,
                     const at::Tensor& num_blocks, const at::Tensor& block_sizes, const at::Tensor& slot_enabled,
                     at::Tensor& slot_mappings, const std::optional<at::Tensor>& rope_positions,
                     const std::optional<at::Tensor>& rope_prefill_positions,
                     const std::optional<at::Tensor>& rope_delta, const std::optional<at::Tensor>& rope_text_only) {
  TORCH_CHECK(n >= 1, "host_mixed_prep: no rows");
  Q36_CHECK_DTYPE(idx, at::kLong);
  Q36_CHECK_DTYPE(qsl, at::kInt);
  Q36_CHECK_DTYPE(cu, at::kInt);
  Q36_CHECK_DTYPE(num_computed, at::kInt);
  Q36_CHECK_DTYPE(prefill_len, at::kInt);
  Q36_CHECK_DTYPE(all_tokens, at::kInt);
  Q36_CHECK_DTYPE(last_sampled, at::kLong);
  Q36_CHECK_DTYPE(draft_tokens, at::kLong);
  Q36_CHECK_DTYPE(next_prefill, at::kInt);
  Q36_CHECK_DTYPE(query_start_loc, at::kInt);
  Q36_CHECK_DTYPE(positions, at::kLong);
  Q36_CHECK_DTYPE(seq_lens, at::kInt);
  Q36_CHECK_DTYPE(input_ids, at::kInt);
  Q36_CHECK_DTYPE(logits_indices, at::kLong);
  Q36_CHECK_DTYPE(num_blocks, at::kInt);
  Q36_CHECK_DTYPE(block_sizes, at::kInt);
  Q36_CHECK_DTYPE(slot_enabled, at::kBool);
  Q36_CHECK_DTYPE(slot_mappings, at::kLong);
  Q36_CHECK_DTYPE(bt_strides, at::kLong);
  TORCH_CHECK(idx.numel() >= n && qsl.numel() >= n + 1 && cu.numel() >= n + 1, "step arrays shorter than n");
  TORCH_CHECK(expanded_idx.has_value() == expanded_pos.has_value(), "expanded idx / pos: both or neither");
  const int64_t G = src_bt_ptrs.numel();
  TORCH_CHECK(G >= 1 && G <= kMaxGroups && dst_bt_ptrs.numel() == G && bt_strides.numel() == G &&
                  block_sizes.numel() == G && slot_enabled.numel() == G && slot_mappings.size(0) == G,
              "inconsistent KV cache group tables");
  TORCH_CHECK(num_tokens >= 0 && num_tokens <= num_tokens_padded && num_tokens_padded <= positions.numel(),
              "bad num_tokens / num_tokens_padded");
  TORCH_CHECK(slot_mappings.stride(1) == 1 && seq_lens.is_contiguous() && query_start_loc.is_contiguous() &&
                  all_tokens.stride(1) == 1 && next_prefill.stride(1) == 1,
              "unexpected strides");
  TORCH_CHECK(query_start_loc.numel() == seq_lens.numel() + 1, "query_start_loc must have max_num_reqs + 1 entries");
  TORCH_CHECK(num_tokens <= slot_mappings.size(1), "more tokens than the slot-mapping length");
  const at::cuda::OptionalCUDAGuard guard(idx.device());

  MixedPrepArgs a{};
  a.idx = idx.data_ptr<int64_t>();
  a.qsl = qsl.data_ptr<int32_t>();
  a.cu = cu.data_ptr<int32_t>();
  a.n = static_cast<int>(n);
  a.num_bt_rows = static_cast<int>(std::max<int64_t>(num_bt_rows, n));
  a.num_tokens = static_cast<int>(num_tokens);
  a.num_tokens_padded = static_cast<int>(num_tokens_padded);
  a.max_num_reqs = static_cast<int>(seq_lens.numel());
  a.max_num_tokens = slot_mappings.size(1);
  a.has_prefill = has_prefill ? 1 : 0;
  a.num_computed = num_computed.data_ptr<int32_t>();
  a.prefill_len = prefill_len.data_ptr<int32_t>();
  a.all_tokens = all_tokens.data_ptr<int32_t>();
  a.all_tokens_stride = all_tokens.stride(0);
  a.last_sampled = last_sampled.data_ptr<int64_t>();
  a.last_sampled_stride = last_sampled.stride(0);
  a.draft_tokens = draft_tokens.data_ptr<int64_t>();
  a.draft_stride = draft_tokens.dim() > 1 ? draft_tokens.stride(0) : 0;
  a.next_prefill = next_prefill.data_ptr<int32_t>();
  a.next_prefill_stride = next_prefill.stride(0);
  a.num_lookahead = static_cast<int>(next_prefill.size(0));
  a.query_start_loc = query_start_loc.data_ptr<int32_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.seq_lens = seq_lens.data_ptr<int32_t>();
  a.input_ids = input_ids.data_ptr<int32_t>();
  a.is_padding = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  if (expanded_idx.has_value()) {
    Q36_CHECK_DTYPE((*expanded_idx), at::kLong);
    Q36_CHECK_DTYPE((*expanded_pos), at::kInt);
    a.expanded_idx = expanded_idx->data_ptr<int64_t>();
    a.expanded_pos = expanded_pos->data_ptr<int32_t>();
  }
  a.logits_indices = logits_indices.data_ptr<int64_t>();
  a.num_groups = static_cast<int>(G);
  a.src_bt = reinterpret_cast<const uint64_t*>(src_bt_ptrs.data_ptr());
  a.dst_bt = reinterpret_cast<const uint64_t*>(dst_bt_ptrs.data_ptr());
  a.bt_strides = bt_strides.data_ptr<int64_t>();
  a.num_blocks = num_blocks.data_ptr<int32_t>();
  a.num_blocks_stride = num_blocks.dim() > 1 ? num_blocks.stride(0) : 0;
  a.block_sizes = block_sizes.data_ptr<int32_t>();
  a.slot_enabled = slot_enabled.data_ptr<bool>();
  a.slot_mappings = slot_mappings.data_ptr<int64_t>();
  a.slot_stride = slot_mappings.stride(0);
  if (rope_positions.has_value()) {
    TORCH_CHECK(rope_prefill_positions.has_value() && rope_delta.has_value(), "M-RoPE needs positions, table, delta");
    Q36_CHECK_DTYPE((*rope_positions), at::kLong);
    Q36_CHECK_DTYPE((*rope_prefill_positions), at::kInt);
    Q36_CHECK_DTYPE((*rope_delta), at::kInt);
    a.rope_positions = rope_positions->data_ptr<int64_t>();
    a.rope_stride = rope_positions->stride(0);
    a.rope_dims = static_cast<int>(rope_positions->size(0));
    a.rope_prefill_positions = rope_prefill_positions->data_ptr<int32_t>();
    a.rope_prefill_stride1 = rope_prefill_positions->size(1);
    a.rope_prefill_stride0 = a.rope_prefill_stride1 * a.rope_dims;
    a.rope_delta = rope_delta->data_ptr<int32_t>();
    if (rope_text_only.has_value()) {
      Q36_CHECK_DTYPE((*rope_text_only), at::kInt);
      a.rope_text_only = rope_text_only->data_ptr<int32_t>();
    }
  }
  const int tok_blocks = static_cast<int>((num_tokens + kThreads - 1) / kThreads);
  const int row_blocks = a.num_bt_rows;
  const int64_t slot_tail = a.max_num_tokens - num_tokens;
  const int per_group = static_cast<int>(std::min<int64_t>(std::max<int64_t>((slot_tail + 2047) / 2048, 1), 64));
  const int tail_blocks = per_group * static_cast<int>(G);
  mixed_prep_kernel<<<tok_blocks + row_blocks + tail_blocks, kThreads, 0, q36_ops::stream_for(idx)>>>(a, tok_blocks,
                                                                                                       row_blocks);
  Q36_CUDA_CHECK(cudaGetLastError());
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "host_mixed_prep(Tensor idx, Tensor qsl, Tensor cu, int n, int num_bt_rows, int num_tokens, "
      "int num_tokens_padded, bool has_prefill, Tensor num_computed, Tensor prefill_len, Tensor all_tokens, Tensor last_sampled, "
      "Tensor draft_tokens, Tensor(a!) next_prefill, Tensor(b!) query_start_loc, Tensor(c!) positions, "
      "Tensor(d!) seq_lens, Tensor(e!) input_ids, Tensor(f!)? is_padding, Tensor(g!)? expanded_idx, "
      "Tensor(h!)? expanded_pos, Tensor(i!) logits_indices, Tensor src_bt_ptrs, Tensor dst_bt_ptrs, "
      "Tensor bt_strides, Tensor num_blocks, Tensor block_sizes, Tensor slot_enabled, Tensor(j!) slot_mappings, "
      "Tensor(k!)? rope_positions, Tensor? rope_prefill_positions, Tensor? rope_delta, Tensor? rope_text_only) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) { m.impl("host_mixed_prep", &host_mixed_prep); }
