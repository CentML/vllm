// SPDX-License-Identifier: Apache-2.0

#include "q36_ops/common.h"
#include "graph_prep.cuh"

namespace {

constexpr int64_t kPadSlot = -1;
constexpr int kMaxGroups = 64;

struct PrepArgs {

  const int64_t* idx;
  int n;
  int q;
  int k;
  int num_bt_rows;
  int num_tokens_padded;
  int max_num_reqs;
  int64_t max_num_tokens;

  const int32_t* num_computed;
  const int32_t* prefill_len;
  const int64_t* last_sampled;
  int64_t last_sampled_stride;
  const int64_t* draft_tokens;
  int64_t draft_stride;

  int32_t* query_start_loc;
  int64_t* positions;
  int32_t* seq_lens;
  int32_t* input_ids;
  bool* is_padding;
  int32_t* cu_num_logits;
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
};

__device__ __forceinline__ void row_work(const PrepArgs& a, int i) {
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
  const int64_t t0 = static_cast<int64_t>(i) * a.q;
  if (warp == 0) {
    const int32_t nc = a.num_computed[r];
    const int32_t prefill = a.prefill_len[r];
    const int32_t delta = a.rope_positions != nullptr ? a.rope_delta[r] : 0;
    const int32_t seq_len = nc + a.q;
    if (lane == 0) {
      a.query_start_loc[i] = static_cast<int32_t>(t0);
      a.cu_num_logits[i] = static_cast<int32_t>(t0);
      a.seq_lens[i] = seq_len;
      if (i == a.n - 1) {
        a.query_start_loc[a.n] = a.n * a.q;
        a.cu_num_logits[a.n] = a.n * a.q;
      }
    }
    for (int j = lane; j < a.q; j += 32) {
      const int64_t t = t0 + j;
      const int64_t pos = static_cast<int64_t>(nc) + j;
      a.positions[t] = pos;
      a.expanded_idx[t] = r;
      a.expanded_pos[t] = j;
      a.logits_indices[t] = t;

      if (seq_len > prefill) {
        if (j == 0) {
          if (nc >= prefill) a.input_ids[t] = static_cast<int32_t>(a.last_sampled[r * a.last_sampled_stride]);
        } else {
          a.input_ids[t] = static_cast<int32_t>(a.draft_tokens[r * a.draft_stride + (j - 1)]);
        }
      }

      if (a.rope_positions != nullptr) {
        const bool is_prefill = nc < prefill;
        for (int d = 0; d < a.rope_dims; ++d) {
          const int64_t p =
              is_prefill ? static_cast<int64_t>(
                               a.rope_prefill_positions[r * a.rope_prefill_stride0 + d * a.rope_prefill_stride1 + pos])
                         : pos + delta;
          a.rope_positions[d * a.rope_stride + t] = p;
        }
      }
    }
  } else if (warp == 1) {

    const int32_t nc = a.num_computed[r];
    for (int e = lane; e < a.num_groups * a.q; e += 32) {
      const int g = e / a.q;
      const int j = e - g * a.q;
      const int64_t pos = static_cast<int64_t>(nc) + j;
      const int64_t bs = a.block_sizes[g];
      int64_t slot = kPadSlot;
      if (a.slot_enabled[g] && r >= 0) {
        const int32_t* src = reinterpret_cast<const int32_t*>(a.src_bt[g]) + r * a.bt_strides[g];
        slot = static_cast<int64_t>(src[pos / bs]) * bs + pos % bs;
      }
      a.slot_mappings[g * a.slot_stride + t0 + j] = slot;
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

__device__ __forceinline__ void tail_work(const PrepArgs& a, int b, int tail_blocks) {
  const int tid = threadIdx.x;
  const int ntok = a.n * a.q;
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

__global__ void __launch_bounds__(256) decode_prep_kernel(const PrepArgs a, int num_row_blocks) {
  if (static_cast<int>(blockIdx.x) < num_row_blocks) {
    row_work(a, blockIdx.x);
  } else {
    tail_work(a, blockIdx.x - num_row_blocks, gridDim.x - num_row_blocks);
  }
}

template <typename T>
T* opt_ptr(const std::optional<at::Tensor>& t) {
  return t.has_value() ? t->data_ptr<T>() : nullptr;
}

void host_decode_prep(const at::Tensor& idx, int64_t n, int64_t q, int64_t num_bt_rows, int64_t num_tokens_padded,
                      const at::Tensor& num_computed, const at::Tensor& prefill_len, const at::Tensor& last_sampled,
                      const at::Tensor& draft_tokens, at::Tensor& query_start_loc, at::Tensor& positions,
                      at::Tensor& seq_lens, at::Tensor& input_ids, const std::optional<at::Tensor>& is_padding,
                      at::Tensor& cu_num_logits, at::Tensor& expanded_idx, at::Tensor& expanded_pos,
                      at::Tensor& logits_indices, const at::Tensor& src_bt_ptrs, const at::Tensor& dst_bt_ptrs,
                      const at::Tensor& bt_strides, const at::Tensor& num_blocks, const at::Tensor& block_sizes,
                      const at::Tensor& slot_enabled, at::Tensor& slot_mappings,
                      const std::optional<at::Tensor>& rope_positions,
                      const std::optional<at::Tensor>& rope_prefill_positions,
                      const std::optional<at::Tensor>& rope_delta) {
  TORCH_CHECK(n >= 1 && q >= 1 && q <= 256, "host_decode_prep: bad n / q");
  Q36_CHECK_DTYPE(idx, at::kLong);
  Q36_CHECK_DTYPE(num_computed, at::kInt);
  Q36_CHECK_DTYPE(prefill_len, at::kInt);
  Q36_CHECK_DTYPE(last_sampled, at::kLong);
  Q36_CHECK_DTYPE(draft_tokens, at::kLong);
  Q36_CHECK_DTYPE(query_start_loc, at::kInt);
  Q36_CHECK_DTYPE(positions, at::kLong);
  Q36_CHECK_DTYPE(seq_lens, at::kInt);
  Q36_CHECK_DTYPE(input_ids, at::kInt);
  Q36_CHECK_DTYPE(cu_num_logits, at::kInt);
  Q36_CHECK_DTYPE(expanded_idx, at::kLong);
  Q36_CHECK_DTYPE(expanded_pos, at::kInt);
  Q36_CHECK_DTYPE(logits_indices, at::kLong);
  Q36_CHECK_DTYPE(num_blocks, at::kInt);
  Q36_CHECK_DTYPE(block_sizes, at::kInt);
  Q36_CHECK_DTYPE(slot_enabled, at::kBool);
  Q36_CHECK_DTYPE(slot_mappings, at::kLong);
  Q36_CHECK_DTYPE(bt_strides, at::kLong);
  TORCH_CHECK(idx.numel() >= n, "idx shorter than n");
  TORCH_CHECK(expanded_idx.numel() >= n * q && expanded_pos.numel() >= n * q && logits_indices.numel() >= n * q,
              "expanded / logits buffers shorter than n * q");
  TORCH_CHECK(cu_num_logits.numel() >= n + 1, "cu_num_logits shorter than n + 1");
  const int64_t G = src_bt_ptrs.numel();
  TORCH_CHECK(G >= 1 && G <= kMaxGroups && dst_bt_ptrs.numel() == G && bt_strides.numel() == G && block_sizes.numel() == G &&
                  slot_enabled.numel() == G && slot_mappings.size(0) == G,
              "inconsistent KV cache group tables");
  TORCH_CHECK(q - 1 <= draft_tokens.size(1) || q == 1, "more drafts than draft_tokens columns");
  TORCH_CHECK(num_tokens_padded >= n * q && num_tokens_padded <= positions.numel(), "bad num_tokens_padded");
  TORCH_CHECK(slot_mappings.stride(1) == 1 && seq_lens.is_contiguous() && query_start_loc.is_contiguous(),
              "unexpected strides");
  const at::cuda::OptionalCUDAGuard guard(idx.device());

  PrepArgs a{};
  a.idx = idx.data_ptr<int64_t>();
  a.n = static_cast<int>(n);
  a.q = static_cast<int>(q);
  a.k = static_cast<int>(q - 1);
  a.num_bt_rows = static_cast<int>(std::max<int64_t>(num_bt_rows, n));
  a.num_tokens_padded = static_cast<int>(num_tokens_padded);
  a.max_num_reqs = static_cast<int>(seq_lens.numel());
  TORCH_CHECK(query_start_loc.numel() == seq_lens.numel() + 1, "query_start_loc must have max_num_reqs + 1 entries");
  a.max_num_tokens = slot_mappings.size(1);
  a.num_computed = num_computed.data_ptr<int32_t>();
  a.prefill_len = prefill_len.data_ptr<int32_t>();
  a.last_sampled = last_sampled.data_ptr<int64_t>();
  a.last_sampled_stride = last_sampled.stride(0);
  a.draft_tokens = draft_tokens.data_ptr<int64_t>();
  a.draft_stride = draft_tokens.dim() > 1 ? draft_tokens.stride(0) : 0;
  a.query_start_loc = query_start_loc.data_ptr<int32_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.seq_lens = seq_lens.data_ptr<int32_t>();
  a.input_ids = input_ids.data_ptr<int32_t>();
  a.is_padding = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  a.cu_num_logits = cu_num_logits.data_ptr<int32_t>();
  a.expanded_idx = expanded_idx.data_ptr<int64_t>();
  a.expanded_pos = expanded_pos.data_ptr<int32_t>();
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
    TORCH_CHECK(rope_prefill_positions.has_value() && rope_delta.has_value(), "M-RoPE needs all three tensors");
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
  }

  const int64_t slot_tail = a.max_num_tokens - n * q;
  TORCH_CHECK(slot_tail >= 0, "n * q exceeds the slot-mapping length");
  const int per_group = static_cast<int>(std::min<int64_t>(std::max<int64_t>((slot_tail + 2047) / 2048, 1), 64));
  const int tail_blocks = per_group * static_cast<int>(G);
  const int row_blocks = a.num_bt_rows;
  decode_prep_kernel<<<row_blocks + tail_blocks, 256, 0, q36_ops::stream_for(idx)>>>(a, row_blocks);
  Q36_CUDA_CHECK(cudaGetLastError());
}

void host_graph_prep(const at::Tensor& idx_cpu, int64_t n, int64_t q, const at::Tensor& num_computed,
                     const at::Tensor& prefill_len, const at::Tensor& last_sampled, const at::Tensor& draft_tokens,
                     at::Tensor& positions, at::Tensor& seq_lens, at::Tensor& input_ids, const at::Tensor& src_bt_ptrs,
                     const at::Tensor& bt_strides, const at::Tensor& block_sizes, const at::Tensor& slot_enabled,
                     at::Tensor& slot_mappings, const std::optional<at::Tensor>& rope_positions,
                     const std::optional<at::Tensor>& rope_prefill_positions,
                     const std::optional<at::Tensor>& rope_delta, const std::optional<at::Tensor>& num_accepted,
                     const std::optional<at::Tensor>& src_off, const std::optional<at::Tensor>& state_idx,
                     const std::optional<at::Tensor>& src_col, const std::optional<at::Tensor>& acc_batch,
                     at::TensorList builder_acc, const std::optional<at::Tensor>& cap_idx,
                     const std::optional<at::Tensor>& cap_exp_idx) {
  namespace gp = q36_graph_prep;
  const at::cuda::OptionalCUDAGuard guard(num_computed.device());
  const gp::Args a = gp::make_args(idx_cpu, n, q, num_computed, prefill_len, last_sampled, draft_tokens, positions,
                                   seq_lens, input_ids, src_bt_ptrs, bt_strides, block_sizes, slot_enabled,
                                   slot_mappings, rope_positions, rope_prefill_positions, rope_delta, num_accepted,
                                   src_off, state_idx, src_col, acc_batch, builder_acc, cap_idx, cap_exp_idx);
  gp::graph_prep_kernel<<<static_cast<int>(n), 64, 0, q36_ops::stream_for(num_computed)>>>(a);
  Q36_CUDA_CHECK(cudaGetLastError());
}

namespace v2 {

constexpr int kMaxMamba = 8;
constexpr int kMaxGdn = 8;
constexpr int kMaxKbt = 4;

struct Gdn {
  int32_t* ssi;
  int64_t ssi_w;
  int32_t* slots;
  int aligned_row;
  bool* masks;
  int32_t* tok_idx;
  int32_t* qsl;
  int32_t* rslots;
};

struct Kbt {
  int32_t* kbt;
  int64_t kbt_stride;
  const int32_t* off;
  int bpk;
  int64_t mul;
  int group;
  int64_t cols;
};

struct Args {
  PrepArgs p;
  int32_t idx[q36_graph_prep::kMaxRows];
  int P;

  const int32_t* num_accepted;
  int32_t* src_off;
  const int32_t* state_idx;
  int32_t* src_col;
  int32_t* acc_batch;
  int num_builders;
  int32_t* builder_acc[q36_graph_prep::kMaxBuilders];
  int64_t* cap_idx;

  int32_t* aligned;
  int64_t al_s0, al_s1;
  int num_mamba;
  int mamba_group[kMaxMamba];
  int mamba_bs;
  int num_gdn;
  Gdn gdn[kMaxGdn];
  int dummy_rslot;
  int num_kbt;
  Kbt kbt[kMaxKbt];
};

__global__ void __launch_bounds__(256) graph_prep_v2_kernel(const Args a, int num_row_blocks) {
  if (static_cast<int>(blockIdx.x) >= num_row_blocks) {
    tail_work(a.p, blockIdx.x - num_row_blocks, gridDim.x - num_row_blocks);
    return;
  }
  const int i = blockIdx.x;
  const int tid = threadIdx.x;
  const int n = a.p.n;
  const int q = a.p.q;
  int64_t r = -1;
  if (i < n) {
    r = a.idx[i];
    if (tid == 0) a.cap_idx[i] = r;
    __syncthreads();
  }
  row_work(a.p, i);
  if (i >= a.P) return;
  __syncthreads();
  const int32_t seq = i < n ? a.p.num_computed[r] + q : 0;
  if (tid < a.num_mamba) {
    const int g = a.mamba_group[tid];
    int32_t c = (seq - 1) / a.mamba_bs;
    c = c > 0 ? c : 0;
    const int32_t* row = reinterpret_cast<const int32_t*>(a.p.dst_bt[g]) + static_cast<int64_t>(i) * a.p.bt_strides[g];
    a.aligned[tid * a.al_s0 + static_cast<int64_t>(i) * a.al_s1] = row[c];
  }
  if (tid == 32 && i < n && a.num_accepted != nullptr) {
    const int32_t na = a.num_accepted[r];
    if (a.src_off != nullptr) {
      a.src_off[r] = na - 1 > 0 ? na - 1 : 0;
      a.src_col[r] = a.state_idx[r];
    }
  }
  if (tid == 64) {
    const int32_t acc = (i < n && a.num_accepted != nullptr) ? a.num_accepted[r] : 1;
    if (a.acc_batch != nullptr) a.acc_batch[i] = acc;
    for (int b = 0; b < a.num_builders; ++b) a.builder_acc[b][i] = acc;
  }

  for (int k = 0; k < a.num_kbt; ++k) {
    const Kbt& K = a.kbt[k];
    const int32_t* row = reinterpret_cast<const int32_t*>(a.p.dst_bt[K.group]) + static_cast<int64_t>(i) * a.p.bt_strides[K.group];
    int32_t* out = K.kbt + static_cast<int64_t>(i) * K.kbt_stride;
    const int64_t total = K.cols * K.bpk;
    for (int64_t e = tid; e < total; e += blockDim.x) {
      const int64_t c = e / K.bpk;
      const int o = static_cast<int>(e - c * K.bpk);
      out[e] = static_cast<int32_t>(K.off[o] + static_cast<int64_t>(row[c]) * K.mul);
    }
  }
  __syncthreads();
  for (int b = 0; b < a.num_gdn; ++b) {
    const Gdn& G = a.gdn[b];
    const int32_t v = i < n ? a.aligned[G.aligned_row * a.al_s0 + static_cast<int64_t>(i) * a.al_s1] : 0;
    for (int64_t c = tid; c < G.ssi_w; c += blockDim.x) G.ssi[static_cast<int64_t>(i) * G.ssi_w + c] = v;
    if (tid == 0) {
      if (G.slots != nullptr) G.slots[i] = v;
      if (G.masks != nullptr) G.masks[i] = i < n;
      if (G.rslots != nullptr) G.rslots[i] = i < n ? static_cast<int32_t>(r) : a.dummy_rslot;
      if (G.qsl != nullptr) {
        if (i < n) {
          G.qsl[i] = i * q;
          if (i == n - 1) G.qsl[n] = n * q;
        } else {
          G.qsl[i + 1] = n * q;
        }
      }
    }
    if (G.tok_idx != nullptr && i < n) {
      for (int j = tid; j < q; j += blockDim.x) G.tok_idx[i * q + j] = i * q + j;
    }
  }
}

}

template <typename T>
T* ptr_or_null(const std::optional<at::Tensor>& t, at::ScalarType st) {
  if (!t.has_value()) return nullptr;
  TORCH_CHECK(t->scalar_type() == st && t->is_cuda(), "host_graph_prep_v2: bad optional tensor");
  return t->data_ptr<T>();
}

void host_graph_prep_v2(const at::Tensor& idx_cpu, int64_t n, int64_t q, int64_t num_reqs_padded, int64_t num_bt_rows,
                        int64_t num_tokens_padded, const at::Tensor& num_computed, const at::Tensor& prefill_len,
                        const at::Tensor& last_sampled, const at::Tensor& draft_tokens, at::Tensor& query_start_loc,
                        at::Tensor& positions, at::Tensor& seq_lens, at::Tensor& input_ids,
                        const std::optional<at::Tensor>& is_padding, at::Tensor& scratch_i32, at::Tensor& scratch_i64,
                        at::Tensor& cap_idx, at::Tensor& cap_exp_idx, const at::Tensor& src_bt_ptrs,
                        const at::Tensor& dst_bt_ptrs, const at::Tensor& bt_strides, const at::Tensor& num_blocks,
                        const at::Tensor& block_sizes, const at::Tensor& slot_enabled, at::Tensor& slot_mappings,
                        const std::optional<at::Tensor>& rope_positions,
                        const std::optional<at::Tensor>& rope_prefill_positions,
                        const std::optional<at::Tensor>& rope_delta, const std::optional<at::Tensor>& num_accepted,
                        const std::optional<at::Tensor>& src_off, const std::optional<at::Tensor>& state_idx,
                        const std::optional<at::Tensor>& src_col, const std::optional<at::Tensor>& acc_batch,
                        at::TensorList builder_acc, const std::optional<at::Tensor>& aligned,
                        at::IntArrayRef mamba_groups, int64_t mamba_bs, at::TensorList gdn_ssi,
                        at::TensorList gdn_slots, at::IntArrayRef gdn_aligned_rows, int64_t gdn_build_index,
                        const std::optional<at::Tensor>& spec_masks, const std::optional<at::Tensor>& spec_tok_idx,
                        const std::optional<at::Tensor>& spec_qsl, const std::optional<at::Tensor>& rslots,
                        int64_t dummy_rslot, at::TensorList kbt, at::TensorList kbt_off, at::IntArrayRef kbt_mul,
                        at::IntArrayRef kbt_group, at::IntArrayRef kbt_cols) {
  namespace gp = q36_graph_prep;
  TORCH_CHECK(n >= 1 && n <= gp::kMaxRows && q >= 1 && q <= 32, "host_graph_prep_v2: bad n / q");
  TORCH_CHECK(num_reqs_padded >= n && num_reqs_padded <= seq_lens.numel(), "host_graph_prep_v2: bad padded rows");
  TORCH_CHECK(!idx_cpu.is_cuda() && idx_cpu.scalar_type() == at::kLong && idx_cpu.numel() >= n, "idx must be CPU int64");
  Q36_CHECK_DTYPE(num_computed, at::kInt);
  Q36_CHECK_DTYPE(prefill_len, at::kInt);
  Q36_CHECK_DTYPE(last_sampled, at::kLong);
  Q36_CHECK_DTYPE(draft_tokens, at::kLong);
  Q36_CHECK_DTYPE(query_start_loc, at::kInt);
  Q36_CHECK_DTYPE(positions, at::kLong);
  Q36_CHECK_DTYPE(seq_lens, at::kInt);
  Q36_CHECK_DTYPE(input_ids, at::kInt);
  Q36_CHECK_DTYPE(scratch_i32, at::kInt);
  Q36_CHECK_DTYPE(scratch_i64, at::kLong);
  Q36_CHECK_DTYPE(cap_idx, at::kLong);
  Q36_CHECK_DTYPE(cap_exp_idx, at::kLong);
  Q36_CHECK_DTYPE(num_blocks, at::kInt);
  Q36_CHECK_DTYPE(block_sizes, at::kInt);
  Q36_CHECK_DTYPE(slot_enabled, at::kBool);
  Q36_CHECK_DTYPE(slot_mappings, at::kLong);
  Q36_CHECK_DTYPE(bt_strides, at::kLong);
  TORCH_CHECK(cap_idx.numel() >= n && cap_exp_idx.numel() >= n * q, "captured idx buffers too short");
  TORCH_CHECK(scratch_i32.numel() >= (n + 1) + n * q && scratch_i64.numel() >= n * q, "scratch too short");
  const int64_t G = src_bt_ptrs.numel();
  TORCH_CHECK(G >= 1 && G <= kMaxGroups && dst_bt_ptrs.numel() == G && bt_strides.numel() == G && block_sizes.numel() == G &&
                  slot_enabled.numel() == G && slot_mappings.size(0) == G,
              "inconsistent KV cache group tables");
  TORCH_CHECK(q - 1 <= draft_tokens.size(1) || q == 1, "more drafts than draft_tokens columns");
  TORCH_CHECK(num_tokens_padded >= n * q && num_tokens_padded <= positions.numel(), "bad num_tokens_padded");
  TORCH_CHECK(slot_mappings.stride(1) == 1 && seq_lens.is_contiguous() && query_start_loc.is_contiguous(),
              "unexpected strides");
  TORCH_CHECK(query_start_loc.numel() == seq_lens.numel() + 1, "query_start_loc must have max_num_reqs + 1 entries");
  const at::cuda::OptionalCUDAGuard guard(num_computed.device());

  v2::Args a{};
  PrepArgs& p = a.p;
  const int64_t* idx = idx_cpu.data_ptr<int64_t>();
  const int64_t max_reqs = num_computed.numel();
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(idx[i] >= 0 && idx[i] < max_reqs, "host_graph_prep_v2: bad request slot");
    a.idx[i] = static_cast<int32_t>(idx[i]);
  }
  p.idx = cap_idx.data_ptr<int64_t>();
  p.n = static_cast<int>(n);
  p.q = static_cast<int>(q);
  p.k = static_cast<int>(q - 1);
  p.num_bt_rows = static_cast<int>(std::max<int64_t>(std::max<int64_t>(num_bt_rows, n), num_reqs_padded));
  p.num_tokens_padded = static_cast<int>(num_tokens_padded);
  p.max_num_reqs = static_cast<int>(seq_lens.numel());
  p.max_num_tokens = slot_mappings.size(1);
  p.num_computed = num_computed.data_ptr<int32_t>();
  p.prefill_len = prefill_len.data_ptr<int32_t>();
  p.last_sampled = last_sampled.data_ptr<int64_t>();
  p.last_sampled_stride = last_sampled.stride(0);
  p.draft_tokens = draft_tokens.data_ptr<int64_t>();
  p.draft_stride = draft_tokens.dim() > 1 ? draft_tokens.stride(0) : 0;
  p.query_start_loc = query_start_loc.data_ptr<int32_t>();
  p.positions = positions.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.input_ids = input_ids.data_ptr<int32_t>();
  p.is_padding = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  p.cu_num_logits = scratch_i32.data_ptr<int32_t>();
  p.expanded_pos = scratch_i32.data_ptr<int32_t>() + (n + 1);
  p.logits_indices = scratch_i64.data_ptr<int64_t>();
  p.expanded_idx = cap_exp_idx.data_ptr<int64_t>();
  p.num_groups = static_cast<int>(G);
  p.src_bt = reinterpret_cast<const uint64_t*>(src_bt_ptrs.data_ptr());
  p.dst_bt = reinterpret_cast<const uint64_t*>(dst_bt_ptrs.data_ptr());
  p.bt_strides = bt_strides.data_ptr<int64_t>();
  p.num_blocks = num_blocks.data_ptr<int32_t>();
  p.num_blocks_stride = num_blocks.dim() > 1 ? num_blocks.stride(0) : 0;
  p.block_sizes = block_sizes.data_ptr<int32_t>();
  p.slot_enabled = slot_enabled.data_ptr<bool>();
  p.slot_mappings = slot_mappings.data_ptr<int64_t>();
  p.slot_stride = slot_mappings.stride(0);
  if (rope_positions.has_value()) {
    TORCH_CHECK(rope_prefill_positions.has_value() && rope_delta.has_value(), "M-RoPE needs all three tensors");
    Q36_CHECK_DTYPE((*rope_positions), at::kLong);
    Q36_CHECK_DTYPE((*rope_prefill_positions), at::kInt);
    Q36_CHECK_DTYPE((*rope_delta), at::kInt);
    p.rope_positions = rope_positions->data_ptr<int64_t>();
    p.rope_stride = rope_positions->stride(0);
    p.rope_dims = static_cast<int>(rope_positions->size(0));
    p.rope_prefill_positions = rope_prefill_positions->data_ptr<int32_t>();
    p.rope_prefill_stride1 = rope_prefill_positions->size(1);
    p.rope_prefill_stride0 = p.rope_prefill_stride1 * p.rope_dims;
    p.rope_delta = rope_delta->data_ptr<int32_t>();
  }
  a.P = static_cast<int>(num_reqs_padded);
  a.cap_idx = cap_idx.data_ptr<int64_t>();
  a.num_accepted = ptr_or_null<int32_t>(num_accepted, at::kInt);
  a.src_off = ptr_or_null<int32_t>(src_off, at::kInt);
  a.state_idx = ptr_or_null<int32_t>(state_idx, at::kInt);
  a.src_col = ptr_or_null<int32_t>(src_col, at::kInt);
  TORCH_CHECK((a.src_off == nullptr) == (a.src_col == nullptr) && (a.src_off == nullptr) == (a.state_idx == nullptr),
              "src_off / state_idx / src_col go together");
  a.acc_batch = ptr_or_null<int32_t>(acc_batch, at::kInt);
  if (a.acc_batch != nullptr) TORCH_CHECK(acc_batch->numel() >= num_reqs_padded, "accepted batch too short");
  TORCH_CHECK(static_cast<int64_t>(builder_acc.size()) <= gp::kMaxBuilders, "too many builder buffers");
  a.num_builders = static_cast<int>(builder_acc.size());
  for (int b = 0; b < a.num_builders; ++b) {
    Q36_CHECK_DTYPE(builder_acc[b], at::kInt);
    TORCH_CHECK(builder_acc[b].numel() >= num_reqs_padded, "builder accepted buffer too short");
    a.builder_acc[b] = builder_acc[b].data_ptr<int32_t>();
  }
  TORCH_CHECK(static_cast<int64_t>(mamba_groups.size()) <= v2::kMaxMamba, "too many mamba groups");
  a.num_mamba = aligned.has_value() ? static_cast<int>(mamba_groups.size()) : 0;
  if (a.num_mamba > 0) {
    Q36_CHECK_DTYPE((*aligned), at::kInt);
    TORCH_CHECK(aligned->dim() == 3 && aligned->size(0) == a.num_mamba && aligned->size(1) >= num_reqs_padded,
                "aligned state indices: bad shape");
    TORCH_CHECK(mamba_bs >= 1, "mamba block size");
    a.aligned = aligned->data_ptr<int32_t>();
    a.al_s0 = aligned->stride(0);
    a.al_s1 = aligned->stride(1);
    a.mamba_bs = static_cast<int>(mamba_bs);
    for (int g = 0; g < a.num_mamba; ++g) {
      TORCH_CHECK(mamba_groups[g] >= 0 && mamba_groups[g] < G, "mamba group out of range");
      a.mamba_group[g] = static_cast<int>(mamba_groups[g]);
    }
  }
  TORCH_CHECK(gdn_ssi.size() <= static_cast<size_t>(v2::kMaxGdn) && gdn_slots.size() == gdn_ssi.size() &&
                  gdn_aligned_rows.size() == gdn_ssi.size(),
              "GDN builder lists");
  a.num_gdn = static_cast<int>(gdn_ssi.size());
  TORCH_CHECK(a.num_gdn == 0 || a.num_mamba > 0, "GDN staging needs the aligned indices");
  for (int b = 0; b < a.num_gdn; ++b) {
    v2::Gdn& g = a.gdn[b];
    Q36_CHECK_DTYPE(gdn_ssi[b], at::kInt);
    TORCH_CHECK(gdn_ssi[b].dim() == 2 && gdn_ssi[b].is_contiguous() && gdn_ssi[b].size(0) >= num_reqs_padded,
                "spec_state_indices_tensor: bad shape");
    g.ssi = gdn_ssi[b].data_ptr<int32_t>();
    g.ssi_w = gdn_ssi[b].size(1);
    if (gdn_slots[b].numel() > 0) {
      Q36_CHECK_DTYPE(gdn_slots[b], at::kInt);
      TORCH_CHECK(gdn_slots[b].numel() >= num_reqs_padded, "q36_slots too short");
      g.slots = gdn_slots[b].data_ptr<int32_t>();
    }
    TORCH_CHECK(gdn_aligned_rows[b] >= 0 && gdn_aligned_rows[b] < a.num_mamba, "GDN aligned row");
    g.aligned_row = static_cast<int>(gdn_aligned_rows[b]);
    if (b == gdn_build_index) {
      g.masks = ptr_or_null<bool>(spec_masks, at::kBool);
      g.tok_idx = ptr_or_null<int32_t>(spec_tok_idx, at::kInt);
      g.qsl = ptr_or_null<int32_t>(spec_qsl, at::kInt);
      g.rslots = ptr_or_null<int32_t>(rslots, at::kInt);
      TORCH_CHECK(g.masks && g.tok_idx && g.qsl, "the building GDN builder needs masks / token idx / qsl");
      TORCH_CHECK(spec_masks->numel() >= num_reqs_padded && spec_tok_idx->numel() >= n * q &&
                      spec_qsl->numel() >= num_reqs_padded + 1 && (!rslots.has_value() || rslots->numel() >= num_reqs_padded),
                  "GDN staging buffers too short");
    }
  }
  a.dummy_rslot = static_cast<int>(dummy_rslot);
  TORCH_CHECK(kbt.size() <= static_cast<size_t>(v2::kMaxKbt) && kbt_off.size() == kbt.size() &&
                  kbt_mul.size() == kbt.size() && kbt_group.size() == kbt.size() && kbt_cols.size() == kbt.size(),
              "kernel block table lists");
  a.num_kbt = static_cast<int>(kbt.size());
  for (int k = 0; k < a.num_kbt; ++k) {
    v2::Kbt& K = a.kbt[k];
    Q36_CHECK_DTYPE(kbt[k], at::kInt);
    Q36_CHECK_DTYPE(kbt_off[k], at::kInt);
    TORCH_CHECK(kbt_group[k] >= 0 && kbt_group[k] < G, "kbt group");
    TORCH_CHECK(kbt[k].dim() == 2 && kbt[k].stride(1) == 1 && kbt[k].size(0) >= num_reqs_padded, "kbt shape");
    K.kbt = kbt[k].data_ptr<int32_t>();
    K.kbt_stride = kbt[k].stride(0);
    K.off = kbt_off[k].data_ptr<int32_t>();
    K.bpk = static_cast<int>(kbt_off[k].numel());
    K.mul = kbt_mul[k];
    K.group = static_cast<int>(kbt_group[k]);
    K.cols = kbt_cols[k];
    TORCH_CHECK(K.cols * K.bpk <= kbt[k].size(1), "kbt narrower than the block table");
  }
  const int64_t slot_tail = p.max_num_tokens - n * q;
  TORCH_CHECK(slot_tail >= 0, "n * q exceeds the slot-mapping length");
  const int per_group = static_cast<int>(std::min<int64_t>(std::max<int64_t>((slot_tail + 2047) / 2048, 1), 64));
  const int tail_blocks = per_group * static_cast<int>(G);
  const int row_blocks = p.num_bt_rows;
  v2::graph_prep_v2_kernel<<<row_blocks + tail_blocks, 256, 0, q36_ops::stream_for(num_computed)>>>(a, row_blocks);
  Q36_CUDA_CHECK(cudaGetLastError());
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "host_decode_prep(Tensor idx, int n, int q, int num_bt_rows, int num_tokens_padded, Tensor num_computed, "
      "Tensor prefill_len, Tensor last_sampled, Tensor draft_tokens, Tensor(a!) query_start_loc, "
      "Tensor(b!) positions, Tensor(c!) seq_lens, Tensor(d!) input_ids, Tensor(e!)? is_padding, "
      "Tensor(f!) cu_num_logits, Tensor(g!) expanded_idx, Tensor(h!) expanded_pos, Tensor(i!) logits_indices, "
      "Tensor src_bt_ptrs, Tensor dst_bt_ptrs, Tensor bt_strides, Tensor num_blocks, Tensor block_sizes, "
      "Tensor slot_enabled, Tensor(j!) slot_mappings, Tensor(k!)? rope_positions, Tensor? rope_prefill_positions, "
      "Tensor? rope_delta) -> ()");
}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "host_graph_prep(Tensor idx_cpu, int n, int q, Tensor num_computed, Tensor prefill_len, Tensor last_sampled, "
      "Tensor draft_tokens, Tensor(a!) positions, Tensor(b!) seq_lens, Tensor(c!) input_ids, Tensor src_bt_ptrs, "
      "Tensor bt_strides, Tensor block_sizes, Tensor slot_enabled, Tensor(d!) slot_mappings, "
      "Tensor(e!)? rope_positions, Tensor? rope_prefill_positions, Tensor? rope_delta, Tensor? num_accepted, "
      "Tensor(f!)? src_off, Tensor? state_idx, Tensor(k!)? src_col, Tensor(g!)? acc_batch, Tensor(h!)[] builder_acc, Tensor(i!)? cap_idx, "
      "Tensor(j!)? cap_exp_idx) -> ()");
}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "host_graph_prep_v2(Tensor idx_cpu, int n, int q, int num_reqs_padded, int num_bt_rows, int num_tokens_padded, "
      "Tensor num_computed, Tensor prefill_len, Tensor last_sampled, Tensor draft_tokens, Tensor(a!) query_start_loc, "
      "Tensor(b!) positions, Tensor(c!) seq_lens, Tensor(d!) input_ids, Tensor(e!)? is_padding, "
      "Tensor(f!) scratch_i32, Tensor(g!) scratch_i64, Tensor(h!) cap_idx, Tensor(i!) cap_exp_idx, "
      "Tensor src_bt_ptrs, Tensor dst_bt_ptrs, Tensor bt_strides, Tensor num_blocks, Tensor block_sizes, "
      "Tensor slot_enabled, Tensor(j!) slot_mappings, Tensor(k!)? rope_positions, Tensor? rope_prefill_positions, "
      "Tensor? rope_delta, Tensor? num_accepted, Tensor(l!)? src_off, Tensor? state_idx, Tensor(m!)? src_col, "
      "Tensor(n!)? acc_batch, Tensor(o!)[] builder_acc, Tensor(p!)? aligned, int[] mamba_groups, int mamba_bs, "
      "Tensor(q!)[] gdn_ssi, Tensor(r!)[] gdn_slots, int[] gdn_aligned_rows, int gdn_build_index, "
      "Tensor(s!)? spec_masks, Tensor(t!)? spec_tok_idx, Tensor(u!)? spec_qsl, Tensor(v!)? rslots, int dummy_rslot, "
      "Tensor(w!)[] kbt, Tensor[] kbt_off, int[] kbt_mul, int[] kbt_group, int[] kbt_cols) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("host_decode_prep", &host_decode_prep);
  m.impl("host_graph_prep", &host_graph_prep);
  m.impl("host_graph_prep_v2", &host_graph_prep_v2);
}
