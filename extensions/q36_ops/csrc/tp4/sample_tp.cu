// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "q36_ops/common.h"
#include "vendor/sample/sample.cu"

namespace q36_ops::tp4_sample {
namespace {

constexpr size_t kAlign = 256;
inline size_t rup(size_t x) { return (x + kAlign - 1) & ~(kAlign - 1); }
inline int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

struct Layout {
  size_t wmax, warg, wsum, submax, gmax, rinfo, surv_val, surv_id;
  size_t pval, pid, rsum, prop, work, work_count, gflag, total;
};

Layout verify_layout(int64_t num_reqs, int64_t num_rows, int64_t vocab) {
  const int64_t nch = cdiv(vocab, kChunk);
  const int64_t nsl = cdiv(vocab, kSlice);
  const int64_t nsub = cdiv(vocab, kSub);
  const int64_t ngrp = cdiv(vocab, kGrp);
  size_t o = 0;
  auto take = [&](int64_t bytes) {
    size_t at = o;
    o += rup(static_cast<size_t>(bytes));
    return at;
  };
  Layout l{};
  l.wmax = take(num_rows * nsl * 4);
  l.warg = take(num_rows * nsl * 4);
  l.wsum = take(num_rows * nsl * 4);
  l.submax = take(num_rows * nsub * 4);
  l.gmax = take(num_rows * ngrp * 4);
  l.rinfo = take(num_rows * static_cast<int64_t>(sizeof(RowInfo)));
  l.surv_val = take(num_rows * kExactK * 4);
  l.surv_id = take(num_rows * kExactK * 4);
  l.pval = take(num_rows * nch * 4);
  l.pid = take(num_rows * nch * 4);
  l.rsum = take(num_rows * nsl * (kProp + 1) * 4);
  l.prop = take(num_rows * kProp * 8);
  l.work = take(num_rows * 8);
  l.work_count = take(4);
  l.gflag = take(num_reqs * 4);
  l.total = o;
  return l;
}

q36k_comm_t make_comm(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                      int64_t slot_bytes, int64_t max_rows) {
  TORCH_CHECK(peer.size() == Q36K_COMM_WORLD && world == Q36K_COMM_WORLD && rank >= 0 && rank < world,
              "tp4_sample: invalid comm");
  q36k_comm_t c{};
  for (int i = 0; i < Q36K_COMM_WORLD; ++i) c.peer[i] = static_cast<uint64_t>(peer[i]);
  c.counter = static_cast<uint64_t>(counter);
  c.rank = static_cast<uint32_t>(rank);
  c.world = static_cast<uint32_t>(world);
  c.slot_bytes = static_cast<uint32_t>(slot_bytes);
  c.max_rows = static_cast<uint32_t>(max_rows);
  return c;
}

void ensure_smem(const void* kern, int smem, bool non_portable = false) {
  static std::mutex mu;
  static std::unordered_map<const void*, int> done[64];
  int dev = 0;
  Q36_CUDA_CHECK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  auto& m = done[dev & 63];
  if (m[kern] >= smem) return;
  if (smem > 0) {
    Q36_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  if (non_portable) {
    Q36_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  }
  m[kern] = smem;
}

template <typename... KArgs, typename... CallArgs>
void launch_ex(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl, unsigned cluster,
               CallArgs&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attrs[2];
  unsigned n = 0;
  if (pdl) {
    attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[n].val.programmaticStreamSerializationAllowed = 1;
    ++n;
  }
  if (cluster > 1) {
    attrs[n].id = cudaLaunchAttributeClusterDimension;
    attrs[n].val.clusterDim.x = cluster;
    attrs[n].val.clusterDim.y = 1;
    attrs[n].val.clusterDim.z = 1;
    ++n;
  }
  cfg.attrs = attrs;
  cfg.numAttrs = n;
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, std::forward<CallArgs>(args)...));
}

Args make_args(const __nv_bfloat16* logits, int64_t ld, int64_t vocab, int64_t num_reqs, int64_t num_rows,
               const int32_t* slots, const int32_t* kv_lens, const q36k_sample_state& st,
               const q36k_sample_draft_q& dq, uint8_t* ws) {
  const Layout l = verify_layout(num_reqs, num_rows, vocab);
  Args a{};
  a.logits = logits;
  a.ld = ld;
  a.vocab = static_cast<int>(vocab);
  a.num_reqs = static_cast<int>(num_reqs);
  a.max_rows = 1;
  a.nch = static_cast<int>(cdiv(vocab, kChunk));
  a.nsl = static_cast<int>(cdiv(vocab, kSlice));
  a.nsub = static_cast<int>(cdiv(vocab, kSub));
  a.ngrp = static_cast<int>(cdiv(vocab, kGrp));
  a.slots = slots;
  a.kv_lens = kv_lens;
  a.ld_dstep = 1;
  a.draft_pass = -1;
  a.dq = dq;
  a.st = st;
  a.wmax = reinterpret_cast<float*>(ws + l.wmax);
  a.warg = reinterpret_cast<int32_t*>(ws + l.warg);
  a.wsum = reinterpret_cast<float*>(ws + l.wsum);
  a.submax = reinterpret_cast<float*>(ws + l.submax);
  a.gmax = reinterpret_cast<float*>(ws + l.gmax);
  a.rinfo = reinterpret_cast<RowInfo*>(ws + l.rinfo);
  a.surv_val = reinterpret_cast<float*>(ws + l.surv_val);
  a.surv_id = reinterpret_cast<int32_t*>(ws + l.surv_id);
  a.pval = reinterpret_cast<float*>(ws + l.pval);
  a.pid = reinterpret_cast<int32_t*>(ws + l.pid);
  a.rsum = reinterpret_cast<float*>(ws + l.rsum);
  a.prop = reinterpret_cast<uint64_t*>(ws + l.prop);
  a.work = reinterpret_cast<int2*>(ws + l.work);
  a.work_count = reinterpret_cast<int32_t*>(ws + l.work_count);
  a.gflag = reinterpret_cast<int32_t*>(ws + l.gflag);
  return a;
}

q36k_sample_state build_state(const at::Tensor& temperature, const at::Tensor& top_k, const at::Tensor& top_p,
                              const at::Tensor& presence, const at::Tensor& repetition, const at::Tensor& seeds,
                              const at::Tensor& prompt_bits, const at::Tensor& output_bits, int64_t full_vocab) {
  q36k_sample_state st{};
  st.temperature = temperature.data_ptr<float>();
  st.top_k = top_k.data_ptr<int32_t>();
  st.top_p = top_p.data_ptr<float>();
  st.presence_penalty = presence.data_ptr<float>();
  st.repetition_penalty = repetition.data_ptr<float>();
  st.seed = reinterpret_cast<uint64_t*>(seeds.data_ptr());
  st.prompt_bits = reinterpret_cast<uint32_t*>(prompt_bits.data_ptr());
  st.output_bits = reinterpret_cast<uint32_t*>(output_bits.data_ptr());
  st.bits_stride = prompt_bits.stride(0);
  st.num_slots = temperature.size(0);
  st.vocab = full_vocab;
  return st;
}

q36k_sample_draft_q build_dq(const c10::optional<at::Tensor>& dq_n, const c10::optional<at::Tensor>& dq_id,
                             const c10::optional<at::Tensor>& dq_logq) {
  q36k_sample_draft_q dq{};
  if (dq_n.has_value()) {
    TORCH_CHECK(dq_id.has_value() && dq_logq.has_value(), "tp4_sample: dq_id and dq_logq required with dq_n");
    dq.n = dq_n->data_ptr<int32_t>();
    dq.id = dq_id->data_ptr<int32_t>();
    dq.logq = dq_logq->data_ptr<float>();
    dq.num_slots = dq_n->size(0);
    dq.max_drafts = dq_n->size(1);
  }
  return dq;
}

int64_t tp4_sample_verify_ws_bytes(int64_t num_reqs, int64_t num_rows, int64_t local_vocab) {
  if (num_reqs <= 0 || num_rows < 0 || local_vocab <= 0) return 256;
  const int64_t full = Q36K_COMM_WORLD * local_vocab;
  return static_cast<int64_t>(verify_layout(num_reqs, num_rows, full).total +
                              rup(static_cast<size_t>(num_rows * full * 2)));
}

int64_t tp4_sample_draft_ws_bytes(int64_t num_rows, int64_t local_vocab) {
  if (num_rows <= 0 || local_vocab <= 0) return 256;
  return static_cast<int64_t>(verify_layout(num_rows, num_rows, local_vocab).total);
}

int64_t tp4_sample_argmax_ws_bytes(int64_t num_rows, int64_t local_vocab) {
  if (num_rows <= 0 || local_vocab <= 0) return 256;
  const int64_t nsl = cdiv(local_vocab, kSlice);
  return static_cast<int64_t>(2 * rup(static_cast<size_t>(num_rows * nsl * 4)));
}

void verify_launch(std::vector<int64_t> xch_peer, int64_t xch_counter, int64_t xch_slot_bytes,
                       int64_t xch_max_rows, std::vector<int64_t> gch_peer, int64_t gch_counter,
                       int64_t gch_slot_bytes, int64_t gch_max_rows, int64_t rank, int64_t world,
                       at::Tensor out_tokens, at::Tensor num_out, const c10::optional<at::Tensor>& n_commit_slot,
                       const at::Tensor& logits, const at::Tensor& cu_rows, const c10::optional<at::Tensor>& req_seq,
                       const at::Tensor& slots, const at::Tensor& kv_lens, const c10::optional<at::Tensor>& drafts,
                       const at::Tensor& temperature, const at::Tensor& top_k, const at::Tensor& top_p,
                       const at::Tensor& presence, const at::Tensor& repetition, const at::Tensor& seeds,
                       const at::Tensor& prompt_bits, at::Tensor output_bits,
                       const c10::optional<at::Tensor>& dq_n, const c10::optional<at::Tensor>& dq_id,
                       const c10::optional<at::Tensor>& dq_logq, at::Tensor workspace, int64_t max_rows_per_req,
                       bool pdl, const c10::optional<at::Tensor>& out64 = c10::nullopt,
                       const c10::optional<at::Tensor>& num_rej = c10::nullopt) {
  const int64_t num_reqs = cu_rows.size(0) - 1;
  const int64_t num_rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  if (num_reqs <= 0) return;
  const int64_t full = Q36K_COMM_WORLD * vocab;
  TORCH_CHECK(vocab % 32 == 0 && full <= kMaxVocab, "tp4_sample_verify: invalid local vocab ", vocab);
  const int64_t need = tp4_sample_verify_ws_bytes(num_reqs, num_rows, vocab);
  TORCH_CHECK(workspace.nbytes() >= static_cast<size_t>(need), "tp4_sample_verify: workspace too small");

  const q36k_comm_t xch = make_comm(xch_peer, xch_counter, rank, world, xch_slot_bytes, xch_max_rows);
  const q36k_comm_t gch = make_comm(gch_peer, gch_counter, rank, world, gch_slot_bytes, gch_max_rows);
  const q36k_sample_state st =
      build_state(temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits, full);
  const q36k_sample_draft_q dq = build_dq(dq_n, dq_id, dq_logq);

  uint8_t* ws = workspace.data_ptr<uint8_t>();
  const size_t full_off = verify_layout(num_reqs, num_rows, full).total;
  auto* glog = reinterpret_cast<__nv_bfloat16*>(ws + full_off);

  const bool s64 = slots.scalar_type() == at::kLong;
  TORCH_CHECK(s64 || slots.scalar_type() == at::kInt, "tp4_sample_verify: slots int32 / int64");
  if (drafts.has_value())
    TORCH_CHECK(drafts->scalar_type() == at::kInt && (drafts->size(1) <= 1 || drafts->stride(1) == 1),
                "tp4_sample_verify: drafts int32 [reqs, k] with unit column stride");
  Args af = make_args(glog, full, full, num_reqs, num_rows, s64 ? nullptr : slots.data_ptr<int32_t>(),
                      kv_lens.data_ptr<int32_t>(), st, dq, ws);
  af.slots64 = s64 ? slots.data_ptr<int64_t>() : nullptr;
  if (out64.has_value()) {
    TORCH_CHECK(out64->scalar_type() == at::kLong && out64->dim() == 2 && out64->stride(0) == out_tokens.stride(0) &&
                    out64->stride(1) == 1 && out64->size(0) >= num_reqs,
                "tp4_sample_verify: out64 int64 [reqs, w] with out_tokens' row stride");
    af.out64 = out64->data_ptr<int64_t>();
  }
  if (num_rej.has_value()) {
    TORCH_CHECK(num_rej->scalar_type() == at::kInt && num_rej->numel() >= num_reqs, "tp4_sample_verify: num_rej int32");
    af.num_rej = num_rej->data_ptr<int32_t>();
  }
  af.max_rows = static_cast<int>(max_rows_per_req);
  af.cu_rows = cu_rows.data_ptr<int32_t>();
  af.req_seq = req_seq.has_value() ? req_seq->data_ptr<int32_t>() : nullptr;
  af.drafts = drafts.has_value() ? drafts->data_ptr<int32_t>() : nullptr;
  af.ld_drafts = drafts.has_value() ? drafts->stride(0) : 0;
  af.out_tokens = out_tokens.data_ptr<int32_t>();
  af.ld_out = out_tokens.stride(0);
  af.num_out = num_out.data_ptr<int32_t>();
  af.n_commit = n_commit_slot.has_value() ? n_commit_slot->data_ptr<int32_t>() : nullptr;
  af.gvocab = static_cast<int>(full);
  af.glog = glog;

  Args al = af;
  al.logits = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr());
  al.ld = logits.stride(0);
  al.vocab = static_cast<int>(vocab);
  al.nch = static_cast<int>(cdiv(vocab, kChunk));
  al.nsl = static_cast<int>(cdiv(vocab, kSlice));
  al.nsub = static_cast<int>(cdiv(vocab, kSub));
  al.ngrp = static_cast<int>(cdiv(vocab, kGrp));
  al.voff = static_cast<int>(rank * vocab);
  al.xch = xch;
  al.gch = gch;

  const at::cuda::OptionalCUDAGuard guard(logits.device());
  const cudaStream_t stream = q36_ops::stream_for(logits);
  const int sms = q36_ops::sm_count(logits);
  const unsigned rpr = static_cast<unsigned>(max_rows_per_req);

  launch_ex(prep_tp_kernel, dim3(al.nch, static_cast<unsigned>(num_reqs), rpr), dim3(kPrepThreads), 0, stream, pdl, 1,
            al);
  if (num_rows > 0) {
    ensure_smem(reinterpret_cast<const void*>(select_tp_kernel<false>), static_cast<int>(kSelDynSmem));
    launch_ex(select_tp_kernel<false>, dim3(static_cast<unsigned>(num_reqs), rpr, 1), dim3(kSelThreads), kSelDynSmem,
              stream, pdl, 1, al);
    const unsigned pg = static_cast<unsigned>(std::min<int64_t>(num_rows * af.nch, static_cast<int64_t>(sms) * kPassPerSM));
    launch_ex(pass_kernel, dim3(pg), dim3(kPassThreads), 0, stream, pdl, 1, af);
  }
  launch_ex(finalize_kernel, dim3(static_cast<unsigned>(num_reqs)), dim3(kPrepThreads), 0, stream, pdl, 1, af);
}

void tp4_sample_verify(std::vector<int64_t> xch_peer, int64_t xch_counter, int64_t xch_slot_bytes,
                       int64_t xch_max_rows, std::vector<int64_t> gch_peer, int64_t gch_counter,
                       int64_t gch_slot_bytes, int64_t gch_max_rows, int64_t rank, int64_t world,
                       at::Tensor out_tokens, at::Tensor num_out, const c10::optional<at::Tensor>& n_commit_slot,
                       const at::Tensor& logits, const at::Tensor& cu_rows, const c10::optional<at::Tensor>& req_seq,
                       const at::Tensor& slots, const at::Tensor& kv_lens, const c10::optional<at::Tensor>& drafts,
                       const at::Tensor& temperature, const at::Tensor& top_k, const at::Tensor& top_p,
                       const at::Tensor& presence, const at::Tensor& repetition, const at::Tensor& seeds,
                       const at::Tensor& prompt_bits, at::Tensor output_bits,
                       const c10::optional<at::Tensor>& dq_n, const c10::optional<at::Tensor>& dq_id,
                       const c10::optional<at::Tensor>& dq_logq, at::Tensor workspace, int64_t max_rows_per_req,
                       bool pdl) {
  TORCH_CHECK(slots.scalar_type() == at::kInt, "tp4_sample_verify: slots int32 (tp4_sample_verify_ex takes int64)");
  verify_launch(xch_peer, xch_counter, xch_slot_bytes, xch_max_rows, gch_peer, gch_counter, gch_slot_bytes,
                gch_max_rows, rank, world, out_tokens, num_out, n_commit_slot, logits, cu_rows, req_seq, slots, kv_lens,
                drafts, temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits, dq_n, dq_id,
                dq_logq, workspace, max_rows_per_req, pdl);
}

void tp4_sample_verify_ex(std::vector<int64_t> xch_peer, int64_t xch_counter, int64_t xch_slot_bytes,
                          int64_t xch_max_rows, std::vector<int64_t> gch_peer, int64_t gch_counter,
                          int64_t gch_slot_bytes, int64_t gch_max_rows, int64_t rank, int64_t world,
                          at::Tensor out_tokens, at::Tensor num_out, const c10::optional<at::Tensor>& out64,
                          const c10::optional<at::Tensor>& num_rej, const at::Tensor& logits, const at::Tensor& cu_rows,
                          const at::Tensor& slots, const at::Tensor& kv_lens, const c10::optional<at::Tensor>& drafts,
                          const at::Tensor& temperature, const at::Tensor& top_k, const at::Tensor& top_p,
                          const at::Tensor& presence, const at::Tensor& repetition, const at::Tensor& seeds,
                          const at::Tensor& prompt_bits, at::Tensor output_bits,
                          const c10::optional<at::Tensor>& dq_n, const c10::optional<at::Tensor>& dq_id,
                          const c10::optional<at::Tensor>& dq_logq, at::Tensor workspace, int64_t max_rows_per_req,
                          bool pdl) {
  verify_launch(xch_peer, xch_counter, xch_slot_bytes, xch_max_rows, gch_peer, gch_counter, gch_slot_bytes,
                gch_max_rows, rank, world, out_tokens, num_out, c10::nullopt, logits, cu_rows, c10::nullopt, slots,
                kv_lens, drafts, temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits, dq_n,
                dq_id, dq_logq, workspace, max_rows_per_req, pdl, out64, num_rej);
}

void draft_launch(const std::vector<int64_t>& xch_peer, int64_t xch_counter, int64_t xch_slot_bytes,
                  int64_t xch_max_rows, int64_t rank, int64_t world, at::Tensor& out,
                  const c10::optional<at::Tensor>& out64, const at::Tensor& logits, int64_t draft_pass,
                  const at::Tensor& slots, const at::Tensor& positions, const c10::optional<at::Tensor>& prev,
                  const at::Tensor& temperature, const at::Tensor& top_k, const at::Tensor& top_p,
                  const at::Tensor& presence, const at::Tensor& repetition, const at::Tensor& seeds,
                  const at::Tensor& prompt_bits, const at::Tensor& output_bits,
                  const c10::optional<at::Tensor>& dq_n, const c10::optional<at::Tensor>& dq_id,
                  const c10::optional<at::Tensor>& dq_logq, const c10::optional<at::Tensor>& slot_drafts,
                  const c10::optional<at::Tensor>& rider_src, const c10::optional<at::Tensor>& rider_dst,
                  const c10::optional<at::Tensor>& rider_req, at::Tensor& workspace, bool pdl,
                  const c10::optional<at::Tensor>& rider_src_rows = c10::nullopt) {
  const int64_t num_rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  if (num_rows <= 0) return;
  const int64_t full = Q36K_COMM_WORLD * vocab;
  TORCH_CHECK(vocab % 32 == 0 && full <= kMaxVocab, "tp4_sample_draft: invalid local vocab ", vocab);
  const int64_t need = tp4_sample_draft_ws_bytes(num_rows, vocab);
  TORCH_CHECK(workspace.nbytes() >= static_cast<size_t>(need), "tp4_sample_draft: workspace too small");
  const bool s64 = slots.scalar_type() == at::kLong, p64 = positions.scalar_type() == at::kLong;
  TORCH_CHECK(s64 || slots.scalar_type() == at::kInt, "tp4_sample_draft: slots int32 / int64");
  TORCH_CHECK(p64 || positions.scalar_type() == at::kInt, "tp4_sample_draft: positions int32 / int64");
  TORCH_CHECK(slots.numel() >= num_rows && positions.numel() >= num_rows && slots.stride(0) == 1 &&
                  positions.stride(0) == 1, "tp4_sample_draft: slots / positions [rows], contiguous");

  const q36k_comm_t xch = make_comm(xch_peer, xch_counter, rank, world, xch_slot_bytes, xch_max_rows);
  const q36k_sample_state st =
      build_state(temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits, full);
  const q36k_sample_draft_q dq = build_dq(dq_n, dq_id, dq_logq);

  Args a = make_args(reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()), logits.stride(0), vocab, num_rows,
                     num_rows, s64 ? nullptr : slots.data_ptr<int32_t>(),
                     p64 ? nullptr : positions.data_ptr<int32_t>(), st, dq, workspace.data_ptr<uint8_t>());
  a.slots64 = s64 ? slots.data_ptr<int64_t>() : nullptr;
  a.kv_lens64 = p64 ? positions.data_ptr<int64_t>() : nullptr;
  a.draft_pass = static_cast<int>(draft_pass);
  a.drafts = prev.has_value() ? prev->data_ptr<int32_t>() : nullptr;
  a.ld_drafts = 1;
  a.ld_dstep = prev.has_value() ? prev->stride(0) : 1;
  a.draft_out = out.data_ptr<int32_t>();
  if (out64.has_value()) {
    TORCH_CHECK(out64->scalar_type() == at::kLong && out64->dim() == 1 && out64->size(0) >= num_rows,
                "tp4_sample_draft: out64 int64 [>= rows]");
    a.draft_out64 = out64->data_ptr<int64_t>();
    a.ld_out64 = out64->stride(0);
  }
  if (rider_src.has_value()) {
    TORCH_CHECK(rider_dst.has_value(), "tp4_sample_draft: rider_src needs rider_dst");
    const auto& rs = *rider_src;
    const auto& rd = *rider_dst;
    TORCH_CHECK(rs.scalar_type() == at::kBFloat16 && rd.scalar_type() == at::kBFloat16 && rs.dim() == 2 &&
                    rd.dim() == 2 && rs.size(1) == rd.size(1) && rs.size(1) % 8 == 0 && rs.stride(1) == 1 &&
                    rd.stride(1) == 1 && rs.stride(0) % 8 == 0 && rd.stride(0) % 8 == 0 &&
                    (rider_src_rows.has_value() || rs.size(0) >= num_rows) && rd.size(0) >= num_rows &&
                    reinterpret_cast<uintptr_t>(rs.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(rd.data_ptr()) % 16 == 0,
                "tp4_sample_draft: rider rows bf16 [rows, h], h % 8 == 0, 16-byte aligned");
    a.rider_src = rs.data_ptr();
    a.rider_src_ld = rs.stride(0);
    a.rider_dst = rd.data_ptr();
    a.rider_dst_ld = rd.stride(0);
    a.rider_h = static_cast<int>(rs.size(1));
    if (rider_src_rows.has_value()) {
      TORCH_CHECK(rider_src_rows->scalar_type() == at::kLong && rider_src_rows->numel() >= num_rows &&
                      rider_src_rows->stride(0) == 1,
                  "tp4_sample_draft: rider_src_rows int64 [>= rows], contiguous");
      a.rider_src_row = rider_src_rows->data_ptr<int64_t>();
    }
  }
  if (rider_req.has_value()) {
    TORCH_CHECK(rider_req->scalar_type() == at::kLong && rider_req->dim() == 2 && rider_req->stride(1) == 1 &&
                    rider_req->size(1) > draft_pass,
                "tp4_sample_draft: rider_req int64 [slots, > pass]");
    a.rider_req = rider_req->data_ptr<int64_t>();
    a.rider_req_ld = rider_req->stride(0);
  }
  a.voff = static_cast<int>(rank * vocab);
  a.gvocab = static_cast<int>(full);
  a.xch = xch;

  int32_t* sd_ptr = slot_drafts.has_value() ? slot_drafts->data_ptr<int32_t>() : nullptr;
  int64_t sd_ld = slot_drafts.has_value() ? slot_drafts->stride(0) : 0;

  const at::cuda::OptionalCUDAGuard guard(logits.device());
  ensure_smem(reinterpret_cast<const void*>(draft_tp_kernel), static_cast<int>(kSelDynSmem), false);
  launch_ex(draft_tp_kernel, dim3(static_cast<unsigned>(kDraftCl * num_rows)), dim3(kSelThreads), kSelDynSmem,
            q36_ops::stream_for(logits), pdl, kDraftCl, a, sd_ptr, sd_ld);
}

void tp4_sample_draft(std::vector<int64_t> xch_peer, int64_t xch_counter, int64_t xch_slot_bytes, int64_t xch_max_rows,
                      int64_t rank, int64_t world, at::Tensor out, const at::Tensor& logits, int64_t draft_pass,
                      const at::Tensor& slots, const at::Tensor& positions, const c10::optional<at::Tensor>& prev,
                      const at::Tensor& temperature, const at::Tensor& top_k, const at::Tensor& top_p,
                      const at::Tensor& presence, const at::Tensor& repetition, const at::Tensor& seeds,
                      const at::Tensor& prompt_bits, const at::Tensor& output_bits,
                      const c10::optional<at::Tensor>& dq_n, const c10::optional<at::Tensor>& dq_id,
                      const c10::optional<at::Tensor>& dq_logq, const c10::optional<at::Tensor>& slot_drafts,
                      at::Tensor workspace, bool pdl) {
  TORCH_CHECK(slots.scalar_type() == at::kInt && positions.scalar_type() == at::kInt,
              "tp4_sample_draft: slots / positions int32 (tp4_sample_draft_ex takes int64)");
  draft_launch(xch_peer, xch_counter, xch_slot_bytes, xch_max_rows, rank, world, out, c10::nullopt, logits, draft_pass,
               slots, positions, prev, temperature, top_k, top_p, presence, repetition, seeds, prompt_bits,
               output_bits, dq_n, dq_id, dq_logq, slot_drafts, c10::nullopt, c10::nullopt, c10::nullopt, workspace,
               pdl);
}

void tp4_sample_draft_ex(std::vector<int64_t> xch_peer, int64_t xch_counter, int64_t xch_slot_bytes,
                         int64_t xch_max_rows, int64_t rank, int64_t world, at::Tensor out,
                         const c10::optional<at::Tensor>& out64, const at::Tensor& logits, int64_t draft_pass,
                         const at::Tensor& slots, const at::Tensor& positions, const c10::optional<at::Tensor>& prev,
                         const at::Tensor& temperature, const at::Tensor& top_k, const at::Tensor& top_p,
                         const at::Tensor& presence, const at::Tensor& repetition, const at::Tensor& seeds,
                         const at::Tensor& prompt_bits, const at::Tensor& output_bits,
                         const c10::optional<at::Tensor>& dq_n, const c10::optional<at::Tensor>& dq_id,
                         const c10::optional<at::Tensor>& dq_logq, const c10::optional<at::Tensor>& rider_src,
                         const c10::optional<at::Tensor>& rider_dst, const c10::optional<at::Tensor>& rider_req,
                         at::Tensor workspace, bool pdl, const c10::optional<at::Tensor>& rider_src_rows) {
  draft_launch(xch_peer, xch_counter, xch_slot_bytes, xch_max_rows, rank, world, out, out64, logits, draft_pass, slots,
               positions, prev, temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits, dq_n,
               dq_id, dq_logq, c10::nullopt, rider_src, rider_dst, rider_req, workspace, pdl, rider_src_rows);
}

void tp4_sample_argmax(std::vector<int64_t> xch_peer, int64_t xch_counter, int64_t xch_slot_bytes, int64_t xch_max_rows,
                       int64_t rank, int64_t world, at::Tensor out, const at::Tensor& logits, at::Tensor workspace,
                       bool pdl) {
  const int64_t num_rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  if (num_rows <= 0) return;
  TORCH_CHECK(vocab % 32 == 0, "tp4_sample_argmax: vocab % 32 == 0");
  const int64_t nsl = cdiv(vocab, kSlice);
  const int64_t need = tp4_sample_argmax_ws_bytes(num_rows, vocab);
  TORCH_CHECK(workspace.nbytes() >= static_cast<size_t>(need), "tp4_sample_argmax: workspace too small");
  const q36k_comm_t xch = make_comm(xch_peer, xch_counter, rank, world, xch_slot_bytes, xch_max_rows);

  uint8_t* ws = workspace.data_ptr<uint8_t>();
  auto* wmax = reinterpret_cast<float*>(ws);
  auto* warg = reinterpret_cast<int32_t*>(ws + rup(static_cast<size_t>(num_rows * nsl * 4)));
  const at::cuda::OptionalCUDAGuard guard(logits.device());
  const cudaStream_t stream = q36_ops::stream_for(logits);
  const unsigned sg = static_cast<unsigned>(cdiv(vocab, (kPrepThreads / 32) * kSlice));
  launch_ex(argmax_slice_kernel, dim3(sg, static_cast<unsigned>(num_rows), 1), dim3(kPrepThreads), 0, stream, pdl, 1,
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()), logits.stride(0), static_cast<int>(vocab),
            static_cast<int>(nsl), wmax, warg);
  launch_ex(argmax_merge_tp_kernel, dim3(static_cast<unsigned>(num_rows)), dim3(kArgmaxMergeThreads), 0, stream, pdl, 1,
            wmax, warg, static_cast<int>(nsl), static_cast<int>(rank * vocab), out.data_ptr<int32_t>(), xch);
}

}
}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def("tp4_sample_verify_ws_bytes(int num_reqs, int num_rows, int local_vocab) -> int",
        &q36_ops::tp4_sample::tp4_sample_verify_ws_bytes);
  m.def("tp4_sample_draft_ws_bytes(int num_rows, int local_vocab) -> int",
        &q36_ops::tp4_sample::tp4_sample_draft_ws_bytes);
  m.def("tp4_sample_argmax_ws_bytes(int num_rows, int local_vocab) -> int",
        &q36_ops::tp4_sample::tp4_sample_argmax_ws_bytes);
  m.def(
      "tp4_sample_verify(int[] xch_peer, int xch_counter, int xch_slot_bytes, int xch_max_rows, "
      "int[] gch_peer, int gch_counter, int gch_slot_bytes, int gch_max_rows, int rank, int world, "
      "Tensor(a!) out_tokens, Tensor(b!) num_out, Tensor(c!)? n_commit_slot, Tensor logits, Tensor cu_rows, "
      "Tensor? req_seq, Tensor slots, Tensor kv_lens, Tensor? drafts, Tensor temperature, Tensor top_k, Tensor top_p, "
      "Tensor presence, Tensor repetition, Tensor seeds, Tensor prompt_bits, Tensor(d!) output_bits, "
      "Tensor? dq_n, Tensor? dq_id, Tensor? dq_logq, Tensor(e!) workspace, int max_rows_per_req, bool pdl=False) -> ()");
  m.def(
      "tp4_sample_verify_ex(int[] xch_peer, int xch_counter, int xch_slot_bytes, int xch_max_rows, "
      "int[] gch_peer, int gch_counter, int gch_slot_bytes, int gch_max_rows, int rank, int world, "
      "Tensor(a!) out_tokens, Tensor(b!) num_out, Tensor(g!)? out64, Tensor(h!)? num_rej, Tensor logits, "
      "Tensor cu_rows, Tensor slots, Tensor kv_lens, Tensor? drafts, Tensor temperature, Tensor top_k, Tensor top_p, "
      "Tensor presence, Tensor repetition, Tensor seeds, Tensor prompt_bits, Tensor(d!) output_bits, "
      "Tensor? dq_n, Tensor? dq_id, Tensor? dq_logq, Tensor(e!) workspace, int max_rows_per_req, bool pdl=False) -> ()");
  m.def(
      "tp4_sample_draft(int[] xch_peer, int xch_counter, int xch_slot_bytes, int xch_max_rows, int rank, int world, "
      "Tensor(a!) out, Tensor logits, int draft_pass, Tensor slots, Tensor positions, Tensor? prev, "
      "Tensor temperature, Tensor top_k, Tensor top_p, Tensor presence, Tensor repetition, Tensor seeds, "
      "Tensor prompt_bits, Tensor output_bits, Tensor(b!)? dq_n, Tensor(c!)? dq_id, Tensor(d!)? dq_logq, "
      "Tensor(e!)? slot_drafts, Tensor(f!) workspace, bool pdl=False) -> ()");
  m.def(
      "tp4_sample_draft_ex(int[] xch_peer, int xch_counter, int xch_slot_bytes, int xch_max_rows, int rank, int world, "
      "Tensor(a!) out, Tensor(g!)? out64, Tensor logits, int draft_pass, Tensor slots, Tensor positions, Tensor? prev, "
      "Tensor temperature, Tensor top_k, Tensor top_p, Tensor presence, Tensor repetition, Tensor seeds, "
      "Tensor prompt_bits, Tensor output_bits, Tensor(b!)? dq_n, Tensor(c!)? dq_id, Tensor(d!)? dq_logq, "
      "Tensor? rider_src, Tensor(h!)? rider_dst, Tensor(i!)? rider_req, Tensor(f!) workspace, bool pdl=False, "
      "Tensor? rider_src_rows=None) -> ()");
  m.def(
      "tp4_sample_argmax(int[] xch_peer, int xch_counter, int xch_slot_bytes, int xch_max_rows, int rank, int world, "
      "Tensor(a!) out, Tensor logits, Tensor(b!) workspace, bool pdl=False) -> ()");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("tp4_sample_verify", &q36_ops::tp4_sample::tp4_sample_verify);
  m.impl("tp4_sample_verify_ex", &q36_ops::tp4_sample::tp4_sample_verify_ex);
  m.impl("tp4_sample_draft", &q36_ops::tp4_sample::tp4_sample_draft);
  m.impl("tp4_sample_draft_ex", &q36_ops::tp4_sample::tp4_sample_draft_ex);
  m.impl("tp4_sample_argmax", &q36_ops::tp4_sample::tp4_sample_argmax);
}
