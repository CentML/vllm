// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include <vector>

#include "q36_mtp/sample_ops.h"
#include "q36_ops/common.h"

namespace {

using Tensor = at::Tensor;
using OptTensor = std::optional<at::Tensor>;

void check_state(const Tensor& t, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype, name,
              " must be a contiguous CUDA tensor of dtype ", dtype, " (got ", t.scalar_type(), ")");
}

void set_common(Q36SampleLaunchArgs& args, const Tensor& logits, const Tensor& idx_mapping, const Tensor& positions,
                const Tensor& temperature, const Tensor& top_k, const Tensor& top_p, const Tensor& presence,
                const Tensor& repetition, const Tensor& seeds, const Tensor& prompt_bits, const Tensor& output_bits) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kBFloat16, "logits must be a CUDA bf16 tensor");
  check_state(idx_mapping, at::kLong, "idx_mapping");
  check_state(positions, at::kLong, "positions");
  check_state(temperature, at::kFloat, "temperature");
  check_state(top_k, at::kInt, "top_k");
  check_state(top_p, at::kFloat, "top_p");
  check_state(presence, at::kFloat, "presence");
  check_state(repetition, at::kFloat, "repetition");
  check_state(seeds, at::kLong, "seeds");
  TORCH_CHECK(prompt_bits.is_cuda() && prompt_bits.scalar_type() == at::kInt && prompt_bits.stride(1) == 1,
              "prompt_bits must be a CUDA int32 [slots, words] tensor with contiguous rows");
  TORCH_CHECK(output_bits.is_cuda() && output_bits.scalar_type() == at::kInt && output_bits.stride(1) == 1,
              "output_bits must be a CUDA int32 [slots, words] tensor with contiguous rows");
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) % 8 == 0 && logits.size(1) <= (1 << 18),
              "logits must be [rows, vocab] with vocab divisible by 8 and <= 2^18");
  TORCH_CHECK(logits.stride(1) == 1 && logits.stride(0) % 8 == 0,
              "logits rows must be contiguous and eight-element aligned");
  args.logits = logits.data_ptr();
  args.logits_stride = logits.stride(0);
  args.vocab = static_cast<int>(logits.size(1));
  args.num_rows = static_cast<int>(logits.size(0));
  args.max_slots = static_cast<int>(seeds.numel());
  args.slots = idx_mapping.data_ptr<int64_t>();
  args.positions = positions.data_ptr<int64_t>();
  args.temperature = temperature.data_ptr<float>();
  args.top_k = top_k.data_ptr<int32_t>();
  args.top_p = top_p.data_ptr<float>();
  args.presence_penalty = presence.data_ptr<float>();
  args.repetition_penalty = repetition.data_ptr<float>();
  args.seeds = seeds.data_ptr<int64_t>();
  args.prompt_bits = prompt_bits.data_ptr<int32_t>();
  args.output_bits = output_bits.data_ptr<int32_t>();
  args.prompt_stride = prompt_bits.stride(0);
  args.output_stride = output_bits.stride(0);
  const int64_t words = (args.vocab + 31) / 32;
  TORCH_CHECK(prompt_bits.dim() == 2 && prompt_bits.size(1) >= words && prompt_bits.size(0) >= args.max_slots &&
                  output_bits.dim() == 2 && output_bits.size(1) >= words && output_bits.size(0) >= args.max_slots,
              "prompt_bits and output_bits must be [slots, ceil(vocab / 32)]");
  TORCH_CHECK(temperature.numel() >= args.max_slots && top_k.numel() >= args.max_slots &&
                  top_p.numel() >= args.max_slots && presence.numel() >= args.max_slots &&
                  repetition.numel() >= args.max_slots,
              "sampling-state arrays must cover every request-state slot");
}

void set_law(Q36SampleLaunchArgs& args, const OptTensor& q_n, const OptTensor& q_ids, const OptTensor& q_val,
             const OptTensor& q_lse) {
  TORCH_CHECK(q_n.has_value() == q_ids.has_value() && q_n.has_value() == q_val.has_value() &&
                  q_n.has_value() == q_lse.has_value(),
              "draft-law tensors must be supplied together");
  if (!q_n.has_value()) return;
  check_state(*q_n, at::kInt, "q_n");
  check_state(*q_ids, at::kInt, "q_ids");
  check_state(*q_val, at::kFloat, "q_val");
  check_state(*q_lse, at::kFloat, "q_lse");
  TORCH_CHECK(q_n->dim() == 2 && q_ids->dim() == 3 && q_val->sizes() == q_ids->sizes() &&
                  q_lse->sizes() == q_n->sizes() && q_ids->size(0) == q_n->size(0) &&
                  q_ids->size(1) == q_n->size(1) && q_ids->size(2) == 32,
              "draft law must be [slots, steps] and [slots, steps, 32]");
  TORCH_CHECK(q_n->size(0) == args.max_slots, "draft-law slot count must match the sampling state");
  args.q_n = q_n->data_ptr<int32_t>();
  args.q_ids = q_ids->data_ptr<int32_t>();
  args.q_val = q_val->data_ptr<float>();
  args.q_lse = q_lse->data_ptr<float>();
  args.q_num_steps = q_n->size(1);
}

void check_launch(cudaError_t rc, const char* op) {
  TORCH_CHECK(rc == cudaSuccess, op, " failed: ", cudaGetErrorString(rc));
}

std::tuple<Tensor, Tensor, Tensor> mtp_sample_verify(
    const Tensor& logits, const Tensor& draft_sampled, const Tensor& cu_num_logits, const Tensor& positions,
    const Tensor& idx_mapping, const Tensor& temperature, const Tensor& top_k, const Tensor& top_p,
    const Tensor& presence, const Tensor& repetition, const Tensor& seeds, const Tensor& prompt_bits,
    const Tensor& output_bits, const OptTensor& q_n, const OptTensor& q_ids, const OptTensor& q_val,
    const OptTensor& q_lse, int64_t max_rows, const OptTensor& seq_lens, const OptTensor& prefill_len,
    const OptTensor& row_slot, const OptTensor& row_pos, bool pdl, const OptTensor& tok_ids,
    const OptTensor& tok_pos, const OptTensor& logit_idx) {
  TORCH_CHECK(max_rows >= 1 && max_rows <= 16, "max_rows must be in 1..16");
  const bool drafts32 = draft_sampled.scalar_type() == at::kInt;
  check_state(draft_sampled, drafts32 ? at::kInt : at::kLong, "draft_sampled");
  check_state(cu_num_logits, at::kInt, "cu_num_logits");

  const bool fused = tok_ids.has_value();
  TORCH_CHECK(fused == tok_pos.has_value() && fused == logit_idx.has_value(),
              "tok_ids, tok_pos and logit_idx must be supplied together");
  TORCH_CHECK((fused || (draft_sampled.numel() == logits.size(0) && positions.numel() == logits.size(0))) &&
                  cu_num_logits.numel() >= 2,
              "verification metadata does not match the logits rows");
  TORCH_CHECK(seq_lens.has_value() == prefill_len.has_value(), "seq_lens and prefill_len must be supplied together");
  Q36SampleLaunchArgs args;
  set_common(args, logits, idx_mapping, positions, temperature, top_k, top_p, presence, repetition, seeds,
             prompt_bits, output_bits);
  args.num_reqs = static_cast<int>(cu_num_logits.numel() - 1);
  TORCH_CHECK(idx_mapping.numel() >= args.num_reqs, "idx_mapping must cover every request");
  args.max_rows = static_cast<int>(max_rows);
  args.cu_rows = cu_num_logits.data_ptr<int32_t>();
  TORCH_CHECK(row_slot.has_value() == row_pos.has_value(), "row_slot and row_pos must be supplied together");
  TORCH_CHECK(row_slot.has_value() || max_rows == 1, "several rows per request need row_slot and row_pos");
  if (row_slot.has_value()) {
    check_state(*row_slot, at::kLong, "row_slot");
    check_state(*row_pos, at::kInt, "row_pos");
    TORCH_CHECK(row_slot->numel() == logits.size(0) && row_pos->numel() == logits.size(0),
                "row_slot / row_pos must have one entry per logits row");
    args.row_slot = row_slot->data_ptr<int64_t>();
    args.row_pos = row_pos->data_ptr<int32_t>();
  }
  args.drafts = draft_sampled.data_ptr();
  args.drafts32 = drafts32;
  args.pdl = pdl;
  set_law(args, q_n, q_ids, q_val, q_lse);
  if (fused) {
    check_state(*tok_ids, at::kInt, "tok_ids");
    check_state(*tok_pos, at::kLong, "tok_pos");
    check_state(*logit_idx, at::kLong, "logit_idx");
    TORCH_CHECK(logit_idx->numel() == logits.size(0), "logit_idx must have one entry per logits row");
    TORCH_CHECK(row_slot.has_value() && prefill_len.has_value(),
                "the fused draft gather needs row_slot / row_pos and prefill_len");
    args.tok_ids = tok_ids->data_ptr<int32_t>();
    args.tok_pos = tok_pos->data_ptr<int64_t>();
    args.logit_idx = logit_idx->data_ptr<int64_t>();
  }
  if (seq_lens.has_value()) {
    check_state(*seq_lens, at::kInt, "seq_lens");
    check_state(*prefill_len, at::kInt, "prefill_len");
    TORCH_CHECK(seq_lens->numel() >= args.num_reqs && prefill_len->numel() >= args.max_slots,
                "seq_lens / prefill_len do not cover the batch");
    args.seq_lens = seq_lens->data_ptr<int32_t>();
    args.prefill_len = prefill_len->data_ptr<int32_t>();
  }
  const at::cuda::OptionalCUDAGuard guard(logits.device());
  auto sampled = at::empty({args.num_reqs, max_rows}, logits.options().dtype(at::kLong));
  auto num_sampled = at::empty({args.num_reqs}, logits.options().dtype(at::kInt));
  auto num_rejected = at::empty_like(num_sampled);
  if (args.num_reqs == 0) return {sampled, num_sampled, num_rejected};
  args.sampled = sampled.data_ptr<int64_t>();
  args.num_sampled = num_sampled.data_ptr<int32_t>();
  args.num_rejected = num_rejected.data_ptr<int32_t>();
  auto workspace = at::empty({static_cast<int64_t>(q36_sample_workspace_bytes(args))},
                             logits.options().dtype(at::kByte));
  check_launch(q36_sample_verify_launch(args, workspace.data_ptr(), q36_ops::stream_for(logits)),
               "q36_ops::mtp_sample_verify");
  return {sampled, num_sampled, num_rejected};
}

Tensor draft_impl(const Tensor& logits, const Tensor& draft_tokens, const Tensor& positions,
                  const Tensor& idx_mapping, const Tensor& temperature, const Tensor& draft_top_k,
                  const Tensor& top_p, const Tensor& presence, const Tensor& repetition, const Tensor& seeds,
                  const Tensor& prompt_bits, const Tensor& output_bits, Tensor& q_n, Tensor& q_ids,
                  Tensor& q_val, Tensor& q_lse, const Tensor& draft_step, bool pdl, int64_t prep_mode,
                  const Q36SampleAdvance& adv, Tensor* out = nullptr, int64_t q36_max_rows = 0,
                  const OptTensor& rider_src = std::nullopt, const OptTensor& rider_dst = std::nullopt,
                  const OptTensor& rider_req = std::nullopt) {
  TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.dim() == 2 && draft_tokens.scalar_type() == at::kLong &&
                  draft_tokens.size(0) >= logits.size(0),
              "draft_tokens must be a CUDA int64 [rows, steps] tensor covering the rows");
  TORCH_CHECK(draft_step.is_cuda() && draft_step.numel() == 1 && draft_step.scalar_type() == at::kLong,
              "draft_step must be a CUDA int64 scalar");
  Q36SampleLaunchArgs args;
  set_common(args, logits, idx_mapping, positions, temperature, draft_top_k, top_p, presence, repetition, seeds,
             prompt_bits, output_bits);
  TORCH_CHECK(idx_mapping.numel() >= logits.size(0) && positions.numel() >= logits.size(0),
              "idx_mapping and positions must cover the rows");
  set_law(args, q_n, q_ids, q_val, q_lse);
  TORCH_CHECK(args.q_num_steps >= 1 && args.q_num_steps <= 15 && draft_tokens.size(1) >= args.q_num_steps - 1,
              "draft steps must be in 1..15 and covered by draft_tokens");
  args.num_reqs = static_cast<int>(logits.size(0));
  args.max_rows = static_cast<int>(args.q_num_steps);
  args.draft_step = draft_step.data_ptr<int64_t>();
  args.pdl = pdl;
  args.prep_mode = static_cast<int>(prep_mode);
  args.drafts = draft_tokens.data_ptr<int64_t>();
  args.draft_stride = draft_tokens.stride(1);
  args.draft_row_stride = draft_tokens.stride(0);
  args.adv = adv;
  args.draft_q36_max_rows = static_cast<int>(q36_max_rows);

  TORCH_CHECK(rider_src.has_value() == rider_dst.has_value(), "rider_src and rider_dst must be supplied together");
  if (rider_src.has_value()) {
    const Tensor& rs = *rider_src;
    const Tensor& rd = *rider_dst;
    TORCH_CHECK(rs.is_cuda() && rd.is_cuda() && rs.scalar_type() == at::kBFloat16 && rd.scalar_type() == at::kBFloat16 &&
                    rs.dim() == 2 && rd.dim() == 2 && rs.size(1) == rd.size(1) && rs.size(1) % 8 == 0 &&
                    rs.stride(1) == 1 && rd.stride(1) == 1 && rs.stride(0) % 8 == 0 && rd.stride(0) % 8 == 0 &&
                    rs.size(0) >= logits.size(0) && rd.size(0) >= logits.size(0) &&
                    reinterpret_cast<uintptr_t>(rs.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(rd.data_ptr()) % 16 == 0,
                "rider_src / rider_dst must be bf16 [>= rows, H] (H % 8 == 0) with 16-byte aligned rows");
    args.rider_src = rs.data_ptr();
    args.rider_src_ld = rs.stride(0);
    args.rider_dst = rd.data_ptr();
    args.rider_dst_ld = rd.stride(0);
    args.rider_h = static_cast<int>(rs.size(1));
  }
  if (rider_req.has_value()) {
    const Tensor& rq = *rider_req;
    TORCH_CHECK(rq.is_cuda() && rq.scalar_type() == at::kLong && rq.dim() == 2 && rq.stride(1) == 1 &&
                    rq.size(0) >= args.max_slots && rq.size(1) >= args.q_num_steps,
                "rider_req must be a CUDA int64 [slots, >= draft steps] tensor with contiguous rows");
    args.rider_req = rq.data_ptr<int64_t>();
    args.rider_req_ld = rq.stride(0);
  }
  const at::cuda::OptionalCUDAGuard guard(logits.device());

  Tensor sampled = out ? *out : at::empty({args.num_reqs}, logits.options().dtype(at::kLong));
  if (out) {
    TORCH_CHECK(out->is_cuda() && out->scalar_type() == at::kLong && out->dim() == 1 && out->size(0) >= args.num_reqs,
                "out must be a CUDA int64 [>= rows] tensor");
    args.draft_out_stride = out->stride(0);
  }
  if (args.num_reqs == 0) return sampled;
  args.draft_out = sampled.data_ptr<int64_t>();
  auto workspace = at::empty({static_cast<int64_t>(q36_sample_workspace_bytes(args))},
                             logits.options().dtype(at::kByte));
  check_launch(q36_sample_draft_launch(args, workspace.data_ptr(), q36_ops::stream_for(logits)),
               "q36_ops::mtp_sample_draft");
  return sampled;
}

Tensor mtp_sample_draft(const Tensor& logits, const Tensor& draft_tokens, const Tensor& positions,
                        const Tensor& idx_mapping, const Tensor& temperature, const Tensor& draft_top_k,
                        const Tensor& top_p, const Tensor& presence, const Tensor& repetition, const Tensor& seeds,
                        const Tensor& prompt_bits, const Tensor& output_bits, Tensor& q_n, Tensor& q_ids,
                        Tensor& q_val, Tensor& q_lse, const Tensor& draft_step, bool pdl, int64_t prep_mode) {
  return draft_impl(logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence,
                    repetition, seeds, prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, draft_step, pdl, prep_mode,
                    Q36SampleAdvance{});
}

void mtp_sample_draft_out(const Tensor& logits, const Tensor& draft_tokens, const Tensor& positions,
                          const Tensor& idx_mapping, const Tensor& temperature, const Tensor& draft_top_k,
                          const Tensor& top_p, const Tensor& presence, const Tensor& repetition, const Tensor& seeds,
                          const Tensor& prompt_bits, const Tensor& output_bits, Tensor& q_n, Tensor& q_ids,
                          Tensor& q_val, Tensor& q_lse, const Tensor& draft_step, bool pdl, int64_t prep_mode,
                          Tensor& out, int64_t q36_max_rows, const OptTensor& rider_src, const OptTensor& rider_dst,
                          const OptTensor& rider_req) {
  draft_impl(logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence, repetition, seeds,
             prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, draft_step, pdl, prep_mode, Q36SampleAdvance{}, &out,
             q36_max_rows, rider_src, rider_dst, rider_req);
}

Tensor mtp_sample_draft_q36(const Tensor& logits, const Tensor& draft_tokens, const Tensor& positions,
                            const Tensor& idx_mapping, const Tensor& temperature, const Tensor& draft_top_k,
                            const Tensor& top_p, const Tensor& presence, const Tensor& repetition, const Tensor& seeds,
                            const Tensor& prompt_bits, const Tensor& output_bits, Tensor& q_n, Tensor& q_ids,
                            Tensor& q_val, Tensor& q_lse, const Tensor& draft_step, bool pdl, int64_t prep_mode,
                            int64_t q36_max_rows) {
  return draft_impl(logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence,
                    repetition, seeds, prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, draft_step, pdl, prep_mode,
                    Q36SampleAdvance{}, nullptr, q36_max_rows);
}

Tensor mtp_sample_draft_adv(const Tensor& logits, Tensor& draft_tokens, Tensor& positions, const Tensor& idx_mapping,
                            const Tensor& temperature, const Tensor& draft_top_k, const Tensor& top_p,
                            const Tensor& presence, const Tensor& repetition, const Tensor& seeds,
                            const Tensor& prompt_bits, const Tensor& output_bits, Tensor& q_n, Tensor& q_ids,
                            Tensor& q_val, Tensor& q_lse, const Tensor& draft_step, bool pdl, int64_t prep_mode,
                            const Tensor& hidden_src, Tensor& hidden_dst, Tensor& input_ids, Tensor& adv_positions,
                            Tensor& seq_lens, Tensor& step_counter, const Tensor& max_model_len, Tensor& slots,
                            const Tensor& meta, int64_t step, int64_t k) {
  const int64_t rows = logits.size(0);
  TORCH_CHECK(step >= 1 && step < k && k <= draft_tokens.size(1), "step in 1..k-1, k <= draft_tokens columns");
  TORCH_CHECK(draft_step.data_ptr() != step_counter.data_ptr(), "draft_step must not be the pass counter");
  TORCH_CHECK(hidden_src.is_cuda() && hidden_dst.is_cuda() && hidden_src.scalar_type() == at::kBFloat16 &&
                  hidden_dst.scalar_type() == at::kBFloat16 && hidden_src.dim() == 2 && hidden_dst.dim() == 2 &&
                  hidden_src.size(1) == hidden_dst.size(1) && hidden_src.size(1) % 8 == 0 &&
                  hidden_src.size(1) <= 4096 &&
                  hidden_src.stride(1) == 1 && hidden_dst.stride(1) == 1 && hidden_src.stride(0) % 8 == 0 &&
                  hidden_dst.stride(0) % 8 == 0 && hidden_src.size(0) >= rows && hidden_dst.size(0) >= rows &&
                  reinterpret_cast<uintptr_t>(hidden_src.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(hidden_dst.data_ptr()) % 16 == 0,
              "hidden_src / hidden_dst must be bf16 [>= rows, H] with 16-byte aligned rows");
  TORCH_CHECK(input_ids.scalar_type() == at::kInt && adv_positions.scalar_type() == at::kLong &&
                  seq_lens.scalar_type() == at::kInt && positions.scalar_type() == at::kLong &&
                  step_counter.scalar_type() == at::kLong && max_model_len.scalar_type() == at::kInt &&
                  slots.scalar_type() == at::kLong && meta.scalar_type() == at::kLong && input_ids.numel() >= rows &&
                  adv_positions.numel() >= rows && seq_lens.numel() >= rows,
              "advance buffers: int32 input_ids / seq_lens / max_model_len, int64 positions / counter / slots / meta");
  TORCH_CHECK(slots.dim() == 2 && meta.dim() == 3 && meta.size(1) == slots.size(0) && slots.size(0) <= kAdvMaxGroups &&
                  slots.stride(1) == 1 && meta.stride(2) == 1 && meta.size(0) >= k - 2 && meta.size(2) >= rows &&
                  slots.size(1) >= rows,
              "slots [groups <= 8, >= rows], meta [>= k - 2, groups, >= rows]");
  Q36SampleAdvance adv;
  adv.step = static_cast<int>(step);
  adv.k = static_cast<int>(k);
  adv.hidden = static_cast<int>(hidden_src.size(1));
  adv.hidden_src = hidden_src.data_ptr();
  adv.hidden_src_ld = hidden_src.stride(0);
  adv.hidden_dst = hidden_dst.data_ptr();
  adv.hidden_dst_ld = hidden_dst.stride(0);
  adv.drafts = draft_tokens.data_ptr<int64_t>();
  adv.drafts_ld = draft_tokens.stride(0);
  adv.input_ids = input_ids.data_ptr<int32_t>();
  adv.positions = adv_positions.data_ptr<int64_t>();
  adv.seq_lens = seq_lens.data_ptr<int32_t>();
  adv.sample_src = positions.data_ptr<int64_t>();
  adv.step_counter = step_counter.data_ptr<int64_t>();
  adv.max_model_len = max_model_len.data_ptr<int32_t>();
  adv.slots = slots.data_ptr<int64_t>();
  adv.slots_ld = slots.stride(0);
  adv.meta = meta.data_ptr<int64_t>();
  adv.meta_ld = meta.stride(1);
  adv.groups = static_cast<int>(slots.size(0));
  return draft_impl(logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence,
                    repetition, seeds, prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, draft_step, pdl, prep_mode,
                    adv);
}

}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def(
      "mtp_sample_verify(Tensor logits, Tensor draft_sampled, Tensor cu_num_logits, Tensor positions, "
      "Tensor idx_mapping, Tensor temperature, Tensor top_k, Tensor top_p, Tensor presence, Tensor repetition, "
      "Tensor seeds, Tensor prompt_bits, Tensor output_bits, Tensor? q_n, Tensor? q_ids, Tensor? q_val, "
      "Tensor? q_lse, int max_rows, Tensor? seq_lens, Tensor? prefill_len, Tensor? row_slot, Tensor? row_pos, "
      "bool pdl, Tensor? tok_ids=None, Tensor? tok_pos=None, Tensor? logit_idx=None) -> (Tensor, Tensor, Tensor)");
  m.def(
      "mtp_sample_draft(Tensor logits, Tensor draft_tokens, Tensor positions, Tensor idx_mapping, "
      "Tensor temperature, Tensor draft_top_k, Tensor top_p, Tensor presence, Tensor repetition, Tensor seeds, "
      "Tensor prompt_bits, Tensor output_bits, Tensor(a!) q_n, Tensor(b!) q_ids, Tensor(c!) q_val, "
      "Tensor(d!) q_lse, Tensor draft_step, bool pdl, int prep_mode=0) -> Tensor");
  m.def(
      "mtp_sample_draft_out(Tensor logits, Tensor draft_tokens, Tensor positions, Tensor idx_mapping, "
      "Tensor temperature, Tensor draft_top_k, Tensor top_p, Tensor presence, Tensor repetition, Tensor seeds, "
      "Tensor prompt_bits, Tensor output_bits, Tensor(a!) q_n, Tensor(b!) q_ids, Tensor(c!) q_val, "
      "Tensor(d!) q_lse, Tensor draft_step, bool pdl, int prep_mode, Tensor(e!) out, int q36_max_rows, "
      "Tensor? rider_src=None, Tensor(f!)? rider_dst=None, Tensor(g!)? rider_req=None) -> ()");
  m.def(
      "mtp_sample_draft_q36(Tensor logits, Tensor draft_tokens, Tensor positions, Tensor idx_mapping, "
      "Tensor temperature, Tensor draft_top_k, Tensor top_p, Tensor presence, Tensor repetition, Tensor seeds, "
      "Tensor prompt_bits, Tensor output_bits, Tensor(a!) q_n, Tensor(b!) q_ids, Tensor(c!) q_val, "
      "Tensor(d!) q_lse, Tensor draft_step, bool pdl, int prep_mode, int q36_max_rows) -> Tensor");
  m.def(
      "mtp_sample_draft_adv(Tensor logits, Tensor(e!) draft_tokens, Tensor(f!) positions, Tensor idx_mapping, "
      "Tensor temperature, Tensor draft_top_k, Tensor top_p, Tensor presence, Tensor repetition, Tensor seeds, "
      "Tensor prompt_bits, Tensor output_bits, Tensor(a!) q_n, Tensor(b!) q_ids, Tensor(c!) q_val, "
      "Tensor(d!) q_lse, Tensor draft_step, bool pdl, int prep_mode, Tensor hidden_src, Tensor(g!) hidden_dst, "
      "Tensor(h!) input_ids, Tensor(i!) adv_positions, Tensor(j!) seq_lens, Tensor(k!) step_counter, "
      "Tensor max_model_len, Tensor(l!) slots, Tensor meta, int step, int k) -> Tensor");
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("mtp_sample_verify", &mtp_sample_verify);
  m.impl("mtp_sample_draft", &mtp_sample_draft);
  m.impl("mtp_sample_draft_adv", &mtp_sample_draft_adv);
  m.impl("mtp_sample_draft_out", &mtp_sample_draft_out);
  m.impl("mtp_sample_draft_q36", &mtp_sample_draft_q36);
}
