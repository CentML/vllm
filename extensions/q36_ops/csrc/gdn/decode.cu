// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <mutex>
#include <unordered_map>

#include "q36_ops/common.h"
#include "vendor/gdn/gdn_decode.cu"
#include "glue.cuh"

namespace q36_ops::gdn {
namespace {

namespace qg = q36k::gdn;
using qg::DecodeParams;

constexpr int64_t kHV = Q36K_GDN_HV, kD = 128, kConv = Q36K_GDN_CONV_DIM, kQkvz = kConv + kHV * kD;
constexpr int64_t kBa = Q36K_GDN_BA_DIM, kHidden = 2048, kPendBytes = Q36K_GDN_PEND_BYTES;
constexpr int64_t kSsmElems = Q36K_GDN_SSM_ELEMS;

const void* opt_ptr(const std::optional<at::Tensor>& t) { return t.has_value() ? t->data_ptr() : nullptr; }

void check_i32(const at::Tensor& t, const char* name, int64_t min_numel) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt && t.is_contiguous(), name, ": contiguous int32 CUDA");
  TORCH_CHECK(t.numel() >= min_numel, name, ": needs >= ", min_numel, " elements, has ", t.numel());
}

q36k_gdn_state state_of(const at::Tensor& ssm, const at::Tensor& conv, const at::Tensor& pend, int64_t min_conv_rows) {
  TORCH_CHECK(ssm.is_cuda() && ssm.scalar_type() == at::kBFloat16 && ssm.dim() == 4 && ssm.size(1) == kHV &&
                  ssm.size(2) == kD && ssm.size(3) == kD && ssm.stride(3) == 1 && ssm.stride(2) == kD &&
                  ssm.stride(1) == kD * kD,
              "ssm: bf16 [S, 32, 128, 128] with contiguous inner dims");
  TORCH_CHECK(ssm.stride(0) % 8 == 0 && ssm.stride(0) >= kSsmElems &&
                  reinterpret_cast<uintptr_t>(ssm.data_ptr()) % 16 == 0,
              "ssm: slot stride a multiple of 8 elements, 16-B aligned base");
  TORCH_CHECK(conv.is_cuda() && conv.scalar_type() == at::kBFloat16 && conv.dim() == 3 && conv.size(2) == kConv &&
                  conv.stride(2) == 1 && conv.stride(1) == kConv && conv.size(1) >= min_conv_rows,
              "conv: bf16 [S, R >= ", min_conv_rows, ", 8192] with row stride 8192");
  TORCH_CHECK(conv.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(conv.data_ptr()) % 16 == 0,
              "conv: slot stride a multiple of 8 elements, 16-B aligned base");
  TORCH_CHECK(pend.is_cuda() && pend.scalar_type() == at::kByte && pend.dim() == 2 && pend.size(1) >= kPendBytes &&
                  pend.stride(1) == 1 && pend.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(pend.data_ptr()) % 16 == 0,
              "pend: u8 [P, >= ", kPendBytes, "], slot stride a multiple of 16, 16-B aligned");
  q36k_gdn_state st{};
  st.ssm = ssm.data_ptr();
  st.ssm_stride = ssm.stride(0);
  st.conv = conv.data_ptr();
  st.conv_stride = conv.stride(0);
  st.pend = pend.data_ptr();
  st.pend_stride = pend.stride(0);
  return st;
}

q36k_gdn_ckpt ckpt_of(const std::optional<at::Tensor>& ck_ssm, const std::optional<at::Tensor>& ck_conv) {
  q36k_gdn_ckpt ck{};
  if (!ck_ssm.has_value()) return ck;
  TORCH_CHECK(ck_conv.has_value(), "ck_ssm and ck_conv go together");
  const auto& s = *ck_ssm;
  const auto& c = *ck_conv;
  TORCH_CHECK(s.scalar_type() == at::kBFloat16 && s.dim() == 4 && s.stride(1) == kD * kD && s.stride(0) % 8 == 0,
              "ck_ssm: bf16 [C, 32, 128, 128]");
  TORCH_CHECK(c.scalar_type() == at::kBFloat16 && c.dim() == 3 && c.size(1) >= 3 && c.stride(1) == kConv &&
                  c.stride(0) % 8 == 0,
              "ck_conv: bf16 [C, >= 3, 8192]");
  ck.ssm = s.data_ptr();
  ck.ssm_stride = s.stride(0);
  ck.conv = c.data_ptr();
  ck.conv_stride = c.stride(0);
  return ck;
}

CUtensorMap state_map(void* ssm, int64_t ssm_stride) {
  static std::mutex mu;
  static std::unordered_map<uint64_t, std::unordered_map<int64_t, CUtensorMap>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto& per = cache[reinterpret_cast<uint64_t>(ssm)];
  auto it = per.find(ssm_stride);
  if (it != per.end()) return it->second;
  constexpr uint64_t kSlots = 1ull << 20;
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(kD), static_cast<cuuint64_t>(kHV * kD), kSlots};
  const cuuint64_t strides[2] = {static_cast<cuuint64_t>(kD * 2), static_cast<cuuint64_t>(ssm_stride) * 2};
  const cuuint32_t box[3] = {64, static_cast<cuuint32_t>(kD), 1};
  const cuuint32_t es[3] = {1, 1, 1};
  CUtensorMap tm{};
  const CUresult r = cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ssm, dims, strides, box, es,
                                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "gdn: ssm pool / stride not encodable as a TMA map (CUresult ", static_cast<int>(r),
              ")");
  per.emplace(ssm_stride, tm);
  return tm;
}

template <typename K>
void set_smem(K kernel, int bytes) {

  static std::mutex mu;
  static std::unordered_map<uint64_t, bool> done;
  int dev = 0;
  Q36_CUDA_CHECK(cudaGetDevice(&dev));
  const uint64_t key = reinterpret_cast<uint64_t>(reinterpret_cast<const void*>(kernel)) ^ (uint64_t(dev) << 56);
  std::lock_guard<std::mutex> lock(mu);
  if (done[key]) return;
  Q36_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  done[key] = true;
}

struct Launch {
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attrs[2]{};
  Launch(dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, int cluster = 1) {
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    int n = 0;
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
  }
};

template <int QL, int MQ>
void launch_persistent(const DecodeParams& p, const CUtensorMap& tm, int sms, cudaStream_t stream, bool pdl) {
  auto kernel = qg::decode_kernel<QL, MQ>;
  constexpr int smem = qg::Lay<MQ>::kSmBytes;
  set_smem(kernel, smem);
  const int64_t units = static_cast<int64_t>(p.nseq) * Q36K_GDN_HK;
  Launch l(dim3(static_cast<unsigned>(std::min<int64_t>(units, sms))), dim3(qg::kNT), smem, stream, pdl);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, kernel, tm, p));
}

template <int QL, int NQ>
void launch_small(const DecodeParams& p, cudaStream_t stream, bool pdl) {
  auto kernel = qg::small_decode_kernel<QL, NQ>;
  const int64_t units = static_cast<int64_t>(p.nseq) * Q36K_GDN_HK;
  Launch l(dim3(static_cast<unsigned>(units * qg::kSmCl)), dim3(qg::kSmNT), 0, stream, pdl, qg::kSmCl);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, kernel, p));
}

template <int QL>
void launch_family(const DecodeParams& p, const CUtensorMap* tm, int family, int sms, cudaStream_t stream,
                   bool pdl) {
  if (family == 1) {
    if (p.max_q <= 6) {
      launch_small<QL, 6>(p, stream, pdl);
    } else {
      launch_small<QL, 7>(p, stream, pdl);
    }
    return;
  }
  if (p.max_q <= 5) {
    launch_persistent<QL, 5>(p, *tm, sms, stream, pdl);
  } else if (p.max_q == 6) {
    launch_persistent<QL, 6>(p, *tm, sms, stream, pdl);
  } else {
    launch_persistent<QL, 7>(p, *tm, sms, stream, pdl);
  }
}

q36k_gdn_batch batch_of(const at::Tensor& cu_seqlens, const at::Tensor& positions, const at::Tensor& slots,
                        const std::optional<at::Tensor>& rslots, const std::optional<at::Tensor>& ckpt_start,
                        const std::optional<at::Tensor>& ckpt_dst, int64_t n, bool need_cu) {
  if (need_cu) check_i32(cu_seqlens, "cu_seqlens", n + 1);
  check_i32(positions, "positions", 1);
  check_i32(slots, "slots", n);
  if (rslots.has_value()) check_i32(*rslots, "rslots", n);
  TORCH_CHECK(ckpt_start.has_value() == ckpt_dst.has_value(), "ckpt_start and ckpt_dst go together");
  if (ckpt_start.has_value()) {
    check_i32(*ckpt_start, "ckpt_start", n);
    check_i32(*ckpt_dst, "ckpt_dst", 1);
  }
  q36k_gdn_batch b{};
  b.cu_seqlens = need_cu ? cu_seqlens.data_ptr<int32_t>() : nullptr;
  b.positions = positions.data_ptr<int32_t>();
  b.slots = slots.data_ptr<int32_t>();
  b.ckpt_start = ckpt_start.has_value() ? ckpt_start->data_ptr<int32_t>() : nullptr;
  b.ckpt_dst = ckpt_dst.has_value() ? ckpt_dst->data_ptr<int32_t>() : nullptr;
  b.rslots = rslots.has_value() ? rslots->data_ptr<int32_t>() : nullptr;
  return b;
}

void gdn_decode(const at::Tensor& qkvz, const std::optional<at::Tensor>& ba, const std::optional<at::Tensor>& xn,
                const std::optional<at::Tensor>& w_ba, const at::Tensor& params, at::Tensor& ssm, at::Tensor& conv,
                at::Tensor& pend, const at::Tensor& cu_seqlens, const at::Tensor& positions, const at::Tensor& slots,
                const std::optional<at::Tensor>& rslots, const at::Tensor& n_commit, const at::Tensor& ring_len,
                const std::optional<at::Tensor>& out, const std::optional<at::Tensor>& xq,
                const std::optional<at::Tensor>& xsf, int64_t quant_layout, int64_t q_m,
                const std::optional<at::Tensor>& ck_ssm, const std::optional<at::Tensor>& ck_conv,
                const std::optional<at::Tensor>& ckpt_start, const std::optional<at::Tensor>& ckpt_dst,
                int64_t num_seqs, int64_t max_q, int64_t family, bool pdl,
                const std::optional<at::Tensor>& nseq_dev, int64_t pdl_trigger,
                const std::optional<at::Tensor>& grid_dev) {
  TORCH_CHECK(family == 0 || family == 1, "gdn_decode: family 0 (persistent) or 1 (small)");

  TORCH_CHECK(!grid_dev.has_value() || family == 0, "gdn_decode: grid_dev needs the persistent family");
  TORCH_CHECK(!grid_dev.has_value() || !xq.has_value() || q_m % 128 == 0,
              "gdn_decode: grid_dev with MXFP8 output needs q_m a multiple of 128");
  if (grid_dev.has_value()) check_i32(*grid_dev, "grid_dev", 1);

  TORCH_CHECK(!nseq_dev.has_value() || family == 0, "gdn_decode: nseq_dev needs the persistent family");
  if (nseq_dev.has_value()) check_i32(*nseq_dev, "nseq_dev", 1);
  TORCH_CHECK(max_q >= 1 && max_q <= Q36K_GDN_MAX_Q, "gdn_decode: max_q in 1..", Q36K_GDN_MAX_Q);
  TORCH_CHECK(num_seqs >= 0 && num_seqs <= (family == 1 ? 256 : (1 << 24)), "gdn_decode: num_seqs out of range");
  if (num_seqs == 0) return;
  const at::cuda::OptionalCUDAGuard guard(qkvz.device());
  TORCH_CHECK(qkvz.scalar_type() == at::kBFloat16 && qkvz.dim() == 2 && qkvz.stride(1) == 1 &&
                  qkvz.size(1) >= kQkvz && qkvz.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(qkvz.data_ptr()) % 16 == 0,
              "qkvz: bf16 [rows, >= 12288], row stride a multiple of 8, 16-B aligned");
  TORCH_CHECK(params.scalar_type() == at::kByte && params.numel() >= static_cast<int64_t>(qg::kParBytes) &&
                  reinterpret_cast<uintptr_t>(params.data_ptr()) % 16 == 0,
              "params: u8 [66304], 16-B aligned");
  check_i32(n_commit, "n_commit", 1);
  check_i32(ring_len, "ring_len", 1);
  DecodeParams p{};
  p.qkvz = reinterpret_cast<const __nv_bfloat16*>(qkvz.data_ptr());
  p.ld_qkvz = qkvz.stride(0);
  if (ba.has_value()) {
    TORCH_CHECK(ba->scalar_type() == at::kBFloat16 && ba->dim() == 2 && ba->stride(1) == 1 && ba->size(1) >= kBa &&
                    ba->stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(ba->data_ptr()) % 16 == 0,
                "ba: bf16 [rows, 64], row stride a multiple of 8, 16-B aligned");
    p.ba = reinterpret_cast<const __nv_bfloat16*>(ba->data_ptr());
    p.ld_ba = ba->stride(0);
    p.fold = 0;
  } else {
    TORCH_CHECK(xn.has_value() && w_ba.has_value(), "gdn_decode: without ba, xn and w_ba are required");
    TORCH_CHECK(xn->scalar_type() == at::kBFloat16 && xn->dim() == 2 && xn->stride(1) == 1 &&
                    xn->size(1) == kHidden && xn->stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(xn->data_ptr()) % 16 == 0,
                "xn: bf16 [rows, 2048], row stride a multiple of 8, 16-B aligned");
    TORCH_CHECK(w_ba->scalar_type() == at::kBFloat16 && w_ba->is_contiguous() && w_ba->numel() == kBa * kHidden &&
                    reinterpret_cast<uintptr_t>(w_ba->data_ptr()) % 16 == 0,
                "w_ba: contiguous bf16 [64, 2048] (rows in_proj_b; in_proj_a)");
    p.xn = reinterpret_cast<const __nv_bfloat16*>(xn->data_ptr());
    p.ld_xn = xn->stride(0);
    p.w_ba = reinterpret_cast<const __nv_bfloat16*>(w_ba->data_ptr());
    p.fold = 1;
  }
  int ql = 0;
  if (xq.has_value()) {
    TORCH_CHECK(quant_layout == 1 || quant_layout == 2, "quant_layout: 1 (R8c4) or 2 (R128c4)");
    TORCH_CHECK(xsf.has_value() && q_m >= 1, "xq needs xsf and q_m >= 1");
    TORCH_CHECK(xq->is_contiguous() && xq->element_size() == 1 && reinterpret_cast<uintptr_t>(xq->data_ptr()) % 16 == 0,
                "xq: contiguous e4m3 [m, 4096], 16-B aligned");
    p.xq = static_cast<uint8_t*>(xq->data_ptr());
    p.xsf = static_cast<uint8_t*>(xsf->data_ptr());
    p.q_m = q_m;
    ql = static_cast<int>(quant_layout);
  }
  TORCH_CHECK(out.has_value() || ql != 0, "gdn_decode: out is required unless MXFP8 output is on");
  if (out.has_value()) {
    TORCH_CHECK(out->scalar_type() == at::kBFloat16 && out->stride(-1) == 1 &&
                    reinterpret_cast<uintptr_t>(out->data_ptr()) % 8 == 0,
                "out: bf16 rows of 4096 (inner contiguous), 8-B aligned");
    const int64_t ld = out->dim() == 3 ? out->stride(0) : out->stride(0);
    TORCH_CHECK(ld % 4 == 0 && ld >= kHV * kD, "out: row stride a multiple of 4, >= 4096");
    p.out = reinterpret_cast<__nv_bfloat16*>(out->data_ptr());
    p.ld_out = ld;
  }
  p.par = static_cast<const uint8_t*>(params.data_ptr());
  p.st = state_of(ssm, conv, pend, 3 + max_q - 1);
  p.ck = ckpt_of(ck_ssm, ck_conv);
  p.b = batch_of(cu_seqlens, positions, slots, rslots, ckpt_start, ckpt_dst, num_seqs, true);
  p.n_commit = n_commit.data_ptr<int32_t>();
  p.ring_len = const_cast<int32_t*>(ring_len.data_ptr<int32_t>());
  p.nseq = static_cast<int>(num_seqs);
  p.nseq_dev = nseq_dev.has_value() ? nseq_dev->data_ptr<int32_t>() : nullptr;
  p.grid_dev = grid_dev.has_value() ? grid_dev->data_ptr<int32_t>() : nullptr;
  p.max_q = static_cast<int>(max_q);
  p.commit = 0;
  TORCH_CHECK(pdl_trigger == 1 || pdl_trigger == 2, "gdn_decode: pdl_trigger 1 (early) or 2 (late)");

  p.pdl = pdl ? (pdl_trigger == 2 && family == 0 ? 2 : 1) : 0;
  const cudaStream_t stream = q36_ops::stream_for(qkvz);
  CUtensorMap tm{};
  if (family == 0) tm = state_map(ssm.data_ptr(), ssm.stride(0));
  const int sms = q36_ops::sm_count(qkvz);
  switch (ql) {
    case 0:
      launch_family<0>(p, &tm, static_cast<int>(family), sms, stream, pdl);
      break;
    case 1:
      launch_family<1>(p, &tm, static_cast<int>(family), sms, stream, pdl);
      break;
    default:
      launch_family<2>(p, &tm, static_cast<int>(family), sms, stream, pdl);
      break;
  }
}

void gdn_replay_advance(const at::Tensor& cu_seqlens, const at::Tensor& slots, const std::optional<at::Tensor>& rslots,
                        const at::Tensor& n_commit, at::Tensor& ring_len, int64_t num_seqs, int64_t max_q,
                        bool flush_all) {
  if (num_seqs == 0) return;
  const at::cuda::OptionalCUDAGuard guard(slots.device());
  check_i32(cu_seqlens, "cu_seqlens", num_seqs + 1);
  check_i32(slots, "slots", num_seqs);
  if (rslots.has_value()) check_i32(*rslots, "rslots", num_seqs);
  check_i32(n_commit, "n_commit", 1);
  check_i32(ring_len, "ring_len", 1);
  DecodeParams p{};
  p.b.cu_seqlens = cu_seqlens.data_ptr<int32_t>();
  p.b.slots = slots.data_ptr<int32_t>();
  p.b.rslots = rslots.has_value() ? rslots->data_ptr<int32_t>() : nullptr;
  p.n_commit = n_commit.data_ptr<int32_t>();
  p.ring_len = ring_len.data_ptr<int32_t>();
  p.nseq = static_cast<int>(num_seqs);
  p.max_q = static_cast<int>(max_q);
  p.commit = flush_all ? 1 : 0;
  Launch l(dim3(static_cast<unsigned>((num_seqs + 255) / 256)), dim3(256), 0, q36_ops::stream_for(slots), false);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, qg::replay_advance_kernel, p));
}

void gdn_commit(at::Tensor& ssm, at::Tensor& conv, const at::Tensor& pend, const at::Tensor& positions,
                const at::Tensor& slots, const std::optional<at::Tensor>& rslots, const at::Tensor& n_commit,
                const at::Tensor& ring_len, const std::optional<at::Tensor>& ck_ssm,
                const std::optional<at::Tensor>& ck_conv, const std::optional<at::Tensor>& ckpt_start,
                const std::optional<at::Tensor>& ckpt_dst, int64_t num_seqs, bool pdl) {
  if (num_seqs == 0) return;
  const at::cuda::OptionalCUDAGuard guard(ssm.device());
  check_i32(n_commit, "n_commit", 1);
  check_i32(ring_len, "ring_len", 1);
  check_i32(positions, "positions", num_seqs);
  DecodeParams p{};
  p.st = state_of(ssm, conv, pend, 3 + Q36K_GDN_MAX_Q - 1 - 1);
  p.ck = ckpt_of(ck_ssm, ck_conv);
  p.b = batch_of(positions, positions, slots, rslots, ckpt_start, ckpt_dst, num_seqs, false);
  p.n_commit = n_commit.data_ptr<int32_t>();
  p.ring_len = const_cast<int32_t*>(ring_len.data_ptr<int32_t>());
  p.commit = 1;
  p.nseq = static_cast<int>(num_seqs);
  p.pdl = pdl ? 1 : 0;
  const cudaStream_t stream = q36_ops::stream_for(ssm);
  const CUtensorMap tm = state_map(ssm.data_ptr(), ssm.stride(0));
  launch_persistent<0, 1>(p, tm, q36_ops::sm_count(ssm), stream, pdl);
  Launch l(dim3(static_cast<unsigned>(num_seqs), static_cast<unsigned>(kConv / 1024)), dim3(128), 0, stream, pdl);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, qg::commit_conv_kernel, p));
}

void gdn_prefetch_state(const at::Tensor& ssm, const at::Tensor& conv, const at::Tensor& pend,
                        const std::optional<at::Tensor>& w_ba, const std::optional<at::Tensor>& params,
                        const at::Tensor& slots, const std::optional<at::Tensor>& rslots, int64_t num_seqs) {
  TORCH_CHECK(num_seqs >= 0 && num_seqs <= 256, "gdn_prefetch_state: num_seqs in 0..256");
  const at::cuda::OptionalCUDAGuard guard(ssm.device());
  const q36k_gdn_state st = state_of(ssm, conv, pend, 1);
  if (num_seqs > 0) check_i32(slots, "slots", num_seqs);
  if (rslots.has_value() && num_seqs > 0) check_i32(*rslots, "rslots", num_seqs);
  qg::PfRegions g{};
  g.p[0] = static_cast<const char*>(opt_ptr(w_ba));
  g.bytes[0] = w_ba.has_value() ? kBa * kHidden * 2 : 0;
  g.p[1] = static_cast<const char*>(opt_ptr(params));
  g.bytes[1] = params.has_value() ? static_cast<int64_t>(qg::kParBytes) : 0;
  const int64_t chunks = num_seqs * qg::kPfSeqChunks + (g.bytes[0] + qg::kPfChunk - 1) / qg::kPfChunk +
                         (g.bytes[1] + qg::kPfChunk - 1) / qg::kPfChunk;
  if (chunks == 0) return;
  Launch l(dim3(static_cast<unsigned>((chunks + 31) / 32)), dim3(32), 0, q36_ops::stream_for(ssm), false);
  const int32_t* rs = rslots.has_value() ? rslots->data_ptr<int32_t>() : nullptr;
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, qg::prefetch_state_kernel, st,
                                    static_cast<const int32_t*>(slots.data_ptr<int32_t>()), rs,
                                    static_cast<int>(num_seqs), g));
}

void gdn_step_advance(const at::Tensor& cu_seqlens, const at::Tensor& rslots, const at::Tensor& n_commit,
                      at::Tensor& ring_len, at::Tensor& decoded, int64_t num_seqs, int64_t max_q, bool flush_all,
                      const std::optional<at::Tensor>& nseq_dev) {
  if (num_seqs == 0) return;
  const at::cuda::OptionalCUDAGuard guard(rslots.device());
  check_i32(cu_seqlens, "cu_seqlens", num_seqs + 1);
  check_i32(rslots, "rslots", num_seqs);
  if (nseq_dev.has_value()) check_i32(*nseq_dev, "nseq_dev", 1);
  Launch l(dim3(static_cast<unsigned>((num_seqs + 255) / 256)), dim3(256), 0, q36_ops::stream_for(rslots), false);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, qg::step_advance_kernel, cu_seqlens.data_ptr<int32_t>(),
                                    static_cast<const int32_t*>(rslots.data_ptr<int32_t>()),
                                    static_cast<const int32_t*>(n_commit.data_ptr<int32_t>()),
                                    ring_len.data_ptr<int32_t>(), decoded.data_ptr<int32_t>(),
                                    static_cast<int>(num_seqs), static_cast<int>(max_q), flush_all ? 1 : 0,
                                    nseq_dev.has_value() ? static_cast<const int32_t*>(nseq_dev->data_ptr<int32_t>())
                                                         : static_cast<const int32_t*>(nullptr)));
}

void gdn_publish(at::Tensor& n_commit, at::Tensor& ring_len, at::Tensor& decoded, const at::Tensor& idx_mapping,
                 const std::optional<at::Tensor>& num_sampled, int64_t num_sampled_scalar,
                 const std::optional<at::Tensor>& num_computed, const std::optional<at::Tensor>& state_col,
                 at::Tensor& commit_table, at::Tensor& commit_count, int64_t num_rows, int64_t block) {
  if (num_rows == 0) return;
  const at::cuda::OptionalCUDAGuard guard(n_commit.device());
  check_i32(idx_mapping, "idx_mapping", num_rows);
  if (num_sampled.has_value()) check_i32(*num_sampled, "num_sampled", num_rows);
  if (block > 0) {
    TORCH_CHECK(num_computed.has_value() && state_col.has_value(), "publish with block > 0 needs num_computed, state_col");
    check_i32(*num_computed, "num_computed", 1);
    check_i32(*state_col, "state_col", 1);
  }
  TORCH_CHECK(commit_table.scalar_type() == at::kInt && commit_table.is_contiguous() &&
                  commit_table.numel() >= num_rows * 8,
              "commit_table: int32 [>= num_rows, 8]");
  Launch l(dim3(static_cast<unsigned>((num_rows + 255) / 256)), dim3(256), 0, q36_ops::stream_for(n_commit), false);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(
      &l.cfg, qg::publish_kernel, n_commit.data_ptr<int32_t>(), ring_len.data_ptr<int32_t>(),
      decoded.data_ptr<int32_t>(), static_cast<const int32_t*>(idx_mapping.data_ptr<int32_t>()),
      num_sampled.has_value() ? static_cast<const int32_t*>(num_sampled->data_ptr<int32_t>()) : nullptr,
      static_cast<int>(num_sampled_scalar),
      block > 0 ? static_cast<const int32_t*>(num_computed->data_ptr<int32_t>()) : nullptr,
      block > 0 ? static_cast<const int32_t*>(state_col->data_ptr<int32_t>()) : nullptr,
      reinterpret_cast<qg::CommitEntry*>(commit_table.data_ptr<int32_t>()), commit_count.data_ptr<int32_t>(),
      static_cast<int>(num_rows), static_cast<int>(block)));
}

void gdn_commit_all(const at::Tensor& layer_table, const at::Tensor& group_table, const at::Tensor& commit_table,
                    at::Tensor& commit_count, int64_t num_layers, int64_t block, int64_t grid) {
  const at::cuda::OptionalCUDAGuard guard(commit_table.device());
  TORCH_CHECK(layer_table.scalar_type() == at::kLong && layer_table.is_contiguous() &&
                  layer_table.numel() == num_layers * 8,
              "layer_table: int64 [L, 8]");
  TORCH_CHECK(group_table.scalar_type() == at::kLong && group_table.is_contiguous() && group_table.dim() == 2 &&
                  group_table.size(1) == 2,
              "group_table: int64 [G, 2]");
  TORCH_CHECK(commit_count.scalar_type() == at::kInt && commit_count.numel() >= 2, "commit_count: int32 [2]");
  constexpr int smem = static_cast<int>(sizeof(qg::CommitAllSm)) + 1024;
  set_smem(qg::commit_all_kernel, smem);
  Launch l(dim3(static_cast<unsigned>(std::max<int64_t>(grid, 1))), dim3(qg::kCaThreads), smem,
           q36_ops::stream_for(commit_table), false);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(
      &l.cfg, qg::commit_all_kernel, reinterpret_cast<const qg::LayerDesc*>(layer_table.data_ptr<int64_t>()),
      reinterpret_cast<const qg::GroupDesc*>(group_table.data_ptr<int64_t>()),
      reinterpret_cast<const qg::CommitEntry*>(commit_table.data_ptr<int32_t>()), commit_count.data_ptr<int32_t>(),
      commit_count.data_ptr<int32_t>() + 1, static_cast<int>(num_layers), static_cast<int>(block)));
}

void gdn_reset_slots(at::Tensor& n_commit, at::Tensor& ring_len, at::Tensor& decoded, const at::Tensor& rslots) {
  const int64_t n = rslots.numel();
  if (n == 0) return;
  const at::cuda::OptionalCUDAGuard guard(rslots.device());
  check_i32(rslots, "rslots", n);
  Launch l(dim3(static_cast<unsigned>((n + 127) / 128)), dim3(128), 0, q36_ops::stream_for(rslots), false);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, qg::reset_slots_kernel, n_commit.data_ptr<int32_t>(),
                                    ring_len.data_ptr<int32_t>(), decoded.data_ptr<int32_t>(),
                                    static_cast<const int32_t*>(rslots.data_ptr<int32_t>()), static_cast<int>(n)));
}

}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("gdn_decode", &q36_ops::gdn::gdn_decode);
  m.impl("gdn_replay_advance", &q36_ops::gdn::gdn_replay_advance);
  m.impl("gdn_commit", &q36_ops::gdn::gdn_commit);
  m.impl("gdn_prefetch_state", &q36_ops::gdn::gdn_prefetch_state);
  m.impl("gdn_step_advance", &q36_ops::gdn::gdn_step_advance);
  m.impl("gdn_publish", &q36_ops::gdn::gdn_publish);
  m.impl("gdn_commit_all", &q36_ops::gdn::gdn_commit_all);
  m.impl("gdn_reset_slots", &q36_ops::gdn::gdn_reset_slots);
}
