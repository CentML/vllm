// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <mutex>
#include <unordered_map>

#include "q36_ops/common.h"
#include "vendor/gdn/gdn_decode.cu"
#include "glue030.cuh"

namespace q36_ops::gdn030 {
namespace {

namespace qg = q36k::gdn;
using qg::DecodeParams;

constexpr int64_t kHV = Q36K_GDN_HV, kHK = Q36K_GDN_HK, kD = 128, kConv = Q36K_GDN_CONV_DIM;
constexpr int64_t kQkvz = kConv + kHV * kD, kBa = Q36K_GDN_BA_DIM, kHidden = 2048;
constexpr int64_t kPendBytes = Q36K_GDN_PEND_BYTES, kSsmElems = Q36K_GDN_SSM_ELEMS;
constexpr int kNP = 6;

static_assert(qg::Lay<5, 6>::kSmBytes == 195904 && qg::Lay<6, 6>::kSmBytes == 216896, "persistent smem != 0.3.0");
static_assert(qg::MidLay<5, 6>::kSmBytes == 100224 && qg::MidLay<6, 6>::kSmBytes == 106896, "mid smem != 0.3.0");
static_assert(qg::Mid3Lay<5, 6>::kSmBytes == 67456 && qg::Mid3Lay<6, 6>::kSmBytes == 74128, "mid3 smem != 0.3.0");
static_assert(qg::kNT == 704 && qg::kMidNT == 512 && qg::kM3NT == 256 && qg::kSmNT == 256 && qg::kSmCl == 8,
              "threads / cluster != 0.3.0");

enum Family : int64_t { kPersistent = 0, kSmall = 1, kMid = 2, kMid3 = 3 };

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
              "pend: u8 [P, >= ", kPendBytes, "], row stride a multiple of 16, 16-B aligned");
  q36k_gdn_state st{};
  st.ssm = ssm.data_ptr();
  st.ssm_stride = ssm.stride(0);
  st.conv = conv.data_ptr();
  st.conv_stride = conv.stride(0);
  st.pend = pend.data_ptr();
  st.pend_stride = pend.stride(0);
  return st;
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
  TORCH_CHECK(r == CUDA_SUCCESS, "gdn030: ssm pool / stride not encodable as a TMA map (CUresult ",
              static_cast<int>(r), ")");
  per.emplace(ssm_stride, tm);
  return tm;
}

template <typename K>
void set_attrs(K kernel, int smem, bool full_carveout) {
  static std::mutex mu;
  static std::unordered_map<uint64_t, bool> done;
  int dev = 0;
  Q36_CUDA_CHECK(cudaGetDevice(&dev));
  const uint64_t key = reinterpret_cast<uint64_t>(reinterpret_cast<const void*>(kernel)) ^ (uint64_t(dev) << 56);
  std::lock_guard<std::mutex> lock(mu);
  if (done[key]) return;
  if (smem > 0) {
    Q36_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  if (full_carveout) {
    Q36_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  }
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

bool compact_sn(int64_t num_seqs, int64_t sms) {
  const int64_t units = num_seqs * kHK;
  const int64_t g = std::max<int64_t>(std::min<int64_t>(sms, units), 1);
  const int64_t n = (units + g - 1) / g;
  const int64_t r = units - (n - 1) * g;
  return n >= 12 || (n >= 7 && 40 * r >= 9 * g);
}

template <int QL, int MQ>
void launch_mq(const DecodeParams& p, const CUtensorMap& tm, int64_t family, bool compact, int sms,
               cudaStream_t stream, bool pdl) {
  const int64_t units = static_cast<int64_t>(p.nseq) * kHK;
  switch (family) {
    case kSmall: {
      auto kernel = qg::small_decode_kernel<QL, kNP>;
      Launch l(dim3(static_cast<unsigned>(units * qg::kSmCl)), dim3(qg::kSmNT), 0, stream, pdl, qg::kSmCl);
      Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, kernel, p));
      return;
    }
    case kMid: {
      auto kernel = qg::mid_decode_kernel<QL, MQ, kNP>;
      constexpr int smem = qg::MidLay<MQ, kNP>::kSmBytes;
      set_attrs(kernel, smem, true);
      Launch l(dim3(static_cast<unsigned>(units)), dim3(qg::kMidNT), smem, stream, pdl);
      Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, kernel, tm, p));
      return;
    }
    case kMid3: {
      auto kernel = qg::mid3_decode_kernel<QL, MQ, kNP>;
      constexpr int smem = qg::Mid3Lay<MQ, kNP>::kSmBytes;
      set_attrs(kernel, smem, true);
      Launch l(dim3(static_cast<unsigned>(units)), dim3(qg::kM3NT), smem, stream, pdl);
      Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, kernel, tm, p));
      return;
    }
    default: {
      constexpr int smem = qg::Lay<MQ, kNP>::kSmBytes;
      const dim3 grid(static_cast<unsigned>(std::min<int64_t>(units, sms)));
      if (compact) {
        auto kernel = qg::decode_kernel<QL, MQ, kNP, true>;
        set_attrs(kernel, smem, false);
        Launch l(grid, dim3(qg::kNT), smem, stream, pdl);
        Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, kernel, tm, p));
      } else {
        auto kernel = qg::decode_kernel<QL, MQ, kNP, false>;
        set_attrs(kernel, smem, false);
        Launch l(grid, dim3(qg::kNT), smem, stream, pdl);
        Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, kernel, tm, p));
      }
      return;
    }
  }
}

template <int QL>
void launch_ql(const DecodeParams& p, const CUtensorMap& tm, int64_t family, bool compact, int sms,
               cudaStream_t stream, bool pdl) {

  if (p.max_q <= 5) {
    launch_mq<QL, 5>(p, tm, family, compact, sms, stream, pdl);
  } else {
    launch_mq<QL, 6>(p, tm, family, compact, sms, stream, pdl);
  }
}

void gdn030_decode(const at::Tensor& qkvz, const std::optional<at::Tensor>& ba, const std::optional<at::Tensor>& xn,
                   const std::optional<at::Tensor>& w_ba, const at::Tensor& params, at::Tensor& ssm, at::Tensor& conv,
                   at::Tensor& pend, const at::Tensor& cu_seqlens, const at::Tensor& positions,
                   const at::Tensor& slots, const at::Tensor& pend_slots, const at::Tensor& n_commit,
                   const std::optional<at::Tensor>& out, const std::optional<at::Tensor>& xq,
                   const std::optional<at::Tensor>& xsf, int64_t quant_layout, int64_t q_m,
                   const std::optional<at::Tensor>& ckpt_start, const std::optional<at::Tensor>& ckpt_dst,
                   int64_t num_seqs, int64_t max_q, int64_t family, int64_t compact, bool pdl) {
  TORCH_CHECK(family >= kPersistent && family <= kMid3, "gdn030_decode: family 0 persistent, 1 small, 2 mid, 3 mid3");
  TORCH_CHECK(max_q >= 1 && max_q <= Q36K_GDN_MAX_Q, "gdn030_decode: max_q in 1..", Q36K_GDN_MAX_Q);
  TORCH_CHECK(num_seqs >= 0 && num_seqs <= (family == kSmall ? 256 : (family == kPersistent ? (1 << 24) : (1 << 20))),
              "gdn030_decode: num_seqs out of range for the family");
  if (num_seqs == 0) return;
  const at::cuda::OptionalCUDAGuard guard(qkvz.device());
  TORCH_CHECK(qkvz.scalar_type() == at::kBFloat16 && qkvz.dim() == 2 && qkvz.stride(1) == 1 &&
                  qkvz.size(1) >= kQkvz && qkvz.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(qkvz.data_ptr()) % 16 == 0,
              "qkvz: bf16 [rows, >= 12288], row stride a multiple of 8, 16-B aligned");
  TORCH_CHECK(params.scalar_type() == at::kByte && params.numel() >= static_cast<int64_t>(qg::kParBytes) &&
                  reinterpret_cast<uintptr_t>(params.data_ptr()) % 16 == 0,
              "params: u8 [66304], 16-B aligned");
  check_i32(cu_seqlens, "cu_seqlens", num_seqs + 1);
  check_i32(positions, "positions", 1);
  check_i32(slots, "slots", num_seqs);
  check_i32(pend_slots, "pend_slots", num_seqs);
  check_i32(n_commit, "n_commit", 1);
  TORCH_CHECK(ckpt_start.has_value() == ckpt_dst.has_value(), "ckpt_start and ckpt_dst go together");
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
    TORCH_CHECK(xn.has_value() && w_ba.has_value(), "gdn030_decode: without ba, xn and w_ba are required");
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
  TORCH_CHECK(out.has_value() || ql != 0, "gdn030_decode: out is required unless MXFP8 output is on");
  if (out.has_value()) {
    TORCH_CHECK(out->scalar_type() == at::kBFloat16 && out->stride(-1) == 1 &&
                    reinterpret_cast<uintptr_t>(out->data_ptr()) % 8 == 0,
                "out: bf16 rows of 4096 (inner contiguous), 8-B aligned");
    const int64_t ld = out->stride(0);
    TORCH_CHECK(ld % 4 == 0 && ld >= kHV * kD, "out: row stride a multiple of 4, >= 4096");
    p.out = reinterpret_cast<__nv_bfloat16*>(out->data_ptr());
    p.ld_out = ld;
  }
  p.par = static_cast<const uint8_t*>(params.data_ptr());
  p.st = state_of(ssm, conv, pend, 3 + max_q - 1);
  if (ckpt_start.has_value()) {
    check_i32(*ckpt_start, "ckpt_start", num_seqs);
    check_i32(*ckpt_dst, "ckpt_dst", 1);
    p.ck.ssm = ssm.data_ptr();
    p.ck.ssm_stride = ssm.stride(0);
    p.ck.conv = conv.data_ptr();
    p.ck.conv_stride = conv.stride(0);
    p.b.ckpt_start = ckpt_start->data_ptr<int32_t>();
    p.b.ckpt_dst = ckpt_dst->data_ptr<int32_t>();
  }
  p.b.cu_seqlens = cu_seqlens.data_ptr<int32_t>();
  p.b.positions = positions.data_ptr<int32_t>();
  p.b.slots = slots.data_ptr<int32_t>();
  p.n_commit = n_commit.data_ptr<int32_t>();
  p.pend_slots = pend_slots.data_ptr<int32_t>();
  p.nseq = static_cast<int>(num_seqs);
  p.max_q = static_cast<int>(max_q);
  p.commit = 0;
  p.pdl = pdl ? 1 : 0;
  const cudaStream_t stream = q36_ops::stream_for(qkvz);
  CUtensorMap tm{};
  if (family != kSmall) tm = state_map(ssm.data_ptr(), ssm.stride(0));
  const int sms = q36_ops::sm_count(qkvz);
  const bool cmp = family == kPersistent && (compact < 0 ? compact_sn(num_seqs, sms) : compact != 0);
  switch (ql) {
    case 0:
      launch_ql<0>(p, tm, family, cmp, sms, stream, pdl);
      break;
    case 1:
      launch_ql<1>(p, tm, family, cmp, sms, stream, pdl);
      break;
    default:
      launch_ql<2>(p, tm, family, cmp, sms, stream, pdl);
      break;
  }
}

__global__ void reset_commit_kernel(int32_t* n_commit, const int32_t* slots, const int32_t* pend_slots,
                                    const int32_t* positions, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n || slots[i] <= 0 || positions[i] < 0) return;
  const int r = pend_slots[i];
  if (r >= 0) n_commit[r] = 0;
}

void gdn030_commit_layers(const at::Tensor& layer_table, at::Tensor& n_commit, const at::Tensor& slots,
                          const at::Tensor& positions, const at::Tensor& pend_slots,
                          const std::optional<at::Tensor>& ckpt_table, int64_t num_seqs, bool reset) {
  if (num_seqs == 0) return;
  TORCH_CHECK(layer_table.device().is_cpu() && layer_table.scalar_type() == at::kLong && layer_table.dim() == 2 &&
                  layer_table.size(1) == 6 && layer_table.is_contiguous(),
              "layer_table: CPU int64 [L, 6]");
  const int64_t L = layer_table.size(0);
  TORCH_CHECK(L >= 1 && L <= qg::kMaxCommitLayers, "layer_table: 1..", qg::kMaxCommitLayers, " layers");
  const at::cuda::OptionalCUDAGuard guard(slots.device());
  check_i32(n_commit, "n_commit", 1);
  check_i32(slots, "slots", num_seqs);
  check_i32(positions, "positions", num_seqs);
  check_i32(pend_slots, "pend_slots", num_seqs);
  if (ckpt_table.has_value()) check_i32(*ckpt_table, "ckpt_table", 2 * num_seqs);
  qg::CommitArgs a{};
  const int64_t* t = layer_table.data_ptr<int64_t>();
  for (int64_t l = 0; l < L; ++l) {
    a.layer[l].ssm = reinterpret_cast<void*>(t[6 * l]);
    a.layer[l].ssm_stride = t[6 * l + 1];
    a.layer[l].conv = reinterpret_cast<void*>(t[6 * l + 2]);
    a.layer[l].conv_stride = t[6 * l + 3];
    a.layer[l].pend = reinterpret_cast<void*>(t[6 * l + 4]);
    a.layer[l].pend_stride = t[6 * l + 5];
    TORCH_CHECK(a.layer[l].pend_stride >= kPendBytes && a.layer[l].pend_stride % 16 == 0, "pend row stride");
  }
  a.n_commit = n_commit.data_ptr<int32_t>();
  a.n_commit_stride = 0;
  a.b.slots = slots.data_ptr<int32_t>();
  a.b.positions = positions.data_ptr<int32_t>();
  if (ckpt_table.has_value()) {
    a.b.ckpt_start = ckpt_table->data_ptr<int32_t>();
    a.b.ckpt_dst = ckpt_table->data_ptr<int32_t>() + num_seqs;
  }
  a.pend_slots = pend_slots.data_ptr<int32_t>();
  a.nseq = static_cast<int>(num_seqs);
  const cudaStream_t stream = q36_ops::stream_for(slots);
  const dim3 grid(static_cast<unsigned>(kHK + 1), static_cast<unsigned>(L), num_seqs >= 64 ? 4u : 1u);
  qg::commit_layers_kernel<<<grid, qg::kCommitThreads, 0, stream>>>(a);
  Q36_CUDA_CHECK(cudaGetLastError());
  if (reset) {
    reset_commit_kernel<<<static_cast<unsigned>((num_seqs + 127) / 128), 128, 0, stream>>>(
        n_commit.data_ptr<int32_t>(), slots.data_ptr<int32_t>(), pend_slots.data_ptr<int32_t>(),
        positions.data_ptr<int32_t>(), static_cast<int>(num_seqs));
    Q36_CUDA_CHECK(cudaGetLastError());
  }
}

void gdn030_prefetch_state(const at::Tensor& ssm, const at::Tensor& conv, const at::Tensor& pend,
                           const std::optional<at::Tensor>& w_ba, const std::optional<at::Tensor>& params,
                           const at::Tensor& slots, const at::Tensor& pend_slots, int64_t num_seqs) {
  TORCH_CHECK(num_seqs >= 0 && num_seqs <= 256, "gdn030_prefetch_state: num_seqs in 0..256");
  const at::cuda::OptionalCUDAGuard guard(ssm.device());
  const q36k_gdn_state st = state_of(ssm, conv, pend, 1);
  if (num_seqs > 0) {
    check_i32(slots, "slots", num_seqs);
    check_i32(pend_slots, "pend_slots", num_seqs);
  }
  qg::PfRegions g{};
  g.p[0] = w_ba.has_value() ? static_cast<const char*>(w_ba->data_ptr()) : nullptr;
  g.bytes[0] = w_ba.has_value() ? kBa * kHidden * 2 : 0;
  g.p[1] = params.has_value() ? static_cast<const char*>(params->data_ptr()) : nullptr;
  g.bytes[1] = params.has_value() ? static_cast<int64_t>(qg::kParBytes) : 0;
  const int64_t chunks = num_seqs * qg::kPfSeqChunks + (g.bytes[0] + qg::kPfChunk - 1) / qg::kPfChunk +
                         (g.bytes[1] + qg::kPfChunk - 1) / qg::kPfChunk;
  if (chunks == 0) return;
  Launch l(dim3(static_cast<unsigned>((chunks + 31) / 32)), dim3(32), 0, q36_ops::stream_for(ssm), false);
  Q36_CUDA_CHECK(cudaLaunchKernelEx(&l.cfg, qg::prefetch_state_kernel, st,
                                    static_cast<const int32_t*>(slots.data_ptr<int32_t>()),
                                    static_cast<const int32_t*>(pend_slots.data_ptr<int32_t>()),
                                    static_cast<int>(num_seqs), g));
}

void gdn030_commit_all(const at::Tensor& layer_table, const at::Tensor& group_table, const at::Tensor& commit_table,
                       at::Tensor& commit_count, const std::optional<at::Tensor>& proto, int64_t num_layers,
                       int64_t block, int64_t grid, bool reset) {
  const at::cuda::OptionalCUDAGuard guard(commit_table.device());
  TORCH_CHECK(layer_table.is_cuda() && layer_table.scalar_type() == at::kLong && layer_table.is_contiguous() &&
                  layer_table.numel() == num_layers * 8,
              "layer_table: int64 [L, 8]");
  TORCH_CHECK(group_table.is_cuda() && group_table.scalar_type() == at::kLong && group_table.is_contiguous() &&
                  group_table.dim() == 2 && group_table.size(1) == 2,
              "group_table: int64 [G, 2]");
  TORCH_CHECK(commit_table.scalar_type() == at::kInt && commit_table.is_contiguous(), "commit_table: int32 [rows, 8]");
  TORCH_CHECK(commit_count.scalar_type() == at::kInt && commit_count.numel() >= 2, "commit_count: int32 [2]");
  if (proto.has_value()) check_i32(*proto, "proto", 1);
  const cudaStream_t stream = q36_ops::stream_for(commit_table);
  qg::commit_all030_kernel<<<static_cast<unsigned>(std::max<int64_t>(grid, 1)), qg::kCa030Threads, 0, stream>>>(
      reinterpret_cast<const qg::LayerDesc030*>(layer_table.data_ptr<int64_t>()),
      reinterpret_cast<const qg::GroupDesc030*>(group_table.data_ptr<int64_t>()),
      reinterpret_cast<const qg::CommitEntry030*>(commit_table.data_ptr<int32_t>()), commit_count.data_ptr<int32_t>(),
      proto.has_value() ? proto->data_ptr<int32_t>() : nullptr, static_cast<int>(num_layers), static_cast<int>(block),
      reset ? 1 : 0);
  Q36_CUDA_CHECK(cudaGetLastError());
}

void gdn030_mark_done(at::Tensor& commit_table, const at::Tensor& commit_count, const at::Tensor& proto) {
  const at::cuda::OptionalCUDAGuard guard(commit_table.device());
  check_i32(proto, "proto", 1);
  qg::mark_done030_kernel<<<1, 256, 0, q36_ops::stream_for(commit_table)>>>(
      reinterpret_cast<qg::CommitEntry030*>(commit_table.data_ptr<int32_t>()), commit_count.data_ptr<int32_t>(),
      proto.data_ptr<int32_t>());
  Q36_CUDA_CHECK(cudaGetLastError());
}

void gdn030_handover(const at::Tensor& rslots, at::TensorList group_slots, at::Tensor& proto,
                     at::Tensor& n_commit, const std::optional<at::Tensor>& ring_len, at::Tensor& bt_h,
                     at::Tensor& commit_table, at::Tensor& commit_count, int64_t num_seqs, int64_t step_proto) {
  if (num_seqs == 0) return;
  const at::cuda::OptionalCUDAGuard guard(rslots.device());
  check_i32(rslots, "rslots", num_seqs);
  TORCH_CHECK(!group_slots.empty() && group_slots.size() <= static_cast<size_t>(qg::kMaxGroups030),
              "group_slots: 1..", qg::kMaxGroups030, " tensors");
  TORCH_CHECK(step_proto == 0 || step_proto == 1, "step_proto: 0 (ReplaySSM) or 1 (0.3.0)");
  check_i32(proto, "proto", 1);
  check_i32(n_commit, "n_commit", 1);
  if (ring_len.has_value()) check_i32(*ring_len, "ring_len", 1);
  TORCH_CHECK(bt_h.scalar_type() == at::kInt && bt_h.is_contiguous() && bt_h.dim() == 2 &&
                  bt_h.size(0) >= static_cast<int64_t>(group_slots.size()),
              "bt_h: int32 [>= G, rows]");
  TORCH_CHECK(commit_table.scalar_type() == at::kInt && commit_table.is_contiguous() &&
                  commit_table.numel() >= num_seqs * 8,
              "commit_table: int32 [>= num_seqs, 8]");
  qg::GroupSlots030 gs{};
  for (size_t g = 0; g < group_slots.size(); ++g) {
    check_i32(group_slots[g], "group_slots", num_seqs);
    gs.s[g] = group_slots[g].data_ptr<int32_t>();
  }
  qg::handover030_kernel<<<static_cast<unsigned>((num_seqs + 255) / 256), 256, 0, q36_ops::stream_for(rslots)>>>(
      rslots.data_ptr<int32_t>(), gs, static_cast<int>(group_slots.size()), proto.data_ptr<int32_t>(),
      n_commit.data_ptr<int32_t>(), ring_len.has_value() ? ring_len->data_ptr<int32_t>() : nullptr,
      bt_h.data_ptr<int32_t>(), static_cast<int>(bt_h.size(1)),
      reinterpret_cast<qg::CommitEntry030*>(commit_table.data_ptr<int32_t>()), commit_count.data_ptr<int32_t>(),
      static_cast<int>(num_seqs), static_cast<int>(step_proto));
  Q36_CUDA_CHECK(cudaGetLastError());
}

}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("gdn030_decode", &q36_ops::gdn030::gdn030_decode);
  m.impl("gdn030_commit_layers", &q36_ops::gdn030::gdn030_commit_layers);
  m.impl("gdn030_prefetch_state", &q36_ops::gdn030::gdn030_prefetch_state);
  m.impl("gdn030_commit_all", &q36_ops::gdn030::gdn030_commit_all);
  m.impl("gdn030_mark_done", &q36_ops::gdn030::gdn030_mark_done);
  m.impl("gdn030_handover", &q36_ops::gdn030::gdn030_handover);
}
