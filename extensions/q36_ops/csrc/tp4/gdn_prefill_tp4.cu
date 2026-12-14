// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <array>
#include <mutex>
#include <vector>

#include "q36_ops/common.h"
#include "vendor/gdn/gdn_prefill.cu"
#include "vendor/gdn/gdn_misc.cu"

namespace q36_ops::tp4_gdn_prefill {
namespace {

namespace qg = q36k::gdn;
using qg::PrefillParams;

constexpr int64_t kHK = qg::kHK;
constexpr int64_t kHV = qg::kHV;
constexpr int64_t kD = qg::kD;
constexpr int64_t kC = 64, kCk = 128;
constexpr int64_t kConvDimQkv = qg::kConvDim;
constexpr int64_t kQkvz = kConvDimQkv + kHV * kD;
constexpr int64_t kBa = Q36K_GDN_BA_DIM;
constexpr int64_t kFiMaxSeqs = 16, kFiGap = 127;
constexpr int64_t kCpSlots = 16, kCpPoolStride = kHV * kD * kD;
constexpr int kConvBlocks = qg::kConvBlocks;
constexpr int kConvMaxTileLog = 6;
constexpr unsigned kConvThreads = 128;
constexpr unsigned kConvRing6Smem = 24576, kConvRing12Smem = 36864;
constexpr unsigned kChunkPrepSmem = sizeof(qg::PrepSmem);
constexpr unsigned kChunkState1Smem = sizeof(qg::StateSmem<32, 1>), kChunkState2Smem = sizeof(qg::StateSmem<32, 2>);
constexpr unsigned kCpCombineSmem = static_cast<unsigned>(qg::kCpCombineSmem);
static_assert(kHK == 4 && kHV == 8 && kConvDimQkv == 2048 && kConvBlocks == 2, "TP4 GDN prefill dims");
static_assert(kConvRing6Smem == qg::conv_smem_bytes<6>() && kConvRing12Smem == qg::conv_smem_bytes<12>(), "conv smem");

struct Layout {
  int64_t total = 0, wq = 0, wk = 0, wv = 0, wg = 0, wb = 0, wa = 0, ct = 0, ca = 0, cgc = 0, cbeta = 0;
  int64_t fm = 0, omap = 0, bounds = 0, sidx = 0, ows = 0, fi_tm = 0, cp_meta = 0, cp_pool = 0;
  int64_t bA = 0, sA = 0, ckA = 0, bC = 0, sC = 0, ckC = 0;
  bool fi = false;
  int64_t rows_padded = 0, ck_len = 0, ckA_len = 0, ckC_len = 0;
};

int64_t max_boundaries(int64_t n, int64_t r) { return r / kCk + 2 * n; }

Layout layout(int64_t num_seqs, int64_t num_rows, int64_t fi_tm_bytes, int64_t cp_m) {
  const auto al = [](int64_t x) { return (x + 255) / 256 * 256; };
  const int64_t r = std::max<int64_t>(num_rows, 0), nn = std::max<int64_t>(num_seqs, 0);
  const int64_t ch = (r + kC - 1) / kC + 2 * nn;
  Layout l;
  l.fi = fi_tm_bytes > 0 && nn <= kFiMaxSeqs;
  const int64_t rp = l.fi ? r + kFiGap * nn : r;
  l.rows_padded = rp;
  int64_t off = 0;
  const auto region = [&](int64_t& at, int64_t bytes) {
    at = off;
    off += al(bytes);
  };
  region(l.wq, rp * kHK * kD * 2);
  region(l.wk, rp * kHK * kD * 2);
  region(l.wv, rp * kHV * kD * 2);
  region(l.wg, rp * kHV * 4);
  region(l.wb, rp * kHV * 4);
  region(l.wa, rp * kHV * 4);
  region(l.ct, ch * kHV * kC * kC * 2);
  region(l.ca, ch * kHV * kC * kC * 2);
  region(l.cgc, ch * kHV * kC * 4);
  region(l.cbeta, ch * kHV * kC * 4);
  if (l.fi) {
    region(l.fm, (nn + r / kCk + 2 * nn + 4 * nn) * 4);
    region(l.omap, r * 4);
    region(l.ows, rp * kHV * kD * 2);
    region(l.fi_tm, fi_tm_bytes);
    region(l.cp_meta, (96 + 3 * (r / kCk)) * 4);
    region(l.cp_pool, kCpSlots * kCpPoolStride * 2);
    const int64_t nb_max = max_boundaries(nn, r);
    l.bounds = l.fm + 4 * (nn + nb_max);
    l.sidx = l.fm + 4 * (nn + nb_max + 2 * nn);
    l.ck_len = nn + nb_max;
    if (cp_m >= 3) {
      const int64_t na = 1 + 2 * (cp_m - 2), nc = cp_m - 1, nb = r / kCk + 1, nblk = r / kCk + 2;
      l.bA = l.cp_meta;
      l.sA = l.cp_meta + 4 * (2 * na);
      l.ckA = l.cp_meta + 4 * (4 * na + 4 * nc);
      l.bC = l.cp_meta + 4 * (4 * na);
      l.sC = l.cp_meta + 4 * (4 * na + 2 * nc);
      l.ckC = l.ckA + 4 * (na + nb + nblk);
      l.ckA_len = na + nb + nblk;
      l.ckC_len = nc + nb;
    }
  }
  l.total = off;
  return l;
}

std::vector<int64_t> tp4_gdn_pf_layout(int64_t num_seqs, int64_t num_rows, int64_t fi_tm_bytes, int64_t cp_m) {
  const Layout l = layout(num_seqs, num_rows, fi_tm_bytes, cp_m);
  return {l.total, l.wq,  l.wk,  l.wv,  l.wg,  l.wb,  l.wa,          l.ct,     l.ca,      l.cgc,
          l.cbeta, l.fm,  l.omap, l.bounds, l.sidx, l.ows, l.fi_tm, l.cp_pool, l.bA,  l.sA,
          l.ckA,   l.bC,  l.sC,  l.ckC, static_cast<int64_t>(l.fi), l.rows_padded, l.ck_len, l.ckA_len, l.ckC_len};
}

const int32_t* i32_ptr(const at::Tensor& t, const char* name, int64_t min_numel) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt && t.is_contiguous(), name, ": contiguous int32 CUDA");
  TORCH_CHECK(t.numel() >= min_numel, name, ": needs >= ", min_numel, " elements, has ", t.numel());
  return t.data_ptr<int32_t>();
}

void check_ssm(const at::Tensor& ssm, const char* name) {
  TORCH_CHECK(ssm.is_cuda() && ssm.scalar_type() == at::kBFloat16 && ssm.dim() == 4 && ssm.size(1) == kHV &&
                  ssm.size(2) == kD && ssm.size(3) == kD && ssm.stride(3) == 1 && ssm.stride(2) == kD &&
                  ssm.stride(1) == kD * kD && ssm.stride(0) % 8 == 0 && ssm.stride(0) >= kHV * kD * kD &&
                  reinterpret_cast<uintptr_t>(ssm.data_ptr()) % 16 == 0,
              name, ": bf16 [S, 8, 128, 128], contiguous inner dims, slot stride a multiple of 8, 16-B aligned");
}

void check_conv(const at::Tensor& conv, const char* name) {
  TORCH_CHECK(conv.is_cuda() && conv.scalar_type() == at::kBFloat16 && conv.dim() == 3 && conv.size(2) == kConvDimQkv &&
                  conv.size(1) >= 3 && conv.stride(2) == 1 && conv.stride(1) == kConvDimQkv &&
                  conv.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(conv.data_ptr()) % 16 == 0,
              name, ": bf16 [S, R >= 3, 2048] with row stride 2048, slot stride a multiple of 8, 16-B aligned");
}

int sms_of(const at::Tensor& t) { return q36_ops::sm_count(t); }

void func_attrs(int dev) {
  static std::mutex mu;
  static std::array<bool, 64> done{};
  std::lock_guard<std::mutex> lk(mu);
  if (dev < 0 || dev >= 64 || done[dev]) return;
  const auto set = [](auto kernel, unsigned smem) {
    Q36_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  };
  set(qg::prefill_conv_kernel<false, 6>, kConvRing6Smem);
  set(qg::prefill_conv_kernel<false, 12>, kConvRing12Smem);
  set(qg::prefill_conv_kernel<true, 6>, kConvRing6Smem);
  set(qg::prefill_conv_kernel<true, 12>, kConvRing12Smem);
  set(qg::chunk_prep_kernel, kChunkPrepSmem);
  set(qg::chunk_state_kernel<32, 1>, kChunkState1Smem);
  set(qg::chunk_state_kernel<32, 2>, kChunkState2Smem);
  set(qg::cp_combine_kernel, kCpCombineSmem);
  done[dev] = true;
}

int conv_per_sm(bool fi) {
  static int per_sm[2] = {-1, -1};
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  int& v = per_sm[fi ? 1 : 0];
  if (v < 0) {
    int b = 0;
    Q36_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &b, fi ? qg::prefill_conv_kernel<true, 12> : qg::prefill_conv_kernel<false, 12>, kConvThreads,
        kConvRing12Smem));
    v = b;
  }
  return v;
}

void tp4_gdn_pf_launch(int64_t stage, const at::Tensor& qkvz, const at::Tensor& ba, at::Tensor& out,
                       const at::Tensor& params, at::Tensor& ssm, at::Tensor& conv,
                       const std::optional<at::Tensor>& ck_ssm, const std::optional<at::Tensor>& ck_conv,
                       const at::Tensor& cu_seqlens, const at::Tensor& positions, const at::Tensor& slots,
                       const std::optional<at::Tensor>& ckpt_start, const std::optional<at::Tensor>& ckpt_dst,
                       at::Tensor& workspace, int64_t num_seqs, int64_t row0, int64_t num_rows, int64_t tactic,
                       int64_t cp_m, int64_t fi_tm_bytes, const std::optional<at::Tensor>& row_lo,
                       const std::optional<at::Tensor>& xq, const std::optional<at::Tensor>& xsf, int64_t q_m,
                       int64_t q_row0) {
  TORCH_CHECK(stage >= 0 && stage <= 4, "tp4_gdn_pf_launch: stage 0..4");
  TORCH_CHECK(tactic >= 0 && tactic <= 2, "tp4_gdn_pf_launch: tactic 0..2");
  TORCH_CHECK(num_seqs >= 0 && row0 >= 0 && num_rows >= 0, "tp4_gdn_pf_launch: non-negative counts");
  if (num_seqs == 0 || num_rows == 0) return;
  TORCH_CHECK(tactic != 2 || (num_seqs == 1 && cp_m >= 3 && cp_m <= qg::kCpMaxSeg),
              "tp4_gdn_pf_launch: context-parallel needs one sequence and 3..6 segments");
  const Layout l = layout(num_seqs, num_rows, fi_tm_bytes, tactic == 2 ? cp_m : 0);
  TORCH_CHECK(tactic == 0 || l.fi, "tp4_gdn_pf_launch: FlashInfer tactics need fi_tm_bytes > 0 and <= 16 sequences");

  TORCH_CHECK(qkvz.scalar_type() == at::kBFloat16 && qkvz.dim() == 2 && qkvz.size(1) >= kQkvz && qkvz.stride(1) == 1 &&
                  qkvz.stride(0) % 8 == 0 && qkvz.size(0) >= row0 + num_rows &&
                  reinterpret_cast<uintptr_t>(qkvz.data_ptr()) % 16 == 0,
              "tp4 qkvz: bf16 [>= row0 + num_rows, 3072], row stride mult of 8, 16-B aligned");
  TORCH_CHECK(ba.scalar_type() == at::kBFloat16 && ba.dim() == 2 && ba.size(1) >= kBa && ba.stride(1) == 1 &&
                  ba.stride(0) % 8 == 0 && ba.size(0) >= row0 + num_rows &&
                  reinterpret_cast<uintptr_t>(ba.data_ptr()) % 16 == 0,
              "tp4 ba: bf16 [>= row0 + num_rows, 16], row stride mult of 8, 16-B aligned");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(1) == kHV * kD && out.stride(1) == 1 &&
                  out.stride(0) % 8 == 0 && out.size(0) >= row0 + num_rows &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "tp4 out: bf16 [>= row0 + num_rows, 1024], row stride mult of 8, 16-B aligned");
  TORCH_CHECK(params.scalar_type() == at::kByte && params.numel() >= static_cast<int64_t>(qg::kParBytes) &&
                  reinterpret_cast<uintptr_t>(params.data_ptr()) % 16 == 0,
              "tp4 params: u8 [kParBytes], 16-B aligned");
  check_ssm(ssm, "ssm");
  check_conv(conv, "conv");
  const at::Tensor& cks = ck_ssm.has_value() ? *ck_ssm : ssm;
  const at::Tensor& ckc = ck_conv.has_value() ? *ck_conv : conv;
  check_ssm(cks, "ck_ssm");
  check_conv(ckc, "ck_conv");
  TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type() == at::kByte && workspace.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 256 == 0 && workspace.numel() >= l.total,
              "workspace: u8, 256-B aligned, >= ", l.total, " bytes");
  TORCH_CHECK(ckpt_start.has_value() == ckpt_dst.has_value(), "ckpt_start and ckpt_dst: both or neither");

  PrefillParams p{};
  p.qkvz = reinterpret_cast<const __nv_bfloat16*>(qkvz.data_ptr());
  p.ld_qkvz = qkvz.stride(0);
  p.ba = reinterpret_cast<const __nv_bfloat16*>(ba.data_ptr());
  p.ld_ba = ba.stride(0);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ld_out = out.stride(0);
  p.par = static_cast<const uint8_t*>(params.data_ptr());
  p.st = q36k_gdn_state{ssm.data_ptr(), ssm.stride(0), conv.data_ptr(), conv.stride(0), nullptr, 0};
  p.ck = q36k_gdn_ckpt{cks.data_ptr(), cks.stride(0), ckc.data_ptr(), ckc.stride(0)};
  p.b = q36k_gdn_batch{};
  p.b.cu_seqlens = i32_ptr(cu_seqlens, "cu_seqlens", num_seqs + 1);
  p.b.positions = i32_ptr(positions, "positions", row0 + num_rows);
  p.b.slots = i32_ptr(slots, "slots", num_seqs);
  if (ckpt_start.has_value()) {
    p.b.ckpt_start = i32_ptr(*ckpt_start, "ckpt_start", num_seqs);
    p.b.ckpt_dst = i32_ptr(*ckpt_dst, "ckpt_dst", 0);
  }
  p.n_commit = nullptr;
  p.n = static_cast<int>(num_seqs);
  p.row0 = row0;
  p.rows = num_rows;
  uint8_t* ws = static_cast<uint8_t*>(workspace.data_ptr());
  const auto at = [&](int64_t off) { return ws + off; };
  p.wq = reinterpret_cast<__nv_bfloat16*>(at(l.wq));
  p.wk = reinterpret_cast<__nv_bfloat16*>(at(l.wk));
  p.wv = reinterpret_cast<__nv_bfloat16*>(at(l.wv));
  p.wg = reinterpret_cast<float*>(at(l.wg));
  p.wb = reinterpret_cast<float*>(at(l.wb));
  p.wa = reinterpret_cast<float*>(at(l.wa));
  p.cT = reinterpret_cast<__nv_bfloat16*>(at(l.ct));
  p.cA = reinterpret_cast<__nv_bfloat16*>(at(l.ca));
  p.cgc = reinterpret_cast<float*>(at(l.cgc));
  p.cbeta = reinterpret_cast<float*>(at(l.cbeta));
  if (tactic != 0) {
    p.fm.ck = reinterpret_cast<int32_t*>(at(l.fm));
    p.fm.omap = reinterpret_cast<int32_t*>(at(l.omap));
    p.fm.bounds = reinterpret_cast<int32_t*>(at(l.bounds));
    p.fm.sidx = reinterpret_cast<int32_t*>(at(l.sidx));
  }
  if (tactic == 2) {
    p.cp.m = static_cast<int>(cp_m);
    p.cp.pool = reinterpret_cast<__nv_bfloat16*>(at(l.cp_pool));
    p.cp.bA = reinterpret_cast<int32_t*>(at(l.bA));
    p.cp.sA = reinterpret_cast<int32_t*>(at(l.sA));
    p.cp.ckA = reinterpret_cast<int32_t*>(at(l.ckA));
    p.cp.bC = reinterpret_cast<int32_t*>(at(l.bC));
    p.cp.sC = reinterpret_cast<int32_t*>(at(l.sC));
    p.cp.ckC = reinterpret_cast<int32_t*>(at(l.ckC));
  }

  const at::cuda::OptionalCUDAGuard guard(qkvz.device());
  func_attrs(qkvz.get_device());
  const cudaStream_t stream = q36_ops::stream_for(qkvz);
  const int sms = sms_of(qkvz);
  const bool fi = tactic != 0;
  switch (stage) {
    case 0: {
      const int64_t wave = static_cast<int64_t>(conv_per_sm(fi)) * sms;
      const auto fills = [&](int64_t tile_log) {
        const int64_t ctas = kConvBlocks * (num_rows >> tile_log);
        if (tile_log >= 5) return 4 * ctas >= 3 * wave;
        if (tile_log == 4) return 2 * ctas >= wave;
        return 8 * ctas >= wave;
      };
      int64_t tile_log = kConvMaxTileLog;
      while (tile_log > 2 && !fills(tile_log)) --tile_log;
      const bool ring6 = tile_log <= 3;
      const int64_t tiles = ((num_rows - 1) >> tile_log) + 1 + num_seqs;
      const dim3 grid(static_cast<unsigned>(tiles), 1 + kConvBlocks);
      const unsigned smem = ring6 ? kConvRing6Smem : kConvRing12Smem;
      const int rlog = static_cast<int>(tile_log);
      if (fi) {
        if (ring6)
          qg::prefill_conv_kernel<true, 6><<<grid, kConvThreads, smem, stream>>>(p, rlog);
        else
          qg::prefill_conv_kernel<true, 12><<<grid, kConvThreads, smem, stream>>>(p, rlog);
      } else {
        if (ring6)
          qg::prefill_conv_kernel<false, 6><<<grid, kConvThreads, smem, stream>>>(p, rlog);
        else
          qg::prefill_conv_kernel<false, 12><<<grid, kConvThreads, smem, stream>>>(p, rlog);
      }
      break;
    }
    case 1: {
      TORCH_CHECK(tactic == 0, "tp4_gdn_pf_launch: chunk passes belong to tactic 0");
      const unsigned chunks = static_cast<unsigned>((num_rows + kC - 1) / kC + 2 * num_seqs);
      qg::chunk_prep_kernel<<<dim3(chunks, kHK), 128, kChunkPrepSmem, stream>>>(p);
      Q36_CUDA_CHECK(cudaGetLastError());
      const bool one_wave = num_seqs * kHV * (kD / 32) <= sms;
      const dim3 grid(static_cast<unsigned>(num_seqs), kHV, kD / 32);
      if (one_wave)
        qg::chunk_state_kernel<32, 2><<<grid, 128, kChunkState2Smem, stream>>>(p);
      else
        qg::chunk_state_kernel<32, 1><<<grid, 128, kChunkState1Smem, stream>>>(p);
      break;
    }
    case 2:
      TORCH_CHECK(tactic == 2, "tp4_gdn_pf_launch: cp_prep belongs to tactic 2");
      qg::cp_prep_kernel<<<static_cast<unsigned>(3 * kHV * qg::kCpPrepParts + 1), qg::kCpPrepThreads, 0, stream>>>(p);
      break;
    case 3:
      TORCH_CHECK(tactic == 2, "tp4_gdn_pf_launch: cp_combine belongs to tactic 2");
      if (cp_m > 2) {
        qg::cp_combine_kernel<<<dim3(static_cast<unsigned>(kD / qg::kCpRows), kHV), 256, kCpCombineSmem, stream>>>(p);
      }
      break;
    case 4: {
      __nv_bfloat16* o = p.out + row0 * p.ld_out;
      const __nv_bfloat16* z = p.qkvz + row0 * p.ld_qkvz + qg::kZCol;
      const __nv_bfloat16* src = fi ? reinterpret_cast<const __nv_bfloat16*>(at(l.ows)) : o;
      const int64_t ld_src = fi ? kHV * kD : p.ld_out;
      const int32_t* omap = fi ? p.fm.omap : nullptr;
      const int32_t* lo = row_lo.has_value() ? i32_ptr(*row_lo, "row_lo", 1) : nullptr;
      const int units = num_rows >= 2048 ? 4 : 1;
      const unsigned grid = static_cast<unsigned>((num_rows * kHV + 16 * units - 1) / (16 * units));
      if (xq.has_value()) {
        const int64_t qr0 = q_row0 >= 0 ? q_row0 : row0;
        TORCH_CHECK(xsf.has_value(), "tp4_gdn_pf_launch: xq needs xsf");
        TORCH_CHECK(xq->is_cuda() && xq->is_contiguous() && xq->element_size() == 1 && xq->dim() == 2 &&
                        xq->size(1) == kHV * kD && xq->size(0) >= qr0 + num_rows &&
                        reinterpret_cast<uintptr_t>(xq->data_ptr()) % 16 == 0,
                    "tp4 xq: contiguous e4m3 [>= q_row0 + num_rows, 1024], 16-B aligned");
        TORCH_CHECK(q_m >= qr0 + num_rows, "tp4_gdn_pf_launch: q_m >= q_row0 + num_rows");
        TORCH_CHECK(xsf->is_cuda() && xsf->is_contiguous() && xsf->element_size() == 1 &&
                        xsf->numel() >= (q_m + 127) / 128 * 128 * (kHV * kD / 32),
                    "tp4 xsf: R128c4 [round_up(q_m, 128) x 32] bytes");
        uint8_t* xqp = static_cast<uint8_t*>(xq->data_ptr());
        uint8_t* xsfp = static_cast<uint8_t*>(xsf->data_ptr());
        if (units == 4)
          qg::gated_norm_kernel<2, 4><<<grid, 256, 0, stream>>>(nullptr, 0, src, ld_src, z, p.ld_qkvz, p.par,
                                                                num_rows, omap, xqp, xsfp, q_m, qr0, lo);
        else
          qg::gated_norm_kernel<2, 1><<<grid, 256, 0, stream>>>(nullptr, 0, src, ld_src, z, p.ld_qkvz, p.par,
                                                                num_rows, omap, xqp, xsfp, q_m, qr0, lo);
        break;
      }
      if (units == 4)
        qg::gated_norm_kernel<0, 4><<<grid, 256, 0, stream>>>(o, p.ld_out, src, ld_src, z, p.ld_qkvz, p.par, num_rows,
                                                              omap, nullptr, nullptr, 0, 0, lo);
      else
        qg::gated_norm_kernel<0, 1><<<grid, 256, 0, stream>>>(o, p.ld_out, src, ld_src, z, p.ld_qkvz, p.par, num_rows,
                                                              omap, nullptr, nullptr, 0, 0, lo);
      break;
    }
  }
  Q36_CUDA_CHECK(cudaGetLastError());
}

__global__ void stage_kernel(const int32_t* __restrict__ qsl, const int32_t* __restrict__ pos0,
                             const int64_t* __restrict__ cu_ck, const int32_t* __restrict__ ck_blocks, int every_n,
                             int32_t* __restrict__ positions, int32_t* __restrict__ ckpt_start,
                             int32_t* __restrict__ ckpt_dst, int32_t* __restrict__ lost, int n) {
  __shared__ int start_s[1025];
  if (threadIdx.x == 0) {
    int acc = 0;
    for (int i = 0; i < n; ++i) {
      start_s[i] = acc + i;
      acc += (qsl[i + 1] - qsl[i]) / 128;
    }
  }
  __syncthreads();
  for (int i = threadIdx.y; i < n; i += blockDim.y) {
    const int s0 = qsl[i], len = qsl[i + 1] - s0, p0 = pos0[i];
    const int start = start_s[i];
    if (threadIdx.x == 0) {
      if (ckpt_start != nullptr) ckpt_start[i] = start;
      if (len > 0) positions[s0] = p0;
    }
    if (ckpt_dst == nullptr) continue;
    const int nb = len > 0 ? (p0 + len) / 128 - p0 / 128 : 0;
    const int64_t c0 = cu_ck != nullptr ? cu_ck[i] : 0;
    const int nrel = cu_ck != nullptr ? static_cast<int>(cu_ck[i + 1] - c0) : 0;
    for (int k = threadIdx.x; k < nb; k += blockDim.x) {
      const int r = (p0 / 128 + k + 1) * 128 - p0;
      int32_t blk = -1;
      if (r % every_n == 0) {
        const int j = r / every_n - 1;
        if (j < nrel) blk = ck_blocks[c0 + j];
      }
      ckpt_dst[start + k] = blk;
    }
    if (lost != nullptr) {
      for (int j = threadIdx.x; j < nrel; j += blockDim.x) {
        if (ck_blocks[c0 + j] >= 0 && (p0 + (j + 1) * every_n) % 128 != 0) atomicAdd(lost, 1);
      }
    }
  }
}

void tp4_gdn_pf_stage(const at::Tensor& qsl, const at::Tensor& pos0, at::Tensor& positions,
                      const std::optional<at::Tensor>& cu_ck, const std::optional<at::Tensor>& ck_blocks,
                      int64_t every_n, const std::optional<at::Tensor>& ckpt_start,
                      const std::optional<at::Tensor>& ckpt_dst, const std::optional<at::Tensor>& lost,
                      int64_t num_seqs) {
  if (num_seqs <= 0) return;
  TORCH_CHECK(num_seqs <= 1024, "tp4_gdn_pf_stage: at most 1024 sequences");
  const int32_t* q = i32_ptr(qsl, "qsl", num_seqs + 1);
  const int32_t* p0 = i32_ptr(pos0, "pos0", num_seqs);
  int32_t* pos = const_cast<int32_t*>(i32_ptr(positions, "positions", 0));
  const int64_t* cc = nullptr;
  const int32_t* blk = nullptr;
  if (cu_ck.has_value()) {
    TORCH_CHECK(ck_blocks.has_value() && every_n > 0, "tp4_gdn_pf_stage: cu_ck needs ck_blocks and every_n > 0");
    TORCH_CHECK(cu_ck->is_cuda() && cu_ck->scalar_type() == at::kLong && cu_ck->is_contiguous() &&
                    cu_ck->numel() >= num_seqs + 1,
                "cu_ck: contiguous int64 [num_seqs + 1]");
    cc = cu_ck->data_ptr<int64_t>();
    blk = i32_ptr(*ck_blocks, "ck_blocks", 0);
  }
  int32_t* cs = ckpt_start.has_value() ? const_cast<int32_t*>(i32_ptr(*ckpt_start, "ckpt_start", num_seqs)) : nullptr;
  int32_t* cd = ckpt_dst.has_value() ? const_cast<int32_t*>(i32_ptr(*ckpt_dst, "ckpt_dst", 0)) : nullptr;
  int32_t* ls = lost.has_value() ? const_cast<int32_t*>(i32_ptr(*lost, "lost", 1)) : nullptr;
  const at::cuda::OptionalCUDAGuard guard(qsl.device());
  stage_kernel<<<1, dim3(32, 8), 0, q36_ops::stream_for(qsl)>>>(q, p0, cc, blk, static_cast<int>(every_n), pos, cs,
                                                                cd, ls, static_cast<int>(num_seqs));
  Q36_CUDA_CHECK(cudaGetLastError());
}

}
}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("tp4_gdn_pf_launch", &q36_ops::tp4_gdn_prefill::tp4_gdn_pf_launch);
  m.impl("tp4_gdn_pf_stage", &q36_ops::tp4_gdn_prefill::tp4_gdn_pf_stage);
}

TORCH_LIBRARY_FRAGMENT(q36_ops, m) {
  m.def("tp4_gdn_pf_layout(int num_seqs, int num_rows, int fi_tm_bytes, int cp_m) -> int[]",
        &q36_ops::tp4_gdn_prefill::tp4_gdn_pf_layout);
}
