// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

#include <atomic>

#include "q36k/launch.cuh"
#include "router_kernels.cuh"

namespace q36_ops::mg::router {
namespace km = q36k::moe;

namespace {

struct TopkTactic {
  const char* name;
  void (*kernel)(km::Params);
  void (*rider)(km::Params);
  int tokens, cluster, warps;
  int64_t max_tokens;
};

const TopkTactic kTopk[] = {
    {"tt8_cl16_nw16", km::router_topk_kernel<8, 16, 16>, km::router_topk_kernel<8, 16, 16, true>, 8, 16, 16, 56},
    {"tt8_cl16_nw8", km::router_topk_kernel<8, 16, 8>, km::router_topk_kernel<8, 16, 8, true>, 8, 16, 8, 176},
    {"tt16_cl8_nw16", km::router_topk_kernel<16, 8, 16>, km::router_topk_kernel<16, 8, 16, true>, 16, 8, 16, 320},

    {"tt16_cl8_nw8", km::router_topk_kernel<16, 8, 8>, nullptr, 16, 8, 8, INT64_MAX},
};

std::atomic<bool> g_rider{false};
bool rider_on() { return g_rider.load(std::memory_order_relaxed); }

std::atomic<bool> g_cl16_384{false};
std::atomic<bool> g_nw16_band{false};
bool cl16_384_on() { return g_cl16_384.load(std::memory_order_relaxed); }
bool nw16_band_on() { return g_nw16_band.load(std::memory_order_relaxed); }

std::atomic<bool> g_nw8_band{false};
bool nw8_band_on() { return g_nw8_band.load(std::memory_order_relaxed); }
const TopkTactic kNw8Band = {"tt16_cl16_nw8", km::router_topk_kernel<16, 16, 8>,
                             km::router_topk_kernel<16, 16, 8, true>, 16, 16, 8, 176};

const TopkTactic& select_topk(int64_t t) {
  if (nw8_band_on() && ((t > 128 && t <= 176) || (t > 320 && t <= 352))) return kNw8Band;
  if (nw16_band_on()) {
    if (t <= 56) return kTopk[0];
    if (t <= 128) return kTopk[1];
    if (t <= 320) return kTopk[2];
    return kTopk[3];
  }
  if (cl16_384_on()) {
    if (t <= 56) return kTopk[0];
    if (t <= 384) return kTopk[1];
    return kTopk[3];
  }
  int i = 0;
  while (i + 1 < 4 && t > kTopk[i].max_tokens) ++i;
  return kTopk[i];
}
int topk_smem(const TopkTactic& t) { return t.warps * (256 / t.cluster) * t.tokens * 4; }
void (*topk_kernel(const TopkTactic& t))(km::Params) { return rider_on() && t.rider ? t.rider : t.kernel; }

void (*route_kernel(int nt))(km::RouteParams) {
  const bool r = rider_on();
  switch (nt) {
    case 1: return r ? km::router_route_kernel<1, true> : km::router_route_kernel<1>;
    case 2: return r ? km::router_route_kernel<2, true> : km::router_route_kernel<2>;
    case 3: return r ? km::router_route_kernel<3, true> : km::router_route_kernel<3>;
    default: return r ? km::router_route_kernel<4, true> : km::router_route_kernel<4>;
  }
}

void (*route_norm_kernel(int nt))(km::RouteNormParams) {
  const bool r = rider_on();
  if (nt == 1) return r ? km::router_route_norm_kernel<1, true> : km::router_route_norm_kernel<1, false>;
  return r ? km::router_route_norm_kernel<2, true> : km::router_route_norm_kernel<2, false>;
}

constexpr int kRouteCluster = 16, kRouteThreads = 512, kRouteMaxTokens = 32;
constexpr int kRouteTopkThreads = 1024, kRoutePermuteThreads = 1024, kRoutePermuteGroup = 4;
constexpr int64_t kRouteLogitsMaxTiles = 256;

inline int log2i(int64_t v) {
  int l = 0;
  while ((int64_t{1} << l) < v) ++l;
  return l;
}

inline void check_tile(int64_t tile, const char* op) {
  TORCH_CHECK(tile >= 8 && tile <= 256 && (tile & (tile - 1)) == 0, op, ": tile must be a power of two in 8..256, got ",
              tile);
}

template <typename T>
T* ptr(const at::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}
template <typename T>
T* optr(const c10::optional<at::Tensor>& t) {
  return t.has_value() ? reinterpret_cast<T*>(t->data_ptr()) : nullptr;
}

void check_x(const at::Tensor& x, const at::Tensor& gate) {
  Q36_CHECK_INPUT(x);
  Q36_CHECK_INPUT(gate);
  Q36_CHECK_DTYPE(x, at::kBFloat16);
  Q36_CHECK_DTYPE(gate, at::kBFloat16);
  TORCH_CHECK(gate.size(0) == 256 && x.size(-1) == gate.size(1) && x.size(-1) % 2048 == 0,
              "q36 router: gate [256, h], h a multiple of 2048");
}

}

bool set_rider(bool on) { return g_rider.exchange(on); }
bool set_cl16_384(bool on) { return g_cl16_384.exchange(on); }
bool set_nw16_band(bool on) { return g_nw16_band.exchange(on); }
bool set_nw8_band(bool on) { return g_nw8_band.exchange(on); }

void router_topk(at::Tensor& packed, const c10::optional<at::Tensor>& logits, const c10::optional<at::Tensor>& xq,
                 const c10::optional<at::Tensor>& xsf, const at::Tensor& x, const at::Tensor& gate, int64_t top_k,
                 int64_t tactic, bool pdl) {
  check_x(x, gate);
  const int64_t t = x.size(0);
  if (t == 0) return;
  TORCH_CHECK(top_k >= 1 && top_k <= 8, "router_topk: top_k");
  const TopkTactic& tt = tactic < 0 ? select_topk(t) : tactic == 4 ? kNw8Band : kTopk[std::min<int64_t>(tactic, 3)];
  km::Params p{};
  p.x = ptr<const __nv_bfloat16>(x);
  p.w = ptr<const __nv_bfloat16>(gate);
  p.packed = ptr<uint32_t>(packed);
  p.logits = optr<__nv_bfloat16>(logits);
  p.xq = optr<uint8_t>(xq);
  p.xsf = optr<uint8_t>(xsf);
  p.t = static_cast<int>(t);
  p.h = static_cast<int>(x.size(1));
  p.k = static_cast<int>(top_k);
  const int smem = topk_smem(tt);
  auto kernel = topk_kernel(tt);
  ensure_attrs(kernel, smem, tt.cluster > 8);
  LaunchCfg c;
  c.grid = dim3(tt.cluster, static_cast<unsigned>((t + tt.tokens - 1) / tt.tokens));
  c.block = dim3(tt.warps * 32);
  c.smem = smem;
  c.stream = q36_ops::stream_for(x);
  c.pdl = pdl;
  c.cluster = tt.cluster;
  launch(kernel, c, p);
}

struct RouteOut {
  uint8_t *xq, *xsf;
  __nv_bfloat16* expw;
  int32_t *exp2perm, *perm2tok, *cta_batch, *cta_limit, *total_padded, *non_exiting;
  uint32_t* packed;
};

static RouteOut route_out(const at::Tensor& xq, const at::Tensor& xsf, const at::Tensor& expw,
                          const at::Tensor& exp2perm, const at::Tensor& perm2tok, const at::Tensor& cta_batch,
                          const at::Tensor& cta_limit, const at::Tensor& total_padded, const at::Tensor& non_exiting,
                          const c10::optional<at::Tensor>& packed) {
  return {ptr<uint8_t>(xq),          ptr<uint8_t>(xsf),         ptr<__nv_bfloat16>(expw),
          ptr<int32_t>(exp2perm),    ptr<int32_t>(perm2tok),    ptr<int32_t>(cta_batch),
          ptr<int32_t>(cta_limit),   ptr<int32_t>(total_padded), ptr<int32_t>(non_exiting),
          optr<uint32_t>(packed)};
}

void router_route(const at::Tensor& x, const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                  at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                  at::Tensor& total_padded, at::Tensor& non_exiting, const c10::optional<at::Tensor>& packed,
                  const c10::optional<at::Tensor>& hist, int64_t top_k, int64_t tile, bool fold, bool pdl) {
  check_x(x, gate);
  const int64_t t = x.size(0);
  if (t == 0) return;
  TORCH_CHECK(t <= kRouteMaxTokens && x.size(1) == 2048, "router_route: T <= 32, h == 2048");
  TORCH_CHECK(top_k >= 1 && top_k <= 8 && (tile & (tile - 1)) == 0 && tile >= 8 && tile <= 256, "router_route: k, tile");
  const RouteOut o = route_out(xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting, packed);
  km::RouteParams p{};
  p.x = ptr<const __nv_bfloat16>(x);
  p.w = ptr<const __nv_bfloat16>(gate);
  p.packed = o.packed;
  p.logits = nullptr;
  p.xq = o.xq;
  p.xsf = o.xsf;
  p.expw = o.expw;
  p.exp2perm = o.exp2perm;
  p.perm2tok = o.perm2tok;
  p.cta_batch = o.cta_batch;
  p.cta_limit = o.cta_limit;
  p.total_padded = o.total_padded;
  p.non_exiting = o.non_exiting;
  p.t = static_cast<int>(t);
  p.k = static_cast<int>(top_k);
  p.ns = fold ? 1 : 0;
  p.tile_log2 = log2i(tile);
  p.hist = optr<int32_t>(hist);
  const int nt = static_cast<int>((t + 7) / 8);
  auto kernel = route_kernel(nt);
  const int smem = kRouteThreads / 32 * (256 / kRouteCluster) * nt * 8 * 4;
  ensure_attrs(kernel, smem, true);
  LaunchCfg c;
  c.grid = dim3(kRouteCluster);
  c.block = dim3(kRouteThreads);
  c.smem = smem;
  c.stream = q36_ops::stream_for(x);
  c.pdl = pdl;
  c.cluster = kRouteCluster;
  launch(kernel, c, p);
}

void router_route_norm(at::Tensor& x, at::Tensor& residual, const at::Tensor& h, const at::Tensor& nw, double eps,
                       const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                       at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                       at::Tensor& total_padded, at::Tensor& non_exiting, const c10::optional<at::Tensor>& packed,
                       const c10::optional<at::Tensor>& hist, int64_t top_k, int64_t tile, bool fold, bool pdl) {
  check_x(h, gate);
  Q36_CHECK_INPUT(x);
  Q36_CHECK_INPUT(residual);
  Q36_CHECK_INPUT(nw);
  Q36_CHECK_DTYPE(x, at::kBFloat16);
  Q36_CHECK_DTYPE(residual, at::kBFloat16);
  Q36_CHECK_DTYPE(nw, at::kBFloat16);
  const int64_t t = h.size(0);
  if (t == 0) return;
  TORCH_CHECK(t <= km::kRouteNormMaxT && h.size(1) == 2048, "router_route_norm: T <= 16, h == 2048");
  TORCH_CHECK(x.size(0) == t && x.size(1) == 2048 && residual.size(0) == t && residual.size(1) == 2048 &&
                  nw.numel() == 2048,
              "router_route_norm: shape mismatch");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(h.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(nw.data_ptr()) % 16 == 0,
              "router_route_norm: 16-byte alignment required");
  TORCH_CHECK(top_k >= 1 && top_k <= 8 && (tile & (tile - 1)) == 0 && tile >= 8 && tile <= 256,
              "router_route_norm: k, tile");
  const RouteOut o = route_out(xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting, packed);
  km::RouteNormParams np{};
  np.r.x = ptr<const __nv_bfloat16>(x);
  np.r.w = ptr<const __nv_bfloat16>(gate);
  np.r.packed = o.packed;
  np.r.logits = nullptr;
  np.r.xq = o.xq;
  np.r.xsf = o.xsf;
  np.r.expw = o.expw;
  np.r.exp2perm = o.exp2perm;
  np.r.perm2tok = o.perm2tok;
  np.r.cta_batch = o.cta_batch;
  np.r.cta_limit = o.cta_limit;
  np.r.total_padded = o.total_padded;
  np.r.non_exiting = o.non_exiting;
  np.r.t = static_cast<int>(t);
  np.r.k = static_cast<int>(top_k);
  np.r.ns = fold ? 1 : 0;
  np.r.tile_log2 = log2i(tile);
  np.r.hist = optr<int32_t>(hist);
  np.residual = ptr<__nv_bfloat16>(residual);
  np.h = ptr<const __nv_bfloat16>(h);
  np.nw = ptr<const __nv_bfloat16>(nw);
  np.eps = static_cast<float>(eps);
  const int nt = static_cast<int>((t + 7) / 8);
  auto kernel = route_norm_kernel(nt);
  const int smem = km::route_norm_smem_bytes(nt);
  ensure_attrs(kernel, smem, true);
  LaunchCfg c;
  c.grid = dim3(kRouteCluster);
  c.block = dim3(kRouteThreads);
  c.smem = smem;
  c.stream = q36_ops::stream_for(h);
  c.pdl = pdl;
  c.cluster = kRouteCluster;
  launch(kernel, c, np);
}

static void launch_permute(const km::LogitsParams& p, cudaStream_t stream, bool pdl) {
  LaunchCfg c;
  c.grid = dim3(static_cast<unsigned>((p.nb + kRoutePermuteGroup - 1) / kRoutePermuteGroup));
  c.block = dim3(kRoutePermuteThreads);
  c.stream = stream;
  c.pdl = pdl;
  launch(km::route_permute_kernel, c, p);
}

void router_permute(const at::Tensor& x, const at::Tensor& gate, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                    at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                    at::Tensor& total_padded, at::Tensor& non_exiting, at::Tensor& packed, at::Tensor& tile_hist,
                    int64_t top_k, int64_t tile, bool fold, bool pdl) {
  check_x(x, gate);
  check_tile(tile, "router_permute");
  const int64_t t = x.size(0);
  if (t == 0) return;
  const TopkTactic& tt = select_topk(t);
  const int64_t nb = (t + tt.tokens - 1) / tt.tokens;
  TORCH_CHECK(nb <= kRouteLogitsMaxTiles, "router_permute: at most 256 token tiles");
  TORCH_CHECK(tile_hist.numel() * tile_hist.element_size() >= nb * 256 * 2, "router_permute: tile_hist too small");
  const RouteOut o = route_out(xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting, packed);
  km::Params p{};
  p.x = ptr<const __nv_bfloat16>(x);
  p.w = ptr<const __nv_bfloat16>(gate);
  p.packed = o.packed;
  p.logits = nullptr;
  p.xq = o.xq;
  p.xsf = o.xsf;
  p.t = static_cast<int>(t);
  p.h = static_cast<int>(x.size(1));
  p.k = static_cast<int>(top_k);
  p.hist = reinterpret_cast<uint4*>(tile_hist.data_ptr());
  p.expw = o.expw;
  p.exp2perm = o.exp2perm;
  p.ns = fold ? 1 : 0;
  const int smem = topk_smem(tt);
  auto kernel = topk_kernel(tt);
  ensure_attrs(kernel, smem, tt.cluster > 8);
  const cudaStream_t stream = q36_ops::stream_for(x);
  LaunchCfg c;
  c.grid = dim3(tt.cluster, static_cast<unsigned>(nb));
  c.block = dim3(tt.warps * 32);
  c.smem = smem;
  c.stream = stream;
  c.pdl = pdl;
  c.cluster = tt.cluster;
  launch(kernel, c, p);
  km::LogitsParams lp{};
  lp.logits = nullptr;
  lp.x = p.x;
  lp.packed = o.packed;
  lp.expw = o.expw;
  lp.xq = o.xq;
  lp.xsf = o.xsf;
  lp.hist = p.hist;
  lp.exp2perm = o.exp2perm;
  lp.perm2tok = o.perm2tok;
  lp.cta_batch = o.cta_batch;
  lp.cta_limit = o.cta_limit;
  lp.total_padded = o.total_padded;
  lp.non_exiting = o.non_exiting;
  lp.t = static_cast<int>(t);
  lp.k = static_cast<int>(top_k);
  lp.ns = fold ? 1 : 0;
  lp.h = p.h;
  lp.tpb = tt.tokens;
  lp.nb = static_cast<int>(nb);
  lp.tile_log2 = log2i(tile);
  launch_permute(lp, stream, pdl);
}

void route_logits(const at::Tensor& logits, const at::Tensor& x, at::Tensor& xq, at::Tensor& xsf, at::Tensor& expw,
                  at::Tensor& exp2perm, at::Tensor& perm2tok, at::Tensor& cta_batch, at::Tensor& cta_limit,
                  at::Tensor& total_padded, at::Tensor& non_exiting, at::Tensor& packed, at::Tensor& tile_hist,
                  int64_t top_k, int64_t tile, bool fold, bool pdl) {
  Q36_CHECK_INPUT(logits);
  Q36_CHECK_INPUT(x);
  check_tile(tile, "route_logits");
  const int64_t t = x.size(0);
  if (t == 0) return;
  TORCH_CHECK(logits.size(-1) == 256 && x.size(1) % 1024 == 0, "route_logits: [T, 256] logits, h % 1024");
  const int64_t sms = q36_ops::sm_count(x);
  const int tpb = static_cast<int>(std::max((t + sms - 1) / sms, (t + kRouteLogitsMaxTiles - 1) / kRouteLogitsMaxTiles));
  const int nb = static_cast<int>((t + tpb - 1) / tpb);
  TORCH_CHECK(tile_hist.numel() * tile_hist.element_size() >= nb * 256 * 2, "route_logits: tile_hist too small");
  const RouteOut o = route_out(xq, xsf, expw, exp2perm, perm2tok, cta_batch, cta_limit, total_padded, non_exiting, packed);
  km::LogitsParams lp{};
  lp.logits = ptr<const __nv_bfloat16>(logits);
  lp.x = ptr<const __nv_bfloat16>(x);
  lp.packed = o.packed;
  lp.expw = o.expw;
  lp.xq = o.xq;
  lp.xsf = o.xsf;
  lp.hist = reinterpret_cast<uint4*>(tile_hist.data_ptr());
  lp.exp2perm = o.exp2perm;
  lp.perm2tok = o.perm2tok;
  lp.cta_batch = o.cta_batch;
  lp.cta_limit = o.cta_limit;
  lp.total_padded = o.total_padded;
  lp.non_exiting = o.non_exiting;
  lp.t = static_cast<int>(t);
  lp.k = static_cast<int>(top_k);
  lp.ns = fold ? 1 : 0;
  lp.h = static_cast<int>(x.size(1));
  lp.tpb = tpb;
  lp.nb = nb;
  lp.tile_log2 = log2i(tile);
  const cudaStream_t stream = q36_ops::stream_for(x);
  LaunchCfg c;
  c.grid = dim3(static_cast<unsigned>(nb));
  c.block = dim3(kRouteTopkThreads);
  c.stream = stream;
  c.pdl = pdl;
  launch(km::route_topk_kernel, c, lp);
  launch_permute(lp, stream, pdl);
}

namespace {
constexpr int kHistThreads = 128;
constexpr int64_t kHistLine = 128;
constexpr int kHistInts = 1 + 32 * 9;

__global__ void __launch_bounds__(kHistThreads)
    prefetch_hist_kernel(const int32_t* hist, int ne, const char* w13, const char* w13_sf, int64_t w13_bytes,
                         int64_t sf_bytes) {
  const int n = min(__ldcg(hist), kHistInts - 1);
  for (int b = static_cast<int>(blockIdx.x); b < n; b += static_cast<int>(gridDim.x)) {
    const int e = __ldcg(hist + 1 + b);
    if (e < 0 || e >= ne || (b > 0 && __ldcg(hist + b) == e)) continue;
    const char* w = w13 + e * w13_bytes;
    for (int64_t off = threadIdx.x * kHistLine; off < w13_bytes; off += kHistThreads * kHistLine)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + off) : "memory");
    const char* sf = w13_sf + e * sf_bytes;
    for (int64_t off = threadIdx.x * kHistLine; off < sf_bytes; off += kHistThreads * kHistLine)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(sf + off) : "memory");
  }
}

constexpr int kPrefetchMax = 4, kPrefetchThreads = 32;
constexpr int64_t kPrefetchChunk = 16 << 10, kPrefetchPerCta = 512 << 10, kPrefetchMaxCtas = 1024;
struct PrefetchArgs {
  const char* p[kPrefetchMax];
  int64_t bytes[kPrefetchMax];
  int32_t n;
};

__global__ void __launch_bounds__(kPrefetchThreads) prefetch_l2_kernel(PrefetchArgs a) {
  int64_t total = 0;
  for (int i = 0; i < a.n; ++i) total += (a.bytes[i] + kPrefetchChunk - 1) / kPrefetchChunk;
  for (int64_t c = int64_t(blockIdx.x) * kPrefetchThreads + threadIdx.x; c < total;
       c += int64_t(gridDim.x) * kPrefetchThreads) {
    int64_t r = c;
    int i = 0;
    for (; i < a.n; ++i) {
      const int64_t chunks = (a.bytes[i] + kPrefetchChunk - 1) / kPrefetchChunk;
      if (r < chunks) break;
      r -= chunks;
    }
    const int64_t off = r * kPrefetchChunk;
    const uint32_t len = uint32_t(min(kPrefetchChunk, a.bytes[i] - off));
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.p[i] + off), "r"(len) : "memory");
  }
}
}

void prefetch_hist(const at::Tensor& hist, const at::Tensor& w13, const at::Tensor& w13_sf, int64_t num_tokens,
                   int64_t top_k, int64_t num_experts) {
  if (num_tokens == 0) return;
  const int64_t w13_bytes = w13.numel() * w13.element_size() / w13.size(0);
  const int64_t sf_bytes = w13_sf.numel() * w13_sf.element_size() / w13_sf.size(0);
  const unsigned ctas = static_cast<unsigned>(std::min<int64_t>(kHistInts - 1, num_tokens * top_k + 1));
  LaunchCfg c;
  c.grid = dim3(ctas);
  c.block = dim3(kHistThreads);
  c.stream = q36_ops::stream_for(hist);
  launch(prefetch_hist_kernel, c, ptr<const int32_t>(hist), static_cast<int>(num_experts),
         ptr<const char>(w13), ptr<const char>(w13_sf), w13_bytes, sf_bytes);
}

void prefetch_l2(const std::vector<at::Tensor>& regions) {
  TORCH_CHECK(regions.size() <= kPrefetchMax, "prefetch_l2: at most 4 regions");
  PrefetchArgs a{};
  int64_t total = 0;
  for (const auto& r : regions) {
    const int64_t bytes = r.numel() * r.element_size() / 16 * 16;
    if (bytes == 0) continue;
    a.p[a.n] = ptr<const char>(r);
    a.bytes[a.n] = bytes;
    ++a.n;
    total += bytes;
  }
  if (total == 0) return;
  LaunchCfg c;
  c.grid = dim3(static_cast<unsigned>(std::min<int64_t>((total + kPrefetchPerCta - 1) / kPrefetchPerCta, kPrefetchMaxCtas)));
  c.block = dim3(kPrefetchThreads);
  c.stream = q36_ops::stream_for(regions[0]);
  launch(prefetch_l2_kernel, c, a);
}

}
