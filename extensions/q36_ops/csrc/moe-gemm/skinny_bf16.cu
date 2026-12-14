// SPDX-License-Identifier: Apache-2.0

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include "q36k/launch.cuh"
#include "q36k/pdl.cuh"
#include "q36k/ptx.cuh"

namespace q36_ops::mg::skinny_bf16 {
namespace {

constexpr int kTileN = 64;
constexpr int kKGroups = 2;
constexpr int kThreads = 32 * 4 * kKGroups;
constexpr int kHdr = 128;

struct Params {
  __nv_bfloat16* y;
  int64_t ldy;
  const uint8_t* x;
  int64_t ldx_bytes;
  const uint8_t* w;
  int64_t w_row_bytes;
  int32_t m;
  int32_t splits, ks, pitch;
  uint32_t off_x, off_t;
};

template <int NT>
__global__ void __launch_bounds__(kThreads, 1) skinny_bf16_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kTok = 8 * NT;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
  const int splits = p.splits, rank = static_cast<int>(blockIdx.x % static_cast<unsigned>(splits));
  const int64_t n0 = static_cast<int64_t>(blockIdx.x / static_cast<unsigned>(splits)) * kTileN;
  const int ks = p.ks, pitch = p.pitch;
  const int64_t kof = static_cast<int64_t>(rank) * ks;
  const uint32_t bar_w = q36k::smem_u32(smem), bar_x = bar_w + 8;
  uint8_t* const sw = smem + kHdr;
  uint8_t* const sx = smem + p.off_x;
  float* const st = reinterpret_cast<float*>(smem + p.off_t);

  if (tid == 0) {
    q36k::mbar_init(bar_w, 1);
    q36k::mbar_init(bar_x, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == 0) {
    if (lane == 0) q36k::mbar_arrive_tx(bar_w, static_cast<uint32_t>(kTileN * ks));
    __syncwarp();
    for (int r = lane; r < kTileN; r += 32)
      q36k::bulk_load(q36k::smem_u32(sw + r * pitch), p.w + (n0 + r) * p.w_row_bytes + kof, static_cast<uint32_t>(ks),
                      bar_w);
  }
  q36k::pdl_wait();
  q36k::pdl_trigger();
  if (warp == 0) {
    if (lane == 0) q36k::mbar_arrive_tx(bar_x, static_cast<uint32_t>(p.m * ks));
    __syncwarp();
    for (int t = lane; t < p.m; t += 32)
      q36k::bulk_load(q36k::smem_u32(sx + t * pitch), p.x + t * p.ldx_bytes + kof, static_cast<uint32_t>(ks), bar_x);
  }
  q36k::mbar_wait(bar_w, 0);
  q36k::mbar_wait(bar_x, 0);

  const int rg = warp & 3, kg = warp >> 2, steps = ks / 32 / kKGroups;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const uint8_t* const wa = sw + (16 * rg + g) * pitch + 8 * tq + kg * steps * 32;
  const uint8_t* const xa = sx + g * pitch + 8 * tq + kg * steps * 32;
#pragma unroll 4
  for (int s = 0; s < steps; ++s) {
    const uint2 ra = *reinterpret_cast<const uint2*>(wa + s * 32);
    const uint2 rb = *reinterpret_cast<const uint2*>(wa + 8 * pitch + s * 32);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint2 xb = *reinterpret_cast<const uint2*>(xa + 8 * j * pitch + s * 32);
      q36k::mma_bf16(acc[j], ra.x, rb.x, ra.y, rb.y, xb.x, xb.y);
    }
  }

  __syncthreads();
  float* const red = reinterpret_cast<float*>(sw);
  constexpr int kPlane = kTileN * kTok;
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int o = (kg * kTileN + 16 * rg + g) * kTok + 8 * j + 2 * tq;
    *reinterpret_cast<float2*>(red + o) = make_float2(acc[j][0], acc[j][1]);
    *reinterpret_cast<float2*>(red + o + 8 * kTok) = make_float2(acc[j][2], acc[j][3]);
  }
  __syncthreads();
  for (int i = tid; i < kPlane; i += kThreads) {
    float v = red[i];
#pragma unroll
    for (int q = 1; q < kKGroups; ++q) v += red[q * kPlane + i];
    st[i] = v;
  }

  namespace cg = cooperative_groups;
  if (splits > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  } else {
    __syncthreads();
  }
  const int nc = kTileN / splits;
  for (int i = tid; i < p.m * nc; i += kThreads) {
    const int t = i / nc, c = rank * nc + (i - t * nc);
    const int o = c * kTok + t;
    float v;
    if (splits > 1) {
      cg::cluster_group cl = cg::this_cluster();
      v = *cl.map_shared_rank(st + o, 0);
      for (int q = 1; q < splits; ++q) v += *cl.map_shared_rank(st + o, q);
    } else {
      v = st[o];
    }
    p.y[static_cast<int64_t>(t) * p.ldy + n0 + c] = __float2bfloat16(v);
  }

  if (splits > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

template __global__ void skinny_bf16_kernel<1>(Params);
template __global__ void skinny_bf16_kernel<2>(Params);
template __global__ void skinny_bf16_kernel<3>(Params);
template __global__ void skinny_bf16_kernel<4>(Params);
template __global__ void skinny_bf16_kernel<6>(Params);
template __global__ void skinny_bf16_kernel<8>(Params);

constexpr int kMaxM = 64, kNAlign = 64, kKAlign = 64;
constexpr int kMaxSmem = 227 * 1024, kPad = 32, kMaxTx = (1 << 20) - 1, kSplitTarget = 32 * 1024;
constexpr int kNts[] = {1, 2, 3, 4, 6, 8};

struct Plan {
  int nt, splits, ks, pitch;
  uint32_t off_x, off_t, smem;
};

bool make_plan(int nt, int splits, int64_t m, int64_t n, int64_t k, Plan* out) {
  const int64_t row_bytes = k * 2;
  if (m < 1 || m > kMaxM || n <= 0 || n % kNAlign != 0 || k <= 0 || row_bytes % splits != 0) return false;
  const int64_t ks = row_bytes / splits;
  if (ks % 128 != 0 || kNAlign * ks > kMaxTx || m * ks > kMaxTx) return false;
  const int64_t tok = 8 * nt, pitch = ks + kPad, red = kKGroups * kNAlign * tok * 4;
  auto rup = [](int64_t a, int64_t b) { return (a + b - 1) / b * b; };
  const int64_t off_x = rup(kHdr + std::max<int64_t>(kNAlign * pitch, red), 128);
  const int64_t off_t = rup(off_x + tok * pitch, 128);
  const int64_t end = off_t + kNAlign * tok * 4;
  if (end > kMaxSmem) return false;
  *out = {nt, splits, static_cast<int>(ks), static_cast<int>(pitch), static_cast<uint32_t>(off_x),
          static_cast<uint32_t>(off_t), static_cast<uint32_t>(end)};
  return true;
}

bool select(int64_t m, int64_t n, int64_t k, Plan* out) {
  int nt = 0;
  for (int t : kNts)
    if (m <= 8 * t) { nt = t; break; }
  if (!nt) return false;
  bool found = false;
  for (int splits : {1, 2, 4, 8}) {
    Plan p;
    if (!make_plan(nt, splits, m, n, k, &p)) continue;
    *out = p;
    found = true;
    if (kNAlign * static_cast<int64_t>(p.ks) <= kSplitTarget) break;
  }
  return found;
}

void (*kernel_for(int nt))(Params) {
  switch (nt) {
    case 1: return skinny_bf16_kernel<1>;
    case 2: return skinny_bf16_kernel<2>;
    case 3: return skinny_bf16_kernel<3>;
    case 4: return skinny_bf16_kernel<4>;
    case 6: return skinny_bf16_kernel<6>;
    default: return skinny_bf16_kernel<8>;
  }
}

}

bool supported(int64_t m, int64_t n, int64_t k) {
  Plan p;
  return k % kKAlign == 0 && select(m, n, k, &p);
}

void run(at::Tensor& y, const at::Tensor& x, const at::Tensor& w, bool pdl) {
  const int64_t m = x.size(0), n = w.size(0), k = w.size(1);
  if (m == 0) return;
  TORCH_CHECK(x.size(1) == k && x.stride(1) == 1 && w.is_contiguous() && y.stride(1) == 1 && y.size(1) >= n,
              "skinny_bf16: shapes / strides");
  TORCH_CHECK(x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "skinny_bf16: 16-byte aligned rows");
  Plan plan;
  TORCH_CHECK(k % kKAlign == 0 && select(m, n, k, &plan), "skinny_bf16: unsupported shape m=", m, " n=", n, " k=", k);
  Params p{};
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.ldy = y.stride(0);
  p.x = reinterpret_cast<const uint8_t*>(x.data_ptr());
  p.ldx_bytes = x.stride(0) * 2;
  p.w = reinterpret_cast<const uint8_t*>(w.data_ptr());
  p.w_row_bytes = k * 2;
  p.m = static_cast<int32_t>(m);
  p.splits = plan.splits;
  p.ks = plan.ks;
  p.pitch = plan.pitch;
  p.off_x = plan.off_x;
  p.off_t = plan.off_t;
  auto kernel = kernel_for(plan.nt);
  ensure_attrs(kernel, kMaxSmem);
  LaunchCfg c;
  c.grid = dim3(static_cast<unsigned>(n / kNAlign * plan.splits));
  c.block = dim3(kThreads);
  c.smem = plan.smem;
  c.stream = q36_ops::stream_for(x);
  c.pdl = pdl;
  c.cluster = static_cast<unsigned>(plan.splits);
  launch(kernel, c, p);
}

}
