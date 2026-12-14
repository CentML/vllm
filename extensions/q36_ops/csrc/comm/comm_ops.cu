// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_bf16.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "comm_launch.cuh"
#include "vendor/comm/comm.cu"

namespace q36_ops::comm {

namespace {

#define Q36_CU_CHECK(expr)                                                   \
  do {                                                                       \
    CUresult r_ = (expr);                                                    \
    if (r_ != CUDA_SUCCESS) {                                                \
      const char* s_ = nullptr;                                              \
      cuGetErrorString(r_, &s_);                                             \
      TORCH_CHECK(false, #expr ": ", s_ ? s_ : "CUDA driver error ", int(r_)); \
    }                                                                        \
  } while (0)

struct PeerGroupObj {
  std::vector<int> devices;
  size_t bytes = 0;
  std::vector<CUdeviceptr> vas;
  std::vector<bool> mapped;

  ~PeerGroupObj() {
    for (size_t i = 0; i < vas.size(); ++i) {
      if (mapped[i]) cuMemUnmap(vas[i], bytes);
      if (vas[i]) cuMemAddressFree(vas[i], bytes);
    }
  }
};

std::mutex g_pg_mu;
std::unordered_map<int64_t, std::unique_ptr<PeerGroupObj>> g_pgs;
std::atomic<int64_t> g_pg_next{1};

CUmemAllocationProp make_prop(int dev) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  return prop;
}

}

int64_t peer_group_create(const std::vector<int64_t>& devices, int64_t bytes_per_rank) {
  const size_t n = devices.size();
  TORCH_CHECK(n >= 1 && n <= Q36K_COMM_WORLD && bytes_per_rank > 0, "PeerGroup: invalid devices/bytes");
  Q36_CU_CHECK(cuInit(0));
  size_t gran = 0;
  for (int64_t d : devices) {
    size_t gd = 0;
    auto prop = make_prop(static_cast<int>(d));
    Q36_CU_CHECK(cuMemGetAllocationGranularity(&gd, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    if (gd > gran) gran = gd;
  }
  const size_t bytes = ((static_cast<size_t>(bytes_per_rank) + gran - 1) / gran) * gran;
  auto pg = std::make_unique<PeerGroupObj>();
  pg->bytes = bytes;
  pg->vas.assign(n, 0);
  pg->mapped.assign(n, false);
  std::vector<CUmemAccessDesc> access(n);
  for (size_t i = 0; i < n; ++i) {
    pg->devices.push_back(static_cast<int>(devices[i]));
    access[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[i].location.id = static_cast<int>(devices[i]);
    access[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  }
  for (size_t i = 0; i < n; ++i) {
    CUdeviceptr va = 0;
    Q36_CU_CHECK(cuMemAddressReserve(&va, bytes, gran, 0, 0));
    pg->vas[i] = va;
    auto prop = make_prop(pg->devices[i]);
    CUmemGenericAllocationHandle h = 0;
    Q36_CU_CHECK(cuMemCreate(&h, bytes, &prop, 0));
    CUresult r = cuMemMap(va, bytes, 0, h, 0);
    cuMemRelease(h);
    Q36_CU_CHECK(r);
    pg->mapped[i] = true;
    Q36_CU_CHECK(cuMemSetAccess(va, bytes, access.data(), access.size()));
  }
  const int64_t id = g_pg_next.fetch_add(1);
  std::lock_guard<std::mutex> lock(g_pg_mu);
  g_pgs.emplace(id, std::move(pg));
  return id;
}

std::vector<int64_t> peer_group_bases(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_pg_mu);
  auto it = g_pgs.find(handle);
  TORCH_CHECK(it != g_pgs.end(), "PeerGroup: invalid handle ", handle);
  std::vector<int64_t> out(Q36K_COMM_WORLD, 0);
  for (size_t i = 0; i < it->second->vas.size(); ++i) out[i] = static_cast<int64_t>(it->second->vas[i]);
  return out;
}

int64_t peer_group_bytes(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_pg_mu);
  auto it = g_pgs.find(handle);
  TORCH_CHECK(it != g_pgs.end(), "PeerGroup: invalid handle ", handle);
  return static_cast<int64_t>(it->second->bytes);
}

void peer_group_free(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_pg_mu);
  g_pgs.erase(handle);
}

void init_channel(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                  int64_t max_rows, int64_t device_idx) {
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_idx));
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  const size_t nvec = static_cast<size_t>(Q36K_COMM_SLOTS) * Q36K_COMM_WORLD * c.slot_bytes / 16;
  const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>((nvec + 255) / 256, 1), 1024));
  LaunchCfg lc{dim3(grid), dim3(256), 0, at::cuda::getCurrentCUDAStream(device_idx).stream(), false, 1};
  launch(q36k::comm::init_channel_kernel, lc, c);
}

void init_bulk_channel(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                       int64_t slot_bytes, int64_t max_rows, int64_t device_idx) {
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_idx));
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  const auto L = q36k::comm::bulk_layout(c.max_rows, c.slot_bytes / c.max_rows);
  const size_t nvec = L.bytes / 16;
  const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>((nvec + 255) / 256, 1), 1024));
  LaunchCfg lc{dim3(grid), dim3(256), 0, at::cuda::getCurrentCUDAStream(device_idx).stream(), false, 1};
  launch(q36k::comm::init_bulk_channel_kernel, lc, c);
}

void allreduce_bf16(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world, int64_t slot_bytes,
                    int64_t max_rows, at::Tensor& out, const at::Tensor& x, int64_t cfg, bool pdl) {
  Q36_CHECK_CUDA_TENSOR(out);
  Q36_CHECK_CUDA_TENSOR(x);
  Q36_CHECK_DTYPE(out, at::kBFloat16);
  Q36_CHECK_DTYPE(x, at::kBFloat16);
  TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes(), "allreduce_bf16: out/x shape mismatch");
  const int64_t rows = x.size(0), cols = x.size(1);
  if (rows == 0 || cols == 0) return;
  TORCH_CHECK(cols % 8 == 0 && x.stride(1) == 1 && out.stride(1) == 1, "allreduce_bf16: cols % 8 == 0, row-major");
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  TORCH_CHECK(static_cast<uint32_t>(cols * 2) <= c.slot_bytes / c.max_rows, "allreduce_bf16: cols exceeds row_bytes");

  q36k::comm::ArParams p{};
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ld_out = out.stride(0);
  p.ld_x = x.stride(0);
  p.rows = static_cast<uint32_t>(rows);
  p.cols = static_cast<uint32_t>(cols);
  p.c = c;

  if (cfg < 0) {
    if (rows <= 8) cfg = 5;
    else if (rows <= 64) cfg = 3;
    else cfg = 2;
  }
  const uint32_t active = std::min<uint32_t>(p.rows, c.max_rows);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = stream_for(x);
  auto go = [&](auto kern, int threads, unsigned parts) {
    LaunchCfg lc{dim3(active * parts), dim3(threads), 0, st, pdl, parts};
    launch(kern, lc, p);
  };
  switch (cfg) {
    case 0: go(q36k::comm::allreduce_kernel<128, 2, false, 1>, 128, 1); break;
    case 1: go(q36k::comm::allreduce_kernel<128, 2, true, 1>, 128, 1); break;
    case 2: go(q36k::comm::allreduce_kernel<256, 1, false, 1>, 256, 1); break;
    case 3: go(q36k::comm::allreduce_kernel<256, 1, true, 1>, 256, 1); break;
    case 4: go(q36k::comm::allreduce_kernel<64, 4, true, 1>, 64, 1); break;
    case 5: go(q36k::comm::allreduce_kernel<128, 1, true, 2>, 128, 2); break;
    case 6: go(q36k::comm::allreduce_kernel<128, 1, false, 2>, 128, 2); break;
    case 7: go(q36k::comm::allreduce_kernel<64, 1, true, 4>, 64, 4); break;
    case 8: go(q36k::comm::allreduce_kernel<32, 1, true, 8>, 32, 8); break;
    default: TORCH_CHECK(false, "allreduce_bf16: invalid cfg ", cfg);
  }
}

void bulk_allreduce_bf16(const std::vector<int64_t>& peer, int64_t counter, int64_t rank, int64_t world,
                         int64_t slot_bytes, int64_t max_rows, int64_t ctas, at::Tensor& out, const at::Tensor& x,
                         bool pdl) {
  Q36_CHECK_CUDA_TENSOR(out);
  Q36_CHECK_CUDA_TENSOR(x);
  Q36_CHECK_DTYPE(out, at::kBFloat16);
  Q36_CHECK_DTYPE(x, at::kBFloat16);
  TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes(), "bulk_allreduce_bf16: shape mismatch");
  const int64_t rows = x.size(0), cols = x.size(1);
  if (rows == 0 || cols == 0) return;
  TORCH_CHECK(cols % 8 == 0 && x.stride(1) == 1 && out.stride(1) == 1, "bulk_allreduce_bf16: cols % 8 == 0");
  const q36k_comm_t c = make_comm(peer, counter, rank, world, slot_bytes, max_rows);
  TORCH_CHECK(rows <= max_rows && ctas >= 1 && ctas <= Q36K_COMM_BULK_MAX_CTAS, "bulk_allreduce_bf16: rows/ctas");
  TORCH_CHECK(static_cast<uint32_t>(cols * 2) <= c.slot_bytes / c.max_rows, "bulk_allreduce_bf16: cols > row_bytes");

  q36k::comm::ArParams p{};
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ld_out = out.stride(0);
  p.ld_x = x.stride(0);
  p.rows = static_cast<uint32_t>(rows);
  p.cols = static_cast<uint32_t>(cols);
  p.c = c;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  LaunchCfg lc{dim3(static_cast<uint32_t>(ctas)), dim3(256), 0, stream_for(x), pdl, 1};
  launch(q36k::comm::bulk_allreduce_kernel, lc, p, static_cast<uint32_t>(ctas));
}

}
