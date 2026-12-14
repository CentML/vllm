// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <vector>

#include "attn_common.cuh"
#include "common/die.cu"

namespace {

constexpr int kProbeThreads = 32;
constexpr int kProbeSmemBytes = 160 * 1024;
constexpr size_t kProbeCounterBytes = 256;

constexpr int kAttrLocalityDomainCount = 149;
constexpr int kLocTypeLocalityDomain = 6;
constexpr int kPtrAttrLocalityDomainOrdinal = 22;

int64_t attn_locality_domains(const at::Tensor& like) {
  CUdevice dev;
  TORCH_CHECK(cuDeviceGet(&dev, like.get_device()) == CUDA_SUCCESS, "cuDeviceGet");
  int n = 0;
  const CUresult r = cuDeviceGetAttribute(&n, static_cast<CUdevice_attribute>(kAttrLocalityDomainCount), dev);
  return r == CUDA_SUCCESS ? std::max(n, 1) : 1;
}

void attn_die_probe(const at::Tensor& sm_die, const at::Tensor& lat, const at::Tensor& pool, int64_t bytes_per_die) {
  TORCH_CHECK(sm_die.nbytes() >= Q36K_DIE_MAX_SMS && lat.nbytes() >= Q36K_DIE_MAX_SMS * 2 * 4, "table sizes");
  TORCH_CHECK(bytes_per_die >= (64 << 20) && pool.nbytes() >= static_cast<size_t>(2 * bytes_per_die), "pool >= 2 x 64 MiB");
  const at::cuda::OptionalCUDAGuard guard(pool.device());
  const int sms = q36_ops::sm_count(pool);
  TORCH_CHECK(sms <= Q36K_DIE_MAX_SMS, "at most ", Q36K_DIE_MAX_SMS, " SMs");
  uint64_t lines = 1;
  while (lines * 2 * kLineBytes <= static_cast<uint64_t>(bytes_per_die)) lines *= 2;
  uint8_t* base = q36_attn::u8m(pool);
  uint32_t* counters = reinterpret_cast<uint32_t*>(base + 2 * bytes_per_die - kProbeCounterBytes);
  const cudaStream_t st = q36_ops::stream_for(pool);
  Q36_CUDA_CHECK(cudaMemsetAsync(sm_die.data_ptr(), 0xFF, Q36K_DIE_MAX_SMS, st));
  Q36_CUDA_CHECK(cudaMemsetAsync(lat.data_ptr(), 0, Q36K_DIE_MAX_SMS * 2 * 4, st));
  Q36_MAX_SMEM_ONCE(die_probe_kernel, kProbeSmemBytes);
  for (int pass = 0; pass < 2; ++pass) {
    Q36_CUDA_CHECK(cudaMemsetAsync(counters, 0, kProbeCounterBytes, st));
    Q36_CUDA_CHECK(q36_attn::launch(die_probe_kernel, dim3(sms), dim3(kProbeThreads), kProbeSmemBytes, st, false,
                                    static_cast<const uint8_t*>(base), static_cast<uint64_t>(bytes_per_die), lines - 1,
                                    counters, q36_attn::u8m(sm_die), reinterpret_cast<float*>(lat.data_ptr())));
  }
}

struct Localized {
  CUdeviceptr va = 0;
  size_t bytes = 0;
  std::vector<std::pair<size_t, size_t>> mapped;
  CUcontext ctx = nullptr;
  ~Localized() {
    if (!va) return;
    if (ctx) cuCtxSetCurrent(ctx);
    for (auto& [off, n] : mapped) cuMemUnmap(va + off, n);
    cuMemAddressFree(va, bytes);
  }
};

CUmemAllocationProp localized_prop(int device, int domain) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = static_cast<CUmemLocationType>(kLocTypeLocalityDomain);

  prop.location.id = device | (domain << 8);
  return prop;
}

int64_t localized_granularity(int device) {
  CUmemAllocationProp prop = localized_prop(device, 0);
  size_t g = 0;
  TORCH_CHECK(cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS,
              "cuMemGetAllocationGranularity(locality domain)");
  return static_cast<int64_t>(g);
}

int64_t attn_localized_granularity(const at::Tensor& like) { return localized_granularity(like.get_device()); }

at::Tensor attn_alloc_localized(const at::Tensor& like, const std::vector<int64_t>& sizes,
                                const std::vector<int64_t>& domains) {
  TORCH_CHECK(sizes.size() == domains.size() && !sizes.empty(), "sizes / domains");
  const int device = like.get_device();
  const at::cuda::OptionalCUDAGuard guard(like.device());
  const int64_t g = localized_granularity(device);
  size_t total = 0;
  for (int64_t s : sizes) {
    TORCH_CHECK(s >= 0 && s % g == 0, "piece sizes must be multiples of ", g);
    total += static_cast<size_t>(s);
  }
  TORCH_CHECK(total > 0, "empty localized allocation");
  auto loc = std::make_shared<Localized>();
  cuCtxGetCurrent(&loc->ctx);
  TORCH_CHECK(cuMemAddressReserve(&loc->va, total, static_cast<size_t>(g), 0, 0) == CUDA_SUCCESS, "cuMemAddressReserve");
  loc->bytes = total;
  size_t off = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    const size_t n = static_cast<size_t>(sizes[i]);
    if (!n) continue;
    CUmemAllocationProp prop = localized_prop(device, static_cast<int>(domains[i]));
    CUmemGenericAllocationHandle h;
    CUresult rc = cuMemCreate(&h, n, &prop, 0);
    TORCH_CHECK(rc == CUDA_SUCCESS, "cuMemCreate(locality domain ", domains[i], "): ", static_cast<int>(rc));
    rc = cuMemMap(loc->va + off, n, 0, h, 0);
    cuMemRelease(h);
    TORCH_CHECK(rc == CUDA_SUCCESS, "cuMemMap: ", static_cast<int>(rc));
    loc->mapped.emplace_back(off, n);
    off += n;
  }
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = device;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  TORCH_CHECK(cuMemSetAccess(loc->va, total, &access, 1) == CUDA_SUCCESS, "cuMemSetAccess");
  auto deleter = [loc](void*) mutable { loc.reset(); };
  return at::from_blob(reinterpret_cast<void*>(loc->va), {static_cast<int64_t>(total)}, deleter,
                       like.options().dtype(at::kByte));
}

int64_t attn_locality_domain_of(const at::Tensor& t) {
  int ord = -2;
  const CUresult r = cuPointerGetAttribute(&ord, static_cast<CUpointer_attribute>(kPtrAttrLocalityDomainOrdinal),
                                           reinterpret_cast<CUdeviceptr>(t.data_ptr()));
  return r == CUDA_SUCCESS ? ord : -1;
}

}

TORCH_LIBRARY_IMPL(q36_ops, CUDA, m) {
  m.impl("attn_die_probe", &attn_die_probe);
  m.impl("attn_alloc_localized", &attn_alloc_localized);
  m.impl("attn_locality_domain_of", &attn_locality_domain_of);
  m.impl("attn_locality_domains", &attn_locality_domains);
  m.impl("attn_localized_granularity", &attn_localized_granularity);
}
