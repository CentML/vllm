// SPDX-License-Identifier: Apache-2.0

#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "q36_ops/common.h"

namespace q36_ops {
namespace {

struct FindBase {
  std::string want;
  uintptr_t base = 0;
  bool found = false;
};

int find_base_cb(struct dl_phdr_info* info, size_t, void* data) {
  auto* f = static_cast<FindBase*>(data);
  if (info->dlpi_name == nullptr || info->dlpi_name[0] == '\0') return 0;
  char buf[PATH_MAX];
  if (realpath(info->dlpi_name, buf) == nullptr) return 0;
  if (f->want == buf) {
    f->base = info->dlpi_addr;
    f->found = true;
    return 1;
  }
  return 0;
}

}

int64_t graph_preload_library(const std::string& path) {
  char real[PATH_MAX];
  TORCH_CHECK(realpath(path.c_str(), real) != nullptr, "graph_preload_library: no such file ", path);
  FindBase fb{real};
  dl_iterate_phdr(find_base_cb, &fb);
  if (!fb.found) return -1;

  const int fd = open(real, O_RDONLY);
  TORCH_CHECK(fd >= 0, "graph_preload_library: cannot open ", real);
  struct stat st{};
  fstat(fd, &st);
  const size_t size = static_cast<size_t>(st.st_size);
  void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  TORCH_CHECK(map != MAP_FAILED, "graph_preload_library: mmap failed for ", real);
  const auto* bytes = static_cast<const uint8_t*>(map);
  const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(bytes);
  int64_t kernels = 0;
  if (size >= sizeof(Elf64_Ehdr) && std::memcmp(eh->e_ident, ELFMAG, SELFMAG) == 0 &&
      eh->e_ident[EI_CLASS] == ELFCLASS64 && eh->e_shoff + eh->e_shnum * sizeof(Elf64_Shdr) <= size) {
    const auto* sh = reinterpret_cast<const Elf64_Shdr*>(bytes + eh->e_shoff);

    const Elf64_Shdr* symtab = nullptr;
    for (int i = 0; i < eh->e_shnum; ++i)
      if (sh[i].sh_type == SHT_SYMTAB) symtab = &sh[i];
    if (symtab == nullptr)
      for (int i = 0; i < eh->e_shnum; ++i)
        if (sh[i].sh_type == SHT_DYNSYM) symtab = &sh[i];
    if (symtab != nullptr && symtab->sh_offset + symtab->sh_size <= size && symtab->sh_link < eh->e_shnum) {
      const auto* syms = reinterpret_cast<const Elf64_Sym*>(bytes + symtab->sh_offset);
      const size_t nsyms = symtab->sh_size / sizeof(Elf64_Sym);
      const c10::cuda::CUDAGuard guard(c10::cuda::current_device());
      for (size_t i = 0; i < nsyms; ++i) {
        const Elf64_Sym& s = syms[i];
        if (ELF64_ST_TYPE(s.st_info) != STT_FUNC || s.st_value == 0 || s.st_shndx == SHN_UNDEF) continue;
        const void* addr = reinterpret_cast<const void*>(fb.base + s.st_value);
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, addr) == cudaSuccess) {
          ++kernels;
        } else {
          (void)cudaGetLastError();
        }
      }
    }
  }
  munmap(map, size);
  return kernels;
}

}
