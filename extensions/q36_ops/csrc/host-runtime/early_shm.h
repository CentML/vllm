// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace q36_host {

static constexpr uint32_t EARLY_SHM_MAGIC = 0x56333645u;
static constexpr uint32_t EARLY_SHM_VERSION = 1u;
static constexpr uint32_t EARLY_SHM_RING_CAP = 4096u;
static constexpr uint32_t EARLY_SHM_MAX_TOKENS = 8u;
static constexpr uint32_t EARLY_SHM_MAX_REQ_ID = 136u;

struct alignas(64) EarlyShmWakeLine {

  std::atomic<uint8_t> wake_flag;

  std::atomic<uint8_t> closed_flag;
  uint8_t pad[62];
};

struct alignas(64) EarlyShmRingHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t capacity;
  uint32_t engine_index;
  std::atomic<uint32_t> tail;
  std::atomic<uint32_t> dropped;
  uint32_t pad[10];
};

struct alignas(64) EarlyShmConsumerHeader {
  std::atomic<uint32_t> head;
  uint32_t pad[15];
};

struct alignas(64) EarlyShmEntry {
  uint32_t seq;
  uint32_t gen_offset;
  uint16_t req_id_len;
  uint8_t num_tokens;
  uint8_t flags;
  int32_t token_ids[EARLY_SHM_MAX_TOKENS];
  uint32_t pad_align;
  double timestamp;
  char req_id[EARLY_SHM_MAX_REQ_ID];
};

struct EarlyShmRegion {
  EarlyShmWakeLine wake;
  EarlyShmRingHeader prod;
  EarlyShmConsumerHeader cons;
  EarlyShmEntry entries[EARLY_SHM_RING_CAP];
};

static_assert(sizeof(EarlyShmWakeLine) == 64, "EarlyShmWakeLine size mismatch");
static_assert(sizeof(EarlyShmRingHeader) == 64, "EarlyShmRingHeader size mismatch");
static_assert(sizeof(EarlyShmConsumerHeader) == 64, "EarlyShmConsumerHeader size mismatch");
static_assert(sizeof(EarlyShmEntry) == 192, "EarlyShmEntry size mismatch");
static_assert(offsetof(EarlyShmRegion, prod) == 64, "prod offset mismatch");
static_assert(offsetof(EarlyShmRegion, cons) == 128, "cons offset mismatch");
static_assert(offsetof(EarlyShmRegion, entries) == 192, "entries offset mismatch");
static_assert(offsetof(EarlyShmEntry, token_ids) == 12, "token_ids offset mismatch");
static_assert(offsetof(EarlyShmEntry, timestamp) == 48, "timestamp offset mismatch");
static_assert(offsetof(EarlyShmEntry, req_id) == 56, "req_id offset mismatch");

inline void early_shm_futex_wake(std::atomic<uint32_t>* addr) {
#ifdef __linux__
  syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE, 1,
          nullptr, nullptr, 0);
#else
  (void)addr;
#endif
}

}
