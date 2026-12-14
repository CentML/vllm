// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace q36_host {

static constexpr uint32_t TP_LINE_MAGIC = 0x5434504cu;
static constexpr uint32_t TP_LINE_VERSION = 2u;
static constexpr int TP_LINE_MAX_RANKS = 8;
static constexpr int TP_LINE_SLOTS = 4;
static constexpr int TP_LINE_MAX_B = 64;
static constexpr int TP_LINE_MAX_Q = 8;
static constexpr int TP_LINE_LOG_STEPS = 1024;
static constexpr int TP_LINE_LOG_MAX_B = 8;

struct alignas(64) TpLineHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t size;
  uint32_t pad0;
  uint8_t pad[48];
};

struct alignas(64) TpLineWake {
  std::atomic<uint32_t> wake;
  std::atomic<uint32_t> closed;
  std::atomic<uint64_t> wake_count;
  uint8_t pad[48];
};

struct alignas(64) TpLineAck {
  std::atomic<uint64_t> tag;
  std::atomic<uint32_t> fault;
  uint32_t fault_step;
  uint64_t fault_burst;
  uint8_t pad[40];
};

struct alignas(64) TpLineSlot {
  std::atomic<uint64_t> tag;
  int32_t decision;
  int32_t B;
  int32_t q;
  int32_t pad0;
  int32_t ns[TP_LINE_MAX_B];
  int32_t tok[TP_LINE_MAX_B * TP_LINE_MAX_Q];
};

struct alignas(64) TpLineLogHdr {
  std::atomic<uint64_t> burst;
  std::atomic<uint32_t> count;
  int32_t B;
  int32_t q;
  int32_t pad0;
  int32_t order[TP_LINE_LOG_MAX_B];
  uint8_t pad[8];
};

struct TpLineLogEntry {
  int32_t ns[TP_LINE_LOG_MAX_B];
  int32_t tok[TP_LINE_LOG_MAX_B * TP_LINE_MAX_Q];
};

struct TpLineRegion {
  TpLineHeader hdr;
  TpLineWake wake;
  TpLineAck ack[TP_LINE_MAX_RANKS];
  TpLineSlot slot[TP_LINE_SLOTS];
  TpLineLogHdr log_hdr;
  TpLineLogEntry log[TP_LINE_LOG_STEPS];
};

static_assert(std::atomic<uint32_t>::is_always_lock_free, "tp line needs lock-free 32-bit atomics");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "tp line needs lock-free 64-bit atomics");
static_assert(sizeof(TpLineHeader) == 64 && sizeof(TpLineWake) == 64 && sizeof(TpLineAck) == 64, "tp line layout");
static_assert(sizeof(TpLineLogHdr) == 64, "tp line log header layout");

inline uint64_t tp_line_tag(int64_t burst_id, int64_t step) {
  return (static_cast<uint64_t>(burst_id) << 24) | static_cast<uint64_t>(step + 1);
}

inline uint64_t tp_line_tag_burst(uint64_t tag) { return tag >> 24; }

}
