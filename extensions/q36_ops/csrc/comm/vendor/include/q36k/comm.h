#pragma once

#include <stdint.h>

#define Q36K_COMM_WORLD 4
#define Q36K_COMM_SLOTS 3

#define Q36K_COMM_SENTINEL 0x8000u

typedef struct {
  uint64_t peer[4];
  uint64_t counter;
  uint32_t rank;
  uint32_t world;
  uint32_t slot_bytes;
  uint32_t max_rows;
} q36k_comm_t;

#define Q36K_COMM_BULK_MAX_CTAS 1024
