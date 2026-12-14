#pragma once

#include <stdint.h>

#define Q36K_SAMPLE_MAX_ROWS_PER_REQ 16
#define Q36K_SAMPLE_FAST_TOP_K 256
#define Q36K_SAMPLE_EXACT_TOP_K \
  4096

#define Q36K_SAMPLE_DRAFT_TOP_K 32
#define Q36K_SAMPLE_DRAFT_SALT 0x5DEECE66DA3B9F27ull

typedef struct {
  float* temperature;
  int32_t* top_k;
  float* top_p;
  float* presence_penalty;
  float* repetition_penalty;
  uint64_t* seed;
  uint32_t* prompt_bits;
  uint32_t* output_bits;
  int64_t bits_stride;
  int64_t num_slots;
  int64_t vocab;
} q36k_sample_state;

typedef struct {
  float temperature;
  int32_t top_k;
  float top_p;
  float presence_penalty;
  float repetition_penalty;
  uint32_t reserved;
  uint64_t seed;
} q36k_sample_slot_params;

typedef struct {
  int32_t* n;
  int32_t* id;
  float* logq;
  int64_t max_drafts;
  int64_t num_slots;
} q36k_sample_draft_q;
