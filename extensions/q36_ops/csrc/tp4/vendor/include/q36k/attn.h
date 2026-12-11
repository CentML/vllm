#pragma once

#include <stdint.h>

#ifdef Q36K_TP4_RANK

#define Q36K_ATTN_NUM_Q_HEADS 4
#define Q36K_ATTN_NUM_KV_HEADS 1
#define Q36K_ATTN_QKV_DIM 2560
#define Q36K_ATTN_OUT_DIM 1024
#else
#define Q36K_ATTN_NUM_Q_HEADS 16
#define Q36K_ATTN_NUM_KV_HEADS 2
#define Q36K_ATTN_QKV_DIM 9216
#define Q36K_ATTN_OUT_DIM 4096
#endif
#define Q36K_ATTN_HEAD_DIM 256
#define Q36K_ATTN_ROTARY_DIM 64
#define Q36K_ATTN_PAGE_SIZE 128
#define Q36K_ATTN_MAX_SEQS 1024

#define Q36K_ATTN_DL_MAX_Q_LEN 8

#define Q36K_ATTN_DL_COUNTER_OFFSET (3584u * 1024u)
#define Q36K_ATTN_DL_COUNTER_BYTES ((32 + 4 * Q36K_ATTN_MAX_SEQS) * 4)

#define Q36K_ATTN_KV4_HEAD_BYTES 36864

#define Q36K_ATTN_KV4_COUNTER_OFFSET (3072u * 1024u)
#define Q36K_ATTN_KV4_COUNTER_BYTES ((2 * Q36K_ATTN_MAX_SEQS + 2 * 1024) * 4)

typedef struct {
  int32_t kernel;
  int32_t sm_count;
  int64_t first_row;
  int64_t num_seqs;
  int32_t kf_variant;
  int32_t kf_nwork, kf_nbins, kf_nmrg, kf_nmbin, kf_nslot;
} q36k_attn_prefill_plan;

#define Q36K_ATTN_KV_SIM_MXFP4_2D 1
#define Q36K_ATTN_KV_SIM_MXFP4_1D 2
#define Q36K_ATTN_KV_SIM_NVFP4 3

#define Q36K_ATTN_KV_SIM_K 1
#define Q36K_ATTN_KV_SIM_V 2
