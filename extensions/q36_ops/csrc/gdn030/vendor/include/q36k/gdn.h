#pragma once

#include <stdint.h>

#define Q36K_GDN_HK 16
#define Q36K_GDN_HV 32
#define Q36K_GDN_CONV_DIM 8192
#define Q36K_GDN_BA_DIM 64
#define Q36K_GDN_MAX_Q 6
#define Q36K_GDN_CONV_ROWS 8
#define Q36K_GDN_CKPT_EVERY 128
#define Q36K_GDN_SSM_ELEMS (32 * 128 * 128)
#define Q36K_GDN_CONV_ELEMS (Q36K_GDN_CONV_ROWS * 8192)
#define Q36K_GDN_PEND_HEAD_BYTES 5440
#define Q36K_GDN_PEND_BYTES (32 * Q36K_GDN_PEND_HEAD_BYTES)

#define Q36K_GDN_PEND_BOUND(max_q) ((max_q) > 6 ? (max_q) : 6)

typedef struct {
  void* ssm;
  int64_t ssm_stride;
  void* conv;
  int64_t conv_stride;
  void* pend;
  int64_t pend_stride;
} q36k_gdn_state;

typedef struct {
  void* ssm;
  int64_t ssm_stride;
  void* conv;
  int64_t conv_stride;
} q36k_gdn_ckpt;

typedef struct {
  const int32_t* cu_seqlens;
  const int32_t* positions;
  const int32_t* slots;
  const int32_t* ckpt_start;
  const int32_t* ckpt_dst;
} q36k_gdn_batch;

typedef struct {
  void* xq;
  void* xsf;
  int64_t m;
  int64_t n;
} q36k_gdn_mxfp8;
