

#pragma once

#include <cstdint>

#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ != 13
#error "q36k::sincosf_nofp64 replicates CUDA 13 libdevice sincosf: re-run csrc/tests/test_sincosf.cu, then update this check"
#endif

namespace q36k {

namespace sincosf_detail {

__device__ __forceinline__ uint32_t i2opi(int i) {
  return i == 0 ? 0x3C439041u : i == 1 ? 0xDB629599u : i == 2 ? 0xF534DDC0u : i == 3 ? 0xFC2757D1u
       : i == 4 ? 0x4E441529u : 0xA2F9836Eu;
}

struct Reduced {
  float r;
  int q;
};

__device__ __noinline__ Reduced slow_reduce(float a) {
  const uint32_t ua = __float_as_uint(a);
  uint32_t sign = ua & 0x80000000u;
  const uint32_t e = ((ua >> 23) & 0xFFu) - 128u;
  const uint32_t ia = (ua << 8) | 0x80000000u;

  uint32_t w[7];
  uint32_t carry = 0;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    uint32_t lo, hi;
    asm("{\n\tmad.lo.cc.u32 %0, %2, %3, %4;\n\tmadc.hi.u32 %1, %2, %3, 0;\n\t}"
        : "=r"(lo), "=r"(hi)
        : "r"(i2opi(i)), "r"(ia), "r"(carry));
    w[i] = lo;
    carry = hi;
  }
  w[6] = carry;

  const uint32_t b = 4u - (e >> 5);
  const uint32_t w2 = b == 1 ? w[3] : b == 2 ? w[4] : b == 3 ? w[5] : w[6];
  const uint32_t w1 = b == 1 ? w[2] : b == 2 ? w[3] : b == 3 ? w[4] : w[5];
  const uint32_t w0 = b == 1 ? w[1] : b == 2 ? w[2] : b == 3 ? w[3] : w[4];
  const uint32_t s = e & 31u;
  uint32_t hi = w2, lo = w1;
  if (s != 0) {
    hi = (w2 << s) + (w1 >> (32u - s));
    lo = (w1 << s) + (w0 >> (32u - s));
  }
  const uint32_t h2 = (hi << 2) + (lo >> 30);
  const uint32_t half = h2 >> 31;
  int q = static_cast<int>((hi >> 30) + half);
  if (sign) q = -q;
  uint64_t v = (static_cast<uint64_t>(h2) << 32) | static_cast<uint64_t>(lo << 2);
  if (half) {
    v = ~v;
    sign ^= 0x80000000u;
  }

  float r = 0.f;
  if (v != 0) {

    int sh = 0;
    uint64_t m = v;
    const int n = 64 - __clzll(static_cast<long long>(v));
    if (n > 53) {
      sh = n - 53;
      m = v >> sh;
      const uint64_t rest = v << (64 - sh);
      if (rest > 0x8000000000000000ull || (rest == 0x8000000000000000ull && (m & 1))) {
        ++m;
        if (m >> 53) {
          m >>= 1;
          ++sh;
        }
      }
    }

    constexpr uint64_t kPio2 = 0x1921FB54442D19ull;
    const uint64_t pl = m * kPio2, ph = __umul64hi(m, kPio2);
    const int lz = ph ? __clzll(static_cast<long long>(ph)) : 64 + __clzll(static_cast<long long>(pl));
    uint64_t top, low;
    if (lz >= 64) {
      top = pl << (lz - 64);
      low = 0;
    } else if (lz == 0) {
      top = ph;
      low = pl;
    } else {
      top = (ph << lz) | (pl >> (64 - lz));
      low = pl << lz;
    }
    int ex = 127 - lz + sh - 116;
    uint64_t d = top >> 11;
    const uint64_t rb = top & 0x7FFull;
    if (rb > 0x400ull || (rb == 0x400ull && (low != 0 || (d & 1)))) {
      ++d;
      if (d >> 53) {
        d >>= 1;
        ++ex;
      }
    }

    uint32_t f = static_cast<uint32_t>(d >> 29);
    const uint32_t rf = static_cast<uint32_t>(d) & 0x1FFFFFFFu;
    if (rf > 0x10000000u || (rf == 0x10000000u && (f & 1))) {
      ++f;
      if (f >> 24) {
        f >>= 1;
        ++ex;
      }
    }
    r = __uint_as_float((static_cast<uint32_t>(ex + 127) << 23) | (f & 0x7FFFFFu));
  }
  return {sign ? -r : r, q};
}

}

__device__ __forceinline__ void sincosf_nofp64(float a, float* sp, float* cp) {
  int q = __float2int_rn(__fmul_rn(a, __uint_as_float(0x3F22F983u)));
  const float qf = __int2float_rn(q);
  float t = __fmaf_rn(qf, __uint_as_float(0xBFC90FDAu), a);
  t = __fmaf_rn(qf, __uint_as_float(0xB3A22168u), t);
  t = __fmaf_rn(qf, __uint_as_float(0xA7C234C5u), t);
  if (fabsf(a) >= 105615.0f) {
    if (fabsf(a) == __uint_as_float(0x7F800000u)) {
      t = __fmul_rn(a, 0.0f);
      q = 0;
    } else {
      const sincosf_detail::Reduced rq = sincosf_detail::slow_reduce(a);
      t = rq.r;
      q = rq.q;
    }
  }
  const float t2 = __fmul_rn(t, t);
  float c = __fmaf_rn(__uint_as_float(0x37CBAC00u), t2, __uint_as_float(0xBAB607EDu));
  c = __fmaf_rn(c, t2, __uint_as_float(0x3D2AAABBu));
  c = __fmaf_rn(c, t2, __uint_as_float(0xBEFFFFFFu));
  c = __fmaf_rn(c, t2, 1.0f);
  const float t3 = __fmaf_rn(t2, t, 0.0f);
  float s = __fmaf_rn(__uint_as_float(0xB94D4153u), t2, __uint_as_float(0x3C0885E4u));
  s = __fmaf_rn(s, t2, __uint_as_float(0xBE2AAAA8u));
  s = __fmaf_rn(s, t3, t);
  if (q & 1) {
    const float x = s;
    s = c;
    c = x;
  }
  if (q & 2) s = -s;
  if ((q + 1) & 2) c = -c;
  *sp = s;
  *cp = c;
}

}
