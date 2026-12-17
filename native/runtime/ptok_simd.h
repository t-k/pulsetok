#ifndef PTOK_SIMD_H
#define PTOK_SIMD_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if !defined(PTOK_SCALAR_SCANS) && !defined(C2PULSE) && (defined(__aarch64__) || defined(_M_ARM64)) && \
    !defined(__AARCH64EB__) && (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#include <arm_neon.h>
#define PTOK_SIMD_BACKEND_NEON 1
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define PTOK_HW_CRC32C 1
#endif
#elif !defined(PTOK_SCALAR_SCANS) && !defined(C2PULSE) && \
    ((defined(__x86_64__) && defined(__SSE2__)) || defined(_M_X64))
#include <emmintrin.h>
#define PTOK_SIMD_BACKEND_SSE2 1
#endif

#if defined(_MSC_VER) && !defined(__clang__) && !defined(C2PULSE)
#include <intrin.h>
static inline uint32_t ptok_simd_ctz32(uint32_t mask) {
  unsigned long idx = 0UL;
  _BitScanForward(&idx, (unsigned long)mask);
  return (uint32_t)idx;
}
#if defined(_M_X64) || defined(_M_ARM64)
static inline uint32_t ptok_simd_ctz64(uint64_t mask) {
  unsigned long idx = 0UL;
  _BitScanForward64(&idx, (unsigned __int64)mask);
  return (uint32_t)idx;
}
#endif
#elif !defined(C2PULSE)
static inline uint32_t ptok_simd_ctz32(uint32_t mask) {
  return (uint32_t)__builtin_ctz((unsigned int)mask);
}
static inline uint32_t ptok_simd_ctz64(uint64_t mask) {
  return (uint32_t)__builtin_ctzll(mask);
}
#endif

/*
 * Return index in [0..15] of the first byte >= 0x80 in `p[0..15]`, or 16 if all 16 bytes are ASCII.
 * Proved bit-exact across NEON, SSE2, and scalar in `verification/smt/verify_simd_equiv.smt2`.
 */
static inline uint32_t ptok_simd_first_non_ascii16(const uint8_t *p) {
#if defined(PTOK_SIMD_BACKEND_NEON)
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t msb = vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(0));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(msb), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(ptok_simd_ctz64(mask) >> 2);
#elif defined(PTOK_SIMD_BACKEND_SSE2)
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  int mask = _mm_movemask_epi8(v);
  return mask == 0 ? 16U : ptok_simd_ctz32((uint32_t)mask);
#else
  for (uint32_t i = 0; i < 16U; i++) {
    if (p[i] >= 0x80U) {
      return i;
    }
  }
  return 16U;
#endif
}

/*
 * Return length in [0..16] of the leading ASCII lowercase `[a-z]` run in `p[0..15]`.
 * Proved bit-exact across NEON, SSE2, and scalar in `verification/smt/verify_simd_equiv.smt2`.
 */
static inline uint32_t ptok_simd_ascii_lower_run16(const uint8_t *p) {
#if defined(PTOK_SIMD_BACKEND_NEON)
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t off = vsubq_u8(v, vdupq_n_u8(97U));
  uint8x16_t stop = vcgeq_u8(off, vdupq_n_u8(26U));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(stop), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(ptok_simd_ctz64(mask) >> 2);
#elif defined(PTOK_SIMD_BACKEND_SSE2)
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  __m128i shifted = _mm_sub_epi8(v, _mm_set1_epi8((char)0xE1U));
  __m128i stop = _mm_cmpgt_epi8(shifted, _mm_set1_epi8((char)-103));
  int mask = _mm_movemask_epi8(stop);
  return mask == 0 ? 16U : ptok_simd_ctz32((uint32_t)mask);
#else
  for (uint32_t i = 0; i < 16U; i++) {
    if ((uint8_t)(p[i] - 97U) >= 26U) {
      return i;
    }
  }
  return 16U;
#endif
}

/*
 * Return length in [0..16] of the leading ASCII alphabetic `[A-Za-z]` run in `p[0..15]`.
 * Proved bit-exact across NEON, SSE2, and scalar in `verification/smt/verify_simd_equiv.smt2`.
 */
static inline uint32_t ptok_simd_ascii_alpha_run16(const uint8_t *p) {
#if defined(PTOK_SIMD_BACKEND_NEON)
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t low = vorrq_u8(v, vdupq_n_u8(0x20U));
  uint8x16_t off = vsubq_u8(low, vdupq_n_u8(97U));
  uint8x16_t stop = vcgeq_u8(off, vdupq_n_u8(26U));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(stop), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(ptok_simd_ctz64(mask) >> 2);
#elif defined(PTOK_SIMD_BACKEND_SSE2)
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  __m128i low = _mm_or_si128(v, _mm_set1_epi8(0x20));
  __m128i shifted = _mm_sub_epi8(low, _mm_set1_epi8((char)0xE1U));
  __m128i stop = _mm_cmpgt_epi8(shifted, _mm_set1_epi8((char)-103));
  int mask = _mm_movemask_epi8(stop);
  return mask == 0 ? 16U : ptok_simd_ctz32((uint32_t)mask);
#else
  for (uint32_t i = 0; i < 16U; i++) {
    uint8_t low = (uint8_t)(p[i] | 0x20U);
    if ((uint8_t)(low - 97U) >= 26U) {
      return i;
    }
  }
  return 16U;
#endif
}

/*
 * Return length in [0..16] of the leading ASCII space `' '` (`0x20`) run in `p[0..15]`.
 * Proved bit-exact across NEON, SSE2, and scalar in `verification/smt/verify_simd_equiv.smt2`.
 */
static inline uint32_t ptok_simd_ascii_space_run16(const uint8_t *p) {
#if defined(PTOK_SIMD_BACKEND_NEON)
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t stop = vmvnq_u8(vceqq_u8(v, vdupq_n_u8(0x20U)));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(stop), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(ptok_simd_ctz64(mask) >> 2);
#elif defined(PTOK_SIMD_BACKEND_SSE2)
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  __m128i eq = _mm_cmpeq_epi8(v, _mm_set1_epi8(0x20));
  __m128i stop = _mm_xor_si128(eq, _mm_set1_epi8((char)0xFFU));
  int mask = _mm_movemask_epi8(stop);
  return mask == 0 ? 16U : ptok_simd_ctz32((uint32_t)mask);
#else
  for (uint32_t i = 0; i < 16U; i++) {
    if (p[i] != 0x20U) {
      return i;
    }
  }
  return 16U;
#endif
}

/*
 * Return 1 if any byte in `p[0..15]` is >= 0x80, else 0.
 * Synthesized & F* LRAT proved via pulse-superopt (SWAR 5 insns, 0 vec->gpr xfers on ARM64).
 */
static inline uint32_t ptok_simd_any_non_ascii16(const uint8_t *p) {
#if !defined(PTOK_SCALAR_SCANS) && !defined(C2PULSE)
  uint64_t a, b;
  memcpy(&a, p, 8U);
  memcpy(&b, p + 8U, 8U);
  return (((a | b) & 0x8080808080808080ULL) != 0ULL) ? 1U : 0U;
#else
  for (uint32_t i = 0U; i < 16U; i++) {
    if (p[i] >= 0x80U) {
      return 1U;
    }
  }
  return 0U;
#endif
}

/*
 * Return index in [0..15] of the first byte of `p[0..15]` that a JSON string parser cannot copy as it is
 * (`c < 0x20 || c == '"' || c == '\\' || c >= 0x80`), or 16 if there is none.
 * The NEON form was found by pulse-superopt. Proved bit-exact across NEON, SSE2, and scalar in `verification/pequiv.json`.
 */
static inline uint32_t ptok_simd_first_json_str_special16(const uint8_t *p) {
#if defined(PTOK_SIMD_BACKEND_NEON)
  static const uint8_t lo_lut[16] = {1U, 1U, 3U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 5U, 1U, 1U, 1U};
  static const uint8_t hi_lut[16] = {1U, 1U, 2U, 0U, 0U, 4U, 0U, 0U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U};
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t mlo = vqtbl1q_u8(vld1q_u8(lo_lut), vandq_u8(v, vdupq_n_u8(0x0FU)));
  uint8x16_t mhi = vqtbl1q_u8(vld1q_u8(hi_lut), vshrq_n_u8(v, 4));
  uint8x16_t stop = vtstq_u8(mlo, mhi);
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(stop), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(ptok_simd_ctz64(mask) >> 2);
#elif defined(PTOK_SIMD_BACKEND_SSE2)
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  /* As signed bytes, the values below 0x20 are 0x00..0x1F and 0x80..0xFF. */
  __m128i low_or_high = _mm_cmpgt_epi8(_mm_set1_epi8(0x20), v);
  __m128i quote = _mm_cmpeq_epi8(v, _mm_set1_epi8((char)'"'));
  __m128i backslash = _mm_cmpeq_epi8(v, _mm_set1_epi8((char)'\\'));
  int mask = _mm_movemask_epi8(_mm_or_si128(low_or_high, _mm_or_si128(quote, backslash)));
  return mask == 0 ? 16U : ptok_simd_ctz32((uint32_t)mask);
#else
  for (uint32_t i = 0; i < 16U; i++) {
    uint8_t c = p[i];
    if (c < 0x20U || c == (uint8_t)'"' || c == (uint8_t)'\\' || c >= 0x80U) {
      return i;
    }
  }
  return 16U;
#endif
}

#endif
