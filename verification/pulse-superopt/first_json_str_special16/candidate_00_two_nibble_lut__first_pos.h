#include <arm_neon.h>
#include <stdint.h>
static inline uint32_t pulse_opt_cand(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  static const uint8_t lo_lut[16] = {1U, 1U, 3U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 5U, 1U, 1U, 1U};
  static const uint8_t hi_lut[16] = {1U, 1U, 2U, 0U, 0U, 4U, 0U, 0U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U};
  uint8x16_t mlo = vqtbl1q_u8(vld1q_u8(lo_lut), vandq_u8(v, vdupq_n_u8(0x0FU)));
  uint8x16_t mhi = vqtbl1q_u8(vld1q_u8(hi_lut), vshrq_n_u8(v, 4));
  uint8x16_t hits = vtstq_u8(mlo, mhi);
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(__builtin_ctzll(mask) >> 2);
}
