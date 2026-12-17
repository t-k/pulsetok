#include <stdint.h>
static inline uint32_t ptok_simd_first_json_str_special16(const uint8_t *p) {
  for (uint32_t i = 0U; i < 16U; i++) {
    uint8_t c = p[i];
    if (c < 0x20U || c == (uint8_t)'"' || c == (uint8_t)'\\' || c >= 0x80U) {
      return i;
    }
  }
  return 16U;
}
