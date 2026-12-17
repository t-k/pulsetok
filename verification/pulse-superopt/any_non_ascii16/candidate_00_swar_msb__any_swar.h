#include <stdint.h>
#include <string.h>
static inline uint32_t pulse_opt_cand(const uint8_t *p) {
  uint64_t a, b;
  memcpy(&a, p, 8);
  memcpy(&b, p + 8, 8);
  return (((a | b) & 0x8080808080808080ULL) != 0ULL) ? 1U : 0U;
}
