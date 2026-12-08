#include "ptok_internal.h"

bool ptok_ucat_is_letter(uint8_t cat)
  _ensures(return <==> (cat >= 1U && cat <= 3U))
{
  return cat >= 1U && cat <= 3U;
}

bool ptok_ucat_is_word_o200k(uint8_t cat)
  _ensures(return <==> (cat >= 1U && cat <= 4U))
{
  return cat >= 1U && cat <= 4U;
}

bool ptok_ucat_is_ws(uint8_t cat)
  _ensures(return <==> (cat == 6U || cat == 7U))
{
  return cat == 6U || cat == 7U;
}

bool ptok_ucat_is_non_ws_l_n(uint8_t cat)
  _ensures(return <==> (cat == 0U || cat == 4U))
{
  return cat == 0U || cat == 4U;
}

uint8_t ptok_ascii_lower_byte(uint8_t c)
  _ensures((c >= 65U && c <= 90U) ==> return == c + 32U)
  _ensures((c < 65U || c > 90U) ==> return == c)
{
  if (c >= 65U && c <= 90U) {
    return (uint8_t)(c + 32U);
  }
  return c;
}

bool ptok_is_bert_cjk_cp(uint32_t cp)
  _ensures(return <==> (
    (cp >= 0x4E00U && cp <= 0x9FFFU) ||
    (cp >= 0x3400U && cp <= 0x4DBFU) ||
    (cp >= 0x20000U && cp <= 0x2A6DFU) ||
    (cp >= 0x2A700U && cp <= 0x2B73FU) ||
    (cp >= 0x2B740U && cp <= 0x2B81FU) ||
    (cp >= 0x2B920U && cp <= 0x2CEAFU) ||
    (cp >= 0xF900U && cp <= 0xFAFFU) ||
    (cp >= 0x2F800U && cp <= 0x2FA1FU)))
{
  return
    (cp >= 0x4E00U && cp <= 0x9FFFU) ||
    (cp >= 0x3400U && cp <= 0x4DBFU) ||
    (cp >= 0x20000U && cp <= 0x2A6DFU) ||
    (cp >= 0x2A700U && cp <= 0x2B73FU) ||
    (cp >= 0x2B740U && cp <= 0x2B81FU) ||
    (cp >= 0x2B920U && cp <= 0x2CEAFU) ||
    (cp >= 0xF900U && cp <= 0xFAFFU) ||
    (cp >= 0x2F800U && cp <= 0x2FA1FU);
}

#ifndef C2PULSE

#include "ptok_ucat_table.h"

uint8_t ptok_ucat_lookup_scalar(uint32_t cp) {
  if (cp > 0x10FFFFU) {
    return PTOK_UCAT_OTHER;
  }
#ifdef PTOK_CBMC_COMPACT_UCAT
  if (cp < 128U) {
    return ptok_ascii_ucat[cp];
  }
  uint8_t low = (uint8_t)(cp & 7U);
  return low == 7U ? PTOK_UCAT_WS_OTHER : low;
#else
  uint32_t blk = ptok_ucat_stage1[cp >> 8U];
  return ptok_ucat_stage2[(blk << 8U) | (cp & 0xFFU)];
#endif
}

uint8_t ptok_utf8_cat_step(
  const uint8_t *buf,
  size_t len,
  size_t pos,
  uint32_t *out_cp,
  uint8_t *out_cat
) {
  uint8_t b0 = buf[pos];
  if (b0 < 0x80U) {
    *out_cp = (uint32_t)b0;
    *out_cat = ptok_ascii_ucat[b0];
    return 1U;
  }
  size_t rem = len - pos;
#ifndef PTOK_CBMC
  /* Z3 QF_BV-proved 3-byte UTF-8 fast-path for CJK / Hiragana / Katakana (`0xE1..0xEC`, `0xEE..0xEF`) */
  if (rem >= 3U && ((b0 >= 0xE1U && b0 <= 0xECU) || (b0 >= 0xEEU && b0 <= 0xEFU))) {
    uint8_t b1 = buf[pos + 1U];
    uint8_t b2 = buf[pos + 2U];
    if (((b1 & 0xC0U) == 0x80U) && ((b2 & 0xC0U) == 0x80U)) {
      uint32_t cp3 = (((uint32_t)b0 & 0x0FU) << 12U) |
                     (((uint32_t)b1 & 0x3FU) << 6U) |
                     ((uint32_t)b2 & 0x3FU);
      *out_cp = cp3;
      uint32_t blk = ptok_ucat_stage1[cp3 >> 8U];
      *out_cat = ptok_ucat_stage2[(blk << 8U) | (cp3 & 0xFFU)];
      return 3U;
    }
  }
#endif
  uint32_t win = rem > 4U ? 4U : (uint32_t)rem;
  uint32_t cp = 0U;
  /* Pulse-extracted unpatched RFC 3629 decoder (never mutates `buf`; avoid `uintptr_t` cast!) */
  const uint8_t *slice = buf + pos;
  uint8_t step = PtokWire_utf8_decode_step((uint8_t *)slice, win, 0U, &cp);
  if (step == 0U) {
    *out_cp = 0U;
    *out_cat = PTOK_UCAT_OTHER;
    return 0U;
  }
  *out_cp = cp;
  *out_cat = ptok_ucat_lookup_scalar(cp);
  return step;
}

#endif /* !C2PULSE */
