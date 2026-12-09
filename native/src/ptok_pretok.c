#include "ptok_internal.h"

size_t ptok_match_contraction(_array const uint8_t *text, size_t len, size_t pos, bool case_insensitive)
  _requires(text._length == len && pos < len)
  _ensures(return <= 3U && pos + return <= len)
{
  if (text[pos] != 39U || len - pos < 2U) {
    return 0U;
  }
  uint8_t raw1 = text[pos + 1U];
  uint8_t c1 = case_insensitive ? ptok_ascii_lower_byte(raw1) : raw1;
  if (c1 == 115U || c1 == 100U || c1 == 109U || c1 == 116U) {
    /* 's, 'd, 'm, 't */
    return 2U;
  }
  if (len - pos >= 3U) {
    uint8_t raw2 = text[pos + 2U];
    if (case_insensitive && raw1 == 0xC5U && raw2 == 0xBFU) {
      /* U+017F LATIN SMALL LETTER LONG S ('ſ') folds to 's' in Unicode `(?i:[sdmt]|...)` */
      return 3U;
    }
    uint8_t c2 = case_insensitive ? ptok_ascii_lower_byte(raw2) : raw2;
    if ((c1 == 108U && c2 == 108U) || (c1 == 118U && c2 == 101U) || (c1 == 114U && c2 == 101U)) {
      /* 'll, 've, 're */
      return 3U;
    }
  }
  return 0U;
}

size_t ptok_scan_crlf_run(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len && pos <= len)
  _ensures(return >= pos && return <= len)
{
  size_t cur = pos;
  while (cur < len)
    _invariant(cur >= pos && cur <= len && text._length == len)
    _decreases(len - cur)
  {
    uint8_t b = text[cur];
    if (b != 10U && b != 13U) {
      break;
    }
    cur = cur + 1U;
  }
  return cur;
}

size_t ptok_scan_crlf_or_slash_run(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len && pos <= len)
  _ensures(return >= pos && return <= len)
{
  size_t cur = pos;
  while (cur < len)
    _invariant(cur >= pos && cur <= len && text._length == len)
    _decreases(len - cur)
  {
    uint8_t b = text[cur];
    if (b != 10U && b != 13U && b != 47U) {
      break;
    }
    cur = cur + 1U;
  }
  return cur;
}

size_t ptok_ws_resolve_tail(
  size_t pos,
  size_t ws_end,
  size_t len,
  size_t ws_count,
  size_t prev_cp_pos,
  size_t last_crlf_end,
  bool eof_before_crlf
)
  _requires(pos < ws_end && ws_end <= len && ws_count >= 1U)
  _requires(ws_count >= 2U ==> (prev_cp_pos > pos && prev_cp_pos < ws_end))
  _requires(last_crlf_end == 0U || (last_crlf_end > pos && last_crlf_end <= ws_end))
  _ensures(return >= 1U && pos + return <= len)
{
  if (eof_before_crlf) {
    /* cl100k / r50k: `\s++$` precedes `\s*[\r\n]` */
    if (ws_end == len) {
      return ws_end - pos;
    }
    if (last_crlf_end > 0U) {
      return last_crlf_end - pos;
    }
  } else {
    /* o200k: `\s*[\r\n]+` precedes `\s+(?!\S)` */
    if (last_crlf_end > 0U) {
      return last_crlf_end - pos;
    }
    if (ws_end == len) {
      return ws_end - pos;
    }
  }
  if (ws_count >= 2U) {
    /* `\s+(?!\S)` stops right before the final whitespace codepoint preceding `\S` */
    return prev_cp_pos - pos;
  }
  return ws_end - pos;
}

bool ptok_is_safe_newline_split(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len)
  _ensures(return ==> (pos >= 2U && pos < len))
{
  if (pos < 2U || pos >= len) {
    return false;
  }
  uint8_t before_nl = text[pos - 2U];
  uint8_t prev = text[pos - 1U];
  uint8_t cur = text[pos];
  /* Require printable non-whitespace ASCII (`0x21..0x7E`) immediately before `\n` (`0x0A`)
     so `\n` is never the tail of a multi-character whitespace run (`\s+(?!\S)` vs `\s+$` in R50K). */
  if (before_nl < 33U || before_nl > 126U || prev != 10U) {
    return false;
  }
  return (cur >= 65U && cur <= 90U) || (cur >= 97U && cur <= 122U);
}

bool ptok_is_safe_word_space_split(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len)
  _ensures(return ==> (pos > 0U && pos + 1U < len))
{
  if (pos == 0U || pos >= len || len - pos <= 1U || text[pos] != 32U) {
    return false;
  }
  uint8_t left = ptok_ascii_lower_byte(text[pos - 1U]);
  uint8_t right = ptok_ascii_lower_byte(text[pos + 1U]);
  return left >= 97U && left <= 122U && right >= 97U && right <= 122U;
}

bool ptok_metaspace_expanded_len(
  _array const uint8_t *text,
  size_t len,
  bool prepend_meta,
  size_t limit,
  _out size_t *out_len
)
  _requires(text._length == len)
  _ensures(return ==> (*out_len >= len && *out_len <= limit))
{
  size_t acc = 0U;
  if (prepend_meta) {
    if (limit < 3U) {
      *out_len = 0U;
      return false;
    }
    acc = 3U;
  }
  size_t i = 0U;
  while (i < len)
    _invariant(text._length == len && i <= len && acc >= i && acc <= limit)
    _decreases(len - i)
  {
    uint8_t b = text[i];
    size_t step = (b == 32U) ? 3U : 1U;
    if (limit - acc < step) {
      *out_len = 0U;
      return false;
    }
    acc = acc + step;
    i = i + 1U;
  }
  *out_len = acc;
  return true;
}

#ifndef C2PULSE

#include "ptok_simd.h"
#include "ptok_ucat_table.h"
#include <string.h>

/* The category predicates of `ptok_utf8_ucat.c`, inlined here (they are in another translation unit, so
   each character paid two calls). Same definitions; CBMC builds keep calling the verified ones. */
#ifdef PTOK_CBMC
#define pretok_is_letter(cat) ptok_ucat_is_letter(cat)
#define pretok_is_word_o200k(cat) ptok_ucat_is_word_o200k(cat)
#define pretok_is_ws(cat) ptok_ucat_is_ws(cat)
#define pretok_is_non_ws_l_n(cat) ptok_ucat_is_non_ws_l_n(cat)
#else
static inline bool pretok_is_letter(uint8_t cat) { return cat >= 1U && cat <= 3U; }
static inline bool pretok_is_word_o200k(uint8_t cat) { return cat >= 1U && cat <= 4U; }
static inline bool pretok_is_ws(uint8_t cat) { return cat == 6U || cat == 7U; }
static inline bool pretok_is_non_ws_l_n(uint8_t cat) { return cat == 0U || cat == 4U; }
#endif

static inline uint8_t pretok_cat_step(
  const uint8_t *text, size_t len, size_t pos, uint32_t *cp, uint8_t *cat
) {
  uint8_t lead = text[pos];
  if (lead < 128U) {
    *cp = (uint32_t)lead;
    *cat = ptok_ascii_ucat[lead];
    return 1U;
  }
  return ptok_utf8_cat_step(text, len, pos, cp, cat);
}


/* `pretok_cat_step` for the loops that scan runs of letters, where kana and CJK are common: the 3-byte path
   of `ptok_utf8_cat_step` (the same lead bytes and checks) is inlined here only, so that the other call
   sites stay small. */
static inline uint8_t pretok_cat_step_cjk(
  const uint8_t *text, size_t len, size_t pos, uint32_t *cp, uint8_t *cat
) {
#ifndef PTOK_CBMC
  uint8_t lead = text[pos];
  if (len - pos >= 3U && ((lead >= 0xE1U && lead <= 0xECU) || lead >= 0xEEU) && lead <= 0xEFU) {
    uint8_t b1 = text[pos + 1U];
    uint8_t b2 = text[pos + 2U];
    if (((b1 & 0xC0U) == 0x80U) && ((b2 & 0xC0U) == 0x80U)) {
      uint32_t cp3 = (((uint32_t)lead & 0x0FU) << 12U) | (((uint32_t)b1 & 0x3FU) << 6U) | ((uint32_t)b2 & 0x3FU);
      *cp = cp3;
      *cat = ptok_ucat_stage2[((uint32_t)ptok_ucat_stage1[cp3 >> 8U] << 8U) | (cp3 & 0xFFU)];
      return 3U;
    }
  }
#endif
  return pretok_cat_step(text, len, pos, cp, cat);
}

#if defined(PTOK_SIMD_BACKEND_NEON) && !defined(PTOK_CBMC)
static inline size_t ascii_lower_run8(const uint8_t *text, uint64_t fold_mask) {
  const uint64_t high_bits = 0x8080808080808080ULL;
  uint64_t word;
  memcpy(&word, text, sizeof(word));
  uint64_t ascii = (word | fold_mask) & ~high_bits;
  /* Each sum fits in one byte. The high bits differ exactly on [a, z]. */
  uint64_t at_least_a = ascii + 0x1F1F1F1F1F1F1F1FULL;
  uint64_t after_z = ascii + 0x0505050505050505ULL;
  uint64_t stop = (word | ~(at_least_a ^ after_z)) & high_bits;
  return stop == 0ULL ? 8U : (size_t)(ptok_simd_ctz64(stop) >> 3U);
}
#endif

static inline size_t skip_letters_fast(const uint8_t *text, size_t len, size_t cur) {
#ifndef PTOK_CBMC
#ifdef PTOK_SIMD_BACKEND_NEON
  while (len - cur >= 8U) {
    size_t run = ascii_lower_run8(text + cur, 0x2020202020202020ULL);
    cur += run;
    if (run < 8U) {
      if (text[cur] < 0x80U) return cur;
      break;
    }
  }
#else
  while (len - cur >= 16U) {
    uint32_t run = ptok_simd_ascii_alpha_run16(text + cur);
    cur += (size_t)run;
    if (run < 16U) {
      break;
    }
  }
#endif
#endif
  while (cur < len) {
    uint8_t b = text[cur];
    if (b < 0x80U) {
      if (((uint8_t)((b | 0x20U) - 97U)) >= 26U) {
        break;
      }
      cur++;
    } else {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step_cjk(text, len, cur, &cp, &cat);
      if (st == 0U || !pretok_is_letter(cat)) {
        break;
      }
      cur += (size_t)st;
    }
  }
  return cur;
}

static inline size_t skip_lower_o200k_fast(const uint8_t *text, size_t len, size_t cur) {
#ifndef PTOK_CBMC
#ifdef PTOK_SIMD_BACKEND_NEON
  while (len - cur >= 8U) {
    size_t run = ascii_lower_run8(text + cur, 0ULL);
    cur += run;
    if (run < 8U) {
      if (text[cur] < 0x80U) return cur;
      break;
    }
  }
#else
  while (len - cur >= 16U) {
    uint32_t run = ptok_simd_ascii_lower_run16(text + cur);
    cur += (size_t)run;
    if (run < 16U) {
      break;
    }
  }
#endif
#endif
  while (cur < len) {
    uint8_t b = text[cur];
    if (b < 0x80U) {
      if ((uint8_t)(b - 97U) >= 26U) {
        break;
      }
      cur++;
    } else {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || !(cat == PTOK_UCAT_LL || cat == PTOK_UCAT_LM_LO || cat == PTOK_UCAT_M)) {
        break;
      }
      cur += (size_t)st;
    }
  }
  return cur;
}

static inline size_t scan_ws_tail(
  const uint8_t *text,
  size_t len,
  size_t pos,
  uint8_t first_step,
  bool track_crlf,
  bool eof_before_crlf
) {
  size_t cur = pos + (size_t)first_step;
  size_t ws_count = 1U;
  size_t prev_cp_pos = pos;
  size_t last_crlf_end = 0U;
  if (track_crlf && first_step == 1U && (text[pos] == 10U || text[pos] == 13U)) {
    last_crlf_end = cur;
  }

  while (cur < len) {
#ifndef PTOK_CBMC
    /* SIMD space run fast-path */
    if (len - cur >= 16U && text[cur] == 0x20U) {
      uint32_t srun = ptok_simd_ascii_space_run16(text + cur);
      if (srun > 0U) {
        prev_cp_pos = cur + (size_t)(srun - 1U);
        cur += (size_t)srun;
        ws_count += (size_t)srun;
        if (srun == 16U) {
          continue;
        }
      }
    }
    if (cur >= len) {
      break;
    }
#endif
    uint8_t b = text[cur];
    if (b < 0x80U) {
      if (b != 0x20U && b != 0x09U && b != 0x0AU && b != 0x0DU && b != 0x0BU && b != 0x0CU) {
        break;
      }
      prev_cp_pos = cur;
      cur++;
      ws_count++;
      if (track_crlf && (b == 0x0AU || b == 0x0DU)) {
        last_crlf_end = cur;
      }
    } else {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || !pretok_is_ws(cat)) {
        break;
      }
      prev_cp_pos = cur;
      cur += (size_t)st;
      ws_count++;
    }
  }
  return ptok_ws_resolve_tail(pos, cur, len, ws_count, prev_cp_pos, last_crlf_end, eof_before_crlf);
}

static size_t pretok_r50k(const uint8_t *text, size_t len, size_t pos, uint8_t st0, uint8_t cat0) {
  size_t c_len = ptok_match_contraction(text, len, pos, false);
  if (c_len > 0U) {
    return c_len;
  }

  bool lead_space = (st0 == 1U && text[pos] == 0x20U);
  if (pretok_is_letter(cat0)) {
    return skip_letters_fast(text, len, pos + (size_t)st0) - pos;
  }
  if (lead_space && pos + 1U < len) {
    uint32_t cp1 = 0U;
    uint8_t cat1 = 0U;
    uint8_t st1 = pretok_cat_step(text, len, pos + 1U, &cp1, &cat1);
    if (st1 > 0U && pretok_is_letter(cat1)) {
      return skip_letters_fast(text, len, pos + 1U + (size_t)st1) - pos;
    }
    if (st1 > 0U && cat1 == PTOK_UCAT_N) {
      size_t cur = pos + 1U + (size_t)st1;
      while (cur < len) {
        uint32_t cp = 0U;
        uint8_t cat = 0U;
        uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
        if (st == 0U || cat != PTOK_UCAT_N) {
          break;
        }
        cur += (size_t)st;
      }
      return cur - pos;
    }
    if (st1 > 0U && pretok_is_non_ws_l_n(cat1)) {
      size_t cur = pos + 1U + (size_t)st1;
      while (cur < len) {
        uint32_t cp = 0U;
        uint8_t cat = 0U;
        uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
        if (st == 0U || !pretok_is_non_ws_l_n(cat)) {
          break;
        }
        cur += (size_t)st;
      }
      return cur - pos;
    }
  }

  if (cat0 == PTOK_UCAT_N) {
    size_t cur = pos + (size_t)st0;
    while (cur < len) {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || cat != PTOK_UCAT_N) {
        break;
      }
      cur += (size_t)st;
    }
    return cur - pos;
  }

  if (pretok_is_non_ws_l_n(cat0)) {
    size_t cur = pos + (size_t)st0;
    while (cur < len) {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || !pretok_is_non_ws_l_n(cat)) {
        break;
      }
      cur += (size_t)st;
    }
    return cur - pos;
  }

  return scan_ws_tail(text, len, pos, st0, false, true);
}

static size_t pretok_cl100k_impl(
  const uint8_t *text,
  size_t len,
  size_t pos,
  uint8_t st0,
  uint8_t cat0,
  bool eof_before_crlf
) {
  /* Hot ASCII fast path: space + ASCII word or standalone ASCII word */
  if (st0 == 1U) {
    uint8_t b0 = text[pos];
    if (((uint8_t)((b0 | 0x20U) - 97U)) < 26U) {
      return skip_letters_fast(text, len, pos + 1U) - pos;
    }
    if (b0 == 0x20U && pos + 1U < len) {
      uint8_t b1 = text[pos + 1U];
      if (((uint8_t)((b1 | 0x20U) - 97U)) < 26U) {
        return skip_letters_fast(text, len, pos + 2U) - pos;
      }
    }
  }

  size_t c_len = ptok_match_contraction(text, len, pos, true);
  if (c_len > 0U) {
    return c_len;
  }

  if (pretok_is_letter(cat0)) {
    return skip_letters_fast(text, len, pos + (size_t)st0) - pos;
  }

  bool is_crlf0 = (st0 == 1U && (text[pos] == 10U || text[pos] == 13U));
  if (!is_crlf0 && cat0 != PTOK_UCAT_N && pos + (size_t)st0 < len) {
    uint32_t cp1 = 0U;
    uint8_t cat1 = 0U;
    uint8_t st1 = pretok_cat_step(text, len, pos + (size_t)st0, &cp1, &cat1);
    if (st1 > 0U && pretok_is_letter(cat1)) {
      return skip_letters_fast(text, len, pos + (size_t)st0 + (size_t)st1) - pos;
    }
  }

  if (cat0 == PTOK_UCAT_N) {
    size_t cur = pos + (size_t)st0;
    uint32_t digits = 1U;
    while (cur < len && digits < 3U) {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || cat != PTOK_UCAT_N) {
        break;
      }
      cur += (size_t)st;
      digits++;
    }
    return cur - pos;
  }

  size_t pstart = (st0 == 1U && text[pos] == 0x20U) ? (pos + 1U) : pos;
  if (pstart < len) {
    uint32_t cp_p = 0U;
    uint8_t cat_p = 0U;
    uint8_t st_p = (pstart == pos) ? st0 : pretok_cat_step(text, len, pstart, &cp_p, &cat_p);
    if (pstart == pos) {
      cat_p = cat0;
    }
    if (st_p > 0U && pretok_is_non_ws_l_n(cat_p)) {
      size_t cur = pstart + (size_t)st_p;
      while (cur < len) {
        uint32_t cp = 0U;
        uint8_t cat = 0U;
        uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
        if (st == 0U || !pretok_is_non_ws_l_n(cat)) {
          break;
        }
        cur += (size_t)st;
      }
      cur = ptok_scan_crlf_run(text, len, cur);
      return cur - pos;
    }
  }

  return scan_ws_tail(text, len, pos, st0, true, eof_before_crlf);
}

static size_t pretok_o200k(const uint8_t *text, size_t len, size_t pos, uint8_t st0, uint8_t cat0) {
  /* Ultra-hot ASCII fast path for `[ ]?[A-Za-z]` words + optional contraction */
  if (st0 == 1U) {
    uint8_t b0 = text[pos];
    if ((uint8_t)(b0 - 97U) < 26U) {
      size_t cur = skip_lower_o200k_fast(text, len, pos + 1U);
      if (cur < len) {
        cur += ptok_match_contraction(text, len, cur, true);
      }
      return cur - pos;
    }
    if (b0 == 0x20U && pos + 1U < len) {
      uint8_t b1 = text[pos + 1U];
      if ((uint8_t)(b1 - 97U) < 26U) {
        size_t cur = skip_lower_o200k_fast(text, len, pos + 2U);
        if (cur < len) {
          cur += ptok_match_contraction(text, len, cur, true);
        }
        return cur - pos;
      }
    }
  }

  bool has_word = false;
  size_t wstart = pos;
  uint8_t w_st0 = st0;
  uint8_t w_cat0 = cat0;

  if (pretok_is_word_o200k(cat0)) {
    has_word = true;
  } else {
    bool is_crlf0 = (st0 == 1U && (text[pos] == 10U || text[pos] == 13U));
    if (!is_crlf0 && cat0 != PTOK_UCAT_N && pos + (size_t)st0 < len) {
      uint32_t cp1 = 0U;
      uint8_t cat1 = 0U;
      uint8_t st1 = pretok_cat_step(text, len, pos + (size_t)st0, &cp1, &cat1);
      if (st1 > 0U && pretok_is_word_o200k(cat1)) {
        has_word = true;
        wstart = pos + (size_t)st0;
        w_st0 = st1;
        w_cat0 = cat1;
      }
    }
  }

  if (has_word) {
    size_t cur = wstart;
    size_t last_o_end = 0U;
    uint8_t cur_st = w_st0;
    uint8_t cur_cat = w_cat0;
    bool have_cur = true;

    /* Scan `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*` */
    while (cur < len) {
      if (!have_cur) {
        uint32_t cp = 0U;
        cur_st = pretok_cat_step_cjk(text, len, cur, &cp, &cur_cat);
        if (cur_st == 0U) {
          break;
        }
      }
      have_cur = false;
      if (cur_cat == PTOK_UCAT_LU_LT) {
        cur += (size_t)cur_st;
      } else if (cur_cat == PTOK_UCAT_LM_LO || cur_cat == PTOK_UCAT_M) {
        cur += (size_t)cur_st;
        last_o_end = cur;
      } else {
        have_cur = true;
        break;
      }
    }

    if (have_cur && cur_st > 0U && cur_cat == PTOK_UCAT_LL) {
      /* Case 1: Branch 1 matched `[\p{Ll}\p{Lm}\p{Lo}\p{M}]+` */
      cur = skip_lower_o200k_fast(text, len, cur + (size_t)cur_st);
      if (cur < len) {
        cur += ptok_match_contraction(text, len, cur, true);
      }
      return cur - pos;
    }
    if (last_o_end > 0U) {
      /* Case 2: Branch 1 backtracked `(U|O)*` so final `O` satisfies `(L|O)+` */
      size_t end = last_o_end;
      if (end < len) {
        end += ptok_match_contraction(text, len, end, true);
      }
      return end - pos;
    }
    /* Case 3: Branch 2 (`(U|O)+ (L|O)*`) with pure `Lu|Lt` run */
    if (cur < len) {
      cur += ptok_match_contraction(text, len, cur, true);
    }
    return cur - pos;
  }

  if (cat0 == PTOK_UCAT_N) {
    size_t cur = pos + (size_t)st0;
    uint32_t digits = 1U;
    while (cur < len && digits < 3U) {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || cat != PTOK_UCAT_N) {
        break;
      }
      cur += (size_t)st;
      digits++;
    }
    return cur - pos;
  }

  size_t pstart = (st0 == 1U && text[pos] == 0x20U) ? (pos + 1U) : pos;
  if (pstart < len) {
    uint32_t cp_p = 0U;
    uint8_t cat_p = 0U;
    uint8_t st_p = (pstart == pos) ? st0 : pretok_cat_step(text, len, pstart, &cp_p, &cat_p);
    if (pstart == pos) {
      cat_p = cat0;
    }
    if (st_p > 0U && pretok_is_non_ws_l_n(cat_p)) {
      size_t cur = pstart + (size_t)st_p;
      while (cur < len) {
        uint32_t cp = 0U;
        uint8_t cat = 0U;
        uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
        if (st == 0U || !pretok_is_non_ws_l_n(cat)) {
          break;
        }
        cur += (size_t)st;
      }
      cur = ptok_scan_crlf_or_slash_run(text, len, cur);
      return cur - pos;
    }
  }

  return scan_ws_tail(text, len, pos, st0, true, false);
}

/* Phase 2: Qwen 2 / Qwen 2.5 / Qwen 3 / DeepSeek ByteLevel BPE pre-tokenizer:
   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+` */
static size_t pretok_qwen2(const uint8_t *text, size_t len, size_t pos, uint8_t st0, uint8_t cat0) {
  if (st0 == 1U) {
    uint8_t b0 = text[pos];
    if (((uint8_t)((b0 | 0x20U) - 97U)) < 26U) {
      return skip_letters_fast(text, len, pos + 1U) - pos;
    }
    if (b0 == 0x20U && pos + 1U < len) {
      uint8_t b1 = text[pos + 1U];
      if (((uint8_t)((b1 | 0x20U) - 97U)) < 26U) {
        return skip_letters_fast(text, len, pos + 2U) - pos;
      }
    }
  }

  size_t c_len = ptok_match_contraction(text, len, pos, true);
  if (c_len > 0U) {
    return c_len;
  }

  if (pretok_is_letter(cat0)) {
    return skip_letters_fast(text, len, pos + (size_t)st0) - pos;
  }

  bool is_crlf0 = (st0 == 1U && (text[pos] == 10U || text[pos] == 13U));
  if (!is_crlf0 && cat0 != PTOK_UCAT_N && pos + (size_t)st0 < len) {
    uint32_t cp1 = 0U;
    uint8_t cat1 = 0U;
    uint8_t st1 = pretok_cat_step(text, len, pos + (size_t)st0, &cp1, &cat1);
    if (st1 > 0U && pretok_is_letter(cat1)) {
      return skip_letters_fast(text, len, pos + (size_t)st0 + (size_t)st1) - pos;
    }
  }

  if (cat0 == PTOK_UCAT_N) {
    /* Single digit `\p{N}` */
    return (size_t)st0;
  }

  size_t pstart = (st0 == 1U && text[pos] == 0x20U) ? (pos + 1U) : pos;
  if (pstart < len) {
    uint32_t cp_p = 0U;
    uint8_t cat_p = 0U;
    uint8_t st_p = (pstart == pos) ? st0 : pretok_cat_step(text, len, pstart, &cp_p, &cat_p);
    if (pstart == pos) {
      cat_p = cat0;
    }
    if (st_p > 0U && pretok_is_non_ws_l_n(cat_p)) {
      size_t cur = pstart + (size_t)st_p;
      while (cur < len) {
        uint32_t cp = 0U;
        uint8_t cat = 0U;
        uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
        if (st == 0U || !pretok_is_non_ws_l_n(cat)) {
          break;
        }
        cur += (size_t)st;
      }
      cur = ptok_scan_crlf_run(text, len, cur);
      return cur - pos;
    }
  }

  /* `\s*[\r\n]+` precedes `\s+(?!\S)` (same `eof_before_crlf = false` priority as o200k) */
  return scan_ws_tail(text, len, pos, st0, true, false);
}

/* Phase 2: HuggingFace `Metaspace(replacement="▁", split=True)` piece scanner on
   already-space-replaced UTF-8 input (`' '` -> `0xE2 0x96 0x81`). Consumes optional leading
   `▁` at `pos` and stops right before the next `▁` or invalid UTF-8 byte. */
static size_t pretok_metaspace_split(const uint8_t *text, size_t len, size_t pos, uint8_t st0) {
  size_t cur = pos + (size_t)st0;
  while (cur < len) {
    if (len - cur >= 3U && text[cur] == 0xE2U && text[cur + 1U] == 0x96U && text[cur + 2U] == 0x81U) {
      break;
    }
    uint8_t b = text[cur];
    if (b < 0x80U) {
      cur++;
    } else {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U) {
        break;
      }
      cur += (size_t)st;
    }
  }
  return cur - pos;
}

/* Maximal valid UTF-8 span for `METASPACE_NOSPLIT` and `RAW` profiles */
static size_t pretok_valid_utf8_span(const uint8_t *text, size_t len, size_t pos, uint8_t st0) {
  size_t cur = pos + (size_t)st0;
  while (cur < len) {
    uint8_t b = text[cur];
    if (b < 0x80U) {
      cur++;
    } else {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U) {
        break;
      }
      cur += (size_t)st;
    }
  }
  return cur - pos;
}

static size_t pretok_bert(const uint8_t *text, size_t len, size_t pos, uint8_t st0, uint32_t cp0) {
  if (ptok_is_rust_ws_cp(cp0)) {
    size_t cur = pos + (size_t)st0;
    while (cur < len) {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || !ptok_is_rust_ws_cp(cp)) {
        break;
      }
      cur += (size_t)st;
    }
    return cur - pos;
  }
  if (ptok_is_bert_punct_cp(cp0)) {
    return (size_t)st0;
  }
  size_t cur = pos + (size_t)st0;
  while (cur < len) {
    uint32_t cp = 0U;
    uint8_t cat = 0U;
    uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
    if (st == 0U || ptok_is_rust_ws_cp(cp) || ptok_is_bert_punct_cp(cp)) {
      break;
    }
    cur += (size_t)st;
  }
  return cur - pos;
}

static size_t pretok_whitespace_split(const uint8_t *text, size_t len, size_t pos, uint8_t st0, uint32_t cp0) {
  bool is_ws0 = ptok_is_rust_ws_cp(cp0);
  size_t cur = pos + (size_t)st0;
  while (cur < len) {
    uint32_t cp = 0U;
    uint8_t cat = 0U;
    uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
    if (st == 0U || ptok_is_rust_ws_cp(cp) != is_ws0) {
      break;
    }
    cur += (size_t)st;
  }
  return cur - pos;
}

static size_t pretok_whitespace(const uint8_t *text, size_t len, size_t pos, uint8_t st0, uint32_t cp0) {
  if (ptok_is_rust_ws_cp(cp0)) {
    size_t cur = pos + (size_t)st0;
    while (cur < len) {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || !ptok_is_rust_ws_cp(cp)) {
        break;
      }
      cur += (size_t)st;
    }
    return cur - pos;
  }
  bool is_word0 = ptok_is_ws_word_cp(cp0);
  size_t cur = pos + (size_t)st0;
  while (cur < len) {
    uint32_t cp = 0U;
    uint8_t cat = 0U;
    uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
    if (st == 0U || ptok_is_rust_ws_cp(cp) || ptok_is_ws_word_cp(cp) != is_word0) {
      break;
    }
    cur += (size_t)st;
  }
  return cur - pos;
}

static size_t pretok_clip(const uint8_t *text, size_t len, size_t pos, uint8_t st0, uint32_t cp0, uint8_t cat0) {
  if (ptok_is_rust_ws_cp(cp0)) {
    size_t cur = pos + (size_t)st0;
    while (cur < len) {
      uint32_t cp = 0U;
      uint8_t cat = 0U;
      uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
      if (st == 0U || !ptok_is_rust_ws_cp(cp)) {
        break;
      }
      cur += (size_t)st;
    }
    return cur - pos;
  }
  size_t c_len = ptok_match_contraction(text, len, pos, false);
  if (c_len > 0U) {
    return c_len;
  }
  if (pretok_is_letter(cat0)) {
    return skip_letters_fast(text, len, pos + (size_t)st0) - pos;
  }
  if (cat0 == PTOK_UCAT_N) {
    return (size_t)st0;
  }
  size_t cur = pos + (size_t)st0;
  while (cur < len) {
    uint32_t cp = 0U;
    uint8_t cat = 0U;
    uint8_t st = pretok_cat_step(text, len, cur, &cp, &cat);
    if (st == 0U || ptok_is_rust_ws_cp(cp) || pretok_is_letter(cat) || cat == PTOK_UCAT_N) {
      break;
    }
    cur += (size_t)st;
  }
  return cur - pos;
}

#if !defined(PTOK_CBMC) || defined(PTOK_CBMC_ASCII_PRETOK)
/* ASCII-only scanners for the cl100k and o200k entry points. Code and English text are mostly ASCII, and
   their pieces are short: the general scanners spent 80 to 130 instructions on each. Each function here
   returns 0 when a byte at or above 0x80 could change the piece; the entry point then runs the general
   scanner from the same position, so a non-ASCII byte never changes the result. */

/* The end of the run of ASCII letters (folded with `fold`: 0x20 for both cases, 0 for lowercase only) that
   starts at `cur`, or `len + 1` when the run stops at a byte at or above 0x80. */
static inline size_t ascii_letters_end(const uint8_t *text, size_t len, size_t cur, uint8_t fold) {
#ifndef PTOK_CBMC
#ifdef PTOK_SIMD_BACKEND_NEON
  const uint64_t fold_mask = (uint64_t)fold * 0x0101010101010101ULL;
  while (len - cur >= 8U) {
    size_t run = ascii_lower_run8(text + cur, fold_mask);
    cur += run;
    if (run < 8U) {
      return text[cur] >= 0x80U ? len + 1U : cur;
    }
  }
#elif defined(PTOK_SIMD_BACKEND_SSE2)
  /* The 16-byte scans of `skip_letters_fast` and `skip_lower_o200k_fast`. */
  while (len - cur >= 16U) {
    uint32_t run = fold != 0U ? ptok_simd_ascii_alpha_run16(text + cur) : ptok_simd_ascii_lower_run16(text + cur);
    cur += (size_t)run;
    if (run < 16U) {
      return text[cur] >= 0x80U ? len + 1U : cur;
    }
  }
#endif
#endif
  while (cur < len) {
    uint8_t b = text[cur];
    if ((uint8_t)((b | fold) - 97U) >= 26U) {
      return b >= 0x80U ? len + 1U : cur;
    }
    cur++;
  }
  return cur;
}

/* The end of the run of ASCII uppercase letters that starts at `cur`, or `len + 1` as above. */
static inline size_t ascii_upper_end(const uint8_t *text, size_t len, size_t cur) {
  while (cur < len) {
    uint8_t b = text[cur];
    if ((uint8_t)(b - 65U) >= 26U) {
      return b >= 0x80U ? len + 1U : cur;
    }
    cur++;
  }
  return cur;
}

/* At most three ASCII digits from `pos` (the first is a digit), or 0 when a byte at or above 0x80 follows
   within the three: it may be a digit. */
static inline size_t ascii_digits_piece(const uint8_t *text, size_t len, size_t pos) {
  size_t cur = pos + 1U;
  while (cur < len && cur - pos < 3U) {
    uint8_t b = text[cur];
    if (b >= 0x80U) {
      return 0U;
    }
    if (ptok_ascii_ucat[b] != PTOK_UCAT_N) {
      break;
    }
    cur++;
  }
  return cur - pos;
}

/* The end of the run of ASCII symbols (neither whitespace, letter nor digit) that starts at `cur`, or 0
   when the run reaches a byte at or above 0x80. */
static inline size_t ascii_symbols_end(const uint8_t *text, size_t len, size_t cur) {
  while (cur < len) {
    uint8_t b = text[cur];
    if (b >= 0x80U) {
      return 0U;
    }
    if (!pretok_is_non_ws_l_n(ptok_ascii_ucat[b])) {
      break;
    }
    cur++;
  }
  return cur;
}

/* A whitespace piece of ASCII bytes from `pos`, resolved like `scan_ws_tail`: the run has `end - pos`
   characters, the last starts at `end - 1`, and the last CR or LF ends at `last_crlf_end`. Returns 0 when
   the run reaches a byte at or above 0x80, which may be whitespace too. */
static inline size_t ascii_ws_piece(const uint8_t *text, size_t len, size_t pos, bool eof_before_crlf) {
  size_t cur = pos;
  size_t last_crlf_end = 0U;
  while (cur < len) {
    uint8_t b = text[cur];
    if (b >= 0x80U) {
      return 0U;
    }
    if (!pretok_is_ws(ptok_ascii_ucat[b])) {
      break;
    }
    cur++;
    if (b == 10U || b == 13U) {
      last_crlf_end = cur;
    }
  }
  return ptok_ws_resolve_tail(pos, cur, len, cur - pos, cur - 1U, last_crlf_end, eof_before_crlf);
}

/* `pretok_cl100k_impl` with `eof_before_crlf`, for a piece that starts with an ASCII byte. */
static inline size_t pretok_cl100k_ascii(const uint8_t *text, size_t len, size_t pos) {
  uint8_t b0 = text[pos];
  uint8_t c0 = ptok_ascii_ucat[b0];
  size_t end;
  if (pretok_is_letter(c0)) {
    end = ascii_letters_end(text, len, pos + 1U, 0x20U);
    return end > len ? 0U : end - pos;
  }
  if (b0 == 39U) {
    size_t c_len = ptok_match_contraction(text, len, pos, true);
    if (c_len > 0U) {
      return c_len;
    }
  }
  if (c0 == PTOK_UCAT_N) {
    return ascii_digits_piece(text, len, pos);
  }
  if (pos + 1U < len) {
    uint8_t b1 = text[pos + 1U];
    if (b1 >= 0x80U) {
      return 0U;
    }
    /* `[^\r\n\p{L}\p{N}]?\p{L}+` */
    if (b0 != 10U && b0 != 13U && pretok_is_letter(ptok_ascii_ucat[b1])) {
      end = ascii_letters_end(text, len, pos + 2U, 0x20U);
      return end > len ? 0U : end - pos;
    }
  }
  /* ` ?[^\s\p{L}\p{N}]+[\r\n]*` */
  size_t pstart = b0 == 0x20U ? pos + 1U : pos;
  if (pstart < len && pretok_is_non_ws_l_n(ptok_ascii_ucat[text[pstart]])) {
    end = ascii_symbols_end(text, len, pstart + 1U);
    return end == 0U ? 0U : ptok_scan_crlf_run(text, len, end) - pos;
  }
  return ascii_ws_piece(text, len, pos, true);
}

/* `pretok_o200k` for a piece that starts with an ASCII byte. */
static inline size_t pretok_o200k_ascii(const uint8_t *text, size_t len, size_t pos) {
  uint8_t b0 = text[pos];
  uint8_t c0 = ptok_ascii_ucat[b0];
  size_t word = len;
  if (pretok_is_letter(c0)) {
    word = pos;
  } else if (c0 != PTOK_UCAT_N && b0 != 10U && b0 != 13U && pos + 1U < len) {
    uint8_t b1 = text[pos + 1U];
    if (b1 >= 0x80U) {
      return 0U;
    }
    if (pretok_is_letter(ptok_ascii_ucat[b1])) {
      word = pos + 1U;
    }
  }
  if (word < len) {
    /* ASCII has no Lt, Lm, Lo or M, so both word branches end after the uppercase run and the lowercase
       run that follows it. */
    size_t end = ascii_upper_end(text, len, word);
    if (end <= len) {
      end = ascii_letters_end(text, len, end, 0U);
    }
    if (end > len) {
      return 0U;
    }
    if (end < len) {
      end += ptok_match_contraction(text, len, end, true);
    }
    return end - pos;
  }
  if (c0 == PTOK_UCAT_N) {
    return ascii_digits_piece(text, len, pos);
  }
  /* ` ?[^\s\p{L}\p{N}]+[\r\n/]*` */
  size_t pstart = b0 == 0x20U ? pos + 1U : pos;
  if (pstart < len) {
    uint8_t bp = text[pstart];
    if (bp >= 0x80U) {
      return 0U;
    }
    if (pretok_is_non_ws_l_n(ptok_ascii_ucat[bp])) {
      size_t end = ascii_symbols_end(text, len, pstart + 1U);
      return end == 0U ? 0U : ptok_scan_crlf_or_slash_run(text, len, end) - pos;
    }
  }
  return ascii_ws_piece(text, len, pos, false);
}

/* The general scanners, kept out of line so that the ASCII path of the entry points stays small. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
static size_t pretok_next_cl100k_general(const uint8_t *text, size_t len, size_t pos) {
  uint32_t cp = 0U;
  uint8_t cat = 0U;
  uint8_t step = pretok_cat_step(text, len, pos, &cp, &cat);
  return step == 0U ? 1U : pretok_cl100k_impl(text, len, pos, step, cat, true);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
static size_t pretok_next_o200k_general(const uint8_t *text, size_t len, size_t pos) {
  uint32_t cp = 0U;
  uint8_t cat = 0U;
  uint8_t step = pretok_cat_step(text, len, pos, &cp, &cat);
  return step == 0U ? 1U : pretok_o200k(text, len, pos, step, cat);
}

size_t ptok_pretok_next_cl100k_bytes(const uint8_t *text, size_t len, size_t pos) {
  if (text[pos] < 0x80U) {
    size_t n = pretok_cl100k_ascii(text, len, pos);
    if (n != 0U) {
      return n;
    }
  }
  return pretok_next_cl100k_general(text, len, pos);
}

size_t ptok_pretok_next_o200k_bytes(const uint8_t *text, size_t len, size_t pos) {
  if (text[pos] < 0x80U) {
    size_t n = pretok_o200k_ascii(text, len, pos);
    if (n != 0U) {
      return n;
    }
  }
  return pretok_next_o200k_general(text, len, pos);
}
#endif

size_t ptok_pretok_next_piece(
  ptok_profile_t profile,
  const uint8_t *text,
  size_t len,
  size_t pos,
  bool *out_valid_utf8
) {
  if (text == NULL || pos >= len) {
    if (out_valid_utf8 != NULL) {
      *out_valid_utf8 = true;
    }
    return 0U;
  }
  uint32_t cp0 = 0U;
  uint8_t cat0 = 0U;
  uint8_t st0 = pretok_cat_step(text, len, pos, &cp0, &cat0);
  if (st0 == 0U) {
    if (out_valid_utf8 != NULL) {
      *out_valid_utf8 = false;
    }
    return 1U;
  }
  if (out_valid_utf8 != NULL) {
    *out_valid_utf8 = true;
  }
  switch (profile) {
    case PTOK_PROFILE_R50K:
      return pretok_r50k(text, len, pos, st0, cat0);
    case PTOK_PROFILE_CL100K:
      return pretok_cl100k_impl(text, len, pos, st0, cat0, true);
    case PTOK_PROFILE_LLAMA3:
      return pretok_cl100k_impl(text, len, pos, st0, cat0, false);
    case PTOK_PROFILE_QWEN2:
      return pretok_qwen2(text, len, pos, st0, cat0);
    case PTOK_PROFILE_METASPACE_SPLIT:
      return pretok_metaspace_split(text, len, pos, st0);
    case PTOK_PROFILE_METASPACE_NOSPLIT:
    case PTOK_PROFILE_RAW:
      return pretok_valid_utf8_span(text, len, pos, st0);
    case PTOK_PROFILE_BERT:
      return pretok_bert(text, len, pos, st0, cp0);
    case PTOK_PROFILE_WHITESPACE_SPLIT:
      return pretok_whitespace_split(text, len, pos, st0, cp0);
    case PTOK_PROFILE_WHITESPACE:
      return pretok_whitespace(text, len, pos, st0, cp0);
    case PTOK_PROFILE_CLIP:
      return pretok_clip(text, len, pos, st0, cp0, cat0);
    case PTOK_PROFILE_O200K:
    default:
      return pretok_o200k(text, len, pos, st0, cat0);
  }
}

#endif /* !C2PULSE */
