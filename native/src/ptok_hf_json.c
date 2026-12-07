#include "ptok_internal.h"

#ifndef C2PULSE

#include <stdlib.h>
#include <string.h>
#ifndef PTOK_CBMC
#if defined(__APPLE__)
#include <xlocale.h>
#endif
#include <locale.h>
#include <stdio.h>
#endif
#ifdef PTOK_CBMC
#undef memcpy
#undef memmove
#undef memset
#endif

#define PTOK_JSON_MAX_DEPTH 64U

typedef struct json_cursor {
  const uint8_t *buf;
  size_t len;
  size_t pos;
  uint32_t depth;
} json_cursor_t;

typedef struct byte_arena {
  uint8_t *data;
  size_t len;
  size_t cap;
} byte_arena_t;

static bool arena_reserve(byte_arena_t *a, size_t extra) {
  size_t need = 0U;
  if (!ptok_checked_add_bounded(a->len, extra, 0x7FFFFFFFU, &need)) {
    return false;
  }
  if (need <= a->cap) {
    return true;
  }
  size_t ncap = a->cap == 0U ? 4096U : a->cap;
  while (ncap < need) {
    if (ncap > 0x3FFFFFFFU) {
      ncap = need;
      break;
    }
    ncap *= 2U;
  }
#ifdef PTOK_CBMC
  ncap = need;
#endif
  uint8_t *nb = (uint8_t *)realloc(a->data, ncap);
  if (nb == NULL) {
    return false;
  }
  a->data = nb;
  a->cap = ncap;
  return true;
}

static bool arena_push_byte(byte_arena_t *a, uint8_t b) {
  if (!arena_reserve(a, 1U)) {
    return false;
  }
  a->data[a->len++] = b;
  return true;
}

static bool arena_push_utf8_cp(byte_arena_t *a, uint32_t cp) {
  if (cp > 0x10FFFFU || (cp >= 0xD800U && cp <= 0xDFFFU)) {
    return false;
  }
  if (cp <= 0x7FU) {
    return arena_push_byte(a, (uint8_t)cp);
  }
  if (cp <= 0x7FFU) {
    if (!arena_reserve(a, 2U)) return false;
    a->data[a->len++] = (uint8_t)(0xC0U | (cp >> 6U));
    a->data[a->len++] = (uint8_t)(0x80U | (cp & 0x3FU));
    return true;
  }
  if (cp <= 0xFFFFU) {
    if (!arena_reserve(a, 3U)) return false;
    a->data[a->len++] = (uint8_t)(0xE0U | (cp >> 12U));
    a->data[a->len++] = (uint8_t)(0x80U | ((cp >> 6U) & 0x3FU));
    a->data[a->len++] = (uint8_t)(0x80U | (cp & 0x3FU));
    return true;
  }
  if (!arena_reserve(a, 4U)) return false;
  a->data[a->len++] = (uint8_t)(0xF0U | (cp >> 18U));
  a->data[a->len++] = (uint8_t)(0x80U | ((cp >> 12U) & 0x3FU));
  a->data[a->len++] = (uint8_t)(0x80U | ((cp >> 6U) & 0x3FU));
  a->data[a->len++] = (uint8_t)(0x80U | (cp & 0x3FU));
  return true;
}

static void json_skip_ws(json_cursor_t *c) {
  while (c->pos < c->len) {
    uint8_t b = c->buf[c->pos];
    if (b == 0x20U || b == 0x09U || b == 0x0AU || b == 0x0DU) {
      c->pos++;
    } else {
      break;
    }
  }
}

static bool json_consume_char(json_cursor_t *c, uint8_t ch) {
  json_skip_ws(c);
  if (c->pos < c->len && c->buf[c->pos] == ch) {
    c->pos++;
    return true;
  }
  return false;
}

static bool json_parse_hex4(json_cursor_t *c, uint32_t *out_u16) {
  if (c->len - c->pos < 4U) {
    return false;
  }
  uint8_t n0 = ptok_json_hex_nibble(c->buf[c->pos]);
  uint8_t n1 = ptok_json_hex_nibble(c->buf[c->pos + 1U]);
  uint8_t n2 = ptok_json_hex_nibble(c->buf[c->pos + 2U]);
  uint8_t n3 = ptok_json_hex_nibble(c->buf[c->pos + 3U]);
  if ((n0 | n1 | n2 | n3) >= 16U) {
    return false;
  }
  c->pos += 4U;
  *out_u16 = ((uint32_t)n0 << 12U) | ((uint32_t)n1 << 8U) |
             ((uint32_t)n2 << 4U) | (uint32_t)n3;
  return true;
}

/* Parse RFC 8259 JSON string into `opt_arena` (or validate & discard if `opt_arena == NULL`) */
static bool json_parse_string(
  json_cursor_t *c,
  byte_arena_t *opt_arena,
  size_t *out_off,
  size_t *out_len
) {
  json_skip_ws(c);
  if (c->pos >= c->len || c->buf[c->pos] != '"') {
    return false;
  }
  c->pos++;
  size_t start_off = opt_arena != NULL ? opt_arena->len : 0U;

  while (c->pos < c->len) {
    uint8_t b = c->buf[c->pos];
    if (b == '"') {
      c->pos++;
      if (out_off != NULL) *out_off = start_off;
      if (out_len != NULL) *out_len = opt_arena != NULL ? (opt_arena->len - start_off) : 0U;
      return true;
    }
    if (b < 0x20U) {
      /* Unescaped control character forbidden by RFC 8259 */
      return false;
    }
    if (b != '\\') {
      if (b < 0x80U) {
        c->pos++;
        if (opt_arena != NULL && !arena_push_byte(opt_arena, b)) return false;
      } else {
        uint32_t cp = 0U;
        uint8_t st = PtokWire_utf8_decode_step(
          (uint8_t *)c->buf, (uint32_t)c->len, (uint32_t)c->pos, &cp);
        if (st == 0U) {
          return false;
        }
        if (opt_arena != NULL) {
          if (!arena_reserve(opt_arena, (size_t)st)) return false;
          for (uint8_t k = 0U; k < st; k++) {
            opt_arena->data[opt_arena->len++] = c->buf[c->pos + (size_t)k];
          }
        }
        c->pos += (size_t)st;
      }
      continue;
    }

    c->pos++;
    if (c->pos >= c->len) {
      return false;
    }
    uint8_t esc = c->buf[c->pos++];
    uint8_t mapped = 0U;
    bool single_mapped = true;
    switch (esc) {
      case '"':  mapped = '"';  break;
      case '\\': mapped = '\\'; break;
      case '/':  mapped = '/';  break;
      case 'b':  mapped = 0x08U; break;
      case 'f':  mapped = 0x0CU; break;
      case 'n':  mapped = 0x0AU; break;
      case 'r':  mapped = 0x0DU; break;
      case 't':  mapped = 0x09U; break;
      case 'u':  single_mapped = false; break;
      default:   return false;
    }
    if (single_mapped) {
      if (opt_arena != NULL && !arena_push_byte(opt_arena, mapped)) return false;
    } else {
      uint32_t u1 = 0U;
      if (!json_parse_hex4(c, &u1)) return false;
      uint32_t cp = u1;
      if (u1 >= 0xD800U && u1 <= 0xDBFFU) {
        /* High surrogate must be followed by `\uDC00..\uDFFF` */
        if (c->len - c->pos < 2U || c->buf[c->pos] != '\\' || c->buf[c->pos + 1U] != 'u') {
          return false;
        }
        c->pos += 2U;
        uint32_t u2 = 0U;
        if (!json_parse_hex4(c, &u2) || u2 < 0xDC00U || u2 > 0xDFFFU) {
          return false;
        }
        cp = 0x10000U + (((u1 - 0xD800U) << 10U) | (u2 - 0xDC00U));
      } else if (u1 >= 0xDC00U && u1 <= 0xDFFFU) {
        return false;
      }
      if (opt_arena != NULL && !arena_push_utf8_cp(opt_arena, cp)) return false;
    }
  }
  return false;
}

static inline const uint8_t *arena_slice_ptr(const byte_arena_t *a, size_t off) {
  static const uint8_t k_empty_byte = 0U;
  return (a->data != NULL) ? (a->data + off) : &k_empty_byte;
}

static inline void copy_arena_slice(void *dst, const byte_arena_t *a, size_t off, size_t slen) {
  if (slen > 0U && a->data != NULL) {
    memcpy(dst, a->data + off, slen);
  }
}

static inline bool key_eq(const char *key, size_t klen, const char *lit) {
  size_t n = strlen(lit);
  return klen == n && memcmp(key, lit, n) == 0;
}

static bool json_parse_key_small(json_cursor_t *c, char *out_key, size_t key_cap, size_t *out_klen) {
  byte_arena_t tmp = {NULL, 0U, 0U};
  size_t off = 0U, slen = 0U;
  if (!json_parse_string(c, &tmp, &off, &slen)) {
    free(tmp.data);
    return false;
  }
  if (!json_consume_char(c, ':')) {
    free(tmp.data);
    return false;
  }
  *out_klen = slen;
  if (slen < key_cap) {
    copy_arena_slice(out_key, &tmp, off, slen);
    out_key[slen] = '\0';
  } else {
    out_key[0] = '\0';
  }
  free(tmp.data);
  return true;
}

static bool json_parse_bool(json_cursor_t *c, bool *out_val) {
  json_skip_ws(c);
  if (c->len - c->pos >= 4U && memcmp(c->buf + c->pos, "true", 4U) == 0) {
    c->pos += 4U;
    *out_val = true;
    return true;
  }
  if (c->len - c->pos >= 5U && memcmp(c->buf + c->pos, "false", 5U) == 0) {
    c->pos += 5U;
    *out_val = false;
    return true;
  }
  return false;
}

static bool json_try_consume_null(json_cursor_t *c) {
  json_skip_ws(c);
  if (c->len - c->pos >= 4U && memcmp(c->buf + c->pos, "null", 4U) == 0) {
    c->pos += 4U;
    return true;
  }
  return false;
}

static bool json_parse_u32(json_cursor_t *c, uint32_t *out_u32) {
  json_skip_ws(c);
  size_t start = c->pos;
  while (c->pos < c->len && c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9') {
    c->pos++;
  }
  if (c->pos == start) {
    return false;
  }
  return ptok_parse_rank_u32(c->buf + start, c->pos - start, out_u32);
}

static bool validate_rfc8259_number(const uint8_t *s, size_t len) {
  if (len == 0U) return false;
  size_t p = 0U;
  if (s[p] == '-') {
    p++;
    if (p >= len) return false;
  }
  if (s[p] == '0') {
    p++;
  } else if (s[p] >= '1' && s[p] <= '9') {
    while (p < len && s[p] >= '0' && s[p] <= '9') p++;
  } else {
    return false;
  }
  if (p < len && s[p] == '.') {
    p++;
    if (p >= len || s[p] < '0' || s[p] > '9') return false;
    while (p < len && s[p] >= '0' && s[p] <= '9') p++;
  }
  if (p < len && (s[p] == 'e' || s[p] == 'E')) {
    p++;
    if (p < len && (s[p] == '+' || s[p] == '-')) p++;
    if (p >= len || s[p] < '0' || s[p] > '9') return false;
    while (p < len && s[p] >= '0' && s[p] <= '9') p++;
  }
  return p == len;
}

static bool json_parse_double(json_cursor_t *c, double *out_d) {
  json_skip_ws(c);
  size_t start = c->pos;
  while (c->pos < c->len) {
    uint8_t b = c->buf[c->pos];
    if ((b >= '0' && b <= '9') || b == '-' || b == '+' || b == '.' || b == 'e' || b == 'E') {
      c->pos++;
    } else {
      break;
    }
  }
  size_t nlen = c->pos - start;
  if (nlen == 0U || nlen >= 60U) {
    return false;
  }
  if (!validate_rfc8259_number(c->buf + start, nlen)) {
    return false;
  }
  char nbuf[64];
  memcpy(nbuf, c->buf + start, nlen);
  nbuf[nlen] = '\0';
  char *endp = NULL;
#if !defined(PTOK_CBMC) && defined(__APPLE__)
  /* On Darwin, `strtod_l(..., NULL)` always uses the fixed "C" locale */
  double val = strtod_l(nbuf, &endp, NULL);
  if (endp != nbuf + nlen) {
    return false;
  }
#elif !defined(PTOK_CBMC)
  const struct lconv *lc = localeconv();
  const char *dp = (lc != NULL && lc->decimal_point != NULL && lc->decimal_point[0] != '\0')
                     ? lc->decimal_point
                     : ".";
  size_t dplen = strlen(dp);
  if (dplen == 1U && dp[0] == '.') {
    double val_c = strtod(nbuf, &endp);
    if (endp != nbuf + nlen) {
      return false;
    }
    uint64_t bits_c = 0ULL;
    memcpy(&bits_c, &val_c, sizeof(double));
    if (((bits_c >> 52U) & 0x7FFULL) == 0x7FFULL) {
      return false;
    }
    *out_d = val_c;
    return true;
  }
  char *lbuf = (char *)malloc(nlen + dplen + 2U);
  if (lbuf == NULL) {
    return false;
  }
  size_t w = 0U;
  for (size_t i = 0U; i < nlen; i++) {
    if (c->buf[start + i] == '.') {
      memcpy(lbuf + w, dp, dplen);
      w += dplen;
    } else {
      lbuf[w++] = (char)c->buf[start + i];
    }
  }
  lbuf[w] = '\0';
  double val = strtod(lbuf, &endp);
  bool ok_end = (endp == lbuf + w);
  free(lbuf);
  if (!ok_end) {
    return false;
  }
#else
  double val = strtod(nbuf, &endp);
  if (endp != nbuf + nlen) {
    return false;
  }
#endif
  uint64_t bits = 0ULL;
  memcpy(&bits, &val, sizeof(double));
  if (((bits >> 52U) & 0x7FFULL) == 0x7FFULL) {
    return false;
  }
  *out_d = val;
  return true;
}

static bool json_skip_value(json_cursor_t *c) {
  if (c->depth >= PTOK_JSON_MAX_DEPTH) {
    return false;
  }
  json_skip_ws(c);
  if (c->pos >= c->len) {
    return false;
  }
  uint8_t b = c->buf[c->pos];
  if (b == '"') {
    return json_parse_string(c, NULL, NULL, NULL);
  }
  if (b == '{') {
    c->pos++;
    c->depth++;
    if (json_consume_char(c, '}')) {
      c->depth--;
      return true;
    }
    for (;;) {
      if (!json_parse_string(c, NULL, NULL, NULL)) return false;
      if (!json_consume_char(c, ':')) return false;
      if (!json_skip_value(c)) return false;
      if (json_consume_char(c, ',')) continue;
      if (json_consume_char(c, '}')) {
        c->depth--;
        return true;
      }
      return false;
    }
  }
  if (b == '[') {
    c->pos++;
    c->depth++;
    if (json_consume_char(c, ']')) {
      c->depth--;
      return true;
    }
    for (;;) {
      if (!json_skip_value(c)) return false;
      if (json_consume_char(c, ',')) continue;
      if (json_consume_char(c, ']')) {
        c->depth--;
        return true;
      }
      return false;
    }
  }
  if (b == 't' || b == 'f') {
    bool dummy = false;
    return json_parse_bool(c, &dummy);
  }
  if (b == 'n') {
    return json_try_consume_null(c);
  }
  double dummy_d = 0.0;
  return json_parse_double(c, &dummy_d);
}

typedef struct hf_parse_state {
  ptok_profile_t profile;
  bool profile_set;
  bool saw_split_pretok;
  bool saw_qwen2_nodigit_split;
  bool saw_byte_level_pretok;
  bool pretok_bl_add_prefix_space;
  bool saw_byte_level_decoder;
  bool saw_byte_fallback_decoder;
  bool saw_metaspace_decoder;
  bool saw_fuse_decoder;
  bool decoder_strip_meta;
  bool saw_individual_digits;
  bool saw_norm_prepend_meta;
  bool saw_norm_replace_space_meta;
  bool metaspace_split;
  bool saw_metaspace;
  ptok_metaspace_prepend_t metaspace_prepend;

  ptok_model_kind_t model_kind;
  bool saw_model;
  bool model_byte_fallback;
  bool model_ignore_merges;
  bool model_fuse_unk;
  bool model_fuse_unk_set;
  uint32_t model_unk_id;
  bool model_has_unk_id;
  size_t unk_tok_str_off;
  size_t unk_tok_str_len;
  bool has_unk_tok_str;
} hf_parse_state_t;

static bool slice_eq_cstr(const uint8_t *s, size_t slen, const char *lit) {
  size_t n = strlen(lit);
  return slen == n && (n == 0U || memcmp(s, lit, n) == 0);
}

static bool classify_exact_split_regex(
  const uint8_t *rx,
  size_t rx_len,
  ptok_profile_t *out_prof,
  bool *out_needs_digits
) {
  *out_needs_digits = false;
  static const char *const k_r50k_pats[] = {
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
    "'(?:[sdmt]|ll|ve|re)| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
  };
  /* Note: HuggingFace Llama-3 regexes use `\s*[\r\n]+|\s+(?!\S)|\s+` (no `\s+$` before `[\r\n]`),
     which maps to `PTOK_PROFILE_LLAMA3` (`eof_before_crlf = false`), whereas OpenAI `cl100k_base`
     places `\s+$` before `\s*[\r\n]+` (`PTOK_PROFILE_CL100K`, `eof_before_crlf = true`). */
  static const char *const k_llama3_pats[] = {
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
  };
  static const char *const k_cl100k_pats[] = {
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s+$|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s+$|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
  };
  static const char *const k_qwen2_pats[] = {
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
  };
  static const char *const k_qwen2_nodigit_pats[] = {
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
  };
  static const char *const k_o200k_pats[] = {
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
  };
  for (size_t i = 0U; i < sizeof(k_r50k_pats) / sizeof(k_r50k_pats[0]); i++) {
    if (slice_eq_cstr(rx, rx_len, k_r50k_pats[i])) {
      *out_prof = PTOK_PROFILE_R50K;
      return true;
    }
  }
  for (size_t i = 0U; i < sizeof(k_llama3_pats) / sizeof(k_llama3_pats[0]); i++) {
    if (slice_eq_cstr(rx, rx_len, k_llama3_pats[i])) {
      *out_prof = PTOK_PROFILE_LLAMA3;
      return true;
    }
  }
  for (size_t i = 0U; i < sizeof(k_cl100k_pats) / sizeof(k_cl100k_pats[0]); i++) {
    if (slice_eq_cstr(rx, rx_len, k_cl100k_pats[i])) {
      *out_prof = PTOK_PROFILE_CL100K;
      return true;
    }
  }
  for (size_t i = 0U; i < sizeof(k_qwen2_pats) / sizeof(k_qwen2_pats[0]); i++) {
    if (slice_eq_cstr(rx, rx_len, k_qwen2_pats[i])) {
      *out_prof = PTOK_PROFILE_QWEN2;
      return true;
    }
  }
  for (size_t i = 0U; i < sizeof(k_qwen2_nodigit_pats) / sizeof(k_qwen2_nodigit_pats[0]); i++) {
    if (slice_eq_cstr(rx, rx_len, k_qwen2_nodigit_pats[i])) {
      *out_prof = PTOK_PROFILE_QWEN2;
      *out_needs_digits = true;
      return true;
    }
  }
  for (size_t i = 0U; i < sizeof(k_o200k_pats) / sizeof(k_o200k_pats[0]); i++) {
    if (slice_eq_cstr(rx, rx_len, k_o200k_pats[i])) {
      *out_prof = PTOK_PROFILE_O200K;
      return true;
    }
  }
  return false;
}

/* Recursively inspect `pre_tokenizer`, `normalizer`, or `decoder` JSON subtree (`depth <= 64`) */
static bool inspect_pipeline_node(json_cursor_t *c, hf_parse_state_t *st, int section_kind) {
  if (c->depth >= PTOK_JSON_MAX_DEPTH) {
    return false;
  }
  if (json_try_consume_null(c)) {
    return true;
  }
  json_skip_ws(c);
  if (c->pos >= c->len) {
    return false;
  }
  if (c->buf[c->pos] == '[') {
    c->pos++;
    c->depth++;
    if (json_consume_char(c, ']')) {
      c->depth--;
      return true;
    }
    for (;;) {
      if (!inspect_pipeline_node(c, st, section_kind)) return false;
      if (json_consume_char(c, ',')) continue;
      if (json_consume_char(c, ']')) {
        c->depth--;
        return true;
      }
      return false;
    }
  }
  if (c->buf[c->pos] != '{') {
    return false;
  }

  c->pos++;
  c->depth++;
  if (json_consume_char(c, '}')) {
    c->depth--;
    return false;
  }

  char node_type[32] = {0};
  size_t node_type_len = 0U;
  bool use_regex = true;
  bool use_regex_set = false;
  bool add_prefix_space = true;
  bool add_prefix_space_set = false;
  bool split_val = true;
  bool split_set = false;
  bool individual_digits = true;
  bool individual_digits_set = false;
  bool invert_val = false;
  bool invert_set = false;
  char behavior_str[24] = {0};
  size_t behavior_len = 0U;
  bool behavior_set = false;
  char prepend_scheme[24] = {0};
  size_t prepend_scheme_len = 0U;
  bool prepend_scheme_set = false;
  byte_arena_t str_arena = {NULL, 0U, 0U};
  size_t regex_off = 0U, regex_len = 0U;
  bool has_regex = false;
  bool replacement_set = false;
  bool prepend_field_set = false;
  bool content_field_set = false;
  bool pattern_set = false;
  bool has_meta_replacement = false;
  bool has_space_pattern = false;
  bool saw_children_array = false;

  for (;;) {
    char key[48];
    size_t klen = 0U;
    if (!json_parse_key_small(c, key, sizeof(key), &klen)) {
      free(str_arena.data);
      return false;
    }
    if (key_eq(key, klen, "type")) {
      size_t off = 0U, slen = 0U;
      if (!json_parse_string(c, &str_arena, &off, &slen)) {
        free(str_arena.data);
        return false;
      }
      node_type_len = slen;
      if (slen < sizeof(node_type)) {
        copy_arena_slice(node_type, &str_arena, off, slen);
        node_type[slen] = '\0';
      }
    } else if ((section_kind == 0 && key_eq(key, klen, "normalizers")) ||
               (section_kind == 1 && key_eq(key, klen, "pretokenizers")) ||
               (section_kind == 2 && key_eq(key, klen, "decoders"))) {
      saw_children_array = true;
      if (!inspect_pipeline_node(c, st, section_kind)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "use_regex")) {
      if (!json_parse_bool(c, &use_regex)) {
        free(str_arena.data);
        return false;
      }
      use_regex_set = true;
    } else if (key_eq(key, klen, "add_prefix_space")) {
      if (!json_parse_bool(c, &add_prefix_space)) {
        free(str_arena.data);
        return false;
      }
      add_prefix_space_set = true;
    } else if (key_eq(key, klen, "split")) {
      if (!json_parse_bool(c, &split_val)) {
        free(str_arena.data);
        return false;
      }
      split_set = true;
    } else if (key_eq(key, klen, "individual_digits")) {
      if (!json_parse_bool(c, &individual_digits)) {
        free(str_arena.data);
        return false;
      }
      individual_digits_set = true;
    } else if (key_eq(key, klen, "invert")) {
      if (!json_parse_bool(c, &invert_val)) {
        free(str_arena.data);
        return false;
      }
      invert_set = true;
    } else if (key_eq(key, klen, "behavior")) {
      size_t off = 0U, slen = 0U;
      if (!json_parse_string(c, &str_arena, &off, &slen)) {
        free(str_arena.data);
        return false;
      }
      behavior_set = true;
      behavior_len = slen;
      if (slen < sizeof(behavior_str)) {
        copy_arena_slice(behavior_str, &str_arena, off, slen);
        behavior_str[slen] = '\0';
      }
    } else if (key_eq(key, klen, "prepend_scheme")) {
      if (!json_try_consume_null(c)) {
        size_t off = 0U, slen = 0U;
        if (!json_parse_string(c, &str_arena, &off, &slen)) {
          free(str_arena.data);
          return false;
        }
        prepend_scheme_set = true;
        prepend_scheme_len = slen;
        if (slen < sizeof(prepend_scheme)) {
          copy_arena_slice(prepend_scheme, &str_arena, off, slen);
          prepend_scheme[slen] = '\0';
        }
      }
    } else if (key_eq(key, klen, "replacement") || key_eq(key, klen, "prepend") ||
               key_eq(key, klen, "content")) {
      if (key_eq(key, klen, "replacement")) replacement_set = true;
      if (key_eq(key, klen, "prepend")) prepend_field_set = true;
      if (key_eq(key, klen, "content")) content_field_set = true;
      json_skip_ws(c);
      if (c->pos < c->len && c->buf[c->pos] == '"') {
        size_t off = 0U, slen = 0U;
        if (!json_parse_string(c, &str_arena, &off, &slen)) {
          free(str_arena.data);
          return false;
        }
        const uint8_t *rp = arena_slice_ptr(&str_arena, off);
        if (slen == 3U && rp[0] == 0xE2U && rp[1] == 0x96U && rp[2] == 0x81U) {
          has_meta_replacement = true;
        }
      } else {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "pattern")) {
      pattern_set = true;
      json_skip_ws(c);
      if (c->pos < c->len && c->buf[c->pos] == '{') {
        c->pos++;
        c->depth++;
        if (!json_consume_char(c, '}')) {
          for (;;) {
            char pkey[24];
            size_t pklen = 0U;
            if (!json_parse_key_small(c, pkey, sizeof(pkey), &pklen)) {
              free(str_arena.data);
              return false;
            }
            if (key_eq(pkey, pklen, "Regex")) {
              if (!json_parse_string(c, &str_arena, &regex_off, &regex_len)) {
                free(str_arena.data);
                return false;
              }
              has_regex = true;
            } else if (key_eq(pkey, pklen, "String")) {
              size_t soff = 0U, slen = 0U;
              if (!json_parse_string(c, &str_arena, &soff, &slen)) {
                free(str_arena.data);
                return false;
              }
              const uint8_t *sp = arena_slice_ptr(&str_arena, soff);
              if (slen == 1U && sp[0] == ' ') {
                has_space_pattern = true;
              }
            } else {
              free(str_arena.data);
              return false;
            }
            if (json_consume_char(c, ',')) continue;
            if (json_consume_char(c, '}')) break;
            free(str_arena.data);
            return false;
          }
        }
        c->depth--;
      } else {
        free(str_arena.data);
        return false;
      }
    } else {
      if (!json_skip_value(c)) {
        free(str_arena.data);
        return false;
      }
    }

    if (json_consume_char(c, ',')) continue;
    if (json_consume_char(c, '}')) break;
    free(str_arena.data);
    return false;
  }
  c->depth--;

  /* Fail-close classification of `normalizer`, `pre_tokenizer`, and `decoder` nodes
     (enforcing exact multiplicity, node ordering, and full regex string equality) */
  bool node_ok = false;
  if (key_eq(node_type, node_type_len, "Sequence")) {
    node_ok = saw_children_array;
  } else if (section_kind == 0) { /* normalizer */
    if (key_eq(node_type, node_type_len, "Prepend") &&
        prepend_field_set && has_meta_replacement && !st->saw_norm_prepend_meta) {
      st->saw_norm_prepend_meta = true;
      node_ok = true;
    } else if (key_eq(node_type, node_type_len, "Replace") &&
               pattern_set && has_space_pattern && content_field_set && has_meta_replacement &&
               !st->saw_norm_replace_space_meta) {
      st->saw_norm_replace_space_meta = true;
      node_ok = true;
    }
  } else if (section_kind == 1) { /* pre_tokenizer */
    if (key_eq(node_type, node_type_len, "ByteLevel")) {
      bool aps = add_prefix_space_set ? add_prefix_space : true;
      bool urx = use_regex_set ? use_regex : true;
      bool after_split = (st->saw_split_pretok || st->saw_individual_digits);
      if (!st->saw_byte_level_pretok && !st->saw_metaspace &&
          !(after_split && (aps || urx))) {
        st->saw_byte_level_pretok = true;
        st->pretok_bl_add_prefix_space = aps;
        if (!st->profile_set) {
          st->profile = urx ? PTOK_PROFILE_R50K : PTOK_PROFILE_RAW;
          st->profile_set = true;
        }
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Digits")) {
      if (!st->saw_individual_digits &&
          (!individual_digits_set || individual_digits) &&
          !st->saw_byte_level_pretok && !st->saw_metaspace) {
        st->saw_individual_digits = true;
        if (st->profile_set && st->profile == PTOK_PROFILE_LLAMA3) {
          st->profile = PTOK_PROFILE_QWEN2;
        } else if (st->profile_set && st->profile != PTOK_PROFILE_QWEN2) {
          node_ok = false;
        } else {
          node_ok = true;
        }
      }
    } else if (key_eq(node_type, node_type_len, "Split") && has_regex) {
      if (!st->saw_split_pretok && !st->saw_byte_level_pretok && !st->saw_metaspace &&
          (!invert_set || !invert_val) &&
          (!behavior_set || key_eq(behavior_str, behavior_len, "Isolated"))) {
        const uint8_t *rx = arena_slice_ptr(&str_arena, regex_off);
        ptok_profile_t matched_prof = PTOK_PROFILE_RAW;
        bool needs_digits = false;
        if (classify_exact_split_regex(rx, regex_len, &matched_prof, &needs_digits)) {
          if (matched_prof == PTOK_PROFILE_LLAMA3 && st->saw_individual_digits) {
            matched_prof = PTOK_PROFILE_QWEN2;
          }
          if (!st->saw_individual_digits || matched_prof == PTOK_PROFILE_QWEN2) {
            st->profile = matched_prof;
            st->profile_set = true;
            st->saw_split_pretok = true;
            st->saw_qwen2_nodigit_split = needs_digits;
            node_ok = true;
          }
        }
      }
    } else if (key_eq(node_type, node_type_len, "Metaspace")) {
      if (!st->saw_metaspace &&
          (!replacement_set || has_meta_replacement) &&
          !st->saw_split_pretok && !st->saw_byte_level_pretok && !st->saw_individual_digits) {
        bool scheme_ok = true;
        if (prepend_scheme_set) {
          if (key_eq(prepend_scheme, prepend_scheme_len, "never")) {
            st->metaspace_prepend = PTOK_METASPACE_NONE;
          } else if (key_eq(prepend_scheme, prepend_scheme_len, "first")) {
            st->metaspace_prepend = PTOK_METASPACE_FIRST;
          } else if (key_eq(prepend_scheme, prepend_scheme_len, "always")) {
            st->metaspace_prepend = PTOK_METASPACE_ALWAYS;
          } else {
            scheme_ok = false;
          }
        } else if (add_prefix_space_set && !add_prefix_space) {
          st->metaspace_prepend = PTOK_METASPACE_NONE;
        } else {
          st->metaspace_prepend = PTOK_METASPACE_ALWAYS;
        }
        if (scheme_ok) {
          st->saw_metaspace = true;
          st->metaspace_split = split_set ? split_val : true;
          node_ok = true;
        }
      }
    }
  } else if (section_kind == 2) { /* decoder */
    if (key_eq(node_type, node_type_len, "ByteLevel")) {
      if (!st->saw_byte_level_decoder && !st->saw_byte_fallback_decoder &&
          !st->saw_metaspace_decoder && !st->saw_fuse_decoder) {
        st->saw_byte_level_decoder = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "ByteFallback")) {
      /* `ByteFallback` must precede `Metaspace` and `Fuse` */
      if (!st->saw_byte_fallback_decoder && !st->saw_metaspace_decoder &&
          !st->saw_byte_level_decoder && !st->saw_fuse_decoder) {
        st->saw_byte_fallback_decoder = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Fuse")) {
      /* At most one `Fuse`, and only at the tail of the decoder pipeline (reject `[Fuse, Fuse]`, `[Fuse, Metaspace]`, etc.) */
      if (!st->saw_byte_level_decoder && !st->saw_fuse_decoder) {
        st->saw_fuse_decoder = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Metaspace")) {
      if (!st->saw_metaspace_decoder && !st->saw_byte_level_decoder && !st->saw_fuse_decoder &&
          (!replacement_set || has_meta_replacement)) {
        bool scheme_ok = true;
        bool strip_m = true;
        if (prepend_scheme_set) {
          if (key_eq(prepend_scheme, prepend_scheme_len, "never")) {
            strip_m = false;
          } else if (key_eq(prepend_scheme, prepend_scheme_len, "first") ||
                     key_eq(prepend_scheme, prepend_scheme_len, "always")) {
            strip_m = true;
          } else {
            scheme_ok = false;
          }
        } else if (add_prefix_space_set && !add_prefix_space) {
          strip_m = false;
        }
        if (scheme_ok) {
          st->saw_metaspace_decoder = true;
          st->decoder_strip_meta = strip_m;
          node_ok = true;
        }
      }
    }
  }

  free(str_arena.data);
  return node_ok;
}

typedef struct raw_vocab_entry {
  uint32_t raw_off;
  uint32_t raw_len;
  uint32_t token_id;
  double score;
} raw_vocab_entry_t;

typedef struct raw_merge_pair {
  uint32_t left_off;
  uint32_t left_len;
  uint32_t right_off;
  uint32_t right_len;
} raw_merge_pair_t;

typedef struct raw_added_tok {
  uint32_t off;
  uint32_t len;
  uint32_t token_id;
  bool is_special;
} raw_added_tok_t;

/* Decode a GPT-2 ByteLevel surface string (UTF-8 of codepoints in `33..323`) to raw bytes using
   Pulse-extracted `PtokWire_utf8_decode_step` and `PtokWire_gpt2_cp_to_byte`. */
static bool decode_gpt2_bytelevel_str(
  const uint8_t *src,
  size_t src_len,
  byte_arena_t *dst,
  size_t *out_off,
  size_t *out_len
) {
  size_t start = dst->len;
  size_t pos = 0U;
  while (pos < src_len) {
    uint32_t cp = 0U;
    uint8_t st = PtokWire_utf8_decode_step((uint8_t *)src, (uint32_t)src_len, (uint32_t)pos, &cp);
    if (st == 0U) {
      return false;
    }
    uint32_t mapped = PtokWire_gpt2_cp_to_byte(cp);
    if (mapped >= 256U) {
      return false;
    }
    if (!arena_push_byte(dst, (uint8_t)mapped)) {
      return false;
    }
    pos += (size_t)st;
  }
  *out_off = start;
  *out_len = dst->len - start;
  return *out_len > 0U;
}

/* Temporary hash index mapping surface string -> token_id while resolving BPE merge strings */
typedef struct temp_str_slot {
  uint32_t hash32;
  uint32_t off;
  uint32_t len;
  uint32_t token_id;
  bool used;
} temp_str_slot_t;

static bool temp_index_lookup(
  const temp_str_slot_t *tbl,
  size_t cap,
  const uint8_t *blob,
  const uint8_t *key,
  size_t klen,
  uint32_t *out_id
) {
  size_t mask = cap - 1U;
  uint32_t h32 = ptok_hash_bytes32(key, klen);
  size_t idx = (size_t)h32 & mask;
  for (size_t step = 0U; step < cap; step++) {
    if (!tbl[idx].used) return false;
    if (tbl[idx].hash32 == h32 && (size_t)tbl[idx].len == klen &&
        memcmp(blob + tbl[idx].off, key, klen) == 0) {
      *out_id = tbl[idx].token_id;
      return true;
    }
    idx = (idx + 1U) & mask;
  }
  return false;
}

/* Build flat BFS-ordered Unigram trie (`child_node > parent_node` and sorted `byte_val` edges) */
typedef struct dyn_trie_node {
  uint32_t head_edge;
  uint16_t n_edges;
  uint16_t has_tok;
  uint32_t tok_id;
  double log_score;
} dyn_trie_node_t;

typedef struct dyn_trie_edge {
  uint32_t next_edge;
  uint32_t child_idx;
  uint8_t byte_val;
} dyn_trie_edge_t;

static bool build_flat_unigram_trie(
  const uint8_t *blob,
  const raw_vocab_entry_t *entries,
  size_t n_entries,
  bool is_byte_level,
  byte_arena_t *decoded_arena,
  ptok_unigram_node_t **out_nodes,
  uint32_t *out_n_nodes,
  ptok_unigram_edge_t **out_edges,
  uint32_t *out_n_edges
) {
  size_t node_cap = 256U;
  size_t edge_cap = 256U;
  dyn_trie_node_t *dnodes = (dyn_trie_node_t *)malloc(node_cap * sizeof(dyn_trie_node_t));
  dyn_trie_edge_t *dedges = (dyn_trie_edge_t *)malloc(edge_cap * sizeof(dyn_trie_edge_t));
  if (dnodes == NULL || dedges == NULL) {
    free(dnodes);
    free(dedges);
    return false;
  }
  uint32_t n_nodes = 1U;
  uint32_t n_edges = 0U;
  memset(&dnodes[0], 0, sizeof(dnodes[0]));
  dnodes[0].head_edge = 0xFFFFFFFFU;

  for (size_t i = 0U; i < n_entries; i++) {
    const uint8_t *pbytes = blob + entries[i].raw_off;
    size_t plen = (size_t)entries[i].raw_len;
    size_t bl_off = 0U, bl_len = 0U;
    if (is_byte_level) {
      if (!decode_gpt2_bytelevel_str(pbytes, plen, decoded_arena, &bl_off, &bl_len)) {
        free(dnodes);
        free(dedges);
        return false;
      }
      pbytes = decoded_arena->data + bl_off;
      plen = bl_len;
    }
    if (plen == 0U) continue;

    uint32_t cur = 0U;
    for (size_t k = 0U; k < plen; k++) {
      uint8_t b = pbytes[k];
      uint32_t e = dnodes[cur].head_edge;
      uint32_t found_child = 0xFFFFFFFFU;
      while (e != 0xFFFFFFFFU) {
        if (dedges[e].byte_val == b) {
          found_child = dedges[e].child_idx;
          break;
        }
        e = dedges[e].next_edge;
      }
      if (found_child == 0xFFFFFFFFU) {
        if ((size_t)n_nodes >= node_cap) {
          if (node_cap > 8388608U) { free(dnodes); free(dedges); return false; }
          node_cap *= 2U;
          dyn_trie_node_t *nn = (dyn_trie_node_t *)realloc(dnodes, node_cap * sizeof(dyn_trie_node_t));
          if (nn == NULL) { free(dnodes); free(dedges); return false; }
          dnodes = nn;
        }
        if ((size_t)n_edges >= edge_cap) {
          if (edge_cap > 8388608U) { free(dnodes); free(dedges); return false; }
          edge_cap *= 2U;
          dyn_trie_edge_t *ne = (dyn_trie_edge_t *)realloc(dedges, edge_cap * sizeof(dyn_trie_edge_t));
          if (ne == NULL) { free(dnodes); free(dedges); return false; }
          dedges = ne;
        }
        uint32_t child = n_nodes++;
        memset(&dnodes[child], 0, sizeof(dnodes[child]));
        dnodes[child].head_edge = 0xFFFFFFFFU;

        uint32_t ei = n_edges++;
        dedges[ei].byte_val = b;
        dedges[ei].child_idx = child;
        dedges[ei].next_edge = dnodes[cur].head_edge;
        dnodes[cur].head_edge = ei;
        dnodes[cur].n_edges++;
        found_child = child;
      }
      cur = found_child;
    }
    if (dnodes[cur].has_tok == 0U || entries[i].score > dnodes[cur].log_score) {
      dnodes[cur].has_tok = 1U;
      dnodes[cur].tok_id = entries[i].token_id;
      dnodes[cur].log_score = entries[i].score;
    }
  }

  /* Flatten in BFS order with sorted `byte_val` edges so `child_node > u` for all edges! */
  ptok_unigram_node_t *fnodes = (ptok_unigram_node_t *)calloc(n_nodes, sizeof(ptok_unigram_node_t));
  ptok_unigram_edge_t *fedges =
    n_edges > 0U ? (ptok_unigram_edge_t *)calloc(n_edges, sizeof(ptok_unigram_edge_t)) : NULL;
  uint32_t *bfs_queue = (uint32_t *)malloc(n_nodes * sizeof(uint32_t));
  if (fnodes == NULL || (n_edges > 0U && fedges == NULL) || bfs_queue == NULL) {
    free(dnodes);
    free(dedges);
    free(fnodes);
    free(fedges);
    free(bfs_queue);
    return false;
  }

  bfs_queue[0] = 0U;
  uint32_t q_tail = 1U;
  uint32_t edge_wp = 0U;
  ptok_unigram_edge_t local_edges[256];

  for (uint32_t bfs_idx = 0U; bfs_idx < q_tail; bfs_idx++) {
    uint32_t orig = bfs_queue[bfs_idx];
    const dyn_trie_node_t *dn = &dnodes[orig];
    fnodes[bfs_idx].first_edge = edge_wp;
    fnodes[bfs_idx].n_edges = dn->n_edges;
    fnodes[bfs_idx].has_tok = dn->has_tok;
    fnodes[bfs_idx].tok_id = dn->tok_id;
    fnodes[bfs_idx].log_score = dn->log_score;
    fnodes[bfs_idx].score_micro = 0;

    uint16_t deg = dn->n_edges;
    uint32_t e = dn->head_edge;
    uint16_t cnt = 0U;
    while (e != 0xFFFFFFFFU && cnt < deg) {
      local_edges[cnt].byte_val = dedges[e].byte_val;
      local_edges[cnt].child_node = dedges[e].child_idx;
      local_edges[cnt].pad[0] = 0U;
      local_edges[cnt].pad[1] = 0U;
      local_edges[cnt].pad[2] = 0U;
      cnt++;
      e = dedges[e].next_edge;
    }
    /* Insertion sort <= 256 outgoing byte edges by `byte_val` ascending */
    for (uint16_t a = 1U; a < cnt; a++) {
      ptok_unigram_edge_t key_e = local_edges[a];
      uint16_t b = a;
      while (b > 0U && local_edges[b - 1U].byte_val > key_e.byte_val) {
        local_edges[b] = local_edges[b - 1U];
        b--;
      }
      local_edges[b] = key_e;
    }
    for (uint16_t a = 0U; a < cnt; a++) {
      uint32_t child_bfs = q_tail++;
      bfs_queue[child_bfs] = local_edges[a].child_node;
      fedges[edge_wp].byte_val = local_edges[a].byte_val;
      fedges[edge_wp].child_node = child_bfs;
      edge_wp++;
    }
  }

  free(dnodes);
  free(dedges);
  free(bfs_queue);
  *out_nodes = fnodes;
  *out_n_nodes = n_nodes;
  *out_edges = fedges;
  *out_n_edges = edge_wp;
  return true;
}

static bool parse_added_tokens_array(
  json_cursor_t *c,
  byte_arena_t *raw_str_arena,
  raw_added_tok_t **io_added,
  size_t *io_n_added,
  size_t *io_cap_added
) {
  if (json_try_consume_null(c)) return true;
  if (!json_consume_char(c, '[')) return false;
  if (json_consume_char(c, ']')) return true;

  for (;;) {
    if (!json_consume_char(c, '{')) return false;
    uint32_t tid = 0U;
    bool has_id = false;
    size_t coff = 0U, clen = 0U;
    bool has_content = false;
    bool is_special = false;
    bool single_word = false;
    bool lstrip = false;
    bool rstrip = false;

    if (!json_consume_char(c, '}')) {
      for (;;) {
        char key[32];
        size_t klen = 0U;
        if (!json_parse_key_small(c, key, sizeof(key), &klen)) return false;
        if (key_eq(key, klen, "id")) {
          if (!json_parse_u32(c, &tid)) return false;
          has_id = true;
        } else if (key_eq(key, klen, "content")) {
          if (!json_parse_string(c, raw_str_arena, &coff, &clen)) return false;
          has_content = true;
        } else if (key_eq(key, klen, "special")) {
          if (!json_parse_bool(c, &is_special)) return false;
        } else if (key_eq(key, klen, "single_word")) {
          if (!json_parse_bool(c, &single_word)) return false;
        } else if (key_eq(key, klen, "lstrip")) {
          if (!json_parse_bool(c, &lstrip)) return false;
        } else if (key_eq(key, klen, "rstrip")) {
          if (!json_parse_bool(c, &rstrip)) return false;
        } else {
          if (!json_skip_value(c)) return false;
        }
        if (json_consume_char(c, ',')) continue;
        if (json_consume_char(c, '}')) break;
        return false;
      }
    }
    /* Fail-close on non-special `AddedToken` entries (`special: false`, which require pre-model
       `AddedVocabulary` splitting) and boundary-modifying flags (`single_word`, `lstrip`, `rstrip`). */
    if (!has_id || !has_content || !is_special || single_word || lstrip || rstrip ||
        clen == 0U || clen > PTOK_MAX_TOKEN_BYTES) {
      return false;
    }
    for (size_t z = 0U; z < clen; z++) {
      if (raw_str_arena->data[coff + z] == 0U) return false;
    }
    if (*io_n_added >= *io_cap_added) {
      size_t ncap = *io_cap_added == 0U ? 32U : (*io_cap_added * 2U);
      if (ncap > 65536U) return false;
      raw_added_tok_t *na = (raw_added_tok_t *)realloc(*io_added, ncap * sizeof(raw_added_tok_t));
      if (na == NULL) return false;
      *io_added = na;
      *io_cap_added = ncap;
    }
    (*io_added)[*io_n_added].off = (uint32_t)coff;
    (*io_added)[*io_n_added].len = (uint32_t)clen;
    (*io_added)[*io_n_added].token_id = tid;
    (*io_added)[*io_n_added].is_special = is_special;
    (*io_n_added)++;

    if (json_consume_char(c, ',')) continue;
    if (json_consume_char(c, ']')) return true;
    return false;
  }
}

static bool parse_model_object(
  json_cursor_t *c,
  hf_parse_state_t *st,
  byte_arena_t *raw_str_arena,
  raw_vocab_entry_t **io_vocab,
  size_t *io_n_vocab,
  size_t *io_cap_vocab,
  raw_merge_pair_t **io_merges,
  size_t *io_n_merges,
  size_t *io_cap_merges
) {
  if (!json_consume_char(c, '{')) return false;
  st->saw_model = true;
  bool explicit_type = false;

  if (json_consume_char(c, '}')) return false;

  for (;;) {
    char key[48];
    size_t klen = 0U;
    if (!json_parse_key_small(c, key, sizeof(key), &klen)) return false;

    if (key_eq(key, klen, "type")) {
      size_t toff = 0U, tlen = 0U;
      if (!json_parse_string(c, raw_str_arena, &toff, &tlen)) return false;
      const uint8_t *tp = arena_slice_ptr(raw_str_arena, toff);
      if (tlen == 3U && memcmp(tp, "BPE", 3U) == 0) {
        st->model_kind = PTOK_MODEL_BPE_PAIRS;
        explicit_type = true;
      } else if (tlen == 7U && memcmp(tp, "Unigram", 7U) == 0) {
        st->model_kind = PTOK_MODEL_UNIGRAM;
        explicit_type = true;
      } else {
        return false;
      }
    } else if (key_eq(key, klen, "byte_fallback")) {
      if (!json_parse_bool(c, &st->model_byte_fallback)) return false;
    } else if (key_eq(key, klen, "ignore_merges")) {
      if (!json_parse_bool(c, &st->model_ignore_merges)) return false;
    } else if (key_eq(key, klen, "fuse_unk")) {
      if (!json_parse_bool(c, &st->model_fuse_unk)) return false;
      st->model_fuse_unk_set = true;
    } else if (key_eq(key, klen, "dropout")) {
      if (!json_try_consume_null(c)) {
        return false;
      }
    } else if (key_eq(key, klen, "continuing_subword_prefix") ||
               key_eq(key, klen, "end_of_word_suffix")) {
      if (!json_try_consume_null(c)) {
        size_t pfx_off = 0U, pfx_len = 0U;
        if (!json_parse_string(c, raw_str_arena, &pfx_off, &pfx_len) || pfx_len != 0U) {
          return false;
        }
      }
    } else if (key_eq(key, klen, "unk_id")) {
      if (!json_try_consume_null(c)) {
        if (!json_parse_u32(c, &st->model_unk_id)) return false;
        st->model_has_unk_id = true;
      }
    } else if (key_eq(key, klen, "unk_token")) {
      if (!json_try_consume_null(c)) {
        json_skip_ws(c);
        if (c->pos < c->len && c->buf[c->pos] == '"') {
          if (!json_parse_string(c, raw_str_arena, &st->unk_tok_str_off, &st->unk_tok_str_len)) {
            return false;
          }
          st->has_unk_tok_str = (st->unk_tok_str_len > 0U);
        } else {
          return false;
        }
      }
    } else if (key_eq(key, klen, "vocab")) {
      json_skip_ws(c);
      if (c->pos >= c->len) return false;
      if (c->buf[c->pos] == '{') {
        /* BPE `"vocab": { "<tok>": <id>, ... }` */
        if (!explicit_type) st->model_kind = PTOK_MODEL_BPE_PAIRS;
        c->pos++;
        if (!json_consume_char(c, '}')) {
          for (;;) {
            size_t poff = 0U, plen = 0U;
            if (!json_parse_string(c, raw_str_arena, &poff, &plen)) return false;
            if (!json_consume_char(c, ':')) return false;
            uint32_t tid = 0U;
            if (!json_parse_u32(c, &tid)) return false;
            if (plen > PTOK_MAX_TOKEN_BYTES) return false;
            if (plen > 0U) {
              if (*io_n_vocab >= *io_cap_vocab) {
                size_t ncap = *io_cap_vocab == 0U ? 512U : (*io_cap_vocab * 2U);
                if (ncap > 2097152U) ncap = 2097152U;
                if (*io_n_vocab >= ncap) return false;
                raw_vocab_entry_t *nv = (raw_vocab_entry_t *)realloc(
                  *io_vocab, ncap * sizeof(raw_vocab_entry_t));
                if (nv == NULL) return false;
                *io_vocab = nv;
                *io_cap_vocab = ncap;
              }
              (*io_vocab)[*io_n_vocab].raw_off = (uint32_t)poff;
              (*io_vocab)[*io_n_vocab].raw_len = (uint32_t)plen;
              (*io_vocab)[*io_n_vocab].token_id = tid;
              (*io_vocab)[*io_n_vocab].score = 0.0;
              (*io_n_vocab)++;
            }
            if (json_consume_char(c, ',')) continue;
            if (json_consume_char(c, '}')) break;
            return false;
          }
        }
      } else if (c->buf[c->pos] == '[') {
        /* Unigram `"vocab": [ ["<piece>", <log_score>], ... ]` */
        if (!explicit_type) st->model_kind = PTOK_MODEL_UNIGRAM;
        c->pos++;
        uint32_t seq_id = 0U;
        if (!json_consume_char(c, ']')) {
          for (;;) {
            if (!json_consume_char(c, '[')) return false;
            size_t poff = 0U, plen = 0U;
            if (!json_parse_string(c, raw_str_arena, &poff, &plen)) return false;
            if (!json_consume_char(c, ',')) return false;
            double sc = 0.0;
            if (!json_parse_double(c, &sc)) return false;
            if (!json_consume_char(c, ']')) return false;
            if (plen == 0U || plen > PTOK_MAX_TOKEN_BYTES) return false;

            if (*io_n_vocab >= *io_cap_vocab) {
              size_t ncap = *io_cap_vocab == 0U ? 512U : (*io_cap_vocab * 2U);
              if (ncap > 2097152U) ncap = 2097152U;
              if (*io_n_vocab >= ncap) return false;
              raw_vocab_entry_t *nv = (raw_vocab_entry_t *)realloc(
                *io_vocab, ncap * sizeof(raw_vocab_entry_t));
              if (nv == NULL) return false;
              *io_vocab = nv;
              *io_cap_vocab = ncap;
            }
            (*io_vocab)[*io_n_vocab].raw_off = (uint32_t)poff;
            (*io_vocab)[*io_n_vocab].raw_len = (uint32_t)plen;
            (*io_vocab)[*io_n_vocab].token_id = seq_id++;
            (*io_vocab)[*io_n_vocab].score = sc;
            (*io_n_vocab)++;

            if (json_consume_char(c, ',')) continue;
            if (json_consume_char(c, ']')) break;
            return false;
          }
        }
      } else {
        return false;
      }
    } else if (key_eq(key, klen, "merges")) {
      if (!json_consume_char(c, '[')) return false;
      if (!json_consume_char(c, ']')) {
        for (;;) {
          json_skip_ws(c);
          if (c->pos >= c->len) return false;
          size_t loff = 0U, llen = 0U, roff = 0U, rlen = 0U;
          if (c->buf[c->pos] == '"') {
            /* Legacy string format: `"left right"` (split on single ASCII space) */
            size_t moff = 0U, mlen = 0U;
            if (!json_parse_string(c, raw_str_arena, &moff, &mlen)) return false;
            size_t sp = 0U;
            while (sp < mlen && raw_str_arena->data[moff + sp] != ' ') sp++;
            if (sp == 0U || sp + 1U >= mlen) return false;
            loff = moff;
            llen = sp;
            roff = moff + sp + 1U;
            rlen = mlen - (sp + 1U);
          } else if (c->buf[c->pos] == '[') {
            /* Modern 2-tuple format: `["left", "right"]` */
            c->pos++;
            if (!json_parse_string(c, raw_str_arena, &loff, &llen)) return false;
            if (!json_consume_char(c, ',')) return false;
            if (!json_parse_string(c, raw_str_arena, &roff, &rlen)) return false;
            if (!json_consume_char(c, ']')) return false;
          } else {
            return false;
          }
          if (llen == 0U || rlen == 0U ||
              llen > PTOK_MAX_TOKEN_BYTES || rlen > PTOK_MAX_TOKEN_BYTES) {
            return false;
          }
          if (*io_n_merges >= *io_cap_merges) {
            size_t ncap = *io_cap_merges == 0U ? 512U : (*io_cap_merges * 2U);
            if (ncap > 4194304U) ncap = 4194304U;
            if (*io_n_merges >= ncap) return false;
            raw_merge_pair_t *nm = (raw_merge_pair_t *)realloc(
              *io_merges, ncap * sizeof(raw_merge_pair_t));
            if (nm == NULL) return false;
            *io_merges = nm;
            *io_cap_merges = ncap;
          }
          (*io_merges)[*io_n_merges].left_off = (uint32_t)loff;
          (*io_merges)[*io_n_merges].left_len = (uint32_t)llen;
          (*io_merges)[*io_n_merges].right_off = (uint32_t)roff;
          (*io_merges)[*io_n_merges].right_len = (uint32_t)rlen;
          (*io_n_merges)++;

          if (json_consume_char(c, ',')) continue;
          if (json_consume_char(c, ']')) break;
          return false;
        }
      }
    } else {
      if (!json_skip_value(c)) return false;
    }

    if (json_consume_char(c, ',')) continue;
    if (json_consume_char(c, '}')) return true;
    return false;
  }
}

ptok_status_t ptok_vocab_load_hf_json_mem(
  const uint8_t *json_bytes,
  size_t json_len,
  ptok_vocab_t **out_vocab
) {
  if ((json_len > 0U && json_bytes == NULL) || out_vocab == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  *out_vocab = NULL;
  if (json_len == 0U || json_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  json_cursor_t cur = {json_bytes, json_len, 0U, 0U};
  hf_parse_state_t st;
  memset(&st, 0, sizeof(st));
  st.profile = PTOK_PROFILE_RAW;
  st.model_kind = PTOK_MODEL_BPE_PAIRS;

  byte_arena_t raw_str_arena = {NULL, 0U, 0U};
  raw_added_tok_t *added = NULL;
  size_t n_added = 0U, cap_added = 0U;
  raw_vocab_entry_t *raw_vocab = NULL;
  size_t n_raw_vocab = 0U, cap_raw_vocab = 0U;
  raw_merge_pair_t *raw_merges = NULL;
  size_t n_raw_merges = 0U, cap_raw_merges = 0U;

  bool parse_ok = false;
  if (json_consume_char(&cur, '{')) {
    if (json_consume_char(&cur, '}')) {
      parse_ok = false;
    } else {
      for (;;) {
        char key[48];
        size_t klen = 0U;
        if (!json_parse_key_small(&cur, key, sizeof(key), &klen)) break;
        bool field_ok = true;
        if (key_eq(key, klen, "added_tokens")) {
          field_ok = parse_added_tokens_array(&cur, &raw_str_arena, &added, &n_added, &cap_added);
        } else if (key_eq(key, klen, "normalizer")) {
          field_ok = inspect_pipeline_node(&cur, &st, 0);
        } else if (key_eq(key, klen, "pre_tokenizer")) {
          field_ok = inspect_pipeline_node(&cur, &st, 1);
        } else if (key_eq(key, klen, "decoder")) {
          field_ok = inspect_pipeline_node(&cur, &st, 2);
        } else if (key_eq(key, klen, "model")) {
          field_ok = parse_model_object(
            &cur, &st, &raw_str_arena,
            &raw_vocab, &n_raw_vocab, &cap_raw_vocab,
            &raw_merges, &n_raw_merges, &cap_raw_merges);
        } else {
          field_ok = json_skip_value(&cur);
        }
        if (!field_ok) break;
        if (json_consume_char(&cur, ',')) continue;
        if (json_consume_char(&cur, '}')) {
          json_skip_ws(&cur);
          parse_ok = (cur.pos == cur.len);
          break;
        }
        break;
      }
    }
  }

  if (!parse_ok || !st.saw_model || n_raw_vocab == 0U) {
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  /* Finalize profile, ByteLevel, Metaspace, and independent encoder/decoder byte_fallback flags */
  bool is_byte_level = (st.saw_byte_level_pretok || st.saw_byte_level_decoder);
  bool has_byte_fallback = st.model_byte_fallback;
  bool decode_byte_fallback = st.saw_byte_fallback_decoder;
  ptok_profile_t final_profile = st.profile;
  ptok_metaspace_prepend_t final_prepend = PTOK_METASPACE_NONE;

  if ((st.saw_individual_digits && st.profile != PTOK_PROFILE_QWEN2) ||
      (st.saw_qwen2_nodigit_split && !st.saw_individual_digits) ||
      (is_byte_level && (st.model_byte_fallback || st.saw_byte_fallback_decoder))) {
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    return PTOK_ERR_CORRUPT_VOCAB;
  }
  if ((st.saw_norm_prepend_meta || st.saw_norm_replace_space_meta) &&
      (!st.saw_norm_replace_space_meta || st.saw_metaspace || st.profile_set || is_byte_level)) {
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  if (st.saw_metaspace) {
    final_profile = st.metaspace_split ? PTOK_PROFILE_METASPACE_SPLIT : PTOK_PROFILE_METASPACE_NOSPLIT;
    final_prepend = st.metaspace_prepend;
  } else if (st.saw_norm_replace_space_meta) {
    final_profile = PTOK_PROFILE_METASPACE_NOSPLIT;
    final_prepend = st.saw_norm_prepend_meta ? PTOK_METASPACE_UNCONDITIONAL : PTOK_METASPACE_NONE;
  }

  /* Collect special tokens (deduplicating identical IDs in `added_tokens`) */
  byte_arena_t blob_arena = {NULL, 0U, 0U};
  /* Reserve 256 canonical single-byte values `[0x00 .. 0xFF]` at offsets `0 .. 255` in `blob_arena`
     so `<0xXX>` byte-fallback tokens can point `decoded_off = bval, decoded_len = 1` in O(1)! */
  if (!arena_reserve(&blob_arena, 256U)) {
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    return PTOK_ERR_OOM;
  }
  for (uint32_t b = 0U; b < 256U; b++) {
    blob_arena.data[b] = (uint8_t)b;
  }
  blob_arena.len = 256U;

  ptok_build_spec_t *spec_items =
    n_added > 0U ? (ptok_build_spec_t *)malloc(n_added * sizeof(ptok_build_spec_t)) : NULL;
  ptok_build_tok_t *tok_items =
    (ptok_build_tok_t *)malloc((n_raw_vocab + n_added) * sizeof(ptok_build_tok_t));
  if ((n_added > 0U && spec_items == NULL) || tok_items == NULL) {
    free(blob_arena.data);
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    free(spec_items);
    free(tok_items);
    return PTOK_ERR_OOM;
  }

  size_t n_specs = 0U;
  for (size_t a = 0U; a < n_added; a++) {
    if (!added[a].is_special) continue;
    if (n_specs >= PTOK_MAX_SPECIAL_TOKENS) {
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    size_t boff = blob_arena.len;
    size_t blen = (size_t)added[a].len;
    if (!arena_reserve(&blob_arena, blen)) {
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_OOM;
    }
    memcpy(blob_arena.data + boff, raw_str_arena.data + added[a].off, blen);
    blob_arena.len += blen;
    spec_items[n_specs].off = (uint32_t)boff;
    spec_items[n_specs].len = (uint32_t)blen;
    spec_items[n_specs].token_id = added[a].token_id;
    n_specs++;
  }

  /* Build temp hash table over raw vocab strings -> token_id (for O(1) merge pair resolution)
     and populate `tok_items` (skipping entries whose `token_id` is already registered in `spec_items`). */
  size_t temp_cap = 16U;
  while (temp_cap < n_raw_vocab * 2U) temp_cap *= 2U;
  temp_str_slot_t *temp_idx = (temp_str_slot_t *)calloc(temp_cap, sizeof(temp_str_slot_t));
  if (temp_idx == NULL) {
    free(blob_arena.data);
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    free(spec_items);
    free(tok_items);
    return PTOK_ERR_OOM;
  }

  size_t temp_mask = temp_cap - 1U;
  size_t n_mergeables = 0U;
  uint32_t resolved_unk_id = st.model_has_unk_id ? st.model_unk_id : PTOK_RANK_NONE;
  double min_unigram_score = 0.0;
  bool have_min_score = false;

  for (size_t i = 0U; i < n_raw_vocab; i++) {
    uint32_t tid = raw_vocab[i].token_id;
    const uint8_t *rstr = raw_str_arena.data + raw_vocab[i].raw_off;
    size_t rlen = (size_t)raw_vocab[i].raw_len;

    if (!st.model_has_unk_id && st.has_unk_tok_str &&
        rlen == st.unk_tok_str_len &&
        memcmp(rstr, raw_str_arena.data + st.unk_tok_str_off, rlen) == 0) {
      resolved_unk_id = tid;
    }
    if (st.model_kind == PTOK_MODEL_UNIGRAM) {
      if (!have_min_score || raw_vocab[i].score < min_unigram_score) {
        min_unigram_score = raw_vocab[i].score;
        have_min_score = true;
      }
    }

    /* Insert raw JSON string into `temp_idx` for BPE merge lookup */
    uint32_t th = ptok_hash_bytes32(rstr, rlen);
    size_t tslot = (size_t)th & temp_mask;
    while (temp_idx[tslot].used) {
      if (temp_idx[tslot].hash32 == th && (size_t)temp_idx[tslot].len == rlen &&
          memcmp(raw_str_arena.data + temp_idx[tslot].off, rstr, rlen) == 0) {
        break;
      }
      tslot = (tslot + 1U) & temp_mask;
    }
    if (!temp_idx[tslot].used) {
      temp_idx[tslot].used = true;
      temp_idx[tslot].hash32 = th;
      temp_idx[tslot].off = raw_vocab[i].raw_off;
      temp_idx[tslot].len = raw_vocab[i].raw_len;
      temp_idx[tslot].token_id = tid;
    }

    bool is_spec_id = false;
    for (size_t s = 0U; s < n_specs; s++) {
      if (spec_items[s].token_id == tid) {
        is_spec_id = true;
        break;
      }
    }
    if (is_spec_id) {
      continue;
    }

    size_t surf_off = 0U, surf_len = 0U;
    if (is_byte_level) {
      if (!decode_gpt2_bytelevel_str(
            raw_str_arena.data + raw_vocab[i].raw_off, rlen, &blob_arena, &surf_off, &surf_len)) {
        free(temp_idx);
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    } else {
      surf_off = blob_arena.len;
      surf_len = rlen;
      if (!arena_reserve(&blob_arena, rlen)) {
        free(temp_idx);
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return PTOK_ERR_OOM;
      }
      memcpy(blob_arena.data + surf_off, raw_str_arena.data + raw_vocab[i].raw_off, rlen);
      blob_arena.len += rlen;
    }

    uint8_t fb_byte = 0U;
    const uint8_t *sptr = blob_arena.data + surf_off;
    bool is_hex_tok = (!is_byte_level && surf_len == 6U &&
                       PtokWire_parse_hex_byte_token((uint8_t *)sptr, 6U, &fb_byte));
    if (!is_byte_level && decode_byte_fallback && !is_hex_tok && surf_len == 6U &&
        sptr[0] == '<' && sptr[1] == '0' && sptr[2] == 'x' && sptr[5] == '>' &&
        ptok_json_hex_nibble(sptr[3]) < 16U && ptok_json_hex_nibble(sptr[4]) < 16U) {
      /* Non-canonical lowercase/mixed-case `<0xff>` token with `ByteFallback` decoder: fail-close */
      free(temp_idx);
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    bool map_bf_enc = (has_byte_fallback || decode_byte_fallback) && is_hex_tok;
    bool map_bf_dec = decode_byte_fallback && is_hex_tok;

    tok_items[n_mergeables].surface_off = (uint32_t)surf_off;
    tok_items[n_mergeables].surface_len = (uint32_t)surf_len;
    tok_items[n_mergeables].decoded_off = map_bf_dec ? (uint32_t)fb_byte : (uint32_t)surf_off;
    tok_items[n_mergeables].decoded_len = map_bf_dec ? 1U : (uint32_t)surf_len;
    tok_items[n_mergeables].token_id = tid;
    tok_items[n_mergeables].is_byte_fallback_tok = map_bf_enc;
    tok_items[n_mergeables].fallback_byte = fb_byte;
    n_mergeables++;
  }

  /* Also check `added_tokens` (`special == true` or `false`) if `unk_token` was only defined there */
  if (resolved_unk_id == PTOK_RANK_NONE && st.has_unk_tok_str) {
    for (size_t a = 0U; a < n_added; a++) {
      if ((size_t)added[a].len == st.unk_tok_str_len &&
          memcmp(raw_str_arena.data + added[a].off,
                 raw_str_arena.data + st.unk_tok_str_off, st.unk_tok_str_len) == 0) {
        resolved_unk_id = added[a].token_id;
        break;
      }
    }
  }

  /* Non-special `added_tokens` that are not in `raw_vocab` require `AddedVocabulary` splitting
     before pre-tokenization; fail-close rather than silently ignoring `special: false` splitting! */
  for (size_t a = 0U; a < n_added; a++) {
    if (added[a].is_special) continue;
    uint32_t existing = 0U;
    if (!temp_index_lookup(
          temp_idx, temp_cap, raw_str_arena.data,
          raw_str_arena.data + added[a].off, (size_t)added[a].len, &existing) ||
        existing != added[a].token_id) {
      free(temp_idx);
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  /* Resolve explicit BPE merges (`(left_str, right_str)` -> `(left_id, right_id, rank, merged_id)`) */
  ptok_build_merge_t *merge_items = NULL;
  size_t n_valid_merges = 0U;
  if (st.model_kind == PTOK_MODEL_BPE_PAIRS && n_raw_merges > 0U) {
    merge_items = (ptok_build_merge_t *)malloc(n_raw_merges * sizeof(ptok_build_merge_t));
    uint8_t *concat_buf = (uint8_t *)malloc(PTOK_MAX_TOKEN_BYTES * 2U);
    if (merge_items == NULL || concat_buf == NULL) {
      free(merge_items);
      free(concat_buf);
      free(temp_idx);
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_OOM;
    }
    for (size_t m = 0U; m < n_raw_merges; m++) {
      const uint8_t *ls = raw_str_arena.data + raw_merges[m].left_off;
      size_t ll = (size_t)raw_merges[m].left_len;
      const uint8_t *rs = raw_str_arena.data + raw_merges[m].right_off;
      size_t rl = (size_t)raw_merges[m].right_len;
      if (ll + rl > PTOK_MAX_TOKEN_BYTES) {
        free(merge_items);
        free(concat_buf);
        free(temp_idx);
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      memcpy(concat_buf, ls, ll);
      memcpy(concat_buf + ll, rs, rl);
      uint32_t lid = 0U, rid = 0U, mid = 0U;
      if (!temp_index_lookup(temp_idx, temp_cap, raw_str_arena.data, ls, ll, &lid) ||
          !temp_index_lookup(temp_idx, temp_cap, raw_str_arena.data, rs, rl, &rid) ||
          !temp_index_lookup(temp_idx, temp_cap, raw_str_arena.data, concat_buf, ll + rl, &mid)) {
        free(merge_items);
        free(concat_buf);
        free(temp_idx);
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      bool touches_special = false;
      for (size_t s = 0U; s < n_specs; s++) {
        uint32_t sid = spec_items[s].token_id;
        if (lid == sid || rid == sid || mid == sid) {
          touches_special = true;
          break;
        }
      }
      if (touches_special) {
        continue;
      }
      merge_items[n_valid_merges].left_id = lid;
      merge_items[n_valid_merges].right_id = rid;
      merge_items[n_valid_merges].rank = (uint32_t)m;
      merge_items[n_valid_merges].merged_id = mid;
      n_valid_merges++;
    }
    free(concat_buf);
  }
  free(temp_idx);

  /* Build flat Unigram trie when `model_kind == PTOK_MODEL_UNIGRAM` */
  ptok_unigram_node_t *uni_nodes = NULL;
  uint32_t n_uni_nodes = 0U;
  ptok_unigram_edge_t *uni_edges = NULL;
  uint32_t n_uni_edges = 0U;
  if (st.model_kind == PTOK_MODEL_UNIGRAM) {
    if (resolved_unk_id == PTOK_RANK_NONE) {
      free(merge_items);
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    byte_arena_t tri_dec = {NULL, 0U, 0U};
    bool tok_ok = build_flat_unigram_trie(
      raw_str_arena.data, raw_vocab, n_raw_vocab, is_byte_level,
      &tri_dec, &uni_nodes, &n_uni_nodes, &uni_edges, &n_uni_edges);
    free(tri_dec.data);
    if (!tok_ok) {
      free(merge_items);
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_OOM;
    }
  }

  bool fuse_unk = (st.model_kind == PTOK_MODEL_UNIGRAM)
    ? (st.model_fuse_unk_set ? st.model_fuse_unk : true)
    : (st.model_fuse_unk_set ? st.model_fuse_unk : false);

  ptok_vocab_build_desc_t desc;
  memset(&desc, 0, sizeof(desc));
  desc.profile = final_profile;
  desc.model_kind = st.model_kind;
  desc.metaspace_prepend = final_prepend;
  desc.has_byte_fallback = has_byte_fallback;
  desc.decode_byte_fallback = decode_byte_fallback;
  desc.decode_metaspace = st.saw_metaspace_decoder;
  desc.decode_strip_metaspace = st.decoder_strip_meta;
  desc.ignore_merges = st.model_ignore_merges;
  desc.is_byte_level = is_byte_level;
  desc.byte_level_prefix_space = st.pretok_bl_add_prefix_space;
  desc.fuse_unk = fuse_unk;
  desc.unk_id = resolved_unk_id;
  desc.unk_log_score = have_min_score ? (min_unigram_score - 10.0) : -10.0;
  desc.blob = blob_arena.data;
  desc.blob_len = blob_arena.len;
  desc.mergeables = tok_items;
  desc.n_mergeables = n_mergeables;
  desc.specials = spec_items;
  desc.n_specials = n_specs;
  desc.merges = merge_items;
  desc.n_merges = n_valid_merges;
  desc.unigram_nodes = uni_nodes;
  desc.n_unigram_nodes = n_uni_nodes;
  desc.unigram_edges = uni_edges;
  desc.n_unigram_edges = n_uni_edges;

  ptok_status_t build_st = ptok_vocab_build_from_desc(&desc, out_vocab);

  free(uni_nodes);
  free(uni_edges);
  free(merge_items);
  free(blob_arena.data);
  free(raw_str_arena.data);
  free(added);
  free(raw_vocab);
  free(raw_merges);
  free(spec_items);
  free(tok_items);
  return build_st;
}

#ifndef PTOK_CBMC
ptok_status_t ptok_vocab_load_hf_json_file(const char *path, ptok_vocab_t **out_vocab) {
  if (path == NULL || out_vocab == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  FILE *fp = fopen(path, "rb");
  if (fp == NULL) {
    return PTOK_ERR_IO;
  }
  if (fseek(fp, 0L, SEEK_END) != 0) {
    fclose(fp);
    return PTOK_ERR_IO;
  }
  long fsize = ftell(fp);
  if (fsize <= 0L || (unsigned long)fsize > PTOK_MAX_INPUT_BYTES || fseek(fp, 0L, SEEK_SET) != 0) {
    fclose(fp);
    return PTOK_ERR_IO;
  }
  size_t ulen = (size_t)fsize;
  uint8_t *buf = (uint8_t *)malloc(ulen);
  if (buf == NULL) {
    fclose(fp);
    return PTOK_ERR_OOM;
  }
  if (fread(buf, 1U, ulen, fp) != ulen) {
    free(buf);
    fclose(fp);
    return PTOK_ERR_IO;
  }
  fclose(fp);
  ptok_status_t st = ptok_vocab_load_hf_json_mem(buf, ulen, out_vocab);
  free(buf);
  return st;
}
#endif

#endif /* !C2PULSE */
