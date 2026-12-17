#include "ptok_internal.h"
#include "ptok_simd.h"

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

/* Take the run of bytes at the cursor that need no unescaping or validation, up to 16 of them. At least 16 bytes
   must remain. All 16 are copied, and the arena grows by the length of the run only. */
static bool json_take_plain16(json_cursor_t *c, byte_arena_t *opt_arena) {
  uint32_t n = ptok_simd_first_json_str_special16(c->buf + c->pos);
  if (opt_arena != NULL) {
    if (!arena_reserve(opt_arena, 16U)) return false;
    memcpy(opt_arena->data + opt_arena->len, c->buf + c->pos, 16U);
    opt_arena->len += n;
  }
  c->pos += n;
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
        if (c->len - c->pos >= 16U) {
          if (!json_take_plain16(c, opt_arena)) return false;
        } else {
          c->pos++;
          if (opt_arena != NULL && !arena_push_byte(opt_arena, b)) return false;
        }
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
  bool saw_space_merged_previous_split;
  bool root_space_replace;
  bool saw_whitespace_split_pretok;
  bool saw_qwen2_nodigit_split;
  bool clip_needs_sot_eot_added;
  bool saw_byte_level_pretok;
  bool pretok_bl_add_prefix_space;
  bool saw_byte_level_decoder;
  bool saw_byte_fallback_decoder;
  bool saw_metaspace_decoder;
  bool saw_replace_meta_before_bf;
  bool saw_fuse_decoder;
  bool saw_strip_decoder;
  bool decoder_strip_meta;
  bool saw_individual_digits;
  bool metaspace_split;
  bool saw_metaspace;
  ptok_metaspace_prepend_t metaspace_prepend;

  uint8_t norm_steps[PTOK_MAX_NORM_STEPS];
  size_t n_norm_steps;

  uint32_t v3_dec_flags;
  uint8_t dec_cont_prefix[16];
  uint8_t dec_cont_prefix_len;
  bool dec_has_wp;
  uint8_t dec_bpe_suffix[16];
  uint8_t dec_bpe_suffix_len;
  bool dec_has_bpe_sfx;
  uint8_t dec_strip_byte;
  uint8_t dec_strip_start;
  uint8_t dec_strip_stop;

  ptok_model_kind_t model_kind;
  bool saw_model;
  bool model_explicit_type;
  bool saw_merges_key;
  bool model_byte_fallback;
  bool model_ignore_merges;
  bool model_fuse_unk;
  bool model_fuse_unk_set;
  uint32_t model_unk_id;
  bool model_has_unk_id;
  size_t unk_tok_str_off;
  size_t unk_tok_str_len;
  bool has_unk_tok_str;
  uint32_t wp_max_chars;
  bool wp_max_chars_set;
  uint8_t cont_prefix[16];
  uint8_t cont_prefix_len;
  bool cont_prefix_set;
  bool cont_prefix_null;
  uint8_t end_suffix[16];
  uint8_t end_suffix_len;

  bool post_unsupported;
  uint8_t post_n_prefix;
  uint8_t post_n_suffix;
  uint32_t post_prefix_ids[PTOK_MAX_POST_IDS];
  uint32_t post_suffix_ids[PTOK_MAX_POST_IDS];
} hf_parse_state_t;

static bool push_norm_step(hf_parse_state_t *st, uint8_t op) {
  if (st->n_norm_steps >= PTOK_MAX_NORM_STEPS) {
    return false;
  }
  st->norm_steps[st->n_norm_steps++] = op;
  return true;
}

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
#if defined(__clang__) && !defined(C2PULSE)
__attribute__((minsize))
#endif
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
  bool clean_text_val = true;
  bool handle_chinese_val = true;
  bool lowercase_val = true;
  bool strip_accents_val = false;
  bool strip_accents_set = false;
  bool strip_left_val = true;
  bool strip_right_val = true;
  bool cleanup_val = true;
  uint32_t strip_start_val = 0U;
  uint32_t strip_stop_val = 0U;
  char behavior_str[24] = {0};
  size_t behavior_len = 0U;
  bool behavior_set = false;
  char prepend_scheme[24] = {0};
  size_t prepend_scheme_len = 0U;
  bool prepend_scheme_set = false;
  byte_arena_t str_arena = {NULL, 0U, 0U};
  size_t regex_off = 0U, regex_len = 0U;
  bool has_regex = false;
  size_t content_off = 0U, content_len = 0U;
  size_t pfx_off = 0U, pfx_len = 0U;
  bool pfx_set = false;
  size_t sfx_off = 0U, sfx_len = 0U;
  bool sfx_set = false;
  bool replacement_set = false;
  bool has_meta_prepend = false;
  bool content_field_set = false;
  bool pattern_set = false;
  bool has_meta_replacement = false;
  bool has_space_content = false;
  bool has_space_pattern = false;
  bool has_meta_pattern = false;
  bool has_ws_plus_regex = false;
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
    } else if (key_eq(key, klen, "clean_text")) {
      if (!json_parse_bool(c, &clean_text_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "handle_chinese_chars")) {
      if (!json_parse_bool(c, &handle_chinese_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "lowercase")) {
      if (!json_parse_bool(c, &lowercase_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "strip_accents")) {
      if (!json_try_consume_null(c)) {
        if (!json_parse_bool(c, &strip_accents_val)) {
          free(str_arena.data);
          return false;
        }
        strip_accents_set = true;
      }
    } else if (key_eq(key, klen, "strip_left")) {
      if (!json_parse_bool(c, &strip_left_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "strip_right")) {
      if (!json_parse_bool(c, &strip_right_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "cleanup")) {
      if (!json_parse_bool(c, &cleanup_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "start")) {
      if (!json_parse_u32(c, &strip_start_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "stop")) {
      if (!json_parse_u32(c, &strip_stop_val)) {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "prefix")) {
      if (!json_parse_string(c, &str_arena, &pfx_off, &pfx_len)) {
        free(str_arena.data);
        return false;
      }
      pfx_set = true;
    } else if (key_eq(key, klen, "suffix")) {
      if (!json_parse_string(c, &str_arena, &sfx_off, &sfx_len)) {
        free(str_arena.data);
        return false;
      }
      sfx_set = true;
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
      bool is_content = key_eq(key, klen, "content");
      if (key_eq(key, klen, "replacement")) replacement_set = true;
      if (is_content) content_field_set = true;
      json_skip_ws(c);
      if (c->pos < c->len && c->buf[c->pos] == '"') {
        size_t off = 0U, slen = 0U;
        if (!json_parse_string(c, &str_arena, &off, &slen)) {
          free(str_arena.data);
          return false;
        }
        const uint8_t *rp = arena_slice_ptr(&str_arena, off);
        bool is_meta = slice_eq_cstr(rp, slen, "\xE2\x96\x81");
        if (key_eq(key, klen, "prepend")) has_meta_prepend = is_meta;
        if (key_eq(key, klen, "replacement")) has_meta_replacement = is_meta;
        if (is_content) {
          content_off = off;
          content_len = slen;
          if (slen == 1U && rp[0] == ' ') {
            has_space_content = true;
          }
        }
      } else {
        free(str_arena.data);
        return false;
      }
    } else if (key_eq(key, klen, "pattern")) {
      if (pattern_set) {
        free(str_arena.data);
        return false;
      }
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
              const uint8_t *rxp = arena_slice_ptr(&str_arena, regex_off);
              if (slice_eq_cstr(rxp, regex_len, "\\s+")) {
                has_ws_plus_regex = true;
              }
            } else if (key_eq(pkey, pklen, "String")) {
              size_t soff = 0U, slen = 0U;
              if (!json_parse_string(c, &str_arena, &soff, &slen)) {
                free(str_arena.data);
                return false;
              }
              const uint8_t *sp = arena_slice_ptr(&str_arena, soff);
              if (slen == 1U && sp[0] == ' ') {
                has_space_pattern = true;
              } else if (slen == 3U && sp[0] == 0xE2U && sp[1] == 0x96U && sp[2] == 0x81U) {
                has_meta_pattern = true;
              }
            } else {
              free(str_arena.data);
              return false;
            }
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
    if (key_eq(node_type, node_type_len, "NFC")) {
      node_ok = push_norm_step(st, PTOK_NORM_OP_NFC);
    } else if (key_eq(node_type, node_type_len, "NFD")) {
      node_ok = push_norm_step(st, PTOK_NORM_OP_NFD);
    } else if (key_eq(node_type, node_type_len, "NFKC")) {
      node_ok = push_norm_step(st, PTOK_NORM_OP_NFKC);
    } else if (key_eq(node_type, node_type_len, "NFKD")) {
      node_ok = push_norm_step(st, PTOK_NORM_OP_NFKD);
    } else if (key_eq(node_type, node_type_len, "Lowercase")) {
      node_ok = push_norm_step(st, PTOK_NORM_OP_LOWERCASE);
    } else if (key_eq(node_type, node_type_len, "StripAccents")) {
      node_ok = push_norm_step(st, PTOK_NORM_OP_STRIP_ACCENTS);
    } else if (key_eq(node_type, node_type_len, "BertNormalizer")) {
      bool ok = true;
      if (clean_text_val && !push_norm_step(st, PTOK_NORM_OP_BERT_CLEAN)) ok = false;
      if (ok && handle_chinese_val && !push_norm_step(st, PTOK_NORM_OP_BERT_CHINESE)) ok = false;
      bool do_strip = strip_accents_set ? strip_accents_val : lowercase_val;
      if (ok && do_strip) {
        if (!push_norm_step(st, PTOK_NORM_OP_NFD) ||
            !push_norm_step(st, PTOK_NORM_OP_STRIP_ACCENTS)) {
          ok = false;
        }
      }
      if (ok && lowercase_val && !push_norm_step(st, PTOK_NORM_OP_LOWERCASE)) ok = false;
      node_ok = ok;
    } else if (key_eq(node_type, node_type_len, "Strip")) {
      bool ok = true;
      if (strip_left_val && !push_norm_step(st, PTOK_NORM_OP_STRIP_LEFT)) ok = false;
      if (ok && strip_right_val && !push_norm_step(st, PTOK_NORM_OP_STRIP_RIGHT)) ok = false;
      node_ok = ok;
    } else if (key_eq(node_type, node_type_len, "Prepend") &&
               has_meta_prepend) {
      node_ok = push_norm_step(st, PTOK_NORM_OP_PREPEND_META);
    } else if (key_eq(node_type, node_type_len, "Replace") &&
               pattern_set && content_field_set) {
      if (has_space_pattern &&
          slice_eq_cstr(arena_slice_ptr(&str_arena, content_off), content_len, "\xE2\x96\x81")) {
        node_ok = push_norm_step(st, PTOK_NORM_OP_REPLACE_SPACE_META);
        st->root_space_replace = c->depth == 0U && !saw_children_array;
      } else if (has_ws_plus_regex && has_space_content) {
        node_ok = push_norm_step(st, PTOK_NORM_OP_WS_COLLAPSE);
      }
    }
  } else if (section_kind == 1) { /* pre_tokenizer */
    if (key_eq(node_type, node_type_len, "ByteLevel")) {
      bool aps = add_prefix_space_set ? add_prefix_space : true;
      bool urx = use_regex_set ? use_regex : true;
      bool after_split = (st->saw_split_pretok || st->saw_individual_digits);
      bool ok_after = !after_split || (!aps && (!urx || st->profile == PTOK_PROFILE_CLIP));
      if (!st->saw_byte_level_pretok && !st->saw_metaspace && ok_after) {
        st->saw_byte_level_pretok = true;
        st->pretok_bl_add_prefix_space = aps;
        if (!st->profile_set) {
          st->profile = urx ? PTOK_PROFILE_R50K : PTOK_PROFILE_RAW;
          st->profile_set = true;
        }
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "BertPreTokenizer")) {
      if (!st->profile_set && !st->saw_split_pretok && !st->saw_byte_level_pretok &&
          !st->saw_metaspace && !st->saw_individual_digits) {
        st->profile = PTOK_PROFILE_BERT;
        st->profile_set = true;
        st->saw_split_pretok = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "WhitespaceSplit")) {
      if (!st->profile_set && !st->saw_split_pretok && !st->saw_byte_level_pretok &&
          !st->saw_metaspace && !st->saw_individual_digits) {
        st->profile = PTOK_PROFILE_WHITESPACE_SPLIT;
        st->profile_set = true;
        st->saw_split_pretok = true;
        st->saw_whitespace_split_pretok = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Punctuation")) {
      if (st->saw_whitespace_split_pretok && st->profile == PTOK_PROFILE_WHITESPACE_SPLIT &&
          !st->saw_byte_level_pretok &&
          (!behavior_set || key_eq(behavior_str, behavior_len, "Isolated"))) {
        st->profile = PTOK_PROFILE_BERT;
        st->saw_whitespace_split_pretok = false;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Whitespace")) {
      if (!st->profile_set && !st->saw_split_pretok && !st->saw_byte_level_pretok &&
          !st->saw_metaspace && !st->saw_individual_digits) {
        st->profile = PTOK_PROFILE_WHITESPACE;
        st->profile_set = true;
        st->saw_split_pretok = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Digits")) {
      if (!st->saw_individual_digits &&
          (!individual_digits_set || individual_digits) &&
          !st->saw_byte_level_pretok && !st->saw_metaspace) {
        st->saw_individual_digits = true;
        if (st->profile_set && st->profile == PTOK_PROFILE_LLAMA3) {
          st->profile = PTOK_PROFILE_QWEN2;
          node_ok = true;
        } else if (st->profile_set && st->profile != PTOK_PROFILE_QWEN2) {
          node_ok = false;
        } else {
          node_ok = true;
        }
      }
    } else if (key_eq(node_type, node_type_len, "Split") &&
               c->depth == 0U && !saw_children_array && has_space_pattern &&
               invert_set && !invert_val &&
               behavior_set && key_eq(behavior_str, behavior_len, "MergedWithPrevious")) {
      st->saw_space_merged_previous_split = true;
      node_ok = true;
    } else if (key_eq(node_type, node_type_len, "Split") && has_regex) {
      if (!st->saw_split_pretok && !st->saw_byte_level_pretok && !st->saw_metaspace) {
        const uint8_t *rx = arena_slice_ptr(&str_arena, regex_off);
        if ((!invert_set || !invert_val) &&
            (!behavior_set || key_eq(behavior_str, behavior_len, "Isolated"))) {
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
        } else if (invert_set && invert_val &&
                   behavior_set && key_eq(behavior_str, behavior_len, "Removed") &&
                   !st->saw_individual_digits) {
          if (slice_eq_cstr(rx, regex_len, "'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+")) {
            st->profile = PTOK_PROFILE_CLIP;
            st->profile_set = true;
            st->saw_split_pretok = true;
            node_ok = true;
          } else if (slice_eq_cstr(
                       rx, regex_len,
                       "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+")) {
            st->profile = PTOK_PROFILE_CLIP;
            st->profile_set = true;
            st->saw_split_pretok = true;
            st->clip_needs_sot_eot_added = true;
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
  } else if (section_kind == 2 && !st->saw_strip_decoder) { /* decoder */
    if (key_eq(node_type, node_type_len, "ByteLevel")) {
      if (!st->saw_byte_level_decoder && !st->saw_byte_fallback_decoder &&
          !st->saw_metaspace_decoder && !st->saw_fuse_decoder &&
          !st->dec_has_wp && !st->dec_has_bpe_sfx) {
        st->saw_byte_level_decoder = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "ByteFallback")) {
      /* `ByteFallback` precedes `Metaspace` (except Llama-2 `Replace("▁"," ")` before `ByteFallback`) and `Fuse` */
      if (!st->saw_byte_fallback_decoder &&
          (!st->saw_metaspace_decoder || st->saw_replace_meta_before_bf) &&
          !st->saw_byte_level_decoder && !st->saw_fuse_decoder &&
          !st->dec_has_wp && !st->dec_has_bpe_sfx) {
        st->saw_byte_fallback_decoder = true;
        if (st->saw_replace_meta_before_bf) {
          st->v3_dec_flags |= PTOK_V3_DEC_META_BEFORE_BF;
        }
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Fuse")) {
      if (!st->saw_byte_level_decoder && !st->saw_fuse_decoder) {
        st->saw_fuse_decoder = true;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Replace")) {
      if (pattern_set && has_meta_pattern && content_field_set && has_space_content &&
          !st->saw_metaspace_decoder && !st->saw_byte_level_decoder && !st->saw_fuse_decoder &&
          !st->dec_has_wp && !st->dec_has_bpe_sfx) {
        st->saw_metaspace_decoder = true;
        st->decoder_strip_meta = false;
        if (!st->saw_byte_fallback_decoder) {
          st->saw_replace_meta_before_bf = true;
        }
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Strip")) {
      const uint8_t *cp_str = arena_slice_ptr(&str_arena, content_off);
      if (st->saw_fuse_decoder &&
          !st->saw_byte_level_decoder &&
          content_field_set && content_len == 1U && cp_str[0] < 0x80U &&
          strip_start_val <= 255U && strip_stop_val <= 255U) {
        st->saw_strip_decoder = true;
        st->v3_dec_flags |= PTOK_V3_DEC_STRIP;
        st->dec_strip_byte = cp_str[0];
        st->dec_strip_start = (uint8_t)strip_start_val;
        st->dec_strip_stop = (uint8_t)strip_stop_val;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "WordPiece")) {
      const uint8_t *pp = pfx_set ? arena_slice_ptr(&str_arena, pfx_off) : (const uint8_t *)"##";
      size_t pl = pfx_set ? pfx_len : 2U;
      if (!st->saw_byte_level_decoder && !st->saw_byte_fallback_decoder &&
          !st->saw_metaspace_decoder && !st->saw_fuse_decoder &&
          !st->dec_has_wp && !st->dec_has_bpe_sfx && pl <= PTOK_MAX_AFFIX_BYTES) {
        st->dec_has_wp = true;
        st->dec_cont_prefix_len = (uint8_t)pl;
        if (pl > 0U) {
          memcpy(st->dec_cont_prefix, pp, pl);
        }
        st->v3_dec_flags |= PTOK_V3_DEC_WORDPIECE | (cleanup_val ? PTOK_V3_DEC_WP_CLEANUP : 0U);
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "BPEDecoder")) {
      const uint8_t *sp = sfx_set ? arena_slice_ptr(&str_arena, sfx_off) : (const uint8_t *)"</w>";
      size_t sl = sfx_set ? sfx_len : 4U;
      if (!st->saw_byte_level_decoder && !st->saw_byte_fallback_decoder &&
          !st->saw_metaspace_decoder && !st->saw_fuse_decoder &&
          !st->dec_has_wp && !st->dec_has_bpe_sfx && sl >= 1U && sl <= PTOK_MAX_AFFIX_BYTES) {
        st->dec_has_bpe_sfx = true;
        st->dec_bpe_suffix_len = (uint8_t)sl;
        memcpy(st->dec_bpe_suffix, sp, sl);
        st->v3_dec_flags |= PTOK_V3_DEC_BPE_SUFFIX;
        node_ok = true;
      }
    } else if (key_eq(node_type, node_type_len, "Metaspace")) {
      if (!st->saw_metaspace_decoder && !st->saw_byte_level_decoder && !st->saw_fuse_decoder &&
          !st->dec_has_wp && !st->dec_has_bpe_sfx &&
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
  bool normalized;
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

/* Decode an `AddedToken` under `ByteLevel` decoder: matching HuggingFace `ByteLevel::decode_chain`,
   conversion is ALL-OR-NOTHING per token — if every codepoint maps to a GPT-2 byte (`33..323`),
   emit those raw bytes; if ANY codepoint is outside the GPT-2 byte map (e.g. `"Ġ🚀"`), keep the
   entire UTF-8 token string verbatim. */
static bool decode_gpt2_bytelevel_added_str(
  byte_arena_t *arena,
  size_t src_off,
  size_t src_len,
  size_t *out_off,
  size_t *out_len
) {
  size_t start = arena->len;
  size_t pos = 0U;
  while (pos < src_len) {
    uint32_t cp = 0U;
    uint8_t st = PtokWire_utf8_decode_step(
      arena->data + src_off, (uint32_t)src_len, (uint32_t)pos, &cp);
    if (st == 0U) {
      arena->len = start;
      *out_off = src_off;
      *out_len = src_len;
      return true;
    }
    uint32_t mapped = PtokWire_gpt2_cp_to_byte(cp);
    if (mapped >= 256U) {
      arena->len = start;
      *out_off = src_off;
      *out_len = src_len;
      return true;
    }
    if (!arena_push_byte(arena, (uint8_t)mapped)) {
      arena->len = start;
      return false;
    }
    pos += (size_t)st;
  }
  *out_off = start;
  *out_len = arena->len - start;
  return *out_len > 0U;
}

static void compose_post_affixes(
  hf_parse_state_t *st,
  const uint32_t *pre,
  size_t n_pre,
  const uint32_t *suf,
  size_t n_suf
) {
  if (st->post_unsupported) {
    return;
  }
  if ((size_t)st->post_n_prefix + n_pre > PTOK_MAX_POST_IDS ||
      (size_t)st->post_n_suffix + n_suf > PTOK_MAX_POST_IDS) {
    st->post_unsupported = true;
    st->post_n_prefix = 0U;
    st->post_n_suffix = 0U;
    return;
  }
  if (n_pre > 0U) {
    memmove(st->post_prefix_ids + n_pre, st->post_prefix_ids, (size_t)st->post_n_prefix * sizeof(uint32_t));
    memcpy(st->post_prefix_ids, pre, n_pre * sizeof(uint32_t));
    st->post_n_prefix = (uint8_t)((size_t)st->post_n_prefix + n_pre);
  }
  if (n_suf > 0U) {
    memcpy(st->post_suffix_ids + st->post_n_suffix, suf, n_suf * sizeof(uint32_t));
    st->post_n_suffix = (uint8_t)((size_t)st->post_n_suffix + n_suf);
  }
}

static bool parse_post_str_id_pair(json_cursor_t *c, uint32_t *out_id) {
  if (!json_consume_char(c, '[')) return false;
  size_t off = 0U, slen = 0U;
  if (!json_parse_string(c, NULL, &off, &slen)) return false;
  if (!json_consume_char(c, ',')) return false;
  if (!json_parse_u32(c, out_id)) return false;
  return json_consume_char(c, ']');
}

typedef struct tmpl_single_item {
  bool is_seq;
  size_t id_off;
  size_t id_len;
} tmpl_single_item_t;

typedef struct tmpl_spec_entry {
  size_t key_off;
  size_t key_len;
  uint32_t ids[PTOK_MAX_POST_IDS];
  size_t n_ids;
  bool overflow;
} tmpl_spec_entry_t;

static bool parse_tmpl_single_array(
  json_cursor_t *c,
  byte_arena_t *arena,
  tmpl_single_item_t *items,
  size_t *out_n,
  bool *out_unsupported
) {
  *out_n = 0U;
  if (!json_consume_char(c, '[')) return false;
  if (json_consume_char(c, ']')) return true;
  for (;;) {
    if (!json_consume_char(c, '{')) return false;
    char outer_k[24] = {0};
    size_t outer_klen = 0U;
    if (!json_parse_key_small(c, outer_k, sizeof(outer_k), &outer_klen)) return false;
    bool is_seq = key_eq(outer_k, outer_klen, "Sequence");
    bool is_sp = key_eq(outer_k, outer_klen, "SpecialToken");
    if (!is_seq && !is_sp) {
      *out_unsupported = true;
      if (!json_skip_value(c)) return false;
    } else {
      if (!json_consume_char(c, '{')) return false;
      size_t id_off = 0U, id_len = 0U;
      bool got_id = false;
      if (!json_consume_char(c, '}')) {
        for (;;) {
          char ik[24] = {0};
          size_t iklen = 0U;
          if (!json_parse_key_small(c, ik, sizeof(ik), &iklen)) return false;
          if (key_eq(ik, iklen, "id")) {
            if (!json_parse_string(c, arena, &id_off, &id_len)) return false;
            got_id = true;
          } else {
            if (!json_skip_value(c)) return false;
          }
          if (json_consume_char(c, ',')) continue;
          if (json_consume_char(c, '}')) break;
          return false;
        }
      }
      if (!got_id || *out_n >= 16U) {
        *out_unsupported = true;
      } else {
        if (is_seq && !(slice_eq_cstr(arena_slice_ptr(arena, id_off), id_len, "A") ||
                        slice_eq_cstr(arena_slice_ptr(arena, id_off), id_len, "0"))) {
          *out_unsupported = true;
        }
        items[*out_n].is_seq = is_seq;
        items[*out_n].id_off = id_off;
        items[*out_n].id_len = id_len;
        (*out_n)++;
      }
    }
    if (!json_consume_char(c, '}')) return false;
    if (json_consume_char(c, ',')) continue;
    if (json_consume_char(c, ']')) return true;
    return false;
  }
}

static bool parse_tmpl_special_map(
  json_cursor_t *c,
  byte_arena_t *arena,
  tmpl_spec_entry_t *specs,
  size_t *out_n,
  bool *out_unsupported
) {
  *out_n = 0U;
  if (!json_consume_char(c, '{')) return false;
  if (json_consume_char(c, '}')) return true;
  for (;;) {
    size_t koff = 0U, klen = 0U;
    if (!json_parse_string(c, arena, &koff, &klen)) return false;
    if (!json_consume_char(c, ':')) return false;
    if (!json_consume_char(c, '{')) return false;
    tmpl_spec_entry_t ent;
    memset(&ent, 0, sizeof(ent));
    ent.key_off = koff;
    ent.key_len = klen;
    if (!json_consume_char(c, '}')) {
      for (;;) {
        char fk[24] = {0};
        size_t fklen = 0U;
        if (!json_parse_key_small(c, fk, sizeof(fk), &fklen)) return false;
        if (key_eq(fk, fklen, "ids")) {
          if (!json_consume_char(c, '[')) return false;
          if (!json_consume_char(c, ']')) {
            for (;;) {
              uint32_t v = 0U;
              if (!json_parse_u32(c, &v)) return false;
              if (ent.n_ids < PTOK_MAX_POST_IDS) {
                ent.ids[ent.n_ids++] = v;
              } else {
                ent.overflow = true;
              }
              if (json_consume_char(c, ',')) continue;
              if (json_consume_char(c, ']')) break;
              return false;
            }
          }
        } else {
          if (!json_skip_value(c)) return false;
        }
        if (json_consume_char(c, ',')) continue;
        if (json_consume_char(c, '}')) break;
        return false;
      }
    }
    if (*out_n < 32U) {
      specs[(*out_n)++] = ent;
    } else {
      *out_unsupported = true;
    }
    if (json_consume_char(c, ',')) continue;
    if (json_consume_char(c, '}')) return true;
    return false;
  }
}

static bool inspect_post_processor_node(json_cursor_t *c, hf_parse_state_t *st) {
  if (c->depth >= PTOK_JSON_MAX_DEPTH) {
    return false;
  }
  if (json_try_consume_null(c)) {
    return true;
  }
  if (!json_consume_char(c, '{')) {
    return false;
  }
  c->depth++;
  if (json_consume_char(c, '}')) {
    c->depth--;
    st->post_unsupported = true;
    return true;
  }

  char ptype[32] = {0};
  size_t ptype_len = 0U;
  uint32_t cls_id = 0U, sep_id = 0U;
  bool has_cls = false, has_sep = false;
  byte_arena_t t_arena = {NULL, 0U, 0U};
  tmpl_single_item_t single_items[16];
  size_t n_single = 0U;
  bool has_single = false;
  tmpl_spec_entry_t spec_map[32];
  size_t n_spec_map = 0U;
  bool tmpl_bad = false;
  bool saw_processors = false;

  for (;;) {
    char key[32] = {0};
    size_t klen = 0U;
    if (!json_parse_key_small(c, key, sizeof(key), &klen)) {
      free(t_arena.data);
      return false;
    }
    bool fok = true;
    if (key_eq(key, klen, "type")) {
      byte_arena_t kt = {NULL, 0U, 0U};
      size_t off = 0U, slen = 0U;
      fok = json_parse_string(c, &kt, &off, &slen);
      if (fok && slen < sizeof(ptype)) {
        copy_arena_slice(ptype, &kt, off, slen);
        ptype[slen] = '\0';
        ptype_len = slen;
      }
      free(kt.data);
    } else if (key_eq(key, klen, "processors")) {
      saw_processors = true;
      if (!json_consume_char(c, '[')) {
        fok = false;
      } else if (!json_consume_char(c, ']')) {
        for (;;) {
          if (!inspect_post_processor_node(c, st)) {
            fok = false;
            break;
          }
          if (json_consume_char(c, ',')) continue;
          if (json_consume_char(c, ']')) break;
          fok = false;
          break;
        }
      }
    } else if (key_eq(key, klen, "cls")) {
      fok = parse_post_str_id_pair(c, &cls_id);
      if (fok) has_cls = true;
    } else if (key_eq(key, klen, "sep")) {
      fok = parse_post_str_id_pair(c, &sep_id);
      if (fok) has_sep = true;
    } else if (key_eq(key, klen, "single")) {
      has_single = true;
      fok = parse_tmpl_single_array(c, &t_arena, single_items, &n_single, &tmpl_bad);
    } else if (key_eq(key, klen, "special_tokens")) {
      fok = parse_tmpl_special_map(c, &t_arena, spec_map, &n_spec_map, &tmpl_bad);
    } else {
      fok = json_skip_value(c);
    }
    if (!fok) {
      free(t_arena.data);
      return false;
    }
    if (json_consume_char(c, ',')) continue;
    if (json_consume_char(c, '}')) break;
    free(t_arena.data);
    return false;
  }
  c->depth--;

  if (key_eq(ptype, ptype_len, "ByteLevel")) {
    /* Offset trimming only; token IDs are unchanged */
  } else if (key_eq(ptype, ptype_len, "Sequence")) {
    if (!saw_processors) {
      st->post_unsupported = true;
    }
  } else if (key_eq(ptype, ptype_len, "BertProcessing") ||
             key_eq(ptype, ptype_len, "RobertaProcessing")) {
    if (has_cls && has_sep) {
      compose_post_affixes(st, &cls_id, 1U, &sep_id, 1U);
    } else {
      st->post_unsupported = true;
    }
  } else if (key_eq(ptype, ptype_len, "TemplateProcessing")) {
    if (!has_single || tmpl_bad) {
      st->post_unsupported = true;
    } else {
      uint32_t lpre[PTOK_MAX_POST_IDS];
      uint32_t lsuf[PTOK_MAX_POST_IDS];
      size_t npre = 0U, nsuf = 0U, nseq = 0U;
      bool ok = true;
      for (size_t i = 0U; i < n_single && ok; i++) {
        if (single_items[i].is_seq) {
          nseq++;
          if (nseq > 1U) ok = false;
          continue;
        }
        const uint8_t *want_k = arena_slice_ptr(&t_arena, single_items[i].id_off);
        size_t want_klen = single_items[i].id_len;
        const tmpl_spec_entry_t *found = NULL;
        for (size_t m = 0U; m < n_spec_map; m++) {
          if (spec_map[m].key_len == want_klen &&
              memcmp(arena_slice_ptr(&t_arena, spec_map[m].key_off), want_k, want_klen) == 0) {
            found = &spec_map[m];
            break;
          }
        }
        if (found == NULL || found->overflow || found->n_ids == 0U) {
          ok = false;
          break;
        }
        if (nseq == 0U) {
          if (npre + found->n_ids > PTOK_MAX_POST_IDS) {
            ok = false;
            break;
          }
          memcpy(lpre + npre, found->ids, found->n_ids * sizeof(uint32_t));
          npre += found->n_ids;
        } else {
          if (nsuf + found->n_ids > PTOK_MAX_POST_IDS) {
            ok = false;
            break;
          }
          memcpy(lsuf + nsuf, found->ids, found->n_ids * sizeof(uint32_t));
          nsuf += found->n_ids;
        }
      }
      if (!ok || nseq != 1U) {
        st->post_unsupported = true;
      } else {
        compose_post_affixes(st, lpre, npre, lsuf, nsuf);
      }
    }
  } else {
    st->post_unsupported = true;
  }

  free(t_arena.data);
  return true;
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

/* Hugging Face `tokenizers` 0.23.3 ignores the `id` written for an added token: a token whose
   content is in the model vocabulary takes that ID, and any other token takes the next ID after
   the vocabulary size (or after the largest ID assigned so far, if that is larger). A file whose
   IDs disagree with this rule, or whose assigned IDs land on a model vocabulary ID, gives
   different IDs in `tokenizers` than the file states, so it is rejected. */
static bool added_ids_match_hf_assignment(
  const raw_added_tok_t *added,
  size_t n_added,
  const raw_vocab_entry_t *raw_vocab,
  size_t n_raw_vocab,
  const temp_str_slot_t *temp_idx,
  size_t temp_cap,
  const uint8_t *str_blob
) {
  uint32_t max_vocab_id = 0U;
  for (size_t i = 0U; i < n_raw_vocab; i++) {
    if (raw_vocab[i].token_id > max_vocab_id) max_vocab_id = raw_vocab[i].token_id;
  }
  bool have_new = false;
  uint32_t max_new = 0U;
  for (size_t a = 0U; a < n_added; a++) {
    const uint8_t *content = str_blob + added[a].off;
    size_t clen = (size_t)added[a].len;
    uint32_t vocab_id = 0U;
    if (temp_index_lookup(temp_idx, temp_cap, str_blob, content, clen, &vocab_id)) {
      if (added[a].token_id != vocab_id) return false;
      continue;
    }
    bool seen = false;
    for (size_t prev = 0U; prev < a; prev++) {
      if ((size_t)added[prev].len == clen && memcmp(str_blob + added[prev].off, content, clen) == 0) {
        if (added[a].token_id != added[prev].token_id) return false;
        seen = true;
        break;
      }
    }
    if (seen) continue;
    uint32_t want = (uint32_t)n_raw_vocab;
    if (have_new && max_new >= want) want = max_new + 1U;
    if (added[a].token_id != want) return false;
    if (n_raw_vocab > 0U && want <= max_vocab_id) {
      for (size_t i = 0U; i < n_raw_vocab; i++) {
        if (raw_vocab[i].token_id == want) return false;
      }
    }
    have_new = true;
    max_new = want;
  }
  return true;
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
    bool normalized_val = false;
    bool normalized_set = false;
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
        } else if (key_eq(key, klen, "normalized")) {
          if (!json_parse_bool(c, &normalized_val)) return false;
          normalized_set = true;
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
    bool eff_norm = normalized_set ? normalized_val : (!is_special);
    /* Fail-close on boundary-modifying flags (`single_word`, `lstrip`, `rstrip`) or
       `special: true, normalized: true`. */
    if (!has_id || !has_content || (is_special && eff_norm) ||
        single_word || lstrip || rstrip ||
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
    (*io_added)[*io_n_added].normalized = eff_norm;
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
        st->model_explicit_type = true;
      } else if (tlen == 7U && memcmp(tp, "Unigram", 7U) == 0) {
        st->model_kind = PTOK_MODEL_UNIGRAM;
        st->model_explicit_type = true;
      } else if (tlen == 9U && memcmp(tp, "WordPiece", 9U) == 0) {
        st->model_kind = PTOK_MODEL_WORDPIECE;
        st->model_explicit_type = true;
      } else {
        return false;
      }
    } else if (key_eq(key, klen, "max_input_chars_per_word")) {
      uint32_t mchars = 0U;
      if (!json_parse_u32(c, &mchars) || mchars == 0U || mchars > 65536U) {
        return false;
      }
      st->wp_max_chars = mchars;
      st->wp_max_chars_set = true;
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
    } else if (key_eq(key, klen, "continuing_subword_prefix")) {
      st->cont_prefix_set = true;
      if (json_try_consume_null(c)) {
        st->cont_prefix_len = 0U;
        st->cont_prefix_null = true;
      } else {
        size_t pfx_off = 0U, pfx_len = 0U;
        if (!json_parse_string(c, raw_str_arena, &pfx_off, &pfx_len) ||
            pfx_len > PTOK_MAX_AFFIX_BYTES) {
          return false;
        }
        st->cont_prefix_len = (uint8_t)pfx_len;
        if (pfx_len > 0U) {
          memcpy(st->cont_prefix, arena_slice_ptr(raw_str_arena, pfx_off), pfx_len);
        }
      }
    } else if (key_eq(key, klen, "end_of_word_suffix")) {
      if (json_try_consume_null(c)) {
        st->end_suffix_len = 0U;
      } else {
        size_t sfx_off = 0U, sfx_len = 0U;
        if (!json_parse_string(c, raw_str_arena, &sfx_off, &sfx_len) ||
            sfx_len > PTOK_MAX_AFFIX_BYTES) {
          return false;
        }
        st->end_suffix_len = (uint8_t)sfx_len;
        if (sfx_len > 0U) {
          memcpy(st->end_suffix, arena_slice_ptr(raw_str_arena, sfx_off), sfx_len);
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
          st->has_unk_tok_str = true;
        } else {
          return false;
        }
      }
    } else if (key_eq(key, klen, "vocab")) {
      json_skip_ws(c);
      if (c->pos >= c->len) return false;
      if (c->buf[c->pos] == '{') {
        /* BPE `"vocab": { "<tok>": <id>, ... }` */
        if (!st->model_explicit_type) st->model_kind = PTOK_MODEL_BPE_PAIRS;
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
        if (!st->model_explicit_type) st->model_kind = PTOK_MODEL_UNIGRAM;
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
      st->saw_merges_key = true;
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

#if defined(__clang__) && !defined(C2PULSE)
__attribute__((minsize))
#endif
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
  bool saw_normalizer_field = false;
  bool saw_pre_tokenizer_field = false;
  bool saw_decoder_object = false;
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
          field_ok = !saw_normalizer_field && inspect_pipeline_node(&cur, &st, 0);
          saw_normalizer_field = true;
        } else if (key_eq(key, klen, "pre_tokenizer")) {
          field_ok = !saw_pre_tokenizer_field && inspect_pipeline_node(&cur, &st, 1);
          saw_pre_tokenizer_field = true;
        } else if (key_eq(key, klen, "decoder")) {
          json_skip_ws(&cur);
          saw_decoder_object = (cur.pos < cur.len && cur.buf[cur.pos] == (uint8_t)'{');
          field_ok = inspect_pipeline_node(&cur, &st, 2);
        } else if (key_eq(key, klen, "post_processor")) {
          field_ok = inspect_post_processor_node(&cur, &st);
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

  /* A `model` without `type` follows HuggingFace `tokenizers` inference. `merges` selects BPE. Without
     `merges`, a string `unk_token`, a string `continuing_subword_prefix`, and `max_input_chars_per_word`
     select WordPiece. Any other map vocabulary would be WordLevel or invalid there, so reject it. */
  if (!st.model_explicit_type && st.model_kind == PTOK_MODEL_BPE_PAIRS && !st.saw_merges_key) {
    if (st.has_unk_tok_str && st.cont_prefix_set && !st.cont_prefix_null && st.wp_max_chars_set) {
      st.model_kind = PTOK_MODEL_WORDPIECE;
    } else {
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  if (st.model_kind == PTOK_MODEL_WORDPIECE) {
    if (!st.cont_prefix_set) {
      st.cont_prefix[0] = '#';
      st.cont_prefix[1] = '#';
      st.cont_prefix_len = 2U;
    }
    if (!st.wp_max_chars_set) {
      st.wp_max_chars = 100U;
    }
    if (n_raw_merges > 0U || st.end_suffix_len > 0U || st.model_byte_fallback) {
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  } else if (st.model_kind == PTOK_MODEL_UNIGRAM) {
    if (st.cont_prefix_len > 0U || st.end_suffix_len > 0U || n_raw_merges > 0U) {
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  /* Finalize profile, ByteLevel, Metaspace, affixes, normalizers, and decoder flags */
  bool is_byte_level = (st.saw_byte_level_pretok || st.saw_byte_level_decoder);
  /* One flag drives ByteLevel on both sides, so a file with ByteLevel on only one side would
     encode or decode differently from Hugging Face; such files are rejected. */
  bool byte_level_one_sided = (st.saw_byte_level_pretok != st.saw_byte_level_decoder);
  if (!saw_decoder_object) {
    st.v3_dec_flags |= PTOK_V3_DEC_JOIN_SPACE;
  }
  bool has_byte_fallback = st.model_byte_fallback;
  bool decode_byte_fallback = st.saw_byte_fallback_decoder;
  ptok_profile_t final_profile = st.profile;
  ptok_metaspace_prepend_t final_prepend = PTOK_METASPACE_NONE;

  if ((st.saw_individual_digits && st.profile != PTOK_PROFILE_QWEN2) ||
      (st.saw_qwen2_nodigit_split && !st.saw_individual_digits) ||
      (is_byte_level && (st.model_byte_fallback || st.saw_byte_fallback_decoder)) ||
      byte_level_one_sided) {
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  /* Verify ByteLevel affixes contain only GPT-2 identity ASCII (`0x21..0x7E`), and verify
     `WordPiece` / `BPEDecoder` decoder affix matches model affix */
  if (is_byte_level) {
    for (uint8_t k = 0U; k < st.cont_prefix_len; k++) {
      if (st.cont_prefix[k] < 0x21U || st.cont_prefix[k] > 0x7EU) {
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }
    for (uint8_t k = 0U; k < st.end_suffix_len; k++) {
      if (st.end_suffix[k] < 0x21U || st.end_suffix[k] > 0x7EU) {
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }
  }
  if ((st.dec_has_wp &&
       (st.dec_cont_prefix_len != st.cont_prefix_len ||
        (st.cont_prefix_len > 0U &&
         memcmp(st.dec_cont_prefix, st.cont_prefix, (size_t)st.cont_prefix_len) != 0))) ||
      (st.dec_has_bpe_sfx &&
       (st.dec_bpe_suffix_len != st.end_suffix_len ||
        (st.end_suffix_len > 0U &&
         memcmp(st.dec_bpe_suffix, st.end_suffix, (size_t)st.end_suffix_len) != 0)))) {
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  bool has_normalized_nonspecial = false;
  for (size_t a = 0U; a < n_added; a++) {
    if (!added[a].is_special && added[a].normalized) {
      has_normalized_nonspecial = true;
    }
  }
  bool fold_space_replace = !st.profile_set && !is_byte_level && !has_normalized_nonspecial &&
    st.n_norm_steps == 1U && st.norm_steps[0] == PTOK_NORM_OP_REPLACE_SPACE_META;
  /* The Gemma 2 splitter cannot match: its literal space was replaced by normalization.
     Check the complete pipeline so the result is independent of the order of JSON keys. */
  if (st.saw_space_merged_previous_split && (!st.root_space_replace || !fold_space_replace)) {
    free(raw_str_arena.data);
    free(added);
    free(raw_vocab);
    free(raw_merges);
    return PTOK_ERR_CORRUPT_VOCAB;
  }
  uint8_t eff_norm_steps[PTOK_MAX_NORM_STEPS];
  memset(eff_norm_steps, 0, sizeof(eff_norm_steps));
  if (st.saw_metaspace) {
    final_profile = st.metaspace_split ? PTOK_PROFILE_METASPACE_SPLIT : PTOK_PROFILE_METASPACE_NOSPLIT;
    final_prepend = st.metaspace_prepend;
    memcpy(eff_norm_steps, st.norm_steps, st.n_norm_steps);
  } else if (fold_space_replace) {
    final_profile = PTOK_PROFILE_METASPACE_NOSPLIT;
    final_prepend = PTOK_METASPACE_NONE;
  } else if (!st.profile_set && !is_byte_level &&
             st.n_norm_steps == 2U &&
             st.norm_steps[0] == PTOK_NORM_OP_PREPEND_META &&
             st.norm_steps[1] == PTOK_NORM_OP_REPLACE_SPACE_META &&
             !has_normalized_nonspecial) {
    /* Folding the normalizer into the profile skips normalizing added-token content, which
       Hugging Face matches in normalized form, so it is only done without such tokens. */
    final_profile = PTOK_PROFILE_METASPACE_NOSPLIT;
    final_prepend = PTOK_METASPACE_UNCONDITIONAL;
  } else {
    memcpy(eff_norm_steps, st.norm_steps, st.n_norm_steps);
  }

  /* Collect special & non-special `AddedToken` entries */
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
    n_added > 0U ? (ptok_build_spec_t *)calloc(n_added, sizeof(ptok_build_spec_t)) : NULL;
  ptok_build_tok_t *tok_items =
    (ptok_build_tok_t *)calloc(n_raw_vocab + n_added, sizeof(ptok_build_tok_t));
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

  ptok_vocab_t norm_tmp_vocab;
  memset(&norm_tmp_vocab, 0, sizeof(norm_tmp_vocab));
  memcpy(norm_tmp_vocab.norm_steps, eff_norm_steps, PTOK_MAX_NORM_STEPS);

  size_t n_specs = 0U;
  bool has_nonspecial_added = false;
  for (size_t a = 0U; a < n_added; a++) {
    const uint8_t *src_ptr = raw_str_arena.data + added[a].off;
    size_t src_len = (size_t)added[a].len;
    uint8_t *owned_norm = NULL;
    uint8_t akind = added[a].is_special ? 0U : (added[a].normalized ? 2U : 1U);

    if (akind == 2U && eff_norm_steps[0] != PTOK_NORM_OP_NONE) {
      ptok_status_t nst = ptok_normalize_span(
        &norm_tmp_vocab, NULL, src_ptr, src_len, true, &src_ptr, &src_len, &owned_norm);
      if (nst != PTOK_OK) {
        free(owned_norm);
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return nst;
      }
      if (src_len == 0U || src_len > PTOK_MAX_TOKEN_BYTES) {
        free(owned_norm);
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      for (size_t z = 0U; z < src_len; z++) {
        if (src_ptr[z] == 0U) {
          free(owned_norm);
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
    }

    bool dup_exact = false;
    bool dup_conflict = false;
    for (size_t prev = 0U; prev < n_specs; prev++) {
      bool same_id = (spec_items[prev].token_id == added[a].token_id);
      bool same_str = ((size_t)spec_items[prev].len == src_len &&
                       memcmp(blob_arena.data + spec_items[prev].off, src_ptr, src_len) == 0);
      bool same_stage = ((spec_items[prev].added_kind == 2U) == (akind == 2U));
      if (same_id && same_str && spec_items[prev].added_kind == akind) {
        dup_exact = true;
        break;
      }
      if (same_id || (same_str && same_stage)) {
        dup_conflict = true;
        break;
      }
    }
    if (dup_conflict || (!dup_exact && n_specs >= PTOK_MAX_SPECIAL_TOKENS)) {
      free(owned_norm);
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    if (dup_exact) {
      free(owned_norm);
      continue;
    }

    const uint8_t *orig_ptr = raw_str_arena.data + added[a].off;
    size_t orig_len = (size_t)added[a].len;
    size_t boff = blob_arena.len;
    if (!arena_reserve(&blob_arena, src_len)) {
      free(owned_norm);
      free(blob_arena.data);
      free(raw_str_arena.data);
      free(added);
      free(raw_vocab);
      free(raw_merges);
      free(spec_items);
      free(tok_items);
      return PTOK_ERR_OOM;
    }
    memcpy(blob_arena.data + boff, src_ptr, src_len);
    blob_arena.len += src_len;
    free(owned_norm);

    size_t raw_boff = boff;
    size_t raw_blen = src_len;
    if (orig_len != src_len || memcmp(orig_ptr, blob_arena.data + boff, src_len) != 0) {
      raw_boff = blob_arena.len;
      raw_blen = orig_len;
      if (!arena_reserve(&blob_arena, orig_len)) {
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return PTOK_ERR_OOM;
      }
      memcpy(blob_arena.data + raw_boff, orig_ptr, orig_len);
      blob_arena.len += orig_len;
    }

    size_t dec_boff = boff;
    size_t dec_blen = src_len;
    uint8_t sp_fb_byte = 0U;
    if (st.saw_byte_level_decoder) {
      if (!decode_gpt2_bytelevel_added_str(
            &blob_arena, boff, src_len, &dec_boff, &dec_blen)) {
        free(blob_arena.data);
        free(raw_str_arena.data);
        free(added);
        free(raw_vocab);
        free(raw_merges);
        free(spec_items);
        free(tok_items);
        return PTOK_ERR_OOM;
      }
    } else if (!is_byte_level && decode_byte_fallback &&
               ((src_len == 6U &&
                 PtokWire_parse_hex_byte_token((uint8_t *)(blob_arena.data + boff), 6U, &sp_fb_byte)) ||
                (orig_len == 6U &&
                 PtokWire_parse_hex_byte_token((uint8_t *)orig_ptr, 6U, &sp_fb_byte)))) {
      dec_boff = (size_t)sp_fb_byte;
      dec_blen = 1U;
    }

    spec_items[n_specs].off = (uint32_t)boff;
    spec_items[n_specs].len = (uint32_t)src_len;
    spec_items[n_specs].decoded_off = (uint32_t)dec_boff;
    spec_items[n_specs].decoded_len = (uint32_t)dec_blen;
    spec_items[n_specs].raw_off = (uint32_t)raw_boff;
    spec_items[n_specs].raw_len = (uint32_t)raw_blen;
    spec_items[n_specs].token_id = added[a].token_id;
    spec_items[n_specs].added_kind = akind;
    if (akind != 0U) {
      has_nonspecial_added = true;
    }
    n_specs++;
  }

  if (st.clip_needs_sot_eot_added) {
    bool saw_sot = false, saw_eot = false;
    for (size_t s = 0U; s < n_specs; s++) {
      if (spec_items[s].added_kind <= 1U) {
        const uint8_t *sp = blob_arena.data + spec_items[s].off;
        size_t sl = (size_t)spec_items[s].len;
        if (slice_eq_cstr(sp, sl, "<|startoftext|>")) saw_sot = true;
        if (slice_eq_cstr(sp, sl, "<|endoftext|>")) saw_eot = true;
      }
    }
    if (!saw_sot || !saw_eot) {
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
  /* Only Unigram uses a numeric unknown ID. BPE and WordPiece resolve the
     string in the model vocabulary, independently of added tokens. */
  if (st.model_kind != PTOK_MODEL_UNIGRAM) st.model_has_unk_id = false;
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

    size_t surf_off = 0U, surf_len = 0U;
    if (is_byte_level) {
      if (!decode_gpt2_bytelevel_str(
            raw_str_arena.data + raw_vocab[i].raw_off, rlen, &blob_arena, &surf_off, &surf_len)) {
        if (is_spec_id) {
          /* Non-ByteLevel special string duplicated in `model.vocab` — handled by `spec_items` */
          continue;
        }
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

  if (!added_ids_match_hf_assignment(
        added, n_added, raw_vocab, n_raw_vocab, temp_idx, temp_cap, raw_str_arena.data)) {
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

  if (resolved_unk_id == PTOK_RANK_NONE &&
      (st.model_kind == PTOK_MODEL_WORDPIECE || (st.model_kind == PTOK_MODEL_BPE_PAIRS && st.has_unk_tok_str))) {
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
      const uint8_t *rs_eff = rs;
      size_t rl_eff = rl;
      if (st.cont_prefix_len > 0U && rl > (size_t)st.cont_prefix_len &&
          memcmp(rs, st.cont_prefix, (size_t)st.cont_prefix_len) == 0) {
        rs_eff = rs + st.cont_prefix_len;
        rl_eff = rl - (size_t)st.cont_prefix_len;
      }
      if (ll + rl_eff > PTOK_MAX_TOKEN_BYTES) {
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
      memcpy(concat_buf + ll, rs_eff, rl_eff);
      uint32_t lid = 0U, rid = 0U, mid = 0U;
      if (!temp_index_lookup(temp_idx, temp_cap, raw_str_arena.data, ls, ll, &lid) ||
          !temp_index_lookup(temp_idx, temp_cap, raw_str_arena.data, rs, rl, &rid) ||
          !temp_index_lookup(temp_idx, temp_cap, raw_str_arena.data, concat_buf, ll + rl_eff, &mid)) {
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
  desc.wp_max_chars = st.wp_max_chars;
  desc.v3_dec_flags = st.v3_dec_flags;
  memcpy(desc.norm_steps, eff_norm_steps, PTOK_MAX_NORM_STEPS);
  desc.cont_prefix_len = st.cont_prefix_len;
  desc.end_suffix_len = st.end_suffix_len;
  desc.dec_strip_byte = st.dec_strip_byte;
  desc.dec_strip_start = st.dec_strip_start;
  desc.dec_strip_stop = st.dec_strip_stop;
  desc.has_nonspecial_added = has_nonspecial_added;
  if (st.cont_prefix_len > 0U) {
    memcpy(desc.cont_prefix, st.cont_prefix, (size_t)st.cont_prefix_len);
  }
  if (st.end_suffix_len > 0U) {
    memcpy(desc.end_suffix, st.end_suffix, (size_t)st.end_suffix_len);
  }
  /* Verify all referenced post_processor special token IDs exist in the loaded vocabulary */
  if (!st.post_unsupported && (st.post_n_prefix > 0U || st.post_n_suffix > 0U)) {
    bool all_ids_valid = true;
    for (size_t pass = 0U; pass < 2U && all_ids_valid; pass++) {
      const uint32_t *arr = (pass == 0U) ? st.post_prefix_ids : st.post_suffix_ids;
      size_t cnt = (pass == 0U) ? (size_t)st.post_n_prefix : (size_t)st.post_n_suffix;
      for (size_t k = 0U; k < cnt; k++) {
        uint32_t want = arr[k];
        bool found_id = false;
        for (size_t s = 0U; s < n_specs && !found_id; s++) {
          if (spec_items[s].token_id == want) found_id = true;
        }
        for (size_t m = 0U; m < n_mergeables && !found_id; m++) {
          if (tok_items[m].token_id == want) found_id = true;
        }
        if (!found_id) {
          all_ids_valid = false;
          break;
        }
      }
    }
    if (!all_ids_valid) {
      st.post_unsupported = true;
      st.post_n_prefix = 0U;
      st.post_n_suffix = 0U;
    }
  }
  desc.post_unsupported = st.post_unsupported;
  desc.post_n_prefix = st.post_unsupported ? 0U : st.post_n_prefix;
  desc.post_n_suffix = st.post_unsupported ? 0U : st.post_n_suffix;
  if (!st.post_unsupported) {
    memcpy(desc.post_prefix_ids, st.post_prefix_ids, sizeof(desc.post_prefix_ids));
    memcpy(desc.post_suffix_ids, st.post_suffix_ids, sizeof(desc.post_suffix_ids));
  }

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
  FILE *fp = ptok_fopen_utf8(path, "rb");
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
