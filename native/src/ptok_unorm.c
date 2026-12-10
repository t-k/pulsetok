#include "ptok_internal.h"

#ifndef C2PULSE

#include <stdlib.h>
#include <string.h>
#include "ptok_simd.h"

#ifdef PTOK_CBMC
#include <assert.h>
#undef memcpy
#undef memmove
#undef memset
#endif

#ifndef PTOK_CBMC_NO_UNORM
#include "ptok_unorm_table.h"

#define PTOK_HANGUL_SBASE  0xAC00U
#define PTOK_HANGUL_LBASE  0x1100U
#define PTOK_HANGUL_VBASE  0x1161U
#define PTOK_HANGUL_TBASE  0x11A7U
#define PTOK_HANGUL_LCOUNT 19U
#define PTOK_HANGUL_VCOUNT 21U
#define PTOK_HANGUL_TCOUNT 28U
#define PTOK_HANGUL_NCOUNT 588U
#define PTOK_HANGUL_SCOUNT 11172U
#define PTOK_RAW_BYTE_TAG  0xDC000000U

#define ARR_LEN(a) (sizeof(a) / sizeof((a)[0]))

static bool cp_in_ranges(uint32_t cp, const ptok_cp_range_t *rs, size_t n) {
  size_t lo = 0U;
  size_t hi = n;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1U);
    if (cp < rs[mid].lo) {
      hi = mid;
    } else if (cp > rs[mid].hi) {
      lo = mid + 1U;
    } else {
      return true;
    }
  }
  return false;
}

static bool cp_in_u32_list(uint32_t cp, const uint32_t *xs, size_t n) {
  size_t lo = 0U;
  size_t hi = n;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1U);
    if (cp < xs[mid]) {
      hi = mid;
    } else if (cp > xs[mid]) {
      lo = mid + 1U;
    } else {
      return true;
    }
  }
  return false;
}

static bool lookup_u32_table(
  uint32_t cp,
  const uint32_t *keys,
  const uint32_t *vals,
  size_t n,
  uint32_t *out_val
) {
  size_t lo = 0U;
  size_t hi = n;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1U);
    uint32_t k = keys[mid];
    if (cp < k) {
      hi = mid;
    } else if (cp > k) {
      lo = mid + 1U;
    } else {
      *out_val = vals[mid];
      return true;
    }
  }
  return false;
}

static uint8_t lookup_ccc(uint32_t cp) {
  if (cp < 0x0300U || (cp & 0xFF000000U) != 0U) {
    return 0U;
  }
  size_t lo = 0U;
  size_t hi = PTOK_CCC_COUNT;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1U);
    uint32_t k = k_ptok_ccc_keys[mid];
    if (cp < k) {
      hi = mid;
    } else if (cp > k) {
      lo = mid + 1U;
    } else {
      return k_ptok_ccc_vals[mid];
    }
  }
  return 0U;
}

uint8_t ptok_unorm_ccc(uint32_t cp) {
  return lookup_ccc(cp);
}

static bool lookup_primary_comp(uint32_t left_cp, uint32_t right_cp, uint32_t *out_cp) {
  uint64_t key = ((uint64_t)left_cp << 32U) | (uint64_t)right_cp;
  size_t lo = 0U;
  size_t hi = PTOK_COMP_COUNT;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1U);
    uint64_t k = k_ptok_comp_keys[mid];
    if (key < k) {
      hi = mid;
    } else if (key > k) {
      lo = mid + 1U;
    } else {
      *out_cp = k_ptok_comp_vals[mid];
      return true;
    }
  }
  return false;
}

bool ptok_is_rust_ws_cp(uint32_t cp) {
  if (cp < 0x80U) {
    return cp == 0x20U || (cp >= 0x09U && cp <= 0x0DU);
  }
  return cp_in_u32_list(cp, k_ptok_rust_ws_cps, ARR_LEN(k_ptok_rust_ws_cps));
}

bool ptok_is_bert_punct_cp(uint32_t cp) {
  if (cp < 0x80U) {
    return (cp >= 33U && cp <= 47U) ||
           (cp >= 58U && cp <= 64U) ||
           (cp >= 91U && cp <= 96U) ||
           (cp >= 123U && cp <= 126U);
  }
  return cp_in_ranges(cp, k_ptok_bert_punct_ranges, ARR_LEN(k_ptok_bert_punct_ranges));
}

bool ptok_is_ws_word_cp(uint32_t cp) {
  if (cp < 0x80U) {
    return (cp >= 'a' && cp <= 'z') ||
           (cp >= 'A' && cp <= 'Z') ||
           (cp >= '0' && cp <= '9') ||
           cp == '_';
  }
  return cp_in_ranges(cp, k_ptok_ws_word_ranges, ARR_LEN(k_ptok_ws_word_ranges));
}

typedef struct cp_vec {
  uint32_t *data;
  size_t len;
  size_t cap;
  bool owns;
} cp_vec_t;

static bool cp_vec_reserve(cp_vec_t *v, size_t need) {
  if (need <= v->cap) {
    return true;
  }
  if (need > 0x3FFFFFFFU) {
    return false;
  }
  size_t ncap = v->cap < 64U ? 64U : v->cap;
  while (ncap < need) {
    if (ncap > 0x1FFFFFFFU) {
      ncap = need;
      break;
    }
    ncap *= 2U;
  }
  uint32_t *nb = NULL;
  if (v->owns) {
    nb = (uint32_t *)realloc(v->data, ncap * sizeof(uint32_t));
  } else {
    nb = (uint32_t *)malloc(ncap * sizeof(uint32_t));
    if (nb != NULL && v->len > 0U) {
      memcpy(nb, v->data, v->len * sizeof(uint32_t));
    }
  }
  if (nb == NULL) {
    return false;
  }
  v->data = nb;
  v->cap = ncap;
  v->owns = true;
  return true;
}

static inline bool cp_vec_push(cp_vec_t *v, uint32_t cp) {
  if (v->len >= v->cap && !cp_vec_reserve(v, v->len + 1U)) {
    return false;
  }
  v->data[v->len++] = cp;
  return true;
}

static bool canonical_order_in_place(uint32_t *cps, size_t n) {
  size_t i = 0U;
  while (i < n) {
    uint8_t c = lookup_ccc(cps[i]);
    if (c == 0U) {
      i++;
      continue;
    }
    size_t run_start = i;
    i++;
    while (i < n && lookup_ccc(cps[i]) > 0U) {
      i++;
    }
    size_t run_len = i - run_start;
    if (run_len <= 32U) {
      /* Fast L1-resident stable insertion sort for short combining-mark runs */
      for (size_t a = run_start + 1U; a < i; a++) {
        uint32_t key_cp = cps[a];
        uint8_t key_c = lookup_ccc(key_cp);
        size_t b = a;
        while (b > run_start && lookup_ccc(cps[b - 1U]) > key_c) {
          cps[b] = cps[b - 1U];
          b--;
        }
        cps[b] = key_cp;
      }
    } else {
      /* Strictly O(N) stable 256-bucket counting sort for adversarial combining-mark runs */
      uint32_t *tmp = (uint32_t *)malloc(run_len * sizeof(uint32_t));
      if (tmp == NULL) {
        return false;
      }
      uint8_t *cccs = (uint8_t *)malloc(run_len);
      if (cccs == NULL) {
        free(tmp);
        return false;
      }
      size_t counts[256];
      memset(counts, 0, sizeof(counts));
      for (size_t k = 0U; k < run_len; k++) {
        uint8_t kc = lookup_ccc(cps[run_start + k]);
        cccs[k] = kc;
        counts[kc]++;
      }
      size_t pos = 0U;
      for (size_t b = 0U; b < 256U; b++) {
        size_t cnt = counts[b];
        counts[b] = pos;
        pos += cnt;
      }
      for (size_t k = 0U; k < run_len; k++) {
        uint8_t kc = cccs[k];
        tmp[counts[kc]++] = cps[run_start + k];
      }
      memcpy(cps + run_start, tmp, run_len * sizeof(uint32_t));
      free(cccs);
      free(tmp);
    }
  }
  return true;
}

static size_t canonical_compose_in_place(uint32_t *cps, size_t n) {
  if (n == 0U) {
    return 0U;
  }
  size_t out_len = 1U;
  uint8_t c0 = lookup_ccc(cps[0]);
  size_t starter_idx = (c0 == 0U) ? 0U : (size_t)-1;
  uint8_t last_ccc = c0;

  for (size_t i = 1U; i < n; i++) {
    uint32_t ch_cp = cps[i];
    uint8_t ccc = lookup_ccc(ch_cp);
    bool did_compose = false;
    uint32_t composed = 0U;

    if (starter_idx != (size_t)-1 && (last_ccc < ccc || last_ccc == 0U) &&
        (ch_cp & 0xFF000000U) == 0U && (cps[starter_idx] & 0xFF000000U) == 0U) {
      uint32_t st = cps[starter_idx];
      if (ccc == 0U && st >= PTOK_HANGUL_LBASE && st < PTOK_HANGUL_LBASE + PTOK_HANGUL_LCOUNT &&
          ch_cp >= PTOK_HANGUL_VBASE && ch_cp < PTOK_HANGUL_VBASE + PTOK_HANGUL_VCOUNT) {
        uint32_t l_idx = st - PTOK_HANGUL_LBASE;
        uint32_t v_idx = ch_cp - PTOK_HANGUL_VBASE;
        composed = PTOK_HANGUL_SBASE + (l_idx * PTOK_HANGUL_VCOUNT + v_idx) * PTOK_HANGUL_TCOUNT;
        did_compose = true;
      } else if (ccc == 0U && st >= PTOK_HANGUL_SBASE && st < PTOK_HANGUL_SBASE + PTOK_HANGUL_SCOUNT &&
                 ((st - PTOK_HANGUL_SBASE) % PTOK_HANGUL_TCOUNT) == 0U &&
                 ch_cp > PTOK_HANGUL_TBASE && ch_cp < PTOK_HANGUL_TBASE + PTOK_HANGUL_TCOUNT) {
        composed = st + (ch_cp - PTOK_HANGUL_TBASE);
        did_compose = true;
      } else if (lookup_primary_comp(st, ch_cp, &composed)) {
        did_compose = true;
      }
    }

    if (did_compose) {
      cps[starter_idx] = composed;
    } else {
      if (ccc == 0U) {
        starter_idx = out_len;
        last_ccc = 0U;
      } else {
        last_ccc = ccc;
      }
      cps[out_len++] = ch_cp;
    }
  }
  return out_len;
}

static bool apply_decompose_step(const cp_vec_t *src, cp_vec_t *dst, bool compat, bool compose) {
  dst->len = 0U;
  if (!cp_vec_reserve(dst, src->len + 16U)) {
    return false;
  }
  for (size_t i = 0U; i < src->len; i++) {
    uint32_t cp = src->data[i];
    if (cp < 0x80U || (cp & 0xFF000000U) != 0U) {
      if (!cp_vec_push(dst, cp)) return false;
      continue;
    }
    if (cp >= PTOK_HANGUL_SBASE && cp < PTOK_HANGUL_SBASE + PTOK_HANGUL_SCOUNT) {
      uint32_t s_idx = cp - PTOK_HANGUL_SBASE;
      uint32_t l = PTOK_HANGUL_LBASE + (s_idx / PTOK_HANGUL_NCOUNT);
      uint32_t v = PTOK_HANGUL_VBASE + ((s_idx % PTOK_HANGUL_NCOUNT) / PTOK_HANGUL_TCOUNT);
      uint32_t t = PTOK_HANGUL_TBASE + (s_idx % PTOK_HANGUL_TCOUNT);
      if (!cp_vec_push(dst, l) || !cp_vec_push(dst, v)) return false;
      if (t != PTOK_HANGUL_TBASE && !cp_vec_push(dst, t)) return false;
      continue;
    }
    uint32_t meta = 0U;
    bool found = false;
    if (compat) {
      found = lookup_u32_table(cp, k_ptok_nfkd_keys, k_ptok_nfkd_meta, PTOK_NFKD_COUNT, &meta);
    }
    if (!found) {
      found = lookup_u32_table(cp, k_ptok_nfd_keys, k_ptok_nfd_meta, PTOK_NFD_COUNT, &meta);
    }
    if (found) {
      uint32_t off = meta >> 8U;
      uint32_t cnt = meta & 0xFFU;
      if (!cp_vec_reserve(dst, dst->len + (size_t)cnt)) return false;
      for (uint32_t k = 0U; k < cnt; k++) {
        dst->data[dst->len++] = k_ptok_decomp_pool[off + k];
      }
    } else {
      if (!cp_vec_push(dst, cp)) return false;
    }
  }
  if (!canonical_order_in_place(dst->data, dst->len)) {
    return false;
  }
  if (compose) {
    dst->len = canonical_compose_in_place(dst->data, dst->len);
  }
  return true;
}

static bool apply_norm_op(uint8_t op, bool is_first_span, const cp_vec_t *src, cp_vec_t *dst) {
  if (op == PTOK_NORM_OP_NFC) {
    return apply_decompose_step(src, dst, false, true);
  }
  if (op == PTOK_NORM_OP_NFD) {
    return apply_decompose_step(src, dst, false, false);
  }
  if (op == PTOK_NORM_OP_NFKC) {
    return apply_decompose_step(src, dst, true, true);
  }
  if (op == PTOK_NORM_OP_NFKD) {
    return apply_decompose_step(src, dst, true, false);
  }

  dst->len = 0U;
  if (!cp_vec_reserve(dst, src->len + 8U)) {
    return false;
  }

  if (op == PTOK_NORM_OP_LOWERCASE) {
    for (size_t i = 0U; i < src->len; i++) {
      uint32_t cp = src->data[i];
      if (cp >= 'A' && cp <= 'Z') {
        if (!cp_vec_push(dst, cp + 32U)) return false;
      } else if (cp == 0x0130U) {
        if (!cp_vec_push(dst, 0x0069U) || !cp_vec_push(dst, 0x0307U)) return false;
      } else if (cp >= 0x80U && (cp & 0xFF000000U) == 0U) {
        uint32_t lo_cp = cp;
        (void)lookup_u32_table(cp, k_ptok_lower_keys, k_ptok_lower_vals, PTOK_LOWER_COUNT, &lo_cp);
        if (!cp_vec_push(dst, lo_cp)) return false;
      } else {
        if (!cp_vec_push(dst, cp)) return false;
      }
    }
    return true;
  }

  if (op == PTOK_NORM_OP_STRIP_ACCENTS) {
    for (size_t i = 0U; i < src->len; i++) {
      uint32_t cp = src->data[i];
      if ((cp & 0xFF000000U) == 0U && cp >= 0x0300U &&
          cp_in_ranges(cp, k_ptok_mn_ranges, ARR_LEN(k_ptok_mn_ranges))) {
        continue;
      }
      if (!cp_vec_push(dst, cp)) return false;
    }
    return true;
  }

  if (op == PTOK_NORM_OP_BERT_CLEAN) {
    for (size_t i = 0U; i < src->len; i++) {
      uint32_t cp = src->data[i];
      if ((cp & 0xFF000000U) != 0U ||
          cp_in_ranges(cp, k_ptok_bert_rem_ranges, ARR_LEN(k_ptok_bert_rem_ranges))) {
        continue;
      }
      if (cp_in_u32_list(cp, k_ptok_bert_clean_spc_cps, ARR_LEN(k_ptok_bert_clean_spc_cps))) {
        cp = 0x20U;
      }
      if (!cp_vec_push(dst, cp)) return false;
    }
    return true;
  }

  if (op == PTOK_NORM_OP_BERT_CHINESE) {
    for (size_t i = 0U; i < src->len; i++) {
      uint32_t cp = src->data[i];
      if ((cp & 0xFF000000U) == 0U && ptok_is_bert_cjk_cp(cp)) {
        if (!cp_vec_push(dst, 0x20U) || !cp_vec_push(dst, cp) || !cp_vec_push(dst, 0x20U)) {
          return false;
        }
      } else {
        if (!cp_vec_push(dst, cp)) return false;
      }
    }
    return true;
  }

  if (op == PTOK_NORM_OP_STRIP_LEFT || op == PTOK_NORM_OP_STRIP_RIGHT) {
    size_t start = 0U;
    size_t end = src->len;
    if (op == PTOK_NORM_OP_STRIP_LEFT) {
      while (start < end && (src->data[start] & 0xFF000000U) == 0U && ptok_is_rust_ws_cp(src->data[start])) {
        start++;
      }
    } else {
      while (end > start && (src->data[end - 1U] & 0xFF000000U) == 0U && ptok_is_rust_ws_cp(src->data[end - 1U])) {
        end--;
      }
    }
    if (end > start) {
      if (!cp_vec_reserve(dst, end - start)) return false;
      memcpy(dst->data, src->data + start, (end - start) * sizeof(uint32_t));
      dst->len = end - start;
    }
    return true;
  }

  if (op == PTOK_NORM_OP_REPLACE_SPACE_META) {
    for (size_t i = 0U; i < src->len; i++) {
      uint32_t cp = src->data[i] == 0x20U ? 0x2581U : src->data[i];
      if (!cp_vec_push(dst, cp)) return false;
    }
    return true;
  }

  if (op == PTOK_NORM_OP_PREPEND_META) {
    if (is_first_span && src->len > 0U) {
      if (!cp_vec_push(dst, 0x2581U)) return false;
    }
    if (src->len > 0U) {
      if (!cp_vec_reserve(dst, dst->len + src->len)) return false;
      memcpy(dst->data + dst->len, src->data, src->len * sizeof(uint32_t));
      dst->len += src->len;
    }
    return true;
  }

  if (op == PTOK_NORM_OP_WS_COLLAPSE) {
    bool in_ws = false;
    for (size_t i = 0U; i < src->len; i++) {
      uint32_t cp = src->data[i];
      if ((cp & 0xFF000000U) == 0U && ptok_is_rust_ws_cp(cp)) {
        if (!in_ws) {
          if (!cp_vec_push(dst, 0x20U)) return false;
          in_ws = true;
        }
      } else {
        in_ws = false;
        if (!cp_vec_push(dst, cp)) return false;
      }
    }
    return true;
  }

  return false;
}

static size_t utf8_encode_cp(uint32_t cp, uint8_t *dst) {
  if ((cp & 0xFF000000U) == PTOK_RAW_BYTE_TAG) {
    dst[0] = (uint8_t)(cp & 0xFFU);
    return 1U;
  }
  if (cp < 0x80U) {
    dst[0] = (uint8_t)cp;
    return 1U;
  }
  if (cp < 0x800U) {
    dst[0] = (uint8_t)(0xC0U | (cp >> 6U));
    dst[1] = (uint8_t)(0x80U | (cp & 0x3FU));
    return 2U;
  }
  if (cp < 0x10000U) {
    dst[0] = (uint8_t)(0xE0U | (cp >> 12U));
    dst[1] = (uint8_t)(0x80U | ((cp >> 6U) & 0x3FU));
    dst[2] = (uint8_t)(0x80U | (cp & 0x3FU));
    return 3U;
  }
  dst[0] = (uint8_t)(0xF0U | (cp >> 18U));
  dst[1] = (uint8_t)(0x80U | ((cp >> 12U) & 0x3FU));
  dst[2] = (uint8_t)(0x80U | ((cp >> 6U) & 0x3FU));
  dst[3] = (uint8_t)(0x80U | (cp & 0x3FU));
  return 4U;
}

static bool span_is_pure_ascii(const uint8_t *text, size_t len) {
  size_t pos = 0U;
  while (len - pos >= 16U) {
    if (ptok_simd_first_non_ascii16(text + pos) != 16U) {
      return false;
    }
    pos += 16U;
  }
  while (pos < len) {
    if (text[pos] >= 0x80U) {
      return false;
    }
    pos++;
  }
  return true;
}

ptok_status_t ptok_normalize_span(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  bool is_first_span,
  const uint8_t **out_ptr,
  size_t *out_len,
  uint8_t **out_owned_buf
) {
  *out_ptr = text;
  *out_len = text_len;
  *out_owned_buf = NULL;

  if (vocab->norm_steps[0] == PTOK_NORM_OP_NONE || text_len == 0U) {
    return PTOK_OK;
  }

  /* Zero-allocation SIMD fast path when only Unicode NFC/NFD/NFKC/NFKD steps are active
     (e.g. Qwen 2.5/3, Whisper, Command-R, Mistral-Nemo) and the input slice is pure ASCII! */
  bool only_unorm = true;
  for (size_t s = 0U; s < PTOK_MAX_NORM_STEPS && vocab->norm_steps[s] != PTOK_NORM_OP_NONE; s++) {
    uint8_t op = vocab->norm_steps[s];
    if (op < PTOK_NORM_OP_NFC || op > PTOK_NORM_OP_NFKD) {
      only_unorm = false;
      break;
    }
  }
  if (only_unorm && span_is_pure_ascii(text, text_len)) {
    return PTOK_OK;
  }

  uint32_t stack_a[128];
  uint32_t stack_b[128];
  cp_vec_t va = {stack_a, 0U, 128U, false};
  cp_vec_t vb = {stack_b, 0U, 128U, false};

  if (text_len > 128U && !cp_vec_reserve(&va, text_len)) {
    return PTOK_ERR_OOM;
  }

  size_t pos = 0U;
  while (pos < text_len) {
    uint8_t b0 = text[pos];
    if (b0 < 0x80U) {
      if (!cp_vec_push(&va, (uint32_t)b0)) {
        if (va.owns) free(va.data);
        return PTOK_ERR_OOM;
      }
      pos++;
    } else {
      size_t rem = text_len - pos;
      uint32_t win = rem > 4U ? 4U : (uint32_t)rem;
      uint32_t cp = 0U;
      uint8_t dlen = PtokWire_utf8_decode_step((uint8_t *)(text + pos), win, 0U, &cp);
      if (dlen == 0U) {
        if (!cp_vec_push(&va, PTOK_RAW_BYTE_TAG | (uint32_t)b0)) {
          if (va.owns) free(va.data);
          return PTOK_ERR_OOM;
        }
        pos++;
      } else {
        if (!cp_vec_push(&va, cp)) {
          if (va.owns) free(va.data);
          return PTOK_ERR_OOM;
        }
        pos += (size_t)dlen;
      }
    }
  }

  cp_vec_t *cur_v = &va;
  cp_vec_t *nxt_v = &vb;
  for (size_t s = 0U; s < PTOK_MAX_NORM_STEPS && vocab->norm_steps[s] != PTOK_NORM_OP_NONE; s++) {
    if (!apply_norm_op(vocab->norm_steps[s], is_first_span, cur_v, nxt_v)) {
      if (va.owns) free(va.data);
      if (vb.owns) free(vb.data);
      return PTOK_ERR_OOM;
    }
    cp_vec_t *tmp = cur_v;
    cur_v = nxt_v;
    nxt_v = tmp;
  }

  /* Upper bound on UTF-8 byte count is `4 * cur_v->len + 1` */
  if (cur_v->len > (((size_t)-1) - 1U) / 4U) {
    if (va.owns) free(va.data);
    if (vb.owns) free(vb.data);
    return PTOK_ERR_OOM;
  }
  size_t max_utf8 = cur_v->len * 4U + 1U;
  uint8_t *dst_buf = NULL;
  if (opt_enc != NULL) {
    if (max_utf8 > opt_enc->norm_cap) {
      uint8_t *nb = (uint8_t *)realloc(opt_enc->norm_buf, max_utf8);
      if (nb == NULL) {
        if (va.owns) free(va.data);
        if (vb.owns) free(vb.data);
        return PTOK_ERR_OOM;
      }
      opt_enc->norm_buf = nb;
      opt_enc->norm_cap = max_utf8;
    }
    dst_buf = opt_enc->norm_buf;
  } else {
    dst_buf = (uint8_t *)malloc(max_utf8);
    if (dst_buf == NULL) {
      if (va.owns) free(va.data);
      if (vb.owns) free(vb.data);
      return PTOK_ERR_OOM;
    }
    *out_owned_buf = dst_buf;
  }

  size_t out_wp = 0U;
  for (size_t i = 0U; i < cur_v->len; i++) {
    out_wp += utf8_encode_cp(cur_v->data[i], dst_buf + out_wp);
  }

  if (va.owns) free(va.data);
  if (vb.owns) free(vb.data);
  *out_ptr = dst_buf;
  *out_len = out_wp;
  return PTOK_OK;
}

/* Whether the first code point of `text` leaves anything in the normalized text. Hugging Face's Metaspace
   `prepend_scheme: first` prepends only when the normalized text still starts at offset 0 of the input, which
   fails exactly when the normalizer deletes the first code point (Strip, StripAccents, BertNormalizer's
   clean_text). Every step deletes whole code points and keeps the order of the rest, so normalizing that code
   point alone decides it. `Prepend` adds text aligned with what follows, and a right strip deletes the first
   code point only when nothing follows it (then the normalized text is empty), so both are left out. */
ptok_status_t ptok_normalize_keeps_first_cp(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  bool *out_keeps
) {
  *out_keeps = true;
  if (vocab->norm_steps[0] == PTOK_NORM_OP_NONE || text_len == 0U) {
    return PTOK_OK;
  }
  /* The decoder reads at most 4 bytes, so any window of at least 4 gives the same code point. */
  uint32_t win = text_len > 4U ? 4U : (uint32_t)text_len; // tmt:ignore[comparison-boundary,integer-threshold] the decoder reads at most 4 bytes
  uint32_t cp = 0U;
  if (PtokWire_utf8_decode_step((uint8_t *)text, win, 0U, &cp) == 0U) {
    cp = PTOK_RAW_BYTE_TAG | (uint32_t)text[0]; /* an invalid lead byte stays one raw byte, as in the span */
  }
  uint32_t stack_a[32];
  uint32_t stack_b[32];
  cp_vec_t va = {stack_a, 1U, 32U, false};
  cp_vec_t vb = {stack_b, 0U, 32U, false};
  stack_a[0] = cp;
  cp_vec_t *cur_v = &va;
  cp_vec_t *nxt_v = &vb;
  bool ok = true;
  /* tmt:ignore[comparison-boundary,integer-threshold:s<9ULL] a larger bound reads one byte past a full step list */
  for (size_t s = 0U; ok && s < PTOK_MAX_NORM_STEPS && vocab->norm_steps[s] != PTOK_NORM_OP_NONE; s++) {
    if (vocab->norm_steps[s] == PTOK_NORM_OP_PREPEND_META || vocab->norm_steps[s] == PTOK_NORM_OP_STRIP_RIGHT) {
      continue;
    }
    ok = apply_norm_op(vocab->norm_steps[s], true, cur_v, nxt_v);
    cp_vec_t *tmp = cur_v;
    cur_v = nxt_v;
    nxt_v = tmp;
  }
  *out_keeps = cur_v->len > 0U;
  if (va.owns) free(va.data);
  if (vb.owns) free(vb.data);
  return ok ? PTOK_OK : PTOK_ERR_OOM;
}

#else /* PTOK_CBMC_NO_UNORM */
bool ptok_is_rust_ws_cp(uint32_t cp) {
  return cp == 0x20U || (cp >= 0x09U && cp <= 0x0DU);
}
bool ptok_is_bert_punct_cp(uint32_t cp) {
  return (cp >= 33U && cp <= 47U) || (cp >= 58U && cp <= 64U) ||
         (cp >= 91U && cp <= 96U) || (cp >= 123U && cp <= 126U);
}
bool ptok_is_ws_word_cp(uint32_t cp) {
  return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
         (cp >= '0' && cp <= '9') || cp == '_';
}
ptok_status_t ptok_normalize_span(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  bool is_first_span,
  const uint8_t **out_ptr,
  size_t *out_len,
  uint8_t **out_owned_buf
) {
  (void)vocab;
  (void)opt_enc;
  (void)is_first_span;
  *out_ptr = text;
  *out_len = text_len;
  *out_owned_buf = NULL;
  return PTOK_OK;
}
ptok_status_t ptok_normalize_keeps_first_cp(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  bool *out_keeps
) {
  (void)vocab;
  (void)text;
  (void)text_len;
  *out_keeps = true;
  return PTOK_OK;
}
#endif /* PTOK_CBMC_NO_UNORM */

/* --- Phase 4: WordPiece Greedy Longest-Match-First Subword Encoder --- */
ptok_status_t ptok_wordpiece_encode_piece(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
#ifdef PTOK_CBMC_NO_WORDPIECE
  (void)vocab;
  (void)piece;
  (void)piece_len;
  (void)out_tokens;
  (void)out_cap;
  (void)io_pos;
  return PTOK_ERR_CORRUPT_VOCAB;
#else
  if (piece_len == 0U) {
    return PTOK_OK;
  }
  uint32_t max_chars = vocab->wp_max_chars;
  if (vocab->unk_id == PTOK_RANK_NONE || vocab->unk_id > vocab->max_token_id ||
      vocab->id_table[vocab->unk_id].off == PTOK_RANK_NONE) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  /* Collect UTF-8 codepoint boundary offsets `cp_offs[0..n_chars]` */
#ifdef PTOK_CBMC
  enum { PTOK_WP_STACK_CHARS = 8, PTOK_WP_STACK_KEY = 16 };
#else
  enum { PTOK_WP_STACK_CHARS = 128, PTOK_WP_STACK_KEY = 256 };
#endif
  uint32_t stack_offs[PTOK_WP_STACK_CHARS + 1];
  uint32_t *cp_offs = stack_offs;
  size_t offs_cap = (size_t)PTOK_WP_STACK_CHARS;
#ifndef PTOK_CBMC
  if (max_chars > (uint32_t)PTOK_WP_STACK_CHARS && piece_len > (size_t)PTOK_WP_STACK_CHARS) {
    size_t want = piece_len < (size_t)max_chars + 1U ? piece_len : ((size_t)max_chars + 1U);
    cp_offs = (uint32_t *)malloc((want + 1U) * sizeof(uint32_t));
    if (cp_offs == NULL) {
      return PTOK_ERR_OOM;
    }
    offs_cap = want;
  }
#else
  assert(max_chars <= (uint32_t)PTOK_WP_STACK_CHARS && piece_len <= (size_t)PTOK_WP_STACK_CHARS);
#endif

  size_t n_chars = 0U;
  size_t pos = 0U;
  bool too_many_chars = false;
  while (pos < piece_len) {
    if (n_chars >= (size_t)max_chars || n_chars >= offs_cap) {
      if (n_chars >= (size_t)max_chars) {
        too_many_chars = true;
        break;
      }
#ifndef PTOK_CBMC
      size_t ncap = offs_cap * 2U;
      uint32_t *nb = (cp_offs == stack_offs)
        ? (uint32_t *)malloc((ncap + 1U) * sizeof(uint32_t))
        : (uint32_t *)realloc(cp_offs, (ncap + 1U) * sizeof(uint32_t));
      if (nb == NULL) {
        if (cp_offs != stack_offs) free(cp_offs);
        return PTOK_ERR_OOM;
      }
      if (cp_offs == stack_offs) {
        memcpy(nb, stack_offs, (n_chars + 1U) * sizeof(uint32_t));
      }
      cp_offs = nb;
      offs_cap = ncap;
#else
      assert(n_chars < offs_cap);
#endif
    }
    cp_offs[n_chars++] = (uint32_t)pos;
    uint8_t b0 = piece[pos];
    /* Under ByteLevel the model sees one character per input byte (the vocabulary holds the bytes those
       characters stand for), so characters and their count are bytes. */
    /* Below or at 0x80 the UTF-8 decoder below also advances by one byte (0x7F is ASCII, 0x80 is invalid). */
    if (b0 < 0x80U || vocab->is_byte_level) { // tmt:ignore[comparison-boundary,integer-threshold] 0x7F and 0x80 also advance one byte below
      pos++;
    } else {
      size_t rem = piece_len - pos;
      uint32_t win = rem > 4U ? 4U : (uint32_t)rem;
      uint32_t cp = 0U;
      uint8_t dlen = PtokWire_utf8_decode_step((uint8_t *)(piece + pos), win, 0U, &cp);
      pos += (dlen == 0U) ? 1U : (size_t)dlen;
    }
  }
  if (!too_many_chars) {
    cp_offs[n_chars] = (uint32_t)piece_len;
  }

  if (too_many_chars) {
    if (cp_offs != stack_offs) free(cp_offs);
    size_t wp = *io_pos;
    size_t next_wp = 0U;
    if (!ptok_checked_add_bounded(wp, 1U, (size_t)-1, &next_wp)) {
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = vocab->unk_id;
    }
    *io_pos = next_wp;
    return PTOK_OK;
  }

  uint32_t stack_sub[PTOK_WP_STACK_CHARS];
  uint32_t *sub_toks = stack_sub;
#ifndef PTOK_CBMC
  if (n_chars > (size_t)PTOK_WP_STACK_CHARS) {
    sub_toks = (uint32_t *)malloc(n_chars * sizeof(uint32_t));
    if (sub_toks == NULL) {
      if (cp_offs != stack_offs) free(cp_offs);
      return PTOK_ERR_OOM;
    }
  }
#else
  assert(n_chars <= (size_t)PTOK_WP_STACK_CHARS);
#endif

  uint8_t stack_key[PTOK_WP_STACK_KEY];
  uint8_t *heap_key = NULL;
#ifndef PTOK_CBMC
  size_t heap_key_cap = 0U;
#endif
  size_t pfx_len = (size_t)vocab->cont_prefix_len;

  size_t n_sub = 0U;
  size_t cur_cp = 0U;
  bool is_bad = false;

  while (cur_cp < n_chars) {
    size_t start_b = (size_t)cp_offs[cur_cp];
    size_t need_pfx = (cur_cp > 0U) ? pfx_len : 0U;
    uint32_t matched_id = PTOK_RANK_NONE;
    size_t matched_end_cp = cur_cp;

    for (size_t end_cp = n_chars; end_cp > cur_cp; end_cp--) {
      size_t end_b = (size_t)cp_offs[end_cp];
      size_t slen = end_b - start_b;
      if (need_pfx + slen > (size_t)vocab->max_token_bytes) {
        continue;
      }
      uint32_t cand = PTOK_RANK_NONE;
      if (need_pfx == 0U) {
        uint32_t h32 = ptok_hash_bytes32(piece + start_b, slen);
        cand = ptok_vocab_lookup_surface_prehashed(vocab, piece + start_b, slen, h32);
      } else {
        size_t tot = need_pfx + slen;
        uint8_t *kbuf = stack_key;
#ifndef PTOK_CBMC
        if (tot > sizeof(stack_key)) {
          if (tot > heap_key_cap) {
            uint8_t *nb = (uint8_t *)realloc(heap_key, tot);
            if (nb == NULL) {
              free(heap_key);
              if (sub_toks != stack_sub) free(sub_toks);
              if (cp_offs != stack_offs) free(cp_offs);
              return PTOK_ERR_OOM;
            }
            heap_key = nb;
            heap_key_cap = tot;
          }
          kbuf = heap_key;
        }
#else
        assert(tot <= sizeof(stack_key));
#endif
#ifdef PTOK_CBMC
        for (size_t bi = 0U; bi < need_pfx; bi++) {
          kbuf[bi] = vocab->cont_prefix[bi];
        }
        for (size_t bi = 0U; bi < slen; bi++) {
          kbuf[need_pfx + bi] = piece[start_b + bi];
        }
#else
        memcpy(kbuf, vocab->cont_prefix, need_pfx);
        memcpy(kbuf + need_pfx, piece + start_b, slen);
#endif
        uint32_t h32 = ptok_hash_bytes32(kbuf, tot);
        cand = ptok_vocab_lookup_surface_prehashed(vocab, kbuf, tot, h32);
      }
      if (cand != PTOK_RANK_NONE) {
        matched_id = cand;
        matched_end_cp = end_cp;
        break;
      }
    }

    if (matched_id == PTOK_RANK_NONE) {
      is_bad = true;
      break;
    }
    sub_toks[n_sub++] = matched_id;
    cur_cp = matched_end_cp;
  }

  free(heap_key);
  if (cp_offs != stack_offs) free(cp_offs);

  size_t wp = *io_pos;
  if (is_bad) {
    if (sub_toks != stack_sub) free(sub_toks);
    size_t next_wp = 0U;
    if (!ptok_checked_add_bounded(wp, 1U, (size_t)-1, &next_wp)) {
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = vocab->unk_id;
    }
    *io_pos = next_wp;
    return PTOK_OK;
  }

  size_t next_wp = 0U;
  if (!ptok_checked_add_bounded(wp, n_sub, (size_t)-1, &next_wp)) {
    if (sub_toks != stack_sub) free(sub_toks);
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  if (next_wp <= out_cap && out_tokens != NULL && n_sub > 0U) {
#ifdef PTOK_CBMC
    for (size_t ti = 0U; ti < n_sub; ti++) {
      out_tokens[wp + ti] = sub_toks[ti];
    }
#else
    memcpy(out_tokens + wp, sub_toks, n_sub * sizeof(uint32_t));
#endif
  }
  if (sub_toks != stack_sub) free(sub_toks);
  *io_pos = next_wp;
  return PTOK_OK;
#endif
}

#endif /* !C2PULSE */
