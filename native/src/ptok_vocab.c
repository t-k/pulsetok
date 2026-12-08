#include "ptok_internal.h"

bool ptok_checked_add_bounded(size_t a, size_t b, size_t limit, _out size_t *out)
  _requires(a <= limit)
  _ensures(return ==> (*out == a + b && *out <= limit))
{
  if (b > limit - a) {
    *out = 0U;
    return false;
  }
  *out = a + b;
  return true;
}

bool ptok_align_up8_bounded(size_t x, size_t limit, _out size_t *out)
  _requires(x <= limit)
  _ensures(return ==> (*out >= x && *out - x < 8U && (*out % 8U) == 0U && *out <= limit))
{
  size_t rem = x % 8U;
  size_t pad = rem == 0U ? 0U : (8U - rem);
  if (pad > limit - x) {
    *out = 0U;
    return false;
  }
  *out = x + pad;
  return true;
}

bool ptok_parse_rank_u32(_array const uint8_t *buf, size_t len, _out uint32_t *out_rank)
  _requires(buf._length == len)
  _ensures(return ==> (len >= 1U && *out_rank < 4294967295U))
{
  if (len == 0U || len > 10U) {
    *out_rank = 0U;
    return false;
  }
  if (len > 1U && buf[0U] == 48U) {
    /* Reject non-canonical leading zeros like "01" */
    *out_rank = 0U;
    return false;
  }
  uint32_t acc = 0U;
  size_t i = 0U;
  while (i < len)
    _invariant(i <= len && buf._length == len && acc < 4294967295U)
    _decreases(len - i)
  {
    uint8_t c = buf[i];
    if (c < 48U || c > 57U) {
      *out_rank = 0U;
      return false;
    }
    uint32_t d = (uint32_t)(c - 48U);
    if (acc > 429496729U || (acc == 429496729U && d >= 5U)) {
      /* Reject >= 4294967295 (PTOK_RANK_NONE) and overflow */
      *out_rank = 0U;
      return false;
    }
    acc = acc * 10U + d;
    i = i + 1U;
  }
  *out_rank = acc;
  return true;
}

uint32_t ptok_crc32c_byte_sw(uint32_t crc, uint8_t byte) {
  uint32_t c = crc ^ (uint32_t)byte;
  for (uint32_t bit = 0U; bit < 8U; bit++)
    _invariant(bit <= 8U)
    _decreases(8U - bit)
  {
    uint32_t lsb = c & 1U;
    uint32_t mask = lsb != 0U ? 0x82F63B78U : 0U;
    c = (c >> 1U) ^ mask;
  }
  return c;
}

void ptok_write_le32(_array uint8_t *out, size_t cap, size_t off, uint32_t val)
  _requires(out._length == cap && off <= cap && cap - off >= 4U)
{
  (void)cap;
  out[off] = (uint8_t)(val % 256U);
  out[off + 1U] = (uint8_t)((val / 256U) % 256U);
  out[off + 2U] = (uint8_t)((val / 65536U) % 256U);
  out[off + 3U] = (uint8_t)(val / 16777216U);
}

uint32_t ptok_read_le32(_array const uint8_t *in_buf, size_t cap, size_t off)
  _requires(in_buf._length == cap && off <= cap && cap - off >= 4U)
{
  (void)cap;
  uint32_t b0 = (uint32_t)in_buf[off];
  uint32_t b1 = (uint32_t)in_buf[off + 1U];
  uint32_t b2 = (uint32_t)in_buf[off + 2U];
  uint32_t b3 = (uint32_t)in_buf[off + 3U];
  return b0 + b1 * 256U + b2 * 65536U + b3 * 16777216U;
}

#ifndef C2PULSE

#include <stdlib.h>
#include <string.h>
#ifndef PTOK_CBMC
#include <stdio.h>
#endif
#ifdef PTOK_CBMC
#include <assert.h>
#undef memcpy
#undef memmove
#undef memset
#endif

#include "ptok_simd.h"

/* Fast 64-bit hash folded to 32-bit for short byte slices (1..128 bytes) */
uint32_t ptok_hash_bytes32(const uint8_t *bytes, size_t len) {
#ifdef PTOK_CBMC
  /* Shift-XOR hash avoids 64x64 symbolic multiplier bit-blasting in CBMC while exercising
     identical open-addressing probe/collision paths */
  uint32_t h = (uint32_t)len ^ 0x5A5A5A5AU;
  for (size_t i = 0U; i < len; i++) {
    h = ((h << 5U) | (h >> 27U)) ^ (uint32_t)bytes[i];
  }
  return h;
#else
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ULL);
  size_t i = 0U;
  while (len - i >= 8U) {
    uint64_t w = 0ULL;
    memcpy(&w, bytes + i, 8U);
    h ^= w;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31U;
    i += 8U;
  }
  if (len - i >= 4U) {
    uint32_t w32 = 0U;
    memcpy(&w32, bytes + i, 4U);
    h ^= (uint64_t)w32;
    h *= 0xBF58476D1CE4E5B9ULL;
    i += 4U;
  }
  while (i < len) {
    h ^= (uint64_t)bytes[i];
    h *= 0x100000001B3ULL;
    i++;
  }
  h ^= h >> 33U;
  return (uint32_t)(h ^ (h >> 32U));
#endif
}

static inline bool slice_eq_fast(const uint8_t *a, const uint8_t *b, size_t len) {
#ifdef PTOK_CBMC
  for (size_t i = 0U; i < len; i++) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
#else
  if (len <= 8U) {
    if (len >= 4U) {
      uint32_t a0 = 0U, b0 = 0U, a1 = 0U, b1 = 0U;
      memcpy(&a0, a, 4U);
      memcpy(&b0, b, 4U);
      memcpy(&a1, a + len - 4U, 4U);
      memcpy(&b1, b + len - 4U, 4U);
      return ((a0 ^ b0) | (a1 ^ b1)) == 0U;
    }
    if (len == 3U) {
      return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    }
    if (len == 2U) {
      return a[0] == b[0] && a[1] == b[1];
    }
    return len == 0U || a[0] == b[0];
  }
  return memcmp(a, b, len) == 0;
#endif
}

static bool hash_table_lookup_slot_prehashed(
  const ptok_hash_slot_t *slots,
  uint32_t hash_cap,
  uint32_t mask,
  const uint8_t *blob,
  const uint8_t *bytes,
  size_t len,
  uint32_t h32,
  uint64_t *io_steps,
  uint64_t max_total_steps,
  uint32_t *out_slot,
  uint32_t *out_rank
) {
  if (slots == NULL || hash_cap == 0U) {
    return false;
  }
  uint32_t idx = h32 & mask;
  for (uint32_t step = 0U; step < hash_cap; step++) {
    if (io_steps != NULL) {
      (*io_steps)++;
      if (*io_steps > max_total_steps) {
        return false;
      }
    }
    const ptok_hash_slot_t *s = &slots[idx];
    uint32_t r = s->rank;
    if (r == PTOK_RANK_NONE) {
      return false;
    }
    if (s->hash32 == h32 && (size_t)s->len == len && slice_eq_fast(blob + s->off, bytes, len)) {
      *out_slot = idx;
      *out_rank = r;
      return true;
    }
    idx = (idx + 1U) & mask;
  }
  return false;
}

static bool hash_table_lookup_slot(
  const ptok_hash_slot_t *slots,
  uint32_t hash_cap,
  uint32_t mask,
  const uint8_t *blob,
  const uint8_t *bytes,
  size_t len,
  uint64_t *io_steps,
  uint64_t max_total_steps,
  uint32_t *out_slot,
  uint32_t *out_rank
) {
  uint32_t h32 = ptok_hash_bytes32(bytes, len);
  return hash_table_lookup_slot_prehashed(
    slots, hash_cap, mask, blob, bytes, len, h32, io_steps, max_total_steps, out_slot, out_rank);
}

static uint32_t hash_table_lookup_raw(
  const ptok_hash_slot_t *slots,
  uint32_t hash_cap,
  uint32_t mask,
  const uint8_t *blob,
  const uint8_t *bytes,
  size_t len
) {
  uint32_t found_slot = 0U;
  uint32_t found_rank = PTOK_RANK_NONE;
  if (hash_table_lookup_slot(slots, hash_cap, mask, blob, bytes, len, NULL, 0ULL, &found_slot, &found_rank)) {
    return found_rank;
  }
  return PTOK_RANK_NONE;
}

uint32_t ptok_vocab_lookup_bytes_prehashed(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t h32
) {
  if (len == 0U || len > (size_t)vocab->max_token_bytes) {
    return PTOK_RANK_NONE;
  }
  if (len == 1U && (vocab->model_kind == PTOK_MODEL_BPE_BYTES || vocab->is_byte_level)) {
    return vocab->byte_to_rank[bytes[0]];
  }
  if (len == 2U && vocab->pair2_to_rank != NULL) {
    return vocab->pair2_to_rank[((uint32_t)bytes[0] << 8U) | (uint32_t)bytes[1]];
  }
  uint32_t found_slot = 0U;
  uint32_t found_rank = PTOK_RANK_NONE;
  if (hash_table_lookup_slot_prehashed(
        vocab->hash_slots, vocab->hash_cap, vocab->hash_mask, vocab->blob,
        bytes, len, h32, NULL, 0ULL, &found_slot, &found_rank)) {
    return found_rank;
  }
  return PTOK_RANK_NONE;
}

uint32_t ptok_vocab_lookup_bytes(const ptok_vocab_t *vocab, const uint8_t *bytes, size_t len) {
  if (len == 0U || len > (size_t)vocab->max_token_bytes) {
    return PTOK_RANK_NONE;
  }
  if (len == 1U && (vocab->model_kind == PTOK_MODEL_BPE_BYTES || vocab->is_byte_level)) {
    return vocab->byte_to_rank[bytes[0]];
  }
  if (len == 2U && vocab->pair2_to_rank != NULL) {
    return vocab->pair2_to_rank[((uint32_t)bytes[0] << 8U) | (uint32_t)bytes[1]];
  }
  return hash_table_lookup_raw(
    vocab->hash_slots, vocab->hash_cap, vocab->hash_mask, vocab->blob, bytes, len);
}

uint32_t ptok_vocab_lookup_surface_prehashed(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t h32
) {
  uint32_t found_slot = 0U;
  uint32_t found_rank = PTOK_RANK_NONE;
  if (hash_table_lookup_slot_prehashed(
        vocab->hash_slots, vocab->hash_cap, vocab->hash_mask, vocab->blob,
        bytes, len, h32, NULL, 0ULL, &found_slot, &found_rank)) {
    return found_rank;
  }
  return PTOK_RANK_NONE;
}

static inline uint32_t hash_pair_key32(uint64_t key) {
#ifdef PTOK_CBMC
  uint32_t lo = (uint32_t)key;
  uint32_t hi = (uint32_t)(key >> 32U);
  return ((lo << 1U) + lo) ^ ((hi << 7U) | (hi >> 25U)) ^ 0x9E3779B9U;
#else
  uint64_t h = key * 0x9E3779B97F4A7C15ULL;
  h ^= h >> 32U;
  h *= 0xBF58476D1CE4E5B9ULL;
  return (uint32_t)(h ^ (h >> 32U));
#endif
}

static bool pair_merge_lookup_slot(
  const ptok_pair_merge_slot_t *slots,
  uint32_t cap,
  uint32_t mask,
  uint64_t pair_key,
  uint64_t *io_steps,
  uint64_t max_steps,
  uint32_t *out_slot,
  uint32_t *out_rank,
  uint32_t *out_merged_id
) {
  if (slots == NULL || cap == 0U) {
    return false;
  }
  uint32_t idx = hash_pair_key32(pair_key) & mask;
  for (uint32_t step = 0U; step < cap; step++) {
    if (io_steps != NULL) {
      (*io_steps)++;
      if (*io_steps > max_steps) {
        return false;
      }
    }
    const ptok_pair_merge_slot_t *s = &slots[idx];
    if (s->pair_key == PTOK_PAIR_KEY_EMPTY) {
      return false;
    }
    if (s->pair_key == pair_key) {
      *out_slot = idx;
      *out_rank = s->rank;
      *out_merged_id = s->merged_id;
      return true;
    }
    idx = (idx + 1U) & mask;
  }
  return false;
}

bool ptok_vocab_lookup_pair_merge(
  const ptok_vocab_t *vocab,
  uint32_t left_id,
  uint32_t right_id,
  uint32_t *out_rank,
  uint32_t *out_merged_id
) {
  if (vocab == NULL || vocab->pair_merges == NULL || vocab->pair_merge_cap == 0U) {
    return false;
  }
  uint64_t pair_key = ((uint64_t)left_id << 32U) | (uint64_t)right_id;
  if (pair_key == PTOK_PAIR_KEY_EMPTY) {
    return false;
  }
  uint32_t slot = 0U;
  return pair_merge_lookup_slot(
    vocab->pair_merges, vocab->pair_merge_cap, vocab->pair_merge_mask,
    pair_key, NULL, 0ULL, &slot, out_rank, out_merged_id);
}

static uint32_t crc32c_update(uint32_t crc_inv, const uint8_t *data, size_t len) {
  size_t i = 0U;
#if defined(PTOK_HW_CRC32C)
  while (len - i >= 8U) {
    uint64_t w = 0ULL;
    memcpy(&w, data + i, 8U);
    crc_inv = __crc32cd(crc_inv, w);
    i += 8U;
  }
#endif
  while (i < len) {
#if defined(PTOK_HW_CRC32C)
    crc_inv = __crc32cb(crc_inv, data[i]);
#else
    crc_inv = ptok_crc32c_byte_sw(crc_inv, data[i]);
#endif
    i++;
  }
  return crc_inv;
}

uint32_t ptok_crc32c_compute(const uint8_t *data, size_t len) {
  return ~crc32c_update(0xFFFFFFFFU, data, len);
}

static uint32_t image_compute_crc32c(const uint8_t *img, size_t total_len) {
  uint32_t c = 0xFFFFFFFFU;
  c = crc32c_update(c, img, 36U);
  if (total_len > PTOK_IMAGE_HEADER_BYTES) {
    c = crc32c_update(c, img + PTOK_IMAGE_HEADER_BYTES, total_len - PTOK_IMAGE_HEADER_BYTES);
  }
  return ~c;
}

/* Built-in presets matching openai_public.py */
static const ptok_special_def_t k_r50k_specials[] = {
  {"<|endoftext|>", 50256U}
};

static const ptok_special_def_t k_p50k_edit_specials[] = {
  {"<|endoftext|>", 50256U},
  {"<|fim_prefix|>", 50281U},
  {"<|fim_middle|>", 50282U},
  {"<|fim_suffix|>", 50283U}
};

static const ptok_special_def_t k_cl100k_specials[] = {
  {"<|endoftext|>", 100257U},
  {"<|fim_prefix|>", 100258U},
  {"<|fim_middle|>", 100259U},
  {"<|fim_suffix|>", 100260U},
  {"<|endofprompt|>", 100276U}
};

static const ptok_special_def_t k_o200k_specials[] = {
  {"<|endoftext|>", 199999U},
  {"<|endofprompt|>", 200018U}
};

#ifndef PTOK_CBMC
typedef struct harmony_preset_table {
  ptok_special_def_t defs[1091];
  char names[1075][24];
} harmony_preset_table_t;

static ptok_atomic_ptr g_harmony_preset_ptr = PTOK_ATOMIC_INIT(NULL);

static const harmony_preset_table_t *get_o200k_harmony_preset(void) {
  void *cur = ptok_atomic_ptr_load_acq(&g_harmony_preset_ptr);
  if (cur != NULL) {
    return (const harmony_preset_table_t *)cur;
  }
  harmony_preset_table_t *t = (harmony_preset_table_t *)calloc(1U, sizeof(harmony_preset_table_t));
  if (t == NULL) {
    return NULL;
  }
  size_t idx = 0U;
  t->defs[idx++] = (ptok_special_def_t){"<|endoftext|>", 199999U};
  t->defs[idx++] = (ptok_special_def_t){"<|endofprompt|>", 200018U};
  t->defs[idx++] = (ptok_special_def_t){"<|startoftext|>", 199998U};
  t->defs[idx++] = (ptok_special_def_t){"<|reserved_200000|>", 200000U};
  t->defs[idx++] = (ptok_special_def_t){"<|reserved_200001|>", 200001U};
  t->defs[idx++] = (ptok_special_def_t){"<|return|>", 200002U};
  t->defs[idx++] = (ptok_special_def_t){"<|constrain|>", 200003U};
  t->defs[idx++] = (ptok_special_def_t){"<|reserved_200004|>", 200004U};
  t->defs[idx++] = (ptok_special_def_t){"<|channel|>", 200005U};
  t->defs[idx++] = (ptok_special_def_t){"<|start|>", 200006U};
  t->defs[idx++] = (ptok_special_def_t){"<|end|>", 200007U};
  t->defs[idx++] = (ptok_special_def_t){"<|message|>", 200008U};
  t->defs[idx++] = (ptok_special_def_t){"<|reserved_200009|>", 200009U};
  t->defs[idx++] = (ptok_special_def_t){"<|reserved_200010|>", 200010U};
  t->defs[idx++] = (ptok_special_def_t){"<|reserved_200011|>", 200011U};
  t->defs[idx++] = (ptok_special_def_t){"<|call|>", 200012U};
  for (uint32_t id = 200013U; id < 201088U; id++) {
    size_t ni = (size_t)(id - 200013U);
    snprintf(t->names[ni], sizeof(t->names[ni]), "<|reserved_%u|>", id);
    t->defs[idx++] = (ptok_special_def_t){t->names[ni], id};
  }
  void *actual = NULL;
  if (ptok_atomic_ptr_cas_null(&g_harmony_preset_ptr, (void *)t, &actual)) {
    return t;
  }
  free(t);
  return (const harmony_preset_table_t *)actual;
}
#endif

ptok_status_t ptok_preset_lookup(
  const char *encoding_name,
  ptok_profile_t *out_profile,
  const ptok_special_def_t **out_specials,
  size_t *out_n_specials
) {
  if (encoding_name == NULL || out_profile == NULL || out_specials == NULL || out_n_specials == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  if (strcmp(encoding_name, "r50k_base") == 0 || strcmp(encoding_name, "gpt2") == 0 ||
      strcmp(encoding_name, "p50k_base") == 0) {
    *out_profile = PTOK_PROFILE_R50K;
    *out_specials = k_r50k_specials;
    *out_n_specials = sizeof(k_r50k_specials) / sizeof(k_r50k_specials[0]);
    return PTOK_OK;
  }
  if (strcmp(encoding_name, "p50k_edit") == 0) {
    *out_profile = PTOK_PROFILE_R50K;
    *out_specials = k_p50k_edit_specials;
    *out_n_specials = sizeof(k_p50k_edit_specials) / sizeof(k_p50k_edit_specials[0]);
    return PTOK_OK;
  }
  if (strcmp(encoding_name, "cl100k_base") == 0) {
    *out_profile = PTOK_PROFILE_CL100K;
    *out_specials = k_cl100k_specials;
    *out_n_specials = sizeof(k_cl100k_specials) / sizeof(k_cl100k_specials[0]);
    return PTOK_OK;
  }
  if (strcmp(encoding_name, "o200k_base") == 0) {
    *out_profile = PTOK_PROFILE_O200K;
    *out_specials = k_o200k_specials;
    *out_n_specials = sizeof(k_o200k_specials) / sizeof(k_o200k_specials[0]);
    return PTOK_OK;
  }
#ifndef PTOK_CBMC
  if (strcmp(encoding_name, "o200k_harmony") == 0) {
    const harmony_preset_table_t *ht = get_o200k_harmony_preset();
    if (ht == NULL) {
      return PTOK_ERR_OOM;
    }
    *out_profile = PTOK_PROFILE_O200K;
    *out_specials = ht->defs;
    *out_n_specials = 1091U;
    return PTOK_OK;
  }
#endif
  return PTOK_ERR_INVALID_ARG;
}

/* Decode RFC 4648 Base64 token bytes using Pulse-extracted `PtokWire_b64std_decode_byte` */
static bool decode_base64_token(
  const uint8_t *b64,
  size_t b64_len,
  uint8_t *out,
  size_t out_cap,
  size_t *out_len
) {
  if (b64_len == 0U) {
    return false;
  }
  size_t pad = 0U;
  if (b64[b64_len - 1U] == '=') {
    if ((b64_len % 4U) != 0U) {
      return false;
    }
    pad = 1U;
    if (b64_len >= 2U && b64[b64_len - 2U] == '=') {
      pad = 2U;
    }
  }
  size_t eff_len = b64_len - pad;
  size_t rem = eff_len % 4U;
  if (rem == 1U) {
    return false;
  }
  size_t full_quads = eff_len / 4U;
  size_t tail_bytes = rem == 0U ? 0U : (rem - 1U);
  size_t needed = full_quads * 3U + tail_bytes;
  if (needed == 0U || needed > out_cap) {
    return false;
  }

  size_t wp = 0U;
  for (size_t q = 0U; q < full_quads; q++) {
    uint8_t v0 = PtokWire_b64std_decode_byte(b64[q * 4U]);
    uint8_t v1 = PtokWire_b64std_decode_byte(b64[q * 4U + 1U]);
    uint8_t v2 = PtokWire_b64std_decode_byte(b64[q * 4U + 2U]);
    uint8_t v3 = PtokWire_b64std_decode_byte(b64[q * 4U + 3U]);
    if ((v0 | v1 | v2 | v3) >= 64U) {
      return false;
    }
    out[wp++] = (uint8_t)((v0 << 2U) | (v1 >> 4U));
    out[wp++] = (uint8_t)((v1 << 4U) | (v2 >> 2U));
    out[wp++] = (uint8_t)((v2 << 6U) | v3);
  }
  if (rem == 2U) {
    uint8_t v0 = PtokWire_b64std_decode_byte(b64[full_quads * 4U]);
    uint8_t v1 = PtokWire_b64std_decode_byte(b64[full_quads * 4U + 1U]);
    if ((v0 | v1) >= 64U || (v1 & 0x0FU) != 0U) {
      return false;
    }
    out[wp++] = (uint8_t)((v0 << 2U) | (v1 >> 4U));
  } else if (rem == 3U) {
    uint8_t v0 = PtokWire_b64std_decode_byte(b64[full_quads * 4U]);
    uint8_t v1 = PtokWire_b64std_decode_byte(b64[full_quads * 4U + 1U]);
    uint8_t v2 = PtokWire_b64std_decode_byte(b64[full_quads * 4U + 2U]);
    if ((v0 | v1 | v2) >= 64U || (v2 & 0x03U) != 0U) {
      return false;
    }
    out[wp++] = (uint8_t)((v0 << 2U) | (v1 >> 4U));
    out[wp++] = (uint8_t)((v1 << 4U) | (v2 >> 2U));
  }
  *out_len = wp;
  return true;
}

#ifndef PTOK_CHECKED_ADD_SZ_DEFINED
#define PTOK_CHECKED_ADD_SZ_DEFINED 1
static inline bool checked_add_sz(size_t a, size_t b, size_t *out) {
  return ptok_checked_add_bounded(a, b, (size_t)-1, out);
}
#endif

static inline bool ieee754_double_is_finite(uint64_t bits) {
  return ((bits >> 52U) & 0x7FFULL) != 0x7FFULL;
}

typedef struct image_offsets {
  size_t off_v2_ext;
  size_t off_v3_ext;
  size_t off_byte_rank;
  size_t off_pair2;
  size_t off_hash;
  size_t off_id;
  size_t off_spec;
  size_t off_spec_raw;
  size_t off_pair_merges;
  size_t off_unigram_nodes;
  size_t off_unigram_edges;
  size_t off_blob;
  size_t total;
} image_offsets_t;

static bool compute_image_section_offsets_v12(
  uint8_t ver,
  uint32_t hash_cap,
  uint32_t max_token_id,
  uint32_t n_specials,
  uint32_t pair_merge_cap,
  uint32_t n_unigram_nodes,
  uint32_t n_unigram_edges,
  uint32_t blob_len,
  bool include_pair2,
  bool include_spec_raw,
  image_offsets_t *out
) {
  const size_t img_max = 0x7FFFFFFFU;
  memset(out, 0, sizeof(*out));
  size_t cur = PTOK_IMAGE_HEADER_BYTES;
  if (ver >= 2U) {
    out->off_v2_ext = cur;
    if (!ptok_checked_add_bounded(cur, PTOK_V2_EXT_HDR_BYTES, img_max, &cur)) return false;
  }
  if (ver == 3U) {
    out->off_v3_ext = cur;
    if (!ptok_checked_add_bounded(cur, PTOK_V3_EXT_HDR_BYTES, img_max, &cur)) return false;
  }
  out->off_byte_rank = cur;
  if (!ptok_checked_add_bounded(cur, 256U * sizeof(uint32_t), img_max, &cur)) return false;
  out->off_pair2 = cur;
  if (include_pair2) {
    if (!ptok_checked_add_bounded(cur, PTOK_PAIR2_TABLE_LEN * sizeof(uint32_t), img_max, &cur)) return false;
  }
  out->off_hash = cur;
  if ((size_t)hash_cap > img_max / sizeof(ptok_hash_slot_t)) return false;
  if (!ptok_checked_add_bounded(cur, (size_t)hash_cap * sizeof(ptok_hash_slot_t), img_max, &cur)) return false;
  out->off_id = cur;
  size_t id_count = (size_t)max_token_id + 1U;
  if (id_count == 0U || id_count > img_max / sizeof(ptok_id_entry_t)) return false;
  if (!ptok_checked_add_bounded(cur, id_count * sizeof(ptok_id_entry_t), img_max, &cur)) return false;
  out->off_spec = cur;
  if (!ptok_checked_add_bounded(cur, (size_t)n_specials * sizeof(ptok_special_entry_t), img_max, &cur)) return false;
  out->off_spec_raw = cur;
  if (ver == 3U && include_spec_raw && n_specials > 0U) {
    if (!ptok_checked_add_bounded(cur, (size_t)n_specials * sizeof(ptok_id_entry_t), img_max, &cur)) return false;
  }
  out->off_pair_merges = cur;
  if (ver >= 2U && pair_merge_cap > 0U) {
    if ((size_t)pair_merge_cap > img_max / sizeof(ptok_pair_merge_slot_t)) return false;
    if (!ptok_checked_add_bounded(cur, (size_t)pair_merge_cap * sizeof(ptok_pair_merge_slot_t), img_max, &cur)) return false;
  }
  out->off_unigram_nodes = cur;
  if (ver >= 2U && n_unigram_nodes > 0U) {
    if ((size_t)n_unigram_nodes > img_max / sizeof(ptok_unigram_node_t)) return false;
    if (!ptok_checked_add_bounded(cur, (size_t)n_unigram_nodes * sizeof(ptok_unigram_node_t), img_max, &cur)) return false;
  }
  out->off_unigram_edges = cur;
  if (ver >= 2U && n_unigram_edges > 0U) {
    if ((size_t)n_unigram_edges > img_max / sizeof(ptok_unigram_edge_t)) return false;
    if (!ptok_checked_add_bounded(cur, (size_t)n_unigram_edges * sizeof(ptok_unigram_edge_t), img_max, &cur)) return false;
  }
  out->off_blob = cur;
  if ((size_t)blob_len > img_max) return false;
  size_t blob_aligned = 0U;
  if (!ptok_align_up8_bounded((size_t)blob_len, img_max, &blob_aligned)) return false;
  if (!ptok_checked_add_bounded(cur, blob_aligned, img_max, &cur)) return false;
  out->total = cur;
  return true;
}

void populate_special_masks(ptok_vocab_t *v) {
  v->special_first_mask_lo = 0ULL;
  v->special_first_mask_hi = 0ULL;
  v->has_high_byte_special = false;
  for (uint32_t i = 0U; i < v->n_specials; i++) {
    uint8_t fb = v->specials[i].first_byte;
    if (fb < 64U) {
      v->special_first_mask_lo |= (1ULL << fb);
    } else if (fb < 128U) {
      v->special_first_mask_hi |= (1ULL << (fb - 64U));
    } else {
      v->has_high_byte_special = true;
    }
  }
}

ptok_status_t ptok_vocab_from_image_borrowed(
  const uint8_t *image,
  size_t image_len,
  bool verify_crc,
  ptok_vocab_t **out_vocab
) {
  if (image == NULL || out_vocab == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  *out_vocab = NULL;
  if (image_len < PTOK_IMAGE_HEADER_BYTES || image_len > 0x7FFFFFFFU) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }
#ifndef PTOK_CBMC
  if (((uintptr_t)image % _Alignof(uint32_t)) != 0U) {
    return PTOK_ERR_INVALID_ARG;
  }
#endif
  if (!PtokWire_ptok_check_magic8((uint8_t *)image, (uint32_t)PTOK_IMAGE_HEADER_BYTES)) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }
  for (size_t z = 40U; z < PTOK_IMAGE_HEADER_BYTES; z++) {
    if (image[z] != 0U) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  uint8_t ver = image[4U];
  uint8_t prof = image[5U];
  uint8_t hash_exp = image[6U];
  uint8_t flg = image[7U];
#ifndef PTOK_CBMC
  if (ver >= 2U && ((uintptr_t)image % 8U) != 0U) {
    return PTOK_ERR_INVALID_ARG;
  }
#endif

  ptok_model_kind_t model_kind = PTOK_MODEL_BPE_BYTES;
  ptok_metaspace_prepend_t metaspace_prepend = PTOK_METASPACE_NONE;
  bool has_byte_fallback = false;
  if (ver >= 2U) {
    has_byte_fallback = ((flg & 1U) != 0U);
    model_kind = (ptok_model_kind_t)((flg / 2U) % 4U);
    metaspace_prepend = (ptok_metaspace_prepend_t)(flg / 8U);
  }

  uint32_t n_mergeable = ptok_read_le32(image, image_len, 8U);
  uint32_t n_specials = ptok_read_le32(image, image_len, 12U);
  uint32_t max_token_id = ptok_read_le32(image, image_len, 16U);
  uint32_t max_token_bytes = ptok_read_le32(image, image_len, 20U);
  uint32_t blob_len = ptok_read_le32(image, image_len, 24U);
  uint32_t has_pair2 = ptok_read_le32(image, image_len, 28U);
  uint32_t total_bytes = ptok_read_le32(image, image_len, 32U);
  uint32_t expected_crc = ptok_read_le32(image, image_len, 36U);

  uint32_t hash_cap = 1U << hash_exp;
  uint32_t min_mergeable = (ver == 1U || model_kind == PTOK_MODEL_BPE_BYTES) ? 256U : 1U;
  uint32_t min_max_id = (ver == 1U || model_kind == PTOK_MODEL_BPE_BYTES) ? 255U : 0U;
  uint32_t max_specs_for_ver = (ver <= 2U) ? 1024U : PTOK_MAX_SPECIAL_TOKENS;
  if (n_mergeable < min_mergeable || n_mergeable > (hash_cap >> 1U) ||
      n_specials > max_specs_for_ver ||
      max_token_id < min_max_id || max_token_id > 2097152U ||
      max_token_bytes == 0U || max_token_bytes > PTOK_MAX_TOKEN_BYTES ||
      has_pair2 > 1U || (size_t)total_bytes != image_len) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }
  if (model_kind != PTOK_MODEL_BPE_BYTES && has_pair2 != 0U) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  uint32_t pair_merge_exp = 0U;
  uint32_t pair_merge_cap = 0U;
  uint32_t n_pair_merges = 0U;
  uint32_t unk_id = PTOK_RANK_NONE;
  bool fuse_unk = false;
  bool ignore_merges = false;
  bool is_byte_level = (model_kind == PTOK_MODEL_BPE_BYTES);
  bool byte_level_prefix_space = false;
  bool decode_byte_fallback = false;
  bool decode_metaspace = false;
  bool decode_strip_metaspace = false;
  uint32_t n_unigram_nodes = 0U;
  uint32_t n_unigram_edges = 0U;
  double unk_log_score = -10.0;
  uint32_t wp_max_chars = 100U;
  uint32_t v3_dec_flags = 0U;
  uint8_t norm_steps[PTOK_MAX_NORM_STEPS];
  memset(norm_steps, 0, sizeof(norm_steps));
  uint8_t cont_prefix_len = 0U;
  uint8_t end_suffix_len = 0U;
  uint8_t dec_strip_byte = 0U;
  uint8_t dec_strip_start = 0U;
  uint8_t dec_strip_stop = 0U;
  bool has_nonspecial_added = false;
  bool has_spec_raw = false;
  bool post_unsupported = false;
  uint8_t post_n_prefix = 0U;
  uint8_t post_n_suffix = 0U;
  uint8_t cont_prefix[16];
  uint8_t end_suffix[16];
  uint32_t post_prefix_ids[PTOK_MAX_POST_IDS];
  uint32_t post_suffix_ids[PTOK_MAX_POST_IDS];
  memset(cont_prefix, 0, sizeof(cont_prefix));
  memset(end_suffix, 0, sizeof(end_suffix));
  memset(post_prefix_ids, 0, sizeof(post_prefix_ids));
  memset(post_suffix_ids, 0, sizeof(post_suffix_ids));

  if (ver >= 2U) {
    size_t min_hdr = PTOK_IMAGE_HEADER_BYTES + PTOK_V2_EXT_HDR_BYTES +
                     (ver == 3U ? PTOK_V3_EXT_HDR_BYTES : 0U);
    if (image_len < min_hdr) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    const size_t eoff = PTOK_IMAGE_HEADER_BYTES;
    pair_merge_exp = ptok_read_le32(image, image_len, eoff + 0U);
    n_pair_merges = ptok_read_le32(image, image_len, eoff + 4U);
    unk_id = ptok_read_le32(image, image_len, eoff + 8U);
    uint32_t eflags = ptok_read_le32(image, image_len, eoff + 12U);
    if (eflags > 127U) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    fuse_unk = ((eflags & PTOK_V2_EXT_FLAG_FUSE_UNK) != 0U);
    ignore_merges = ((eflags & PTOK_V2_EXT_FLAG_IGNORE_MERGES) != 0U);
    is_byte_level = (model_kind == PTOK_MODEL_BPE_BYTES) ||
                    ((eflags & PTOK_V2_EXT_FLAG_BYTE_LEVEL) != 0U);
    byte_level_prefix_space = ((eflags & PTOK_V2_EXT_FLAG_BL_PREFIX_SPACE) != 0U);
    decode_byte_fallback = ((eflags & PTOK_V2_EXT_FLAG_DEC_BYTE_FALLBACK) != 0U);
    decode_metaspace = ((eflags & PTOK_V2_EXT_FLAG_DEC_METASPACE) != 0U);
    decode_strip_metaspace = ((eflags & PTOK_V2_EXT_FLAG_DEC_STRIP_META) != 0U);
    n_unigram_nodes = ptok_read_le32(image, image_len, eoff + 16U);
    n_unigram_edges = ptok_read_le32(image, image_len, eoff + 20U);
    uint64_t ubits_lo = (uint64_t)ptok_read_le32(image, image_len, eoff + 24U);
    uint64_t ubits_hi = (uint64_t)ptok_read_le32(image, image_len, eoff + 28U);
    uint64_t ubits = (ubits_hi << 32U) | ubits_lo;
    if (!ieee754_double_is_finite(ubits)) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    memcpy(&unk_log_score, &ubits, sizeof(double));

    if (ver == 3U) {
      const size_t v3off = PTOK_IMAGE_HEADER_BYTES + PTOK_V2_EXT_HDR_BYTES;
      wp_max_chars = ptok_read_le32(image, image_len, v3off + 0U);
      v3_dec_flags = ptok_read_le32(image, image_len, v3off + 4U);
      if (v3_dec_flags > PTOK_V3_DEC_FLAGS_MAX) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      memcpy(norm_steps, image + v3off + 8U, PTOK_MAX_NORM_STEPS);
      bool saw_zero_op = false;
      for (size_t ns = 0U; ns < PTOK_MAX_NORM_STEPS; ns++) {
        if (norm_steps[ns] > PTOK_NORM_OP_MAX || (saw_zero_op && norm_steps[ns] != 0U)) {
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        if (norm_steps[ns] == 0U) saw_zero_op = true;
      }
      cont_prefix_len = image[v3off + 16U];
      end_suffix_len = image[v3off + 17U];
      dec_strip_byte = image[v3off + 18U];
      dec_strip_start = image[v3off + 19U];
      dec_strip_stop = image[v3off + 20U];
      uint8_t ns_flag = image[v3off + 21U];
      uint8_t p_flags = image[v3off + 22U];
      post_n_prefix = image[v3off + 23U];
      post_n_suffix = image[v3off + 24U];
      uint8_t raw_flag = image[v3off + 25U];
      if (cont_prefix_len > PTOK_MAX_AFFIX_BYTES || end_suffix_len > PTOK_MAX_AFFIX_BYTES ||
          ns_flag > 1U || p_flags > 1U || raw_flag > 1U ||
          (raw_flag != 0U && n_specials == 0U) ||
          post_n_prefix > PTOK_MAX_POST_IDS || post_n_suffix > PTOK_MAX_POST_IDS ||
          (p_flags != 0U && (post_n_prefix != 0U || post_n_suffix != 0U))) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      has_nonspecial_added = (ns_flag != 0U);
      has_spec_raw = (raw_flag != 0U);
      post_unsupported = (p_flags != 0U);
      for (size_t rp = 26U; rp < 32U; rp++) {
        if (image[v3off + rp] != 0U) return PTOK_ERR_CORRUPT_VOCAB;
      }
      memcpy(cont_prefix, image + v3off + 32U, 16U);
      memcpy(end_suffix, image + v3off + 48U, 16U);
      for (size_t z = cont_prefix_len; z < 16U; z++) {
        if (cont_prefix[z] != 0U) return PTOK_ERR_CORRUPT_VOCAB;
      }
      for (size_t z = end_suffix_len; z < 16U; z++) {
        if (end_suffix[z] != 0U) return PTOK_ERR_CORRUPT_VOCAB;
      }
      for (size_t pk = 0U; pk < PTOK_MAX_POST_IDS; pk++) {
        post_prefix_ids[pk] = ptok_read_le32(image, image_len, v3off + 64U + pk * 4U);
        post_suffix_ids[pk] = ptok_read_le32(image, image_len, v3off + 80U + pk * 4U);
        if ((pk >= (size_t)post_n_prefix && post_prefix_ids[pk] != 0U) ||
            (pk >= (size_t)post_n_suffix && post_suffix_ids[pk] != 0U)) {
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
    }

    if (model_kind == PTOK_MODEL_BPE_BYTES) {
      if (pair_merge_exp != 0U || n_pair_merges != 0U ||
          n_unigram_nodes != 0U || n_unigram_edges != 0U) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    } else if (model_kind == PTOK_MODEL_BPE_PAIRS) {
      if (n_unigram_nodes != 0U || n_unigram_edges != 0U) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      if (pair_merge_exp == 0U) {
        if (n_pair_merges != 0U) return PTOK_ERR_CORRUPT_VOCAB;
      } else {
        if (pair_merge_exp < 4U || pair_merge_exp > 23U) return PTOK_ERR_CORRUPT_VOCAB;
        pair_merge_cap = 1U << pair_merge_exp;
        if (n_pair_merges > (pair_merge_cap >> 1U)) return PTOK_ERR_CORRUPT_VOCAB;
      }
    } else if (model_kind == PTOK_MODEL_UNIGRAM) {
      if (pair_merge_exp != 0U || n_pair_merges != 0U ||
          n_unigram_nodes < 1U || n_unigram_nodes > 16777216U ||
          n_unigram_edges > 16777216U ||
          unk_id > max_token_id ||
          unk_log_score < -1.0e200 || unk_log_score > 1.0e200) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    } else if (ver == 3U && model_kind == PTOK_MODEL_WORDPIECE) {
      if (pair_merge_exp != 0U || n_pair_merges != 0U ||
          n_unigram_nodes != 0U || n_unigram_edges != 0U ||
          unk_id > max_token_id || wp_max_chars == 0U || wp_max_chars > 65536U) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    } else {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    if (unk_id != PTOK_RANK_NONE && unk_id > max_token_id) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  image_offsets_t offs;
  if (!compute_image_section_offsets_v12(
        ver, hash_cap, max_token_id, n_specials, pair_merge_cap,
        n_unigram_nodes, n_unigram_edges, blob_len, has_pair2 != 0U, has_spec_raw, &offs) ||
      offs.total != image_len) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  if (verify_crc) {
    if (image_compute_crc32c(image, image_len) != expected_crc) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  const uint32_t *byte_to_rank = (const uint32_t *)(const void *)(image + offs.off_byte_rank);
  const uint32_t *pair2_to_rank = has_pair2 != 0U ? (const uint32_t *)(const void *)(image + offs.off_pair2) : NULL;
  const ptok_hash_slot_t *hash_slots = (const ptok_hash_slot_t *)(const void *)(image + offs.off_hash);
  const ptok_id_entry_t *id_table = (const ptok_id_entry_t *)(const void *)(image + offs.off_id);
  const ptok_special_entry_t *specials = (const ptok_special_entry_t *)(const void *)(image + offs.off_spec);
  const ptok_id_entry_t *spec_raw_keys =
    (ver == 3U && has_spec_raw && n_specials > 0U)
      ? (const ptok_id_entry_t *)(const void *)(image + offs.off_spec_raw)
      : NULL;
  const ptok_pair_merge_slot_t *pair_merges =
    (ver >= 2U && pair_merge_cap > 0U)
      ? (const ptok_pair_merge_slot_t *)(const void *)(image + offs.off_pair_merges)
      : NULL;
  const ptok_unigram_node_t *unigram_nodes =
    (ver >= 2U && n_unigram_nodes > 0U)
      ? (const ptok_unigram_node_t *)(const void *)(image + offs.off_unigram_nodes)
      : NULL;
  const ptok_unigram_edge_t *unigram_edges =
    (ver >= 2U && n_unigram_edges > 0U)
      ? (const ptok_unigram_edge_t *)(const void *)(image + offs.off_unigram_edges)
      : NULL;
  const uint8_t *blob = image + offs.off_blob;

  /* Always validate special tokens (<= PTOK_MAX_SPECIAL_TOKENS) and v3 post_processor IDs */
  for (uint32_t s = 0U; s < n_specials; s++) {
    uint32_t off = specials[s].off;
    uint32_t len = specials[s].len;
    uint32_t tid = specials[s].token_id;
    uint8_t max_pad0 = (ver == 3U && has_nonspecial_added) ? 2U : 0U;
    if (tid > max_token_id ||
        len == 0U || len > max_token_bytes || off > blob_len || blob_len - off < len) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    bool id_match = (ver == 3U)
      ? (id_table[tid].off != PTOK_RANK_NONE)
      : (id_table[tid].off == off && id_table[tid].len == len);
    if (!id_match ||
        specials[s].first_byte != blob[off] ||
        specials[s].pad[0] > max_pad0 || specials[s].pad[1] != 0U || specials[s].pad[2] != 0U) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    for (uint32_t j = 0U; j < len; j++) {
      if (blob[off + j] == 0U) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }
    if (spec_raw_keys != NULL) {
      uint32_t roff = spec_raw_keys[s].off;
      uint32_t rlen = spec_raw_keys[s].len;
      if (rlen == 0U || rlen > max_token_bytes || roff > blob_len || blob_len - roff < rlen) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      for (uint32_t j = 0U; j < rlen; j++) {
        if (blob[roff + j] == 0U) {
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
    }
  }
  for (size_t pk = 0U; pk < (size_t)post_n_prefix; pk++) {
    uint32_t pid = post_prefix_ids[pk];
    if (pid > max_token_id || id_table[pid].off == PTOK_RANK_NONE) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }
  for (size_t sk = 0U; sk < (size_t)post_n_suffix; sk++) {
    uint32_t sid = post_suffix_ids[sk];
    if (sid > max_token_id || id_table[sid].off == PTOK_RANK_NONE) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  if (verify_crc) {
    for (uint32_t id = 0U; id <= max_token_id; id++) {
      uint32_t off = id_table[id].off;
      uint32_t len = id_table[id].len;
      if (off == PTOK_RANK_NONE) {
        if (len != 0U) return PTOK_ERR_CORRUPT_VOCAB;
      } else {
        if (len == 0U || len > max_token_bytes || off > blob_len || blob_len - off < len) {
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
    }
    if (unk_id != PTOK_RANK_NONE && id_table[unk_id].off == PTOK_RANK_NONE) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }

    /* Track assigned `id_table` IDs: bit 0 (`1U`) = mergeable, bit 1 (`2U`) = special/added.
       In `ver == 1U` (tiktoken), mergeable and special IDs are strictly disjoint; in `ver >= 2U`
       (HuggingFace `tokenizer.json`), an `AddedToken` may share an ID with `model.vocab`. */
    uint8_t *id_kind = (uint8_t *)calloc((size_t)max_token_id + 1U, 1U);
    if (id_kind == NULL) {
      return PTOK_ERR_OOM;
    }
    for (uint32_t s = 0U; s < n_specials; s++) {
      uint32_t tid = specials[s].token_id;
      if (id_kind[tid] == 0U) {
        bool sp_id_ok = (ver >= 3U && is_byte_level) ||
                        (id_table[tid].off == specials[s].off && id_table[tid].len == specials[s].len);
        if (!sp_id_ok && ver >= 2U && decode_byte_fallback) {
          const uint8_t *hex_cand = NULL;
          if (specials[s].len == 6U) {
            hex_cand = blob + specials[s].off;
          }
          uint8_t fb_val = 0U;
          bool hex_ok = (hex_cand != NULL &&
                         PtokWire_parse_hex_byte_token((uint8_t *)hex_cand, 6U, &fb_val));
          if (!hex_ok && spec_raw_keys != NULL && spec_raw_keys[s].len == 6U) {
            hex_ok = PtokWire_parse_hex_byte_token(
              (uint8_t *)(blob + spec_raw_keys[s].off), 6U, &fb_val);
          }
          if (hex_ok && id_table[tid].off != PTOK_RANK_NONE && id_table[tid].len == 1U &&
              blob[id_table[tid].off] == fb_val) {
            sp_id_ok = true;
          }
        }
        if (!sp_id_ok) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      } else if (ver < 3U || id_kind[tid] != 2U) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      for (uint32_t s2 = 0U; s2 < s; s2++) {
        bool same_stage = ((specials[s].pad[0] == 2U) == (specials[s2].pad[0] == 2U));
        if (same_stage && specials[s].len == specials[s2].len &&
            memcmp(blob + specials[s].off, blob + specials[s2].off, (size_t)specials[s].len) == 0) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
      id_kind[tid] |= 2U;
    }

    uint32_t occupied = 0U;
    uint32_t expected_pair2 = 0U;
    uint32_t mask = hash_cap - 1U;
    for (uint32_t k = 0U; k < hash_cap; k++) {
      uint32_t r = hash_slots[k].rank;
      if (r != PTOK_RANK_NONE) {
        occupied++;
        uint32_t off = hash_slots[k].off;
        uint32_t len = hash_slots[k].len;
        if (r > max_token_id || off == PTOK_RANK_NONE || len == 0U || len > max_token_bytes ||
            off > blob_len || blob_len - off < len ||
            (id_kind[r] & 1U) != 0U || (ver == 1U && id_kind[r] != 0U)) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        bool id_ok = (id_table[r].off == off && id_table[r].len == len) ||
                     (ver >= 2U && (id_kind[r] & 2U) != 0U);
        if (!id_ok && ver >= 2U && decode_byte_fallback && len == 6U) {
          uint8_t fb_val = 0U;
          if (PtokWire_parse_hex_byte_token((uint8_t *)(blob + off), 6U, &fb_val) &&
              id_table[r].off != PTOK_RANK_NONE && id_table[r].len == 1U &&
              blob[id_table[r].off] == fb_val && byte_to_rank[fb_val] == r) {
            id_ok = true;
          }
        }
        if (!id_ok) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        uint32_t calc_h32 = ptok_hash_bytes32(blob + off, (size_t)len);
        if (hash_slots[k].hash32 != calc_h32) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        id_kind[r] |= 1U;
        if (len == 2U) {
          expected_pair2++;
        }
      }
    }
    if (occupied != n_mergeable) {
      free(id_kind);
      return PTOK_ERR_CORRUPT_VOCAB;
    }

    for (uint32_t id = 0U; id <= max_token_id; id++) {
      bool assigned = (id_table[id].off != PTOK_RANK_NONE);
      if (assigned != (id_kind[id] != 0U)) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }

    bool require_all_256_bytes = (ver == 1U || model_kind == PTOK_MODEL_BPE_BYTES);
    for (uint32_t b = 0U; b < 256U; b++) {
      uint32_t r = byte_to_rank[b];
      if (r == PTOK_RANK_NONE) {
        if (require_all_256_bytes) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      } else {
        if (r > max_token_id || (id_kind[r] & 1U) == 0U) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        bool byte_map_ok = (id_table[r].len == 1U && blob[id_table[r].off] == (uint8_t)b);
        if (!byte_map_ok && ver >= 2U && has_byte_fallback && !decode_byte_fallback &&
            id_table[r].len == 6U) {
          uint8_t fb_val = 0U;
          if (PtokWire_parse_hex_byte_token((uint8_t *)(blob + id_table[r].off), 6U, &fb_val) &&
              fb_val == (uint8_t)b) {
            byte_map_ok = true;
          }
        }
        if (!byte_map_ok) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
    }

    uint64_t total_probe_steps = 0ULL;
    uint64_t max_probe_budget = (uint64_t)hash_cap * 32ULL;
    for (uint32_t k = 0U; k < hash_cap; k++) {
      uint32_t r = hash_slots[k].rank;
      if (r != PTOK_RANK_NONE) {
        const uint8_t *tbytes = blob + hash_slots[k].off;
        size_t tlen = (size_t)hash_slots[k].len;
        uint32_t found_slot = 0U;
        uint32_t found_rank = PTOK_RANK_NONE;
        if (!hash_table_lookup_slot(
              hash_slots, hash_cap, mask, blob, tbytes, tlen,
              &total_probe_steps, max_probe_budget, &found_slot, &found_rank) ||
            found_slot != k || found_rank != r) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        if ((require_all_256_bytes || is_byte_level) && tlen == 1U && byte_to_rank[tbytes[0]] != r) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
    }

    if (pair2_to_rank != NULL) {
      uint32_t actual_pair2 = 0U;
      for (uint32_t p = 0U; p < PTOK_PAIR2_TABLE_LEN; p++) {
        uint32_t r = pair2_to_rank[p];
        if (r != PTOK_RANK_NONE) {
          actual_pair2++;
          uint8_t b0 = (uint8_t)(p >> 8U);
          uint8_t b1 = (uint8_t)(p & 0xFFU);
          if (r > max_token_id || (id_kind[r] & 1U) == 0U || id_table[r].len != 2U ||
              blob[id_table[r].off] != b0 || blob[id_table[r].off + 1U] != b1) {
            free(id_kind);
            return PTOK_ERR_CORRUPT_VOCAB;
          }
        }
      }
      if (actual_pair2 != expected_pair2) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }

    /* Audit `pair_merges` open-addressing table & surface concatenation (`BPE_PAIRS`) */
    if (pair_merges != NULL && pair_merge_cap > 0U) {
      uint32_t *surf_off_by_id = (uint32_t *)malloc(((size_t)max_token_id + 1U) * sizeof(uint32_t));
      uint32_t *surf_len_by_id = (uint32_t *)malloc(((size_t)max_token_id + 1U) * sizeof(uint32_t));
      if (surf_off_by_id == NULL || surf_len_by_id == NULL) {
        free(surf_off_by_id);
        free(surf_len_by_id);
        free(id_kind);
        return PTOK_ERR_OOM;
      }
      for (uint32_t k = 0U; k < hash_cap; k++) {
        uint32_t r = hash_slots[k].rank;
        if (r != PTOK_RANK_NONE) {
          surf_off_by_id[r] = hash_slots[k].off;
          surf_len_by_id[r] = hash_slots[k].len;
        }
      }
      uint32_t pm_occ = 0U;
      uint32_t pm_mask = pair_merge_cap - 1U;
      uint64_t pm_steps = 0ULL;
      uint64_t pm_budget = (uint64_t)pair_merge_cap * 32ULL;
      for (uint32_t k = 0U; k < pair_merge_cap; k++) {
        uint64_t pk = pair_merges[k].pair_key;
        if (pk != PTOK_PAIR_KEY_EMPTY) {
          pm_occ++;
          uint32_t lid = (uint32_t)(pk >> 32U);
          uint32_t rid = (uint32_t)pk;
          uint32_t mrk = pair_merges[k].rank;
          uint32_t mid = pair_merges[k].merged_id;
          if (lid > max_token_id || rid > max_token_id || mid > max_token_id ||
              (id_kind[lid] & 1U) == 0U || (id_kind[rid] & 1U) == 0U || (id_kind[mid] & 1U) == 0U ||
              mrk == PTOK_RANK_NONE) {
            free(surf_off_by_id);
            free(surf_len_by_id);
            free(id_kind);
            return PTOK_ERR_CORRUPT_VOCAB;
          }
          uint32_t ll = surf_len_by_id[lid];
          uint32_t rl = surf_len_by_id[rid];
          uint32_t ml = surf_len_by_id[mid];
          uint32_t r_off = surf_off_by_id[rid];
          uint32_t r_eff_len = rl;
          if (cont_prefix_len > 0U && rl > cont_prefix_len &&
              memcmp(blob + r_off, cont_prefix, (size_t)cont_prefix_len) == 0) {
            r_off += cont_prefix_len;
            r_eff_len -= cont_prefix_len;
          }
          if (ll + r_eff_len != ml ||
              memcmp(blob + surf_off_by_id[lid], blob + surf_off_by_id[mid], (size_t)ll) != 0 ||
              memcmp(blob + r_off, blob + surf_off_by_id[mid] + ll, (size_t)r_eff_len) != 0) {
            free(surf_off_by_id);
            free(surf_len_by_id);
            free(id_kind);
            return PTOK_ERR_CORRUPT_VOCAB;
          }
          uint32_t fslot = 0U, frank = 0U, fmid = 0U;
          if (!pair_merge_lookup_slot(
                pair_merges, pair_merge_cap, pm_mask, pk,
                &pm_steps, pm_budget, &fslot, &frank, &fmid) ||
              fslot != k || frank != mrk || fmid != mid) {
            free(surf_off_by_id);
            free(surf_len_by_id);
            free(id_kind);
            return PTOK_ERR_CORRUPT_VOCAB;
          }
        }
      }
      free(surf_off_by_id);
      free(surf_len_by_id);
      if (pm_occ != n_pair_merges) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }

    /* Audit `unigram_nodes` & `unigram_edges` flat trie + terminal surface-path match (`UNIGRAM`) */
    if (model_kind == PTOK_MODEL_UNIGRAM) {
      if (unigram_nodes == NULL || (n_unigram_edges > 0U && unigram_edges == NULL)) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      uint32_t *surf_off_by_id = (uint32_t *)malloc(((size_t)max_token_id + 1U) * sizeof(uint32_t));
      uint32_t *surf_len_by_id = (uint32_t *)malloc(((size_t)max_token_id + 1U) * sizeof(uint32_t));
      uint8_t *seen_in_trie = (uint8_t *)calloc((size_t)max_token_id + 1U, 1U);
      uint32_t *parent_node = (uint32_t *)malloc((size_t)n_unigram_nodes * sizeof(uint32_t));
      uint16_t *node_depth = (uint16_t *)calloc((size_t)n_unigram_nodes, sizeof(uint16_t));
      uint8_t *parent_byte = (uint8_t *)calloc((size_t)n_unigram_nodes, 1U);
      if (surf_off_by_id == NULL || surf_len_by_id == NULL || seen_in_trie == NULL ||
          parent_node == NULL || node_depth == NULL || parent_byte == NULL) {
        free(surf_off_by_id);
        free(surf_len_by_id);
        free(seen_in_trie);
        free(parent_node);
        free(node_depth);
        free(parent_byte);
        free(id_kind);
        return PTOK_ERR_OOM;
      }
      for (uint32_t id = 0U; id <= max_token_id; id++) {
        surf_off_by_id[id] = id_table[id].off;
        surf_len_by_id[id] = id_table[id].len;
      }
      for (uint32_t k = 0U; k < hash_cap; k++) {
        uint32_t r = hash_slots[k].rank;
        if (r != PTOK_RANK_NONE) {
          surf_off_by_id[r] = hash_slots[k].off;
          surf_len_by_id[r] = hash_slots[k].len;
        }
      }
      for (uint32_t u = 0U; u < n_unigram_nodes; u++) {
        parent_node[u] = PTOK_RANK_NONE;
      }

      bool trie_ok = true;
      for (uint32_t u = 0U; u < n_unigram_nodes; u++) {
        if (u > 0U && parent_node[u] == PTOK_RANK_NONE) {
          trie_ok = false;
          break;
        }
        const ptok_unigram_node_t *nd = &unigram_nodes[u];
        if (nd->first_edge > n_unigram_edges ||
            n_unigram_edges - nd->first_edge < (uint32_t)nd->n_edges) {
          trie_ok = false;
          break;
        }
        if (nd->has_tok != 0U) {
          uint64_t sbits = 0ULL;
          memcpy(&sbits, &nd->log_score, sizeof(double));
          if (u == 0U || nd->tok_id > max_token_id || id_kind[nd->tok_id] == 0U ||
              !ieee754_double_is_finite(sbits) ||
              nd->log_score < -1.0e200 || nd->log_score > 1.0e200) {
            trie_ok = false;
            break;
          }
          uint32_t tid = nd->tok_id;
          uint32_t exp_off = surf_off_by_id[tid];
          uint32_t exp_len = surf_len_by_id[tid];
          uint16_t dep = node_depth[u];
          if (exp_len != (uint32_t)dep) {
            trie_ok = false;
            break;
          }
          uint32_t walk = u;
          for (uint16_t step = dep; step > 0U; step--) {
            if (blob[exp_off + (uint32_t)(step - 1U)] != parent_byte[walk]) {
              trie_ok = false;
              break;
            }
            walk = parent_node[walk];
          }
          if (!trie_ok || walk != 0U || seen_in_trie[tid] != 0U) {
            trie_ok = false;
            break;
          }
          seen_in_trie[tid] = 1U;
        }
        uint8_t prev_byte = 0U;
        for (uint16_t e = 0U; e < nd->n_edges; e++) {
          const ptok_unigram_edge_t *ed = &unigram_edges[nd->first_edge + (uint32_t)e];
          uint32_t ch = ed->child_node;
          if (ch <= u || ch >= n_unigram_nodes || parent_node[ch] != PTOK_RANK_NONE ||
              (uint32_t)node_depth[u] + 1U > max_token_bytes) {
            trie_ok = false;
            break;
          }
          if (e > 0U && ed->byte_val <= prev_byte) {
            trie_ok = false;
            break;
          }
          prev_byte = ed->byte_val;
          parent_node[ch] = u;
          node_depth[ch] = (uint16_t)(node_depth[u] + 1U);
          parent_byte[ch] = ed->byte_val;
        }
        if (!trie_ok) {
          break;
        }
      }
      if (trie_ok) {
        /* Reverse check: every mergeable vocabulary ID (`(id_kind[id] & 1U) != 0`) must appear in the trie */
        for (uint32_t id = 0U; id <= max_token_id; id++) {
          if ((id_kind[id] & 1U) != 0U && seen_in_trie[id] == 0U) {
            trie_ok = false;
            break;
          }
        }
      }
      free(surf_off_by_id);
      free(surf_len_by_id);
      free(seen_in_trie);
      free(parent_node);
      free(node_depth);
      free(parent_byte);
      if (!trie_ok) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }
    free(id_kind);
  }

  ptok_vocab_t *v = (ptok_vocab_t *)malloc(sizeof(ptok_vocab_t));
  if (v == NULL) {
    return PTOK_ERR_OOM;
  }
  memset(v, 0, sizeof(*v));
  v->profile = (ptok_profile_t)prof;
  v->model_kind = model_kind;
  v->metaspace_prepend = metaspace_prepend;
  v->has_byte_fallback = has_byte_fallback;
  v->decode_byte_fallback = decode_byte_fallback;
  v->decode_metaspace = decode_metaspace;
  v->decode_strip_metaspace = decode_strip_metaspace;
  v->ignore_merges = ignore_merges;
  v->is_byte_level = is_byte_level;
  v->byte_level_prefix_space = byte_level_prefix_space;
  v->n_mergeable = n_mergeable;
  v->n_specials = n_specials;
  v->max_token_id = max_token_id;
  v->max_token_bytes = max_token_bytes;
  v->hash_cap = hash_cap;
  v->hash_mask = hash_cap - 1U;
  v->hash_exp = hash_exp;
  v->pair_merge_exp = (uint8_t)pair_merge_exp;
  v->image_base = image;
  v->image_size = image_len;
  v->byte_to_rank = byte_to_rank;
  v->pair2_to_rank = pair2_to_rank;
  v->hash_slots = hash_slots;
  v->id_table = id_table;
  v->specials = specials;
  v->spec_raw_keys = spec_raw_keys;
  v->blob = blob;
  v->blob_len = blob_len;
  v->pair_merge_cap = pair_merge_cap;
  v->pair_merge_mask = pair_merge_cap > 0U ? (pair_merge_cap - 1U) : 0U;
  v->n_pair_merges = n_pair_merges;
  v->pair_merges = pair_merges;
  v->unk_id = unk_id;
  v->fuse_unk = fuse_unk;
  v->unk_log_score = unk_log_score;
  v->n_unigram_nodes = n_unigram_nodes;
  v->n_unigram_edges = n_unigram_edges;
  v->unigram_nodes = unigram_nodes;
  v->unigram_edges = unigram_edges;
  v->wp_max_chars = wp_max_chars;
  v->v3_dec_flags = v3_dec_flags;
  memcpy(v->norm_steps, norm_steps, PTOK_MAX_NORM_STEPS);
  v->cont_prefix_len = cont_prefix_len;
  v->end_suffix_len = end_suffix_len;
  v->dec_strip_byte = dec_strip_byte;
  v->dec_strip_start = dec_strip_start;
  v->dec_strip_stop = dec_strip_stop;
  v->has_nonspecial_added = has_nonspecial_added;
  v->post_unsupported = post_unsupported;
  v->post_n_prefix = post_n_prefix;
  v->post_n_suffix = post_n_suffix;
  memcpy(v->cont_prefix, cont_prefix, 16U);
  memcpy(v->end_suffix, end_suffix, 16U);
  memcpy(v->post_prefix_ids, post_prefix_ids, sizeof(post_prefix_ids));
  memcpy(v->post_suffix_ids, post_suffix_ids, sizeof(post_suffix_ids));
  populate_special_masks(v);
  *out_vocab = v;
  return PTOK_OK;
}

ptok_status_t ptok_vocab_build_from_desc(
  const ptok_vocab_build_desc_t *desc,
  ptok_vocab_t **out_vocab
) {
  if (desc == NULL || out_vocab == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  *out_vocab = NULL;
  bool has_spec_id_alias = false;
  bool has_spec_decoded_diff = false;
  bool has_spec_raw_diff = false;
  for (size_t s = 0U; s < desc->n_specials; s++) {
    if (desc->specials[s].decoded_len > 0U &&
        (desc->specials[s].decoded_off != desc->specials[s].off ||
         desc->specials[s].decoded_len != desc->specials[s].len)) {
      has_spec_decoded_diff = true;
    }
    if (desc->specials[s].raw_len > 0U &&
        (desc->specials[s].raw_off != desc->specials[s].off ||
         desc->specials[s].raw_len != desc->specials[s].len)) {
      has_spec_raw_diff = true;
    }
    for (size_t prev = 0U; prev < s && !has_spec_id_alias; prev++) {
      if (desc->specials[prev].token_id == desc->specials[s].token_id) {
        has_spec_id_alias = true;
        break;
      }
    }
  }
  bool need_v3 = (desc->model_kind == PTOK_MODEL_WORDPIECE ||
                  desc->profile > PTOK_PROFILE_LLAMA3 ||
                  desc->norm_steps[0] != PTOK_NORM_OP_NONE ||
                  desc->cont_prefix_len > 0U ||
                  desc->end_suffix_len > 0U ||
                  desc->v3_dec_flags != 0U ||
                  desc->has_nonspecial_added ||
                  desc->post_unsupported ||
                  desc->post_n_prefix > 0U ||
                  desc->post_n_suffix > 0U ||
                  desc->n_specials > 1024U ||
                  has_spec_id_alias ||
                  has_spec_decoded_diff ||
                  has_spec_raw_diff);
  bool emit_v1 = (!need_v3 &&
                  desc->model_kind == PTOK_MODEL_BPE_BYTES &&
                  desc->profile >= PTOK_PROFILE_R50K &&
                  desc->profile <= PTOK_PROFILE_O200K &&
                  desc->metaspace_prepend == PTOK_METASPACE_NONE &&
                  !desc->has_byte_fallback &&
                  !desc->decode_byte_fallback &&
                  !desc->decode_metaspace &&
                  !desc->byte_level_prefix_space);
  uint8_t ver = need_v3 ? 3U : (emit_v1 ? 1U : 2U);

  size_t min_items = (ver == 1U || desc->model_kind == PTOK_MODEL_BPE_BYTES) ? 256U : 1U;
  if (desc->n_mergeables < min_items || desc->n_mergeables > 2097152U ||
      desc->n_specials > PTOK_MAX_SPECIAL_TOKENS ||
      desc->blob_len == 0U || desc->blob_len > 0x7FFFFFFFU) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  uint32_t max_id = 0U;
  uint32_t max_tok_bytes = 1U;
  for (size_t i = 0U; i < desc->n_mergeables; i++) {
    const ptok_build_tok_t *it = &desc->mergeables[i];
    if (it->token_id == PTOK_RANK_NONE || it->token_id > 2097152U ||
        it->surface_len == 0U || it->surface_len > PTOK_MAX_TOKEN_BYTES ||
        it->decoded_len == 0U || it->decoded_len > PTOK_MAX_TOKEN_BYTES ||
        (size_t)it->surface_off > desc->blob_len || desc->blob_len - (size_t)it->surface_off < (size_t)it->surface_len ||
        (size_t)it->decoded_off > desc->blob_len || desc->blob_len - (size_t)it->decoded_off < (size_t)it->decoded_len) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    if (it->token_id > max_id) max_id = it->token_id;
    if (it->surface_len > max_tok_bytes) max_tok_bytes = it->surface_len;
    if (it->decoded_len > max_tok_bytes) max_tok_bytes = it->decoded_len;
  }
  for (size_t s = 0U; s < desc->n_specials; s++) {
    const ptok_build_spec_t *sp = &desc->specials[s];
    uint32_t doff = sp->decoded_len > 0U ? sp->decoded_off : sp->off;
    uint32_t dlen = sp->decoded_len > 0U ? sp->decoded_len : sp->len;
    uint32_t roff = sp->raw_len > 0U ? sp->raw_off : sp->off;
    uint32_t rlen = sp->raw_len > 0U ? sp->raw_len : sp->len;
    if (sp->token_id == PTOK_RANK_NONE || sp->token_id > 2097152U ||
        sp->len == 0U || sp->len > PTOK_MAX_TOKEN_BYTES ||
        dlen == 0U || dlen > PTOK_MAX_TOKEN_BYTES ||
        rlen == 0U || rlen > PTOK_MAX_TOKEN_BYTES ||
        (size_t)sp->off > desc->blob_len || desc->blob_len - (size_t)sp->off < (size_t)sp->len ||
        (size_t)doff > desc->blob_len || desc->blob_len - (size_t)doff < (size_t)dlen ||
        (size_t)roff > desc->blob_len || desc->blob_len - (size_t)roff < (size_t)rlen) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    if (sp->token_id > max_id) max_id = sp->token_id;
    if (sp->len > max_tok_bytes) max_tok_bytes = sp->len;
    if (dlen > max_tok_bytes) max_tok_bytes = dlen;
    if (rlen > max_tok_bytes) max_tok_bytes = rlen;
  }

  uint8_t hash_exp = 9U;
  while (hash_exp < 22U && ((1U << hash_exp) >> 1U) < (uint32_t)desc->n_mergeables) {
    hash_exp++;
  }
  uint32_t hash_cap = 1U << hash_exp;
  if ((uint32_t)desc->n_mergeables > (hash_cap >> 1U)) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  uint32_t pair_merge_exp = 0U;
  uint32_t pair_merge_cap = 0U;
  if (desc->model_kind == PTOK_MODEL_BPE_PAIRS && desc->n_merges > 0U) {
    pair_merge_exp = 4U;
    while (pair_merge_exp < 23U && ((1U << pair_merge_exp) >> 1U) < (uint32_t)desc->n_merges) {
      pair_merge_exp++;
    }
    pair_merge_cap = 1U << pair_merge_exp;
    if (desc->n_merges > (size_t)(pair_merge_cap >> 1U)) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

#ifdef PTOK_NO_PAIR2_CACHE
  bool include_pair2 = false;
#else
  bool include_pair2 = (desc->model_kind == PTOK_MODEL_BPE_BYTES &&
                        max_tok_bytes >= 2U && desc->n_mergeables >= 512U);
#endif

  image_offsets_t offs;
  if (!compute_image_section_offsets_v12(
        ver, hash_cap, max_id, (uint32_t)desc->n_specials,
        pair_merge_cap, desc->n_unigram_nodes, desc->n_unigram_edges,
        (uint32_t)desc->blob_len, include_pair2, has_spec_raw_diff, &offs)) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  uint8_t *img = (uint8_t *)malloc(offs.total);
  if (img == NULL) {
    return PTOK_ERR_OOM;
  }
  memset(img, 0, PTOK_IMAGE_HEADER_BYTES);
  if (offs.total > offs.off_blob + desc->blob_len) {
    memset(img + offs.off_blob + desc->blob_len, 0, offs.total - (offs.off_blob + desc->blob_len));
  }

  uint32_t *byte_to_rank = (uint32_t *)(void *)(img + offs.off_byte_rank);
  uint32_t *pair2_to_rank = include_pair2 ? (uint32_t *)(void *)(img + offs.off_pair2) : NULL;
  ptok_hash_slot_t *hash_slots = (ptok_hash_slot_t *)(void *)(img + offs.off_hash);
  ptok_id_entry_t *id_table = (ptok_id_entry_t *)(void *)(img + offs.off_id);
  ptok_special_entry_t *spec_table = (ptok_special_entry_t *)(void *)(img + offs.off_spec);
  ptok_id_entry_t *spec_raw_table =
    (ver == 3U && has_spec_raw_diff && desc->n_specials > 0U)
      ? (ptok_id_entry_t *)(void *)(img + offs.off_spec_raw)
      : NULL;
  ptok_pair_merge_slot_t *pm_table =
    (ver >= 2U && pair_merge_cap > 0U)
      ? (ptok_pair_merge_slot_t *)(void *)(img + offs.off_pair_merges)
      : NULL;
  uint8_t *blob_out = img + offs.off_blob;

  memcpy(blob_out, desc->blob, desc->blob_len);
  for (uint32_t b = 0U; b < 256U; b++) {
    byte_to_rank[b] = PTOK_RANK_NONE;
  }
  if (pair2_to_rank != NULL) {
    for (uint32_t p = 0U; p < PTOK_PAIR2_TABLE_LEN; p++) {
      pair2_to_rank[p] = PTOK_RANK_NONE;
    }
  }
  for (uint32_t k = 0U; k < hash_cap; k++) {
    hash_slots[k].rank = PTOK_RANK_NONE;
    hash_slots[k].hash32 = 0U;
    hash_slots[k].off = 0U;
    hash_slots[k].len = 0U;
  }
  for (uint32_t id = 0U; id <= max_id; id++) {
    id_table[id].off = PTOK_RANK_NONE;
    id_table[id].len = 0U;
  }

  uint32_t mask = hash_cap - 1U;
  bool map_raw_single_bytes = (desc->model_kind == PTOK_MODEL_BPE_BYTES || desc->is_byte_level);
  for (size_t i = 0U; i < desc->n_mergeables; i++) {
    const ptok_build_tok_t *it = &desc->mergeables[i];
    uint32_t tid = it->token_id;
    if (id_table[tid].off != PTOK_RANK_NONE) {
      free(img);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    id_table[tid].off = it->decoded_off;
    id_table[tid].len = it->decoded_len;

    const uint8_t *sbytes = blob_out + it->surface_off;
    if (it->is_byte_fallback_tok) {
      if (byte_to_rank[it->fallback_byte] != PTOK_RANK_NONE) {
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      byte_to_rank[it->fallback_byte] = tid;
    } else if (map_raw_single_bytes && it->surface_len == 1U) {
      if (byte_to_rank[sbytes[0]] != PTOK_RANK_NONE) {
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      byte_to_rank[sbytes[0]] = tid;
    } else if (it->surface_len == 2U && pair2_to_rank != NULL) {
      uint32_t p2 = ((uint32_t)sbytes[0] << 8U) | (uint32_t)sbytes[1];
      if (pair2_to_rank[p2] != PTOK_RANK_NONE) {
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      pair2_to_rank[p2] = tid;
    }

    uint32_t h32 = ptok_hash_bytes32(sbytes, (size_t)it->surface_len);
    uint32_t slot = h32 & mask;
    for (;;) {
      if (hash_slots[slot].rank == PTOK_RANK_NONE) {
        hash_slots[slot].rank = tid;
        hash_slots[slot].hash32 = h32;
        hash_slots[slot].off = it->surface_off;
        hash_slots[slot].len = it->surface_len;
        break;
      }
      if (hash_slots[slot].hash32 == h32 && hash_slots[slot].len == it->surface_len &&
          memcmp(blob_out + hash_slots[slot].off, sbytes, (size_t)it->surface_len) == 0) {
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      slot = (slot + 1U) & mask;
    }
  }

  for (size_t s = 0U; s < desc->n_specials; s++) {
    uint32_t tid = desc->specials[s].token_id;
    uint32_t soff = desc->specials[s].off;
    uint32_t slen = desc->specials[s].len;
    uint8_t k_cur = (ver == 3U && desc->has_nonspecial_added) ? desc->specials[s].added_kind : 0U;
    bool alias_prev = false;
    for (size_t prev = 0U; prev < s; prev++) {
      uint8_t k_prev = (ver == 3U && desc->has_nonspecial_added) ? desc->specials[prev].added_kind : 0U;
      bool same_stage = ((k_cur == 2U) == (k_prev == 2U));
      if (same_stage && desc->specials[prev].len == slen &&
          memcmp(blob_out + desc->specials[prev].off, blob_out + soff, (size_t)slen) == 0) {
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      if (desc->specials[prev].token_id == tid) {
        alias_prev = true;
      }
    }
    if (id_table[tid].off != PTOK_RANK_NONE && !alias_prev && ver == 1U) {
      free(img);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    if (!alias_prev) {
      id_table[tid].off = desc->specials[s].decoded_len > 0U ? desc->specials[s].decoded_off : soff;
      id_table[tid].len = desc->specials[s].decoded_len > 0U ? desc->specials[s].decoded_len : slen;
    }
    spec_table[s].off = soff;
    spec_table[s].len = slen;
    spec_table[s].token_id = tid;
    spec_table[s].first_byte = blob_out[soff];
    spec_table[s].pad[0] = (ver == 3U && desc->has_nonspecial_added) ? desc->specials[s].added_kind : 0U;
    spec_table[s].pad[1] = 0U;
    spec_table[s].pad[2] = 0U;
    if (spec_raw_table != NULL) {
      spec_raw_table[s].off = desc->specials[s].raw_len > 0U ? desc->specials[s].raw_off : soff;
      spec_raw_table[s].len = desc->specials[s].raw_len > 0U ? desc->specials[s].raw_len : slen;
    }
  }

  uint32_t actual_merges = 0U;
  if (pm_table != NULL) {
    uint32_t pm_mask = pair_merge_cap - 1U;
    for (uint32_t k = 0U; k < pair_merge_cap; k++) {
      pm_table[k].pair_key = PTOK_PAIR_KEY_EMPTY;
      pm_table[k].rank = PTOK_RANK_NONE;
      pm_table[k].merged_id = 0U;
    }
    for (size_t m = 0U; m < desc->n_merges; m++) {
      uint64_t pk = ((uint64_t)desc->merges[m].left_id << 32U) | (uint64_t)desc->merges[m].right_id;
      if (pk == PTOK_PAIR_KEY_EMPTY) {
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      uint32_t slot = hash_pair_key32(pk) & pm_mask;
      for (;;) {
        if (pm_table[slot].pair_key == PTOK_PAIR_KEY_EMPTY) {
          pm_table[slot].pair_key = pk;
          pm_table[slot].rank = desc->merges[m].rank;
          pm_table[slot].merged_id = desc->merges[m].merged_id;
          actual_merges++;
          break;
        }
        if (pm_table[slot].pair_key == pk) {
          /* Keep earliest merge rank if tokenizer.json lists a duplicate pair */
          break;
        }
        slot = (slot + 1U) & pm_mask;
      }
    }
  }

  if (ver >= 2U) {
    if (desc->n_unigram_nodes > 0U) {
      memcpy(img + offs.off_unigram_nodes, desc->unigram_nodes,
             (size_t)desc->n_unigram_nodes * sizeof(ptok_unigram_node_t));
    }
    if (desc->n_unigram_edges > 0U) {
      memcpy(img + offs.off_unigram_edges, desc->unigram_edges,
             (size_t)desc->n_unigram_edges * sizeof(ptok_unigram_edge_t));
    }
    uint32_t eflags = 0U;
    if (desc->fuse_unk) eflags |= PTOK_V2_EXT_FLAG_FUSE_UNK;
    if (desc->ignore_merges) eflags |= PTOK_V2_EXT_FLAG_IGNORE_MERGES;
    if (desc->is_byte_level) eflags |= PTOK_V2_EXT_FLAG_BYTE_LEVEL;
    if (desc->byte_level_prefix_space) eflags |= PTOK_V2_EXT_FLAG_BL_PREFIX_SPACE;
    if (desc->decode_byte_fallback) eflags |= PTOK_V2_EXT_FLAG_DEC_BYTE_FALLBACK;
    if (desc->decode_metaspace) eflags |= PTOK_V2_EXT_FLAG_DEC_METASPACE;
    if (desc->decode_strip_metaspace) eflags |= PTOK_V2_EXT_FLAG_DEC_STRIP_META;
    uint64_t ubits = 0ULL;
    memcpy(&ubits, &desc->unk_log_score, sizeof(double));
    const size_t eoff = offs.off_v2_ext;
    ptok_write_le32(img, offs.total, eoff + 0U, pair_merge_exp);
    ptok_write_le32(img, offs.total, eoff + 4U, actual_merges);
    ptok_write_le32(img, offs.total, eoff + 8U, desc->unk_id);
    ptok_write_le32(img, offs.total, eoff + 12U, eflags);
    ptok_write_le32(img, offs.total, eoff + 16U, desc->n_unigram_nodes);
    ptok_write_le32(img, offs.total, eoff + 20U, desc->n_unigram_edges);
    ptok_write_le32(img, offs.total, eoff + 24U, (uint32_t)(ubits & 0xFFFFFFFFULL));
    ptok_write_le32(img, offs.total, eoff + 28U, (uint32_t)(ubits >> 32U));

    if (ver == 3U) {
      const size_t v3off = offs.off_v3_ext;
      memset(img + v3off, 0, PTOK_V3_EXT_HDR_BYTES);
      uint32_t wpm = desc->wp_max_chars == 0U ? 100U : desc->wp_max_chars;
      ptok_write_le32(img, offs.total, v3off + 0U, wpm);
      ptok_write_le32(img, offs.total, v3off + 4U, desc->v3_dec_flags);
      memcpy(img + v3off + 8U, desc->norm_steps, PTOK_MAX_NORM_STEPS);
      img[v3off + 16U] = desc->cont_prefix_len;
      img[v3off + 17U] = desc->end_suffix_len;
      img[v3off + 18U] = desc->dec_strip_byte;
      img[v3off + 19U] = desc->dec_strip_start;
      img[v3off + 20U] = desc->dec_strip_stop;
      img[v3off + 21U] = desc->has_nonspecial_added ? 1U : 0U;
      img[v3off + 22U] = desc->post_unsupported ? 1U : 0U;
      img[v3off + 23U] = desc->post_unsupported ? 0U : desc->post_n_prefix;
      img[v3off + 24U] = desc->post_unsupported ? 0U : desc->post_n_suffix;
      img[v3off + 25U] = has_spec_raw_diff ? 1U : 0U;
      if (desc->cont_prefix_len > 0U) {
        memcpy(img + v3off + 32U, desc->cont_prefix, desc->cont_prefix_len);
      }
      if (desc->end_suffix_len > 0U) {
        memcpy(img + v3off + 48U, desc->end_suffix, desc->end_suffix_len);
      }
      if (!desc->post_unsupported) {
        for (size_t pk = 0U; pk < (size_t)desc->post_n_prefix && pk < PTOK_MAX_POST_IDS; pk++) {
          ptok_write_le32(img, offs.total, v3off + 64U + pk * 4U, desc->post_prefix_ids[pk]);
        }
        for (size_t sk = 0U; sk < (size_t)desc->post_n_suffix && sk < PTOK_MAX_POST_IDS; sk++) {
          ptok_write_le32(img, offs.total, v3off + 80U + sk * 4U, desc->post_suffix_ids[sk]);
        }
      }
    }
  }

  uint8_t hdr_flags = 0U;
  if (ver >= 2U) {
    hdr_flags = (uint8_t)((desc->has_byte_fallback ? 1U : 0U) |
                          ((uint8_t)desc->model_kind * 2U) |
                          ((uint8_t)desc->metaspace_prepend * 8U));
  }

  img[0] = 80U;
  img[1] = 84U;
  img[2] = 79U;
  img[3] = 75U;
  img[4] = ver;
  img[5] = (uint8_t)desc->profile;
  img[6] = hash_exp;
  img[7] = hdr_flags;
  ptok_write_le32(img, offs.total, 8U, (uint32_t)desc->n_mergeables);
  ptok_write_le32(img, offs.total, 12U, (uint32_t)desc->n_specials);
  ptok_write_le32(img, offs.total, 16U, max_id);
  ptok_write_le32(img, offs.total, 20U, max_tok_bytes);
  ptok_write_le32(img, offs.total, 24U, (uint32_t)desc->blob_len);
  ptok_write_le32(img, offs.total, 28U, include_pair2 ? 1U : 0U);
  ptok_write_le32(img, offs.total, 32U, (uint32_t)offs.total);
  uint32_t crc = image_compute_crc32c(img, offs.total);
  ptok_write_le32(img, offs.total, 36U, crc);

  ptok_vocab_t *v = NULL;
  ptok_status_t st = ptok_vocab_from_image_borrowed(img, offs.total, true, &v);
  if (st != PTOK_OK) {
    free(img);
    return st;
  }
  v->owns_buffers = true;
  v->owned_slab = img;
  *out_vocab = v;
  return PTOK_OK;
}

ptok_status_t ptok_vocab_load_tiktoken_mem(
  const uint8_t *data,
  size_t len,
  ptok_profile_t profile,
  const ptok_special_def_t *specials,
  size_t n_specials,
  ptok_vocab_t **out_vocab
) {
  if ((len > 0U && data == NULL) || out_vocab == NULL ||
      (n_specials > 0U && specials == NULL) ||
      n_specials > PTOK_MAX_SPECIAL_TOKENS ||
      (profile != PTOK_PROFILE_R50K && profile != PTOK_PROFILE_CL100K && profile != PTOK_PROFILE_O200K)) {
    return PTOK_ERR_INVALID_ARG;
  }
  *out_vocab = NULL;
  if (len == 0U || len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  size_t est_lines = 1U;
  for (size_t i = 0U; i < len; i++) {
    if (data[i] == '\n') est_lines++;
  }
  if (est_lines < 256U || est_lines > 2097152U) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  size_t spec_bytes_total = 0U;
  for (size_t s = 0U; s < n_specials; s++) {
    if (specials[s].token_str == NULL) {
      return PTOK_ERR_INVALID_ARG;
    }
    size_t slen = strlen(specials[s].token_str);
    if (slen == 0U || slen > PTOK_MAX_TOKEN_BYTES) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    if (!checked_add_sz(spec_bytes_total, slen, &spec_bytes_total)) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  size_t blob_cap = 0U;
  if (!checked_add_sz(len, spec_bytes_total, &blob_cap)) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  ptok_build_tok_t *items = (ptok_build_tok_t *)calloc(est_lines, sizeof(ptok_build_tok_t));
  ptok_build_spec_t *spec_items =
    n_specials > 0U ? (ptok_build_spec_t *)calloc(n_specials, sizeof(ptok_build_spec_t)) : NULL;
  uint8_t *temp_blob = (uint8_t *)malloc(blob_cap);
  if (items == NULL || (n_specials > 0U && spec_items == NULL) || temp_blob == NULL) {
    free(items);
    free(spec_items);
    free(temp_blob);
    return PTOK_ERR_OOM;
  }

  size_t n_items = 0U;
  size_t blob_pos = 0U;
  size_t cursor = 0U;
  while (cursor < len) {
    size_t line_end = cursor;
    while (line_end < len && data[line_end] != '\n') {
      line_end++;
    }
    size_t content_end = line_end;
    if (content_end > cursor && data[content_end - 1U] == '\r') {
      content_end--;
    }
    if (content_end > cursor) {
      size_t sp = cursor;
      while (sp < content_end && data[sp] != ' ') {
        sp++;
      }
      if (sp == cursor || sp + 1U >= content_end) {
        free(items);
        free(spec_items);
        free(temp_blob);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      size_t dec_len = 0U;
      size_t rem_cap = blob_cap - blob_pos;
      size_t max_one = rem_cap < PTOK_MAX_TOKEN_BYTES ? rem_cap : PTOK_MAX_TOKEN_BYTES;
      if (!decode_base64_token(data + cursor, sp - cursor, temp_blob + blob_pos, max_one, &dec_len)) {
        free(items);
        free(spec_items);
        free(temp_blob);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      uint32_t rank = 0U;
      if (!ptok_parse_rank_u32(data + sp + 1U, content_end - (sp + 1U), &rank) || rank > 2097152U) {
        free(items);
        free(spec_items);
        free(temp_blob);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      items[n_items].surface_off = (uint32_t)blob_pos;
      items[n_items].surface_len = (uint32_t)dec_len;
      items[n_items].decoded_off = (uint32_t)blob_pos;
      items[n_items].decoded_len = (uint32_t)dec_len;
      items[n_items].token_id = rank;
      items[n_items].is_byte_fallback_tok = false;
      items[n_items].fallback_byte = 0U;
      n_items++;
      blob_pos += dec_len;
    }
    cursor = line_end < len ? (line_end + 1U) : len;
  }

  for (size_t s = 0U; s < n_specials; s++) {
    size_t slen = strlen(specials[s].token_str);
    uint32_t tid = specials[s].token_id;
    memcpy(temp_blob + blob_pos, specials[s].token_str, slen);
    spec_items[s].off = (uint32_t)blob_pos;
    spec_items[s].len = (uint32_t)slen;
    spec_items[s].decoded_off = 0U;
    spec_items[s].decoded_len = 0U;
    spec_items[s].token_id = tid;
    spec_items[s].added_kind = 0U;
    blob_pos += slen;
  }

  ptok_vocab_build_desc_t desc;
  memset(&desc, 0, sizeof(desc));
  desc.profile = profile;
  desc.model_kind = PTOK_MODEL_BPE_BYTES;
  desc.metaspace_prepend = PTOK_METASPACE_NONE;
  desc.is_byte_level = true;
  desc.unk_id = PTOK_RANK_NONE;
  desc.unk_log_score = -10.0;
  desc.blob = temp_blob;
  desc.blob_len = blob_pos;
  desc.mergeables = items;
  desc.n_mergeables = n_items;
  desc.specials = spec_items;
  desc.n_specials = n_specials;

  ptok_status_t st = ptok_vocab_build_from_desc(&desc, out_vocab);
  free(items);
  free(spec_items);
  free(temp_blob);
  return st;
}

#ifndef PTOK_CBMC
ptok_status_t ptok_vocab_load_tiktoken_file(
  const char *path,
  ptok_profile_t profile,
  const ptok_special_def_t *specials,
  size_t n_specials,
  ptok_vocab_t **out_vocab
) {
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
  ptok_status_t st = ptok_vocab_load_tiktoken_mem(buf, ulen, profile, specials, n_specials, out_vocab);
  free(buf);
  return st;
}
#endif

ptok_status_t ptok_vocab_save_image_mem(
  const ptok_vocab_t *vocab,
  uint8_t **out_buf,
  size_t *out_len
) {
  if (vocab == NULL || vocab->image_base == NULL || out_buf == NULL || out_len == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  size_t total = vocab->image_size;
  uint8_t *copy = (uint8_t *)malloc(total);
  if (copy == NULL) {
    return PTOK_ERR_OOM;
  }
  memcpy(copy, vocab->image_base, total);
  *out_buf = copy;
  *out_len = total;
  return PTOK_OK;
}

#ifndef PTOK_CBMC
ptok_status_t ptok_vocab_save_image_file(const ptok_vocab_t *vocab, const char *path) {
  if (vocab == NULL || vocab->image_base == NULL || path == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  size_t total = vocab->image_size;
  FILE *fp = ptok_fopen_utf8(path, "wb");
  if (fp == NULL) {
    return PTOK_ERR_IO;
  }
  size_t wr = fwrite(vocab->image_base, 1U, total, fp);
  int rc = fclose(fp);
  if (wr != total || rc != 0) {
    return PTOK_ERR_IO;
  }
  return PTOK_OK;
}

ptok_status_t ptok_vocab_mmap_image_file(
  const char *path,
  bool verify_crc,
  ptok_vocab_t **out_vocab
) {
  if (path == NULL || out_vocab == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  void *addr = NULL;
  size_t map_len = 0U;
  if (!ptok_mmap_readonly(path, PTOK_IMAGE_HEADER_BYTES, &addr, &map_len)) {
    return PTOK_ERR_IO;
  }
  ptok_vocab_t *v = NULL;
  ptok_status_t st = ptok_vocab_from_image_borrowed((const uint8_t *)addr, map_len, verify_crc, &v);
  if (st != PTOK_OK) {
    ptok_munmap_readonly(addr, map_len);
    return st;
  }
  v->is_mmapped = true;
  v->mmap_addr = addr;
  v->mmap_len = map_len;
  *out_vocab = v;
  return PTOK_OK;
}
#endif

void ptok_vocab_free(ptok_vocab_t *vocab) {
  if (vocab == NULL) {
    return;
  }
#ifdef PTOK_CBMC
  free(vocab->lazy_lin_masks);
  ptok_bt_tables_free((ptok_bt_tables_t *)vocab->lazy_bt_tables);
#else
  void *lin_masks = ptok_atomic_ptr_load_rlx(&vocab->lazy_lin_masks);
  free(lin_masks);
  ptok_bt_tables_free((ptok_bt_tables_t *)ptok_atomic_ptr_load_rlx(&vocab->lazy_bt_tables));
#endif
  free(vocab->owned_pair_merges);
  free(vocab->owned_unigram_nodes);
  free(vocab->owned_unigram_edges);
  if (vocab->owns_buffers && vocab->owned_slab != NULL) {
    free(vocab->owned_slab);
  }
#ifndef PTOK_CBMC
  if (vocab->is_mmapped && vocab->mmap_addr != NULL) {
    ptok_munmap_readonly(vocab->mmap_addr, vocab->mmap_len);
  }
#endif
  free(vocab);
}

const ptok_lin_prefix_masks_t *ptok_vocab_get_lin_masks(const ptok_vocab_t *vocab) {
#ifdef PTOK_CBMC
  (void)vocab;
  return NULL;
#else
  if (vocab == NULL || vocab->hash_slots == NULL) {
    return NULL;
  }
  void *cur = ptok_atomic_ptr_load_acq(&vocab->lazy_lin_masks);
  if (cur != NULL) {
    return (const ptok_lin_prefix_masks_t *)cur;
  }
  ptok_lin_prefix_masks_t *built =
    (ptok_lin_prefix_masks_t *)calloc(1U, sizeof(ptok_lin_prefix_masks_t));
  if (built == NULL) {
    return NULL;
  }
  const ptok_hash_slot_t *slots = vocab->hash_slots;
  const uint8_t *blob = vocab->blob;
  uint32_t cap = vocab->hash_cap;
  for (uint32_t i = 0U; i < cap; i++) {
    if (slots[i].rank == PTOK_RANK_NONE) {
      continue;
    }
    uint32_t tlen = slots[i].len;
    if (tlen < 3U) {
      continue;
    }
    const uint8_t *p = blob + slots[i].off;
    uint32_t bit = (tlen <= 32U) ? (1U << (tlen - 1U)) : 1U;
    built->tri3[ptok_lin_tri3_hash(p[0], p[1], p[2])] |= bit;
    if (tlen >= 4U) {
      built->quad4[ptok_lin_quad4_hash(p[0], p[1], p[2], p[3])] |= bit;
    }
  }
  void *actual = NULL;
  ptok_vocab_t *mut_v = (ptok_vocab_t *)vocab;
  if (ptok_atomic_ptr_cas_null(&mut_v->lazy_lin_masks, (void *)built, &actual)) {
    return built;
  }
  free(built);
  return (const ptok_lin_prefix_masks_t *)actual;
#endif
}

uint32_t ptok_vocab_max_token_id(const ptok_vocab_t *vocab) {
  return vocab == NULL ? 0U : vocab->max_token_id;
}

size_t ptok_vocab_mergeable_count(const ptok_vocab_t *vocab) {
  return vocab == NULL ? 0U : (size_t)vocab->n_mergeable;
}

size_t ptok_vocab_assigned_count(const ptok_vocab_t *vocab) {
  if (vocab == NULL || vocab->id_table == NULL) {
    return 0U;
  }
  size_t cnt = 0U;
  for (uint32_t id = 0U; id <= vocab->max_token_id; id++) {
    if (vocab->id_table[id].off != PTOK_RANK_NONE) {
      cnt++;
    }
  }
  return cnt;
}

size_t ptok_vocab_special_count(const ptok_vocab_t *vocab) {
  return vocab == NULL ? 0U : (size_t)vocab->n_specials;
}

ptok_status_t ptok_vocab_special_info(
  const ptok_vocab_t *vocab,
  size_t index,
  const uint8_t **out_bytes,
  size_t *out_len,
  uint32_t *out_token_id,
  bool *out_is_special
) {
  if (vocab == NULL || index >= (size_t)vocab->n_specials) {
    return PTOK_ERR_INVALID_ARG;
  }
  const ptok_special_entry_t *sp = &vocab->specials[index];
  if (out_bytes != NULL) {
    *out_bytes = vocab->blob + sp->off;
  }
  if (out_len != NULL) {
    *out_len = (size_t)sp->len;
  }
  if (out_token_id != NULL) {
    *out_token_id = sp->token_id;
  }
  if (out_is_special != NULL) {
    *out_is_special = (sp->pad[0] == 0U);
  }
  return PTOK_OK;
}

ptok_status_t ptok_vocab_special_raw_key(
  const ptok_vocab_t *vocab,
  size_t index,
  const uint8_t **out_bytes,
  size_t *out_len
) {
  if (vocab == NULL || index >= (size_t)vocab->n_specials) {
    return PTOK_ERR_INVALID_ARG;
  }
  uint32_t off = vocab->spec_raw_keys != NULL ? vocab->spec_raw_keys[index].off : vocab->specials[index].off;
  uint32_t len = vocab->spec_raw_keys != NULL ? vocab->spec_raw_keys[index].len : vocab->specials[index].len;
  if (out_bytes != NULL) {
    *out_bytes = vocab->blob + off;
  }
  if (out_len != NULL) {
    *out_len = (size_t)len;
  }
  return PTOK_OK;
}

ptok_profile_t ptok_vocab_profile(const ptok_vocab_t *vocab) {
  return vocab == NULL ? PTOK_PROFILE_CL100K : vocab->profile;
}

ptok_model_kind_t ptok_vocab_model_kind(const ptok_vocab_t *vocab) {
  return vocab == NULL ? PTOK_MODEL_BPE_BYTES : vocab->model_kind;
}

bool ptok_vocab_is_byte_level(const ptok_vocab_t *vocab) {
  return vocab != NULL && vocab->is_byte_level;
}

ptok_status_t ptok_vocab_post_processor(
  const ptok_vocab_t *vocab,
  bool *out_unsupported,
  const uint32_t **out_prefix_ids,
  size_t *out_n_prefix,
  const uint32_t **out_suffix_ids,
  size_t *out_n_suffix
) {
  if (vocab == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  if (out_unsupported != NULL) {
    *out_unsupported = vocab->post_unsupported;
  }
  if (out_prefix_ids != NULL) {
    *out_prefix_ids = vocab->post_prefix_ids;
  }
  if (out_n_prefix != NULL) {
    *out_n_prefix = (size_t)vocab->post_n_prefix;
  }
  if (out_suffix_ids != NULL) {
    *out_suffix_ids = vocab->post_suffix_ids;
  }
  if (out_n_suffix != NULL) {
    *out_n_suffix = (size_t)vocab->post_n_suffix;
  }
  return PTOK_OK;
}

ptok_status_t ptok_decode_single_token(
  const ptok_vocab_t *vocab,
  uint32_t token_id,
  const uint8_t **out_bytes,
  size_t *out_len
) {
  if (vocab == NULL || out_bytes == NULL || out_len == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  if (token_id > vocab->max_token_id || vocab->id_table[token_id].off == PTOK_RANK_NONE) {
    return PTOK_ERR_INVALID_TOKEN_ID;
  }
  *out_bytes = vocab->blob + vocab->id_table[token_id].off;
  *out_len = (size_t)vocab->id_table[token_id].len;
  return PTOK_OK;
}

ptok_status_t ptok_decode_bytes(
  const ptok_vocab_t *vocab,
  const uint32_t *tokens,
  size_t n_tokens,
  uint8_t *out_bytes,
  size_t out_cap,
  size_t *out_len
) {
  if (vocab == NULL || out_len == NULL || (n_tokens > 0U && tokens == NULL) ||
      (out_cap > 0U && out_bytes == NULL)) {
    return PTOK_ERR_INVALID_ARG;
  }
  size_t pos = 0U;
  const ptok_id_entry_t *id_tbl = vocab->id_table;
  uint32_t max_id = vocab->max_token_id;
  const uint8_t *blob = vocab->blob;

#ifndef PTOK_CBMC
  if (out_bytes == NULL) {
    for (size_t i = 0U; i < n_tokens; i++) {
      uint32_t tid = tokens[i];
      if (tid > max_id) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      uint32_t off = id_tbl[tid].off;
      uint32_t tlen = id_tbl[tid].len;
      if (off == PTOK_RANK_NONE) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      if (((size_t)-1) - pos < (size_t)tlen) {
        *out_len = (size_t)-1;
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      pos += (size_t)tlen;
    }
    *out_len = pos;
    return pos > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
  }
  if (out_bytes != NULL) {
    size_t i = 0U;
    while (i < n_tokens) {
      uint32_t tid = tokens[i];
      if (tid > max_id) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      uint32_t off = id_tbl[tid].off;
      uint32_t tlen = id_tbl[tid].len;
      if (off == PTOK_RANK_NONE) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      if (pos > out_cap || out_cap - pos < (size_t)tlen) {
        break;
      }
      uint8_t *dst = out_bytes + pos;
      const uint8_t *src = blob + off;
      if (tlen <= 4U) {
        if (tlen == 1U) {
          dst[0] = src[0];
        } else if (tlen == 2U) {
          memcpy(dst, src, 2U);
        } else if (tlen >= 3U) {
          memcpy(dst, src, 2U);
          memcpy(dst + tlen - 2U, src + tlen - 2U, 2U);
        }
      } else if (tlen <= 8U) {
        memcpy(dst, src, 4U);
        memcpy(dst + tlen - 4U, src + tlen - 4U, 4U);
      } else if (tlen <= 16U) {
        memcpy(dst, src, 8U);
        memcpy(dst + tlen - 8U, src + tlen - 8U, 8U);
      } else {
        memcpy(dst, src, (size_t)tlen);
      }
      pos += (size_t)tlen;
      i++;
    }
    if (i == n_tokens) {
      *out_len = pos;
      return PTOK_OK;
    }
    /* Remaining tokens overflowed `out_cap`: validate IDs and accumulate exact required `*out_len` */
    for (; i < n_tokens; i++) {
      uint32_t tid = tokens[i];
      if (tid > max_id) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      uint32_t off = id_tbl[tid].off;
      uint32_t tlen = id_tbl[tid].len;
      if (off == PTOK_RANK_NONE) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      if (!checked_add_sz(pos, (size_t)tlen, &pos)) {
        *out_len = (size_t)-1;
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
    }
    *out_len = pos;
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
#endif

  for (size_t i = 0U; i < n_tokens; i++) {
    uint32_t tid = tokens[i];
    if (tid > max_id) {
      return PTOK_ERR_INVALID_TOKEN_ID;
    }
    uint32_t off = id_tbl[tid].off;
    uint32_t tlen = id_tbl[tid].len;
    if (off == PTOK_RANK_NONE) {
      return PTOK_ERR_INVALID_TOKEN_ID;
    }
    size_t next_pos = 0U;
    if (!checked_add_sz(pos, (size_t)tlen, &next_pos)) {
      *out_len = (size_t)-1;
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    if (next_pos <= out_cap && out_bytes != NULL) {
#ifdef PTOK_CBMC
      for (uint32_t j = 0U; j < tlen; j++) {
        out_bytes[pos + (size_t)j] = blob[off + j];
      }
#else
      memcpy(out_bytes + pos, blob + off, (size_t)tlen);
#endif
    }
    pos = next_pos;
  }
  *out_len = pos;
  if (pos > out_cap) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  return PTOK_OK;
}

static inline bool decode_emit_byte(
  uint8_t b,
  uint8_t *out_bytes,
  size_t out_cap,
  size_t *io_pos
) {
  size_t p = *io_pos;
  if (p < out_cap && out_bytes != NULL) {
    out_bytes[p] = b;
  }
  return checked_add_sz(p, 1U, io_pos);
}

typedef struct decode_strip_ctx {
  bool active;
  uint8_t strip_byte;
  uint8_t max_start;
  uint8_t max_stop;
  uint8_t stripped_start;
  bool start_done;
  uint8_t pending_tail;
} decode_strip_ctx_t;

static inline bool decode_emit_byte_ex(
  uint8_t b,
  decode_strip_ctx_t *sc,
  uint8_t *out_bytes,
  size_t out_cap,
  size_t *io_pos
) {
  if (sc == NULL || !sc->active) {
    return decode_emit_byte(b, out_bytes, out_cap, io_pos);
  }
  if (!sc->start_done) {
    if (b == sc->strip_byte && sc->stripped_start < sc->max_start) {
      sc->stripped_start++;
      return true;
    }
    sc->start_done = true;
  }
  if (sc->max_stop > 0U) {
    if (b == sc->strip_byte) {
      if (sc->pending_tail < sc->max_stop) {
        sc->pending_tail++;
        return true;
      }
      return decode_emit_byte(sc->strip_byte, out_bytes, out_cap, io_pos);
    }
    while (sc->pending_tail > 0U) {
      sc->pending_tail--;
      if (!decode_emit_byte(sc->strip_byte, out_bytes, out_cap, io_pos)) {
        return false;
      }
    }
  }
  return decode_emit_byte(b, out_bytes, out_cap, io_pos);
}

static inline bool emit_metaspace_filtered_byte_ex(
  uint8_t b,
  bool apply_meta,
  bool strip_this_tok,
  uint8_t pend[2],
  size_t *io_npend,
  decode_strip_ctx_t *sc,
  uint8_t *out_bytes,
  size_t out_cap,
  size_t *io_pos
) {
  if (!apply_meta) {
    return decode_emit_byte_ex(b, sc, out_bytes, out_cap, io_pos);
  }
  size_t npend = *io_npend;
  if (npend == 0U) {
    if (b == 0xE2U) {
      pend[0] = 0xE2U;
      *io_npend = 1U;
      return true;
    }
    return decode_emit_byte_ex(b, sc, out_bytes, out_cap, io_pos);
  }
  if (npend == 1U) {
    if (b == 0x96U) {
      pend[1] = 0x96U;
      *io_npend = 2U;
      return true;
    }
    if (!decode_emit_byte_ex(0xE2U, sc, out_bytes, out_cap, io_pos)) {
      return false;
    }
    if (b == 0xE2U) {
      pend[0] = 0xE2U;
      *io_npend = 1U;
      return true;
    }
    *io_npend = 0U;
    return decode_emit_byte_ex(b, sc, out_bytes, out_cap, io_pos);
  }
  if (b == 0x81U) {
    *io_npend = 0U;
    if (strip_this_tok) {
      return true;
    }
    return decode_emit_byte_ex(0x20U, sc, out_bytes, out_cap, io_pos);
  }
  if (!decode_emit_byte_ex(0xE2U, sc, out_bytes, out_cap, io_pos) ||
      !decode_emit_byte_ex(0x96U, sc, out_bytes, out_cap, io_pos)) {
    return false;
  }
  if (b == 0xE2U) {
    pend[0] = 0xE2U;
    *io_npend = 1U;
    return true;
  }
  *io_npend = 0U;
  return decode_emit_byte_ex(b, sc, out_bytes, out_cap, io_pos);
}

static size_t apply_wp_cleanup_in_place(uint8_t *buf, size_t len) {
  static const struct {
    uint8_t pat[4];
    uint8_t plen;
    uint8_t rep[3];
    uint8_t rlen;
  } k_apos_rules[6] = {
    {{' ', '\'', ' ', 0U},   3U, {'\'', 0U, 0U},      1U},
    {{' ', 'n', '\'', 't'},  4U, {'n', '\'', 't'},    3U},
    {{' ', '\'', 'm', 0U},   3U, {'\'', 'm', 0U},     2U},
    {{' ', '\'', 's', 0U},   3U, {'\'', 's', 0U},     2U},
    {{' ', '\'', 'v', 'e'},  4U, {'\'', 'v', 'e'},    3U},
    {{' ', '\'', 'r', 'e'},  4U, {'\'', 'r', 'e'},    3U},
  };
  bool any_space = false;
  for (size_t k = 0U; k < len; k++) {
    if (buf[k] == 0x20U) {
      any_space = true;
      break;
    }
  }
  if (!any_space) {
    return len;
  }

  /* Pass 1: exact single-pass fusion of non-overlapping `" ."`, `" ?"`, `" !"`, `" ,"` rules */
  bool rem_space = false;
  bool any_apos = false;
  {
    size_t rp = 0U;
    size_t wp = 0U;
    while (rp < len) {
      uint8_t b0 = buf[rp];
      if (b0 == 0x20U && rp + 1U < len) {
        uint8_t b1 = buf[rp + 1U];
        if (b1 == '.' || b1 == '?' || b1 == '!' || b1 == ',') {
          buf[wp++] = b1;
          rp += 2U;
          continue;
        }
      }
      if (b0 == 0x20U) rem_space = true;
      if (b0 == '\'') any_apos = true;
      buf[wp++] = b0;
      rp++;
    }
    len = wp;
  }
  if (!rem_space || !any_apos) {
    return len;
  }

  /* Pass 2: sequential contraction rules (`" ' "`, `" n't"`, `" 'm"`, `" 's"`, `" 've"`, `" 're"`) */
  for (size_t r = 0U; r < 6U; r++) {
    const uint8_t *pat = k_apos_rules[r].pat;
    const uint8_t *rep = k_apos_rules[r].rep;
    size_t plen = (size_t)k_apos_rules[r].plen;
    size_t rlen = (size_t)k_apos_rules[r].rlen;
    size_t rp = 0U;
    size_t wp = 0U;
    while (rp < len) {
      bool hit = false;
      if (buf[rp] == 0x20U && len - rp >= plen && buf[rp + 1U] == pat[1]) {
        hit = (plen == 3U && buf[rp + 2U] == pat[2]) ||
              (plen == 4U && buf[rp + 2U] == pat[2] && buf[rp + 3U] == pat[3]);
      }
      if (hit) {
        buf[wp] = rep[0];
        if (rlen >= 2U) buf[wp + 1U] = rep[1];
        if (rlen >= 3U) buf[wp + 2U] = rep[2];
        wp += rlen;
        rp += plen;
      } else {
        buf[wp++] = buf[rp++];
      }
    }
    len = wp;
  }
  return len;
}

ptok_status_t ptok_decode_text(
  const ptok_vocab_t *vocab,
  const uint32_t *tokens,
  size_t n_tokens,
  uint8_t *out_bytes,
  size_t out_cap,
  size_t *out_len
) {
  if (vocab == NULL || out_len == NULL || (n_tokens > 0U && tokens == NULL) ||
      (out_cap > 0U && out_bytes == NULL)) {
    return PTOK_ERR_INVALID_ARG;
  }
  bool apply_meta = vocab->decode_metaspace;
  bool check_bf = vocab->decode_byte_fallback && !vocab->is_byte_level;
  uint32_t df = vocab->v3_dec_flags;
  if (!apply_meta && !check_bf && df == 0U) {
    return ptok_decode_bytes(vocab, tokens, n_tokens, out_bytes, out_cap, out_len);
  }

  const ptok_id_entry_t *id_tbl = vocab->id_table;
  uint32_t max_id = vocab->max_token_id;
  const uint8_t *blob = vocab->blob;
  decode_strip_ctx_t sc;
  memset(&sc, 0, sizeof(sc));
  if ((df & PTOK_V3_DEC_STRIP) != 0U) {
    sc.active = true;
    sc.strip_byte = vocab->dec_strip_byte;
    sc.max_start = vocab->dec_strip_start;
    sc.max_stop = vocab->dec_strip_stop;
  }

  /* WordPiece decoder (`##` prefix join + optional per-token punctuation/contraction cleanup) */
  if ((df & PTOK_V3_DEC_WORDPIECE) != 0U) {
    bool do_cleanup = ((df & PTOK_V3_DEC_WP_CLEANUP) != 0U);
#ifdef PTOK_CBMC
    uint8_t stack_tok[16];
#else
    uint8_t stack_tok[260];
#endif
    uint8_t *heap_tok = NULL;
#ifndef PTOK_CBMC
    size_t heap_cap = 0U;
#endif
    size_t pos = 0U;
    size_t pfx_len = (size_t)vocab->cont_prefix_len;

    for (size_t i = 0U; i < n_tokens; i++) {
      uint32_t tid = tokens[i];
      if (tid > max_id || id_tbl[tid].off == PTOK_RANK_NONE) {
        free(heap_tok);
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      const uint8_t *src = blob + id_tbl[tid].off;
      size_t slen = (size_t)id_tbl[tid].len;
      bool has_pfx = false;
      /* An empty prefix matches every later token, as in Hugging Face, so no space is added. */
      if (i > 0U && slen >= pfx_len) {
#ifdef PTOK_CBMC
        has_pfx = true;
        for (size_t pi = 0U; pi < pfx_len; pi++) {
          if (src[pi] != vocab->cont_prefix[pi]) {
            has_pfx = false;
            break;
          }
        }
#else
        has_pfx = (memcmp(src, vocab->cont_prefix, pfx_len) == 0);
#endif
      }
      size_t need = slen + 2U;
      uint8_t *tbuf = stack_tok;
#ifndef PTOK_CBMC
      if (need > sizeof(stack_tok)) {
        if (need > heap_cap) {
          uint8_t *nb = (uint8_t *)realloc(heap_tok, need);
          if (nb == NULL) {
            free(heap_tok);
            return PTOK_ERR_OOM;
          }
          heap_tok = nb;
          heap_cap = need;
        }
        tbuf = heap_tok;
      }
#else
      assert(need <= sizeof(stack_tok));
#endif
      size_t tlen = 0U;
      if (i == 0U) {
#ifdef PTOK_CBMC
        for (size_t bi = 0U; bi < slen; bi++) {
          tbuf[bi] = src[bi];
        }
#else
        memcpy(tbuf, src, slen);
#endif
        tlen = slen;
      } else if (has_pfx) {
        tlen = slen - pfx_len;
        if (tlen > 0U) {
#ifdef PTOK_CBMC
          for (size_t bi = 0U; bi < tlen; bi++) {
            tbuf[bi] = src[pfx_len + bi];
          }
#else
          memcpy(tbuf, src + pfx_len, tlen);
#endif
        }
      } else {
        tbuf[0] = 0x20U;
#ifdef PTOK_CBMC
        for (size_t bi = 0U; bi < slen; bi++) {
          tbuf[1U + bi] = src[bi];
        }
#else
        memcpy(tbuf + 1U, src, slen);
#endif
        tlen = slen + 1U;
      }
      if (do_cleanup && tlen > 0U) {
        tlen = apply_wp_cleanup_in_place(tbuf, tlen);
      }
      for (size_t j = 0U; j < tlen; j++) {
        if (!decode_emit_byte_ex(tbuf[j], &sc, out_bytes, out_cap, &pos)) {
          free(heap_tok);
          *out_len = (size_t)-1;
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
      }
    }
    free(heap_tok);
    *out_len = pos;
    return pos > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
  }

  /* BPEDecoder (`end_of_word_suffix` e.g. `"</w>"` -> `" "` on `i < n - 1`, `""` on `i == n - 1`) */
  /* No decoder: Hugging Face joins the token strings with one space. */
  if ((df & PTOK_V3_DEC_JOIN_SPACE) != 0U) {
    size_t pos = 0U;
    for (size_t i = 0U; i < n_tokens; i++) {
      uint32_t tid = tokens[i];
      if (tid > max_id || id_tbl[tid].off == PTOK_RANK_NONE) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      const uint8_t *src = blob + id_tbl[tid].off;
      size_t slen = (size_t)id_tbl[tid].len;
      if (i > 0U && !decode_emit_byte_ex(0x20U, &sc, out_bytes, out_cap, &pos)) {
        *out_len = (size_t)-1;
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      for (size_t j = 0U; j < slen; j++) {
        if (!decode_emit_byte_ex(src[j], &sc, out_bytes, out_cap, &pos)) {
          *out_len = (size_t)-1;
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
      }
    }
    *out_len = pos;
    return pos > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
  }

  if ((df & PTOK_V3_DEC_BPE_SUFFIX) != 0U) {
    size_t pos = 0U;
    size_t sfx_len = (size_t)vocab->end_suffix_len;
    for (size_t i = 0U; i < n_tokens; i++) {
      uint32_t tid = tokens[i];
      if (tid > max_id || id_tbl[tid].off == PTOK_RANK_NONE) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      const uint8_t *src = blob + id_tbl[tid].off;
      size_t slen = (size_t)id_tbl[tid].len;
      size_t j = 0U;
      while (j < slen) {
        if (sfx_len > 0U && slen - j >= sfx_len &&
            memcmp(src + j, vocab->end_suffix, sfx_len) == 0) {
          if (i + 1U < n_tokens) {
            if (!decode_emit_byte_ex(0x20U, &sc, out_bytes, out_cap, &pos)) {
              *out_len = (size_t)-1;
              return PTOK_ERR_BUFFER_TOO_SMALL;
            }
          }
          j += sfx_len;
        } else {
          if (!decode_emit_byte_ex(src[j], &sc, out_bytes, out_cap, &pos)) {
            *out_len = (size_t)-1;
            return PTOK_ERR_BUFFER_TOO_SMALL;
          }
          j++;
        }
      }
    }
    *out_len = pos;
    return pos > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
  }

  /* Zero-allocation streaming `ByteFallback` + `Metaspace` + `Strip` decoder matching HuggingFace `tokenizers` */
  bool strip_tok0 = vocab->decode_strip_metaspace;
  size_t pos = 0U;
  size_t logical_idx = 0U;
  size_t i = 0U;

  while (i < n_tokens) {
    uint32_t tid = tokens[i];
    if (tid > max_id) {
      return PTOK_ERR_INVALID_TOKEN_ID;
    }
    uint32_t off = id_tbl[tid].off;
    uint32_t tlen = id_tbl[tid].len;
    if (off == PTOK_RANK_NONE) {
      return PTOK_ERR_INVALID_TOKEN_ID;
    }
    bool is_bf = (check_bf && tlen == 1U &&
                  ((vocab->byte_to_rank != NULL && vocab->byte_to_rank[blob[off]] == tid) ||
                   blob[off] >= 0x80U));
    bool strip_this = strip_tok0 && (logical_idx == 0U);

    if (!is_bf) {
      uint8_t pend[2] = {0U, 0U};
      size_t npend = 0U;
      for (uint32_t j = 0U; j < tlen; j++) {
        if (!emit_metaspace_filtered_byte_ex(
              blob[off + j], apply_meta, strip_this, pend, &npend, &sc, out_bytes, out_cap, &pos)) {
          *out_len = (size_t)-1;
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
      }
      if (npend >= 1U && !decode_emit_byte_ex(pend[0], &sc, out_bytes, out_cap, &pos)) {
        *out_len = (size_t)-1;
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      if (npend == 2U && !decode_emit_byte_ex(pend[1], &sc, out_bytes, out_cap, &pos)) {
        *out_len = (size_t)-1;
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      logical_idx++;
      i++;
      continue;
    }

    /* Scan maximal contiguous `<0xXX>` byte-fallback run `tokens[i .. run_end)` */
    size_t run_end = i + 1U;
    while (run_end < n_tokens) {
      uint32_t ntid = tokens[run_end];
      if (ntid > max_id) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      uint32_t noff = id_tbl[ntid].off;
      uint32_t ntlen = id_tbl[ntid].len;
      if (noff == PTOK_RANK_NONE) {
        return PTOK_ERR_INVALID_TOKEN_ID;
      }
      if (!(ntlen == 1U &&
            ((vocab->byte_to_rank != NULL && vocab->byte_to_rank[blob[noff]] == ntid) ||
             blob[noff] >= 0x80U))) {
        break;
      }
      run_end++;
    }

    /* Validate RFC 3629 UTF-8 across the `<0xXX>` run in O(1) stack space (`u8[4]`) */
    bool run_utf8_ok = true;
    size_t k = i;
    while (k < run_end) {
      uint8_t u8[4] = {0U, 0U, 0U, 0U};
      uint32_t win = 0U;
      while (win < 4U && k + (size_t)win < run_end) {
        u8[win] = blob[id_tbl[tokens[k + (size_t)win]].off];
        win++;
      }
      uint32_t dummy_cp = 0U;
      uint8_t st = PtokWire_utf8_decode_step(u8, win, 0U, &dummy_cp);
      if (st == 0U) {
        run_utf8_ok = false;
        break;
      }
      k += (size_t)st;
    }

    if (run_utf8_ok) {
      bool apply_meta_bf = apply_meta && ((df & PTOK_V3_DEC_META_BEFORE_BF) == 0U);
      uint8_t pend[2] = {0U, 0U};
      size_t npend = 0U;
      for (size_t r = i; r < run_end; r++) {
        uint8_t b = blob[id_tbl[tokens[r]].off];
        if (!emit_metaspace_filtered_byte_ex(
              b, apply_meta_bf, strip_this, pend, &npend, &sc, out_bytes, out_cap, &pos)) {
          *out_len = (size_t)-1;
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
      }
      if (npend >= 1U && !decode_emit_byte_ex(pend[0], &sc, out_bytes, out_cap, &pos)) {
        *out_len = (size_t)-1;
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      if (npend == 2U && !decode_emit_byte_ex(pend[1], &sc, out_bytes, out_cap, &pos)) {
        *out_len = (size_t)-1;
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
    } else {
      for (size_t r = i; r < run_end; r++) {
        if (!decode_emit_byte_ex(0xEFU, &sc, out_bytes, out_cap, &pos) ||
            !decode_emit_byte_ex(0xBFU, &sc, out_bytes, out_cap, &pos) ||
            !decode_emit_byte_ex(0xBDU, &sc, out_bytes, out_cap, &pos)) {
          *out_len = (size_t)-1;
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
      }
    }
    logical_idx++;
    i = run_end;
  }

  *out_len = pos;
  if (pos > out_cap) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  return PTOK_OK;
}

ptok_status_t ptok_encode_single_token(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t *out_token
) {
  if (vocab == NULL || out_token == NULL || (len > 0U && bytes == NULL)) {
    return PTOK_ERR_INVALID_ARG;
  }
  if (len == 0U) {
    return PTOK_ERR_INVALID_TOKEN_ID;
  }
  uint32_t r = ptok_vocab_lookup_bytes(vocab, bytes, len);
  if (r != PTOK_RANK_NONE) {
    *out_token = r;
    return PTOK_OK;
  }
  for (uint32_t s = 0U; s < vocab->n_specials; s++) {
    if ((size_t)vocab->specials[s].len == len &&
        memcmp(vocab->blob + vocab->specials[s].off, bytes, len) == 0) {
      *out_token = vocab->specials[s].token_id;
      return PTOK_OK;
    }
  }
  return PTOK_ERR_INVALID_TOKEN_ID;
}

ptok_status_t ptok_encode_mergeable_token(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t *out_token
) {
  if (vocab == NULL || out_token == NULL || (len > 0U && bytes == NULL)) {
    return PTOK_ERR_INVALID_ARG;
  }
  if (len == 0U) {
    return PTOK_ERR_INVALID_TOKEN_ID;
  }
  uint32_t r = ptok_vocab_lookup_bytes(vocab, bytes, len);
  if (r != PTOK_RANK_NONE) {
    *out_token = r;
    return PTOK_OK;
  }
  return PTOK_ERR_INVALID_TOKEN_ID;
}

#endif /* !C2PULSE */
