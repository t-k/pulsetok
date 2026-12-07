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
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef PTOK_CBMC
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
  if (len == 1U) {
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
  if (len == 1U) {
    return vocab->byte_to_rank[bytes[0]];
  }
  if (len == 2U && vocab->pair2_to_rank != NULL) {
    return vocab->pair2_to_rank[((uint32_t)bytes[0] << 8U) | (uint32_t)bytes[1]];
  }
  return hash_table_lookup_raw(
    vocab->hash_slots, vocab->hash_cap, vocab->hash_mask, vocab->blob, bytes, len);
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

static inline bool checked_add_sz(size_t a, size_t b, size_t *out) {
  return ptok_checked_add_bounded(a, b, (size_t)-1, out);
}

static bool compute_image_section_offsets(
  uint32_t hash_cap,
  uint32_t max_token_id,
  uint32_t n_specials,
  uint32_t blob_len,
  bool include_pair2,
  size_t *off_byte_rank,
  size_t *off_pair2,
  size_t *off_hash,
  size_t *off_id,
  size_t *off_spec,
  size_t *off_blob,
  size_t *out_total
) {
  const size_t img_max = 0x7FFFFFFFU;
  size_t cur = PTOK_IMAGE_HEADER_BYTES;
  *off_byte_rank = cur;
  if (!ptok_checked_add_bounded(cur, 256U * sizeof(uint32_t), img_max, &cur)) return false;
  *off_pair2 = cur;
  if (include_pair2) {
    if (!ptok_checked_add_bounded(cur, PTOK_PAIR2_TABLE_LEN * sizeof(uint32_t), img_max, &cur)) return false;
  }
  *off_hash = cur;
  if ((size_t)hash_cap > img_max / sizeof(ptok_hash_slot_t)) return false;
  if (!ptok_checked_add_bounded(cur, (size_t)hash_cap * sizeof(ptok_hash_slot_t), img_max, &cur)) return false;
  *off_id = cur;
  size_t id_count = (size_t)max_token_id + 1U;
  if (id_count == 0U || id_count > img_max / sizeof(ptok_id_entry_t)) return false;
  if (!ptok_checked_add_bounded(cur, id_count * sizeof(ptok_id_entry_t), img_max, &cur)) return false;
  *off_spec = cur;
  if (!ptok_checked_add_bounded(cur, (size_t)n_specials * sizeof(ptok_special_entry_t), img_max, &cur)) return false;
  *off_blob = cur;
  if ((size_t)blob_len > img_max) return false;
  size_t blob_aligned = 0U;
  if (!ptok_align_up8_bounded((size_t)blob_len, img_max, &blob_aligned)) return false;
  if (!ptok_checked_add_bounded(cur, blob_aligned, img_max, &cur)) return false;
  *out_total = cur;
  return true;
}

static void populate_special_masks(ptok_vocab_t *v) {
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

  uint8_t prof = image[5U];
  uint8_t hash_exp = image[6U];
  uint32_t n_mergeable = ptok_read_le32(image, image_len, 8U);
  uint32_t n_specials = ptok_read_le32(image, image_len, 12U);
  uint32_t max_token_id = ptok_read_le32(image, image_len, 16U);
  uint32_t max_token_bytes = ptok_read_le32(image, image_len, 20U);
  uint32_t blob_len = ptok_read_le32(image, image_len, 24U);
  uint32_t has_pair2 = ptok_read_le32(image, image_len, 28U);
  uint32_t total_bytes = ptok_read_le32(image, image_len, 32U);
  uint32_t expected_crc = ptok_read_le32(image, image_len, 36U);

  uint32_t hash_cap = 1U << hash_exp;
  if (n_mergeable < 256U || n_mergeable > (hash_cap >> 1U) ||
      n_specials > PTOK_MAX_SPECIAL_TOKENS ||
      max_token_id < 255U || max_token_id > 2097152U ||
      max_token_bytes == 0U || max_token_bytes > PTOK_MAX_TOKEN_BYTES ||
      has_pair2 > 1U || (size_t)total_bytes != image_len) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  size_t off_byte = 0U, off_pair2 = 0U, off_hash = 0U, off_id = 0U, off_spec = 0U, off_blob = 0U, calc_total = 0U;
  if (!compute_image_section_offsets(
        hash_cap, max_token_id, n_specials, blob_len, has_pair2 != 0U,
        &off_byte, &off_pair2, &off_hash, &off_id, &off_spec, &off_blob, &calc_total) ||
      calc_total != image_len) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  if (verify_crc) {
    if (image_compute_crc32c(image, image_len) != expected_crc) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
  }

  const uint32_t *byte_to_rank = (const uint32_t *)(const void *)(image + off_byte);
  const uint32_t *pair2_to_rank = has_pair2 != 0U ? (const uint32_t *)(const void *)(image + off_pair2) : NULL;
  const ptok_hash_slot_t *hash_slots = (const ptok_hash_slot_t *)(const void *)(image + off_hash);
  const ptok_id_entry_t *id_table = (const ptok_id_entry_t *)(const void *)(image + off_id);
  const ptok_special_entry_t *specials = (const ptok_special_entry_t *)(const void *)(image + off_spec);
  const uint8_t *blob = image + off_blob;

  /* Always validate special tokens (at most 64); run full O(V) table audit when `verify_crc` is true
     or when building from untrusted `.tiktoken` input */
  for (uint32_t s = 0U; s < n_specials; s++) {
    uint32_t off = specials[s].off;
    uint32_t len = specials[s].len;
    uint32_t tid = specials[s].token_id;
    if (len == 0U || len > max_token_bytes || off > blob_len || blob_len - off < len ||
        tid > max_token_id || id_table[tid].off != off || id_table[tid].len != len ||
        specials[s].first_byte != blob[off]) {
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    for (uint32_t j = 0U; j < len; j++) {
      if (blob[off + j] == 0U) {
        return PTOK_ERR_CORRUPT_VOCAB;
      }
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

    /* Track exact 1-to-1 partition of assigned `id_table` IDs into mergeable (1) XOR special (2) */
    uint8_t *id_kind = (uint8_t *)calloc((size_t)max_token_id + 1U, 1U);
    if (id_kind == NULL) {
      return PTOK_ERR_OOM;
    }
    for (uint32_t s = 0U; s < n_specials; s++) {
      uint32_t tid = specials[s].token_id;
      if (id_kind[tid] != 0U) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      for (uint32_t s2 = 0U; s2 < s; s2++) {
        if (specials[s].len == specials[s2].len &&
            memcmp(blob + specials[s].off, blob + specials[s2].off, (size_t)specials[s].len) == 0) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
      id_kind[tid] = 2U;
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
        /* Guard `off != PTOK_RANK_NONE && len != 0U` BEFORE forming `blob + off` so unassigned gap IDs cannot cause UB */
        if (r > max_token_id || off == PTOK_RANK_NONE || len == 0U ||
            id_table[r].off != off || id_table[r].len != len || id_kind[r] != 0U) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        uint32_t calc_h32 = ptok_hash_bytes32(blob + off, (size_t)len);
        if (hash_slots[k].hash32 != calc_h32) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
        id_kind[r] = 1U;
        if (len == 2U) {
          expected_pair2++;
        }
      }
    }
    if (occupied != n_mergeable) {
      free(id_kind);
      return PTOK_ERR_CORRUPT_VOCAB;
    }

    /* Every assigned `id_table` slot must belong to either `hash_slots` (1) or `specials` (2) */
    for (uint32_t id = 0U; id <= max_token_id; id++) {
      bool assigned = (id_table[id].off != PTOK_RANK_NONE);
      if (assigned != (id_kind[id] != 0U)) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }
    for (uint32_t b = 0U; b < 256U; b++) {
      uint32_t r = byte_to_rank[b];
      if (r > max_token_id || id_kind[r] != 1U || id_table[r].len != 1U ||
          blob[id_table[r].off] != (uint8_t)b) {
        free(id_kind);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }

    /* Verify probe-chain reachability, exact slot uniqueness (`found_slot == k`, ruling out duplicate
       byte keys), and linear worst-case probe budget (`<= 32 * hash_cap` total probe steps) */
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
        if (tlen == 1U && byte_to_rank[tbytes[0]] != r) {
          free(id_kind);
          return PTOK_ERR_CORRUPT_VOCAB;
        }
      }
    }

    /* Verify 2-byte fast lookup table matches 2-byte mergeable tokens (`id_kind[r] == 1`) bijectively */
    if (pair2_to_rank != NULL) {
      uint32_t actual_pair2 = 0U;
      for (uint32_t p = 0U; p < PTOK_PAIR2_TABLE_LEN; p++) {
        uint32_t r = pair2_to_rank[p];
        if (r != PTOK_RANK_NONE) {
          actual_pair2++;
          uint8_t b0 = (uint8_t)(p >> 8U);
          uint8_t b1 = (uint8_t)(p & 0xFFU);
          if (r > max_token_id || id_kind[r] != 1U || id_table[r].len != 2U ||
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
    free(id_kind);
  }

  ptok_vocab_t *v = (ptok_vocab_t *)malloc(sizeof(ptok_vocab_t));
  if (v == NULL) {
    return PTOK_ERR_OOM;
  }
  memset(v, 0, sizeof(*v));
  v->profile = (ptok_profile_t)prof;
  v->n_mergeable = n_mergeable;
  v->n_specials = n_specials;
  v->max_token_id = max_token_id;
  v->max_token_bytes = max_token_bytes;
  v->hash_cap = hash_cap;
  v->hash_mask = hash_cap - 1U;
  v->hash_exp = hash_exp;
  v->byte_to_rank = byte_to_rank;
  v->pair2_to_rank = pair2_to_rank;
  v->hash_slots = hash_slots;
  v->id_table = id_table;
  v->specials = specials;
  v->blob = blob;
  v->blob_len = blob_len;
  populate_special_masks(v);
  *out_vocab = v;
  return PTOK_OK;
}

typedef struct parsed_tok {
  uint32_t off;
  uint32_t len;
  uint32_t rank;
} parsed_tok_t;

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

  /* Count lines upper bound */
  size_t est_lines = 1U;
  for (size_t i = 0U; i < len; i++) {
    if (data[i] == '\n') est_lines++;
  }
  if (est_lines < 256U || est_lines > 2097152U) {
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  /* Upper bound on decoded blob bytes: decoded Base64 is <= 3/4 of input + specials */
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

  parsed_tok_t *items = (parsed_tok_t *)malloc(est_lines * sizeof(parsed_tok_t));
  uint8_t *temp_blob = (uint8_t *)malloc(blob_cap);
  if (items == NULL || temp_blob == NULL) {
    free(items);
    free(temp_blob);
    return PTOK_ERR_OOM;
  }

  size_t n_items = 0U;
  size_t blob_pos = 0U;
  uint32_t max_id = 0U;
  uint32_t max_tok_bytes = 1U;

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
      /* Split `<base64> <rank>` */
      size_t sp = cursor;
      while (sp < content_end && data[sp] != ' ') {
        sp++;
      }
      if (sp == cursor || sp + 1U >= content_end) {
        free(items);
        free(temp_blob);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      size_t dec_len = 0U;
      size_t rem_cap = blob_cap - blob_pos;
      size_t max_one = rem_cap < PTOK_MAX_TOKEN_BYTES ? rem_cap : PTOK_MAX_TOKEN_BYTES;
      if (!decode_base64_token(data + cursor, sp - cursor, temp_blob + blob_pos, max_one, &dec_len)) {
        free(items);
        free(temp_blob);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      uint32_t rank = 0U;
      if (!ptok_parse_rank_u32(data + sp + 1U, content_end - (sp + 1U), &rank) || rank > 2097152U) {
        free(items);
        free(temp_blob);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      items[n_items].off = (uint32_t)blob_pos;
      items[n_items].len = (uint32_t)dec_len;
      items[n_items].rank = rank;
      n_items++;
      blob_pos += dec_len;
      if (rank > max_id) max_id = rank;
      if ((uint32_t)dec_len > max_tok_bytes) max_tok_bytes = (uint32_t)dec_len;
    }
    cursor = line_end < len ? (line_end + 1U) : len;
  }

  if (n_items < 256U) {
    free(items);
    free(temp_blob);
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  uint32_t spec_offs[PTOK_MAX_SPECIAL_TOKENS];
  uint32_t spec_lens[PTOK_MAX_SPECIAL_TOKENS];
  for (size_t s = 0U; s < n_specials; s++) {
    size_t slen = strlen(specials[s].token_str);
    uint32_t tid = specials[s].token_id;
    if (tid == PTOK_RANK_NONE || tid > 2097152U) {
      free(items);
      free(temp_blob);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    memcpy(temp_blob + blob_pos, specials[s].token_str, slen);
    spec_offs[s] = (uint32_t)blob_pos;
    spec_lens[s] = (uint32_t)slen;
    blob_pos += slen;
    if (tid > max_id) max_id = tid;
    if ((uint32_t)slen > max_tok_bytes) max_tok_bytes = (uint32_t)slen;
  }

  uint8_t hash_exp = 9U;
  while (hash_exp < 22U && ((1U << hash_exp) >> 1U) < (uint32_t)n_items) {
    hash_exp++;
  }
  uint32_t hash_cap = 1U << hash_exp;
  if ((uint32_t)n_items > (hash_cap >> 1U)) {
    free(items);
    free(temp_blob);
    return PTOK_ERR_CORRUPT_VOCAB;
  }

#ifdef PTOK_NO_PAIR2_CACHE
  bool include_pair2 = false;
#else
  bool include_pair2 = (max_tok_bytes >= 2U && n_items >= 512U);
#endif

  size_t off_byte = 0U, off_pair2 = 0U, off_hash = 0U, off_id = 0U, off_spec = 0U, off_blob = 0U, img_size = 0U;
  if (!compute_image_section_offsets(
        hash_cap, max_id, (uint32_t)n_specials, (uint32_t)blob_pos, include_pair2,
        &off_byte, &off_pair2, &off_hash, &off_id, &off_spec, &off_blob, &img_size)) {
    free(items);
    free(temp_blob);
    return PTOK_ERR_CORRUPT_VOCAB;
  }

  uint8_t *img = (uint8_t *)malloc(img_size);
  if (img == NULL) {
    free(items);
    free(temp_blob);
    return PTOK_ERR_OOM;
  }
  memset(img, 0, PTOK_IMAGE_HEADER_BYTES);
  /* Zero padding bytes at tail of blob section */
  if (img_size > off_blob + blob_pos) {
    memset(img + off_blob + blob_pos, 0, img_size - (off_blob + blob_pos));
  }

  uint32_t *byte_to_rank = (uint32_t *)(void *)(img + off_byte);
  uint32_t *pair2_to_rank = include_pair2 ? (uint32_t *)(void *)(img + off_pair2) : NULL;
  ptok_hash_slot_t *hash_slots = (ptok_hash_slot_t *)(void *)(img + off_hash);
  ptok_id_entry_t *id_table = (ptok_id_entry_t *)(void *)(img + off_id);
  ptok_special_entry_t *spec_table = (ptok_special_entry_t *)(void *)(img + off_spec);
  uint8_t *blob_out = img + off_blob;

  memcpy(blob_out, temp_blob, blob_pos);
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
  for (size_t i = 0U; i < n_items; i++) {
    uint32_t off = items[i].off;
    uint32_t tlen = items[i].len;
    uint32_t rank = items[i].rank;
    if (id_table[rank].off != PTOK_RANK_NONE) {
      /* Duplicate rank */
      free(items);
      free(temp_blob);
      free(img);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    id_table[rank].off = off;
    id_table[rank].len = tlen;

    const uint8_t *tbytes = blob_out + off;
    if (tlen == 1U) {
      if (byte_to_rank[tbytes[0]] != PTOK_RANK_NONE) {
        free(items);
        free(temp_blob);
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      byte_to_rank[tbytes[0]] = rank;
    } else if (tlen == 2U && pair2_to_rank != NULL) {
      uint32_t p2 = ((uint32_t)tbytes[0] << 8U) | (uint32_t)tbytes[1];
      if (pair2_to_rank[p2] != PTOK_RANK_NONE) {
        free(items);
        free(temp_blob);
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      pair2_to_rank[p2] = rank;
    }

    uint32_t h32 = ptok_hash_bytes32(tbytes, tlen);
    uint32_t slot = h32 & mask;
    for (;;) {
      if (hash_slots[slot].rank == PTOK_RANK_NONE) {
        hash_slots[slot].rank = rank;
        hash_slots[slot].hash32 = h32;
        hash_slots[slot].off = off;
        hash_slots[slot].len = tlen;
        break;
      }
      if (hash_slots[slot].hash32 == h32 && hash_slots[slot].len == tlen &&
          memcmp(blob_out + hash_slots[slot].off, tbytes, tlen) == 0) {
        /* Duplicate token bytes */
        free(items);
        free(temp_blob);
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
      slot = (slot + 1U) & mask;
    }
  }

  for (size_t s = 0U; s < n_specials; s++) {
    uint32_t tid = specials[s].token_id;
    if (id_table[tid].off != PTOK_RANK_NONE) {
      /* Special token ID collides with mergeable rank or another special */
      free(items);
      free(temp_blob);
      free(img);
      return PTOK_ERR_CORRUPT_VOCAB;
    }
    /* Reject duplicate special token strings */
    for (size_t prev = 0U; prev < s; prev++) {
      if (spec_lens[prev] == spec_lens[s] &&
          memcmp(blob_out + spec_offs[prev], blob_out + spec_offs[s], spec_lens[s]) == 0) {
        free(items);
        free(temp_blob);
        free(img);
        return PTOK_ERR_CORRUPT_VOCAB;
      }
    }
    id_table[tid].off = spec_offs[s];
    id_table[tid].len = spec_lens[s];
    spec_table[s].off = spec_offs[s];
    spec_table[s].len = spec_lens[s];
    spec_table[s].token_id = tid;
    spec_table[s].first_byte = blob_out[spec_offs[s]];
    spec_table[s].pad[0] = 0U;
    spec_table[s].pad[1] = 0U;
    spec_table[s].pad[2] = 0U;
  }

  free(items);
  free(temp_blob);

  img[0] = 80U;
  img[1] = 84U;
  img[2] = 79U;
  img[3] = 75U;
  img[4] = 1U;
  img[5] = (uint8_t)profile;
  img[6] = hash_exp;
  img[7] = 0U;
  ptok_write_le32(img, img_size, 8U, (uint32_t)n_items);
  ptok_write_le32(img, img_size, 12U, (uint32_t)n_specials);
  ptok_write_le32(img, img_size, 16U, max_id);
  ptok_write_le32(img, img_size, 20U, max_tok_bytes);
  ptok_write_le32(img, img_size, 24U, (uint32_t)blob_pos);
  ptok_write_le32(img, img_size, 28U, include_pair2 ? 1U : 0U);
  ptok_write_le32(img, img_size, 32U, (uint32_t)img_size);
  uint32_t crc = image_compute_crc32c(img, img_size);
  ptok_write_le32(img, img_size, 36U, crc);

  ptok_vocab_t *v = NULL;
  ptok_status_t st = ptok_vocab_from_image_borrowed(img, img_size, true, &v);
  if (st != PTOK_OK) {
    free(img);
    return st;
  }
  v->owns_buffers = true;
  v->owned_slab = img;
  *out_vocab = v;
  return PTOK_OK;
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
  if (vocab == NULL || out_buf == NULL || out_len == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  const uint8_t *base = (const uint8_t *)(const void *)vocab->byte_to_rank - PTOK_IMAGE_HEADER_BYTES;
  uint32_t total = ptok_read_le32(base, PTOK_IMAGE_HEADER_BYTES, 32U);
  uint8_t *copy = (uint8_t *)malloc((size_t)total);
  if (copy == NULL) {
    return PTOK_ERR_OOM;
  }
  memcpy(copy, base, (size_t)total);
  *out_buf = copy;
  *out_len = (size_t)total;
  return PTOK_OK;
}

#ifndef PTOK_CBMC
ptok_status_t ptok_vocab_save_image_file(const ptok_vocab_t *vocab, const char *path) {
  if (vocab == NULL || path == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  const uint8_t *base = (const uint8_t *)(const void *)vocab->byte_to_rank - PTOK_IMAGE_HEADER_BYTES;
  uint32_t total = ptok_read_le32(base, PTOK_IMAGE_HEADER_BYTES, 32U);
  FILE *fp = fopen(path, "wb");
  if (fp == NULL) {
    return PTOK_ERR_IO;
  }
  size_t wr = fwrite(base, 1U, (size_t)total, fp);
  int rc = fclose(fp);
  if (wr != (size_t)total || rc != 0) {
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
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    return PTOK_ERR_IO;
  }
  struct stat st_buf;
  if (fstat(fd, &st_buf) != 0 || st_buf.st_size < (off_t)PTOK_IMAGE_HEADER_BYTES ||
      (uint64_t)st_buf.st_size > 0x7FFFFFFFULL) {
    close(fd);
    return PTOK_ERR_IO;
  }
  size_t map_len = (size_t)st_buf.st_size;
  void *addr = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (addr == MAP_FAILED) {
    return PTOK_ERR_IO;
  }
  ptok_vocab_t *v = NULL;
  ptok_status_t st = ptok_vocab_from_image_borrowed((const uint8_t *)addr, map_len, verify_crc, &v);
  if (st != PTOK_OK) {
    munmap(addr, map_len);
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
  if (vocab->owns_buffers && vocab->owned_slab != NULL) {
    free(vocab->owned_slab);
  }
#ifndef PTOK_CBMC
  if (vocab->is_mmapped && vocab->mmap_addr != NULL) {
    munmap(vocab->mmap_addr, vocab->mmap_len);
  }
#endif
  free(vocab);
}

uint32_t ptok_vocab_max_token_id(const ptok_vocab_t *vocab) {
  return vocab == NULL ? 0U : vocab->max_token_id;
}

size_t ptok_vocab_mergeable_count(const ptok_vocab_t *vocab) {
  return vocab == NULL ? 0U : (size_t)vocab->n_mergeable;
}

size_t ptok_vocab_special_count(const ptok_vocab_t *vocab) {
  return vocab == NULL ? 0U : (size_t)vocab->n_specials;
}

ptok_profile_t ptok_vocab_profile(const ptok_vocab_t *vocab) {
  return vocab == NULL ? PTOK_PROFILE_CL100K : vocab->profile;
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

#endif /* !C2PULSE */
