#ifndef PTOK_INTERNAL_H
#define PTOK_INTERNAL_H

#include "pal.h"
#include "pulsetok.h"

/* Format constants for zero-copy `PTOK` v1 binary vocabulary image (64-byte header) */
#define PTOK_IMAGE_HEADER_BYTES 64U
#define PTOK_PAIR2_TABLE_LEN 65536U

/* --- PAL-verified kernel declarations (contracts must match definitions identically) --- */

bool ptok_ucat_is_letter(uint8_t cat)
  _ensures(return <==> (cat >= 1U && cat <= 3U));

bool ptok_ucat_is_word_o200k(uint8_t cat)
  _ensures(return <==> (cat >= 1U && cat <= 4U));

bool ptok_ucat_is_ws(uint8_t cat)
  _ensures(return <==> (cat == 6U || cat == 7U));

bool ptok_ucat_is_non_ws_l_n(uint8_t cat)
  _ensures(return <==> (cat == 0U || cat == 4U));

uint8_t ptok_ascii_lower_byte(uint8_t c)
  _ensures((c >= 65U && c <= 90U) ==> return == c + 32U)
  _ensures((c < 65U || c > 90U) ==> return == c);

size_t ptok_match_contraction(_array const uint8_t *text, size_t len, size_t pos, bool case_insensitive)
  _requires(text._length == len && pos < len)
  _ensures(return <= 3U && pos + return <= len);

size_t ptok_scan_crlf_run(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len && pos <= len)
  _ensures(return >= pos && return <= len);

size_t ptok_scan_crlf_or_slash_run(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len && pos <= len)
  _ensures(return >= pos && return <= len);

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
  _ensures(return >= 1U && pos + return <= len);

bool ptok_checked_add_bounded(size_t a, size_t b, size_t limit, _out size_t *out)
  _requires(a <= limit)
  _ensures(return ==> (*out == a + b && *out <= limit));

bool ptok_align_up8_bounded(size_t x, size_t limit, _out size_t *out)
  _requires(x <= limit)
  _ensures(return ==> (*out >= x && *out - x < 8U && (*out % 8U) == 0U && *out <= limit));

bool ptok_parse_rank_u32(_array const uint8_t *buf, size_t len, _out uint32_t *out_rank)
  _requires(buf._length == len)
  _ensures(return ==> (len >= 1U && *out_rank < 4294967295U));

uint32_t ptok_crc32c_byte_sw(uint32_t crc, uint8_t byte);

void ptok_write_le32(_array uint8_t *out, size_t cap, size_t off, uint32_t val)
  _requires(out._length == cap && off <= cap && cap - off >= 4U);

uint32_t ptok_read_le32(_array const uint8_t *in_buf, size_t cap, size_t off)
  _requires(in_buf._length == cap && off <= cap && cap - off >= 4U);

bool ptok_bpe_heap_less(uint32_t r1, uint32_t l1, uint32_t r2, uint32_t l2)
  _ensures(return <==> (r1 < r2 || (r1 == r2 && l1 < l2)));

bool ptok_bpe_find_min_small(_array const uint32_t *ranks, size_t count, _out size_t *out_best_idx)
  _requires(ranks._length >= count)
  _ensures(return ==> (*out_best_idx < count && ranks[*out_best_idx] < 4294967295U));

void ptok_bpe_compact_left(
  _array uint16_t *starts,
  size_t starts_cap,
  _array uint32_t *ranks,
  size_t ranks_cap,
  size_t count,
  size_t merge_idx
)
  _requires(starts._length == starts_cap && ranks._length == ranks_cap)
  _requires(count >= 2U && merge_idx + 1U < count)
  _requires(count + 1U <= starts_cap && count <= ranks_cap);

bool ptok_bpe_heap_entry_is_valid(
  _array const uint8_t *alive,
  _array const uint32_t *next_idx,
  uint32_t n_bytes,
  uint32_t left,
  uint32_t right,
  uint32_t right_end
)
  _requires(alive._length == (size_t)n_bytes && next_idx._length == (size_t)n_bytes)
  _ensures(return ==> (left < n_bytes && right < n_bytes && right_end <= n_bytes));

#ifndef C2PULSE

#include "PtokWire.h"

/* Open-addressing hash slot (16 bytes -> 4 slots per 64-byte cache line) */
typedef struct ptok_hash_slot {
  uint32_t rank;    /* PTOK_RANK_NONE if unoccupied */
  uint32_t hash32;  /* 32-bit folded wyhash/FNV fingerprint */
  uint32_t off;     /* Byte offset into blob */
  uint32_t len;     /* Byte length (>= 1) */
} ptok_hash_slot_t;

/* Direct token ID -> byte slice entry (8 bytes per ID; off == PTOK_RANK_NONE for unassigned gaps) */
typedef struct ptok_id_entry {
  uint32_t off;
  uint32_t len;
} ptok_id_entry_t;

typedef struct ptok_special_entry {
  uint32_t off;       /* Byte offset in special_blob */
  uint32_t len;       /* Byte length (>= 1, NUL-free) */
  uint32_t token_id;
  uint8_t first_byte;
  uint8_t pad[3];
} ptok_special_entry_t;

struct ptok_vocab {
  ptok_profile_t profile;
  uint32_t n_mergeable;
  uint32_t n_specials;
  uint32_t max_token_id;
  uint32_t max_token_bytes;
  uint32_t hash_cap;
  uint32_t hash_mask;
  uint8_t hash_exp;
  bool owns_buffers;
  bool is_mmapped;
  size_t mmap_len;
  void *mmap_addr;

  const uint32_t *byte_to_rank;           /* [256] */
  const uint32_t *pair2_to_rank;          /* [65536] or NULL under tiny CBMC mode */
  const ptok_hash_slot_t *hash_slots;     /* [hash_cap] */
  const ptok_id_entry_t *id_table;        /* [max_token_id + 1] */
  const ptok_special_entry_t *specials;   /* [n_specials] */
  const uint8_t *blob;                    /* Mergeable + special token bytes */
  uint32_t blob_len;
  uint64_t special_first_mask_lo;         /* Quick 128-bit ASCII/byte bloom filter for specials */
  uint64_t special_first_mask_hi;
  bool has_high_byte_special;

  /* Owned backing allocations when loaded from `.tiktoken` rather than borrowed/mmapped image */
  uint8_t *owned_slab;
};

typedef struct ptok_heap_node {
  uint64_t key; /* `(uint64_t)rank << 32 | left` — proved == lex_lt in verify_simd_equiv.smt2 */
  uint32_t right;
  uint32_t right_end;
} ptok_heap_node_t;

#ifdef PTOK_CBMC
#define PTOK_PIECE_CACHE_CAP 4U
#define PTOK_PIECE_CACHE_MAX_KEY 4U
#define PTOK_PIECE_CACHE_MAX_TOKS 4U
#else
#define PTOK_PIECE_CACHE_CAP 4096U
#define PTOK_PIECE_CACHE_MAX_KEY 52U
#define PTOK_PIECE_CACHE_MAX_TOKS 16U
#endif
#define PTOK_PIECE_CACHE_MASK (PTOK_PIECE_CACHE_CAP - 1U)

/* Direct-mapped memoization cache slot for multi-token & single-token pre-tokenized pieces
   (128 bytes = 2 cache lines in release mode; caches exact greedy BPE outputs for `enc->vocab`) */
typedef struct ptok_piece_cache_slot {
  uint32_t gen;
  uint32_t hash32;
  uint16_t key_len;
  uint16_t n_toks;
  uint8_t key[PTOK_PIECE_CACHE_MAX_KEY];
  uint32_t toks[PTOK_PIECE_CACHE_MAX_TOKS];
} ptok_piece_cache_slot_t;

struct ptok_encoder {
  const ptok_vocab_t *vocab;
  size_t scratch_cap_bytes;
  uint8_t *alive;
  uint32_t *prev_idx;
  uint32_t *next_idx;
  uint32_t *cur_tok;
  ptok_heap_node_t *heap;
  uint32_t cache_gen;
  ptok_piece_cache_slot_t piece_cache[PTOK_PIECE_CACHE_CAP];
};

/* Fast inline UTF-8 + Unicode category step (ASCII 1-byte fast path + Pulse RFC 3629 fallback) */
uint8_t ptok_ucat_lookup_scalar(uint32_t cp);
uint8_t ptok_utf8_cat_step(const uint8_t *buf, size_t len, size_t pos, uint32_t *out_cp, uint8_t *out_cat);

/* Vocabulary lookup helpers */
uint32_t ptok_hash_bytes32(const uint8_t *bytes, size_t len);
uint32_t ptok_vocab_lookup_bytes(const ptok_vocab_t *vocab, const uint8_t *bytes, size_t len);
uint32_t ptok_vocab_lookup_bytes_prehashed(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t h32
);
uint32_t ptok_crc32c_compute(const uint8_t *data, size_t len);

#endif /* !C2PULSE */

#endif
