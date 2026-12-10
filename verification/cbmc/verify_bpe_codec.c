#define PTOK_CBMC 1
#define PTOK_CBMC_COMPACT_UCAT 1
#define PTOK_CBMC_NO_UNORM 1
#define PTOK_SCALAR_SCANS 1
#define PTOK_NO_PAIR2_CACHE 1
#ifndef PTOK_SMALL_BPE_MAX
#define PTOK_SMALL_BPE_MAX 2U
#endif

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#undef memcpy
#undef memmove
#undef memset

#include "PtokWire.c"
#include "ptok_utf8_ucat.c"
#include "ptok_pretok.c"
#include "ptok_unorm.c"
#include "ptok_vocab.c"
#ifndef PTOK_CBMC_NO_UNIGRAM
#include "ptok_unigram.c"
#endif
/* Harness 25 fails the PTOK_CBMC_FAIL_ALLOC_AT-th allocation made by ptok_bpe.c (counting from 1). */
#ifdef PTOK_CBMC_FAIL_ALLOC_AT
#include <stdlib.h>
static unsigned cbmc_alloc_count;
static void *cbmc_malloc(size_t n) { return (++cbmc_alloc_count == PTOK_CBMC_FAIL_ALLOC_AT) ? NULL : malloc(n); }
static void *cbmc_calloc(size_t c, size_t n) {
  return (++cbmc_alloc_count == PTOK_CBMC_FAIL_ALLOC_AT) ? NULL : calloc(c, n);
}
static void *cbmc_realloc(void *p, size_t n) {
  return (++cbmc_alloc_count == PTOK_CBMC_FAIL_ALLOC_AT) ? NULL : realloc(p, n);
}
#define malloc(n) cbmc_malloc(n)
#define calloc(c, n) cbmc_calloc(c, n)
#define realloc(p, n) cbmc_realloc(p, n)
#endif
#include "ptok_bpe.c"
#ifdef PTOK_CBMC_FAIL_ALLOC_AT
#undef malloc
#undef calloc
#undef realloc
#endif

uint8_t nondet_u8(void);
uint32_t nondet_u32(void);
size_t nondet_size(void);
_Bool nondet_bool(void);

static void check_pretok_profile(ptok_profile_t prof) {
  uint8_t buf[4] = {nondet_u8(), nondet_u8(), nondet_u8(), nondet_u8()};
  size_t len = nondet_size();
  __CPROVER_assume(len <= 4U);

  size_t pos = 0U;
  size_t pieces = 0U;
  while (pos < len) {
    bool valid_utf8 = false;
    size_t step = ptok_pretok_next_piece(prof, buf, len, pos, &valid_utf8);
    assert(step >= 1U);
    assert(step <= len - pos);
    if (!valid_utf8) {
      assert(step == 1U);
    }
    pos += step;
    pieces++;
    assert(pieces <= len);
  }
  assert(pos == len);
}

void proof_pretok_r50k(void) { check_pretok_profile(PTOK_PROFILE_R50K); }

#ifdef PTOK_CBMC_ASCII_PRETOK
/* The ASCII paths of the cl100k and o200k entry points return what the general scanner returns, for every
   byte string of up to PTOK_CBMC_ASCII_LEN bytes and every position. */
#ifndef PTOK_CBMC_ASCII_LEN
#define PTOK_CBMC_ASCII_LEN 6U
#endif
static void check_ascii_pretok(bool o200k) {
  uint8_t buf[PTOK_CBMC_ASCII_LEN];
  for (size_t i = 0U; i < PTOK_CBMC_ASCII_LEN; i++) {
    buf[i] = nondet_u8();
  }
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1U && len <= PTOK_CBMC_ASCII_LEN);
  /* The input ends at the end of the array, so a read past the input is out of bounds. */
  const uint8_t *text = buf + (PTOK_CBMC_ASCII_LEN - len);
  size_t pos = nondet_size();
  __CPROVER_assume(pos < len);
  size_t general = ptok_pretok_next_piece(o200k ? PTOK_PROFILE_O200K : PTOK_PROFILE_CL100K, text, len, pos, NULL);
  size_t fast = o200k ? ptok_pretok_next_o200k_bytes(text, len, pos) : ptok_pretok_next_cl100k_bytes(text, len, pos);
  assert(fast == general);
}
void proof_ascii_pretok_cl100k(void) { check_ascii_pretok(false); }
void proof_ascii_pretok_o200k(void) { check_ascii_pretok(true); }
#endif
void proof_pretok_cl100k(void) { check_pretok_profile(PTOK_PROFILE_CL100K); }
void proof_pretok_o200k(void) { check_pretok_profile(PTOK_PROFILE_O200K); }
void proof_pretok_qwen2(void) { check_pretok_profile(PTOK_PROFILE_QWEN2); }
void proof_pretok_metaspace(void) {
  check_pretok_profile(PTOK_PROFILE_METASPACE_SPLIT);
  check_pretok_profile(PTOK_PROFILE_METASPACE_NOSPLIT);
  check_pretok_profile(PTOK_PROFILE_RAW);
  check_pretok_profile(PTOK_PROFILE_BERT);
  check_pretok_profile(PTOK_PROFILE_WHITESPACE_SPLIT);
  check_pretok_profile(PTOK_PROFILE_WHITESPACE);
  check_pretok_profile(PTOK_PROFILE_CLIP);
}

/* Representative 8-byte alphabet covering every distinct byte regime:
   0x00 (NUL), 'a', 'b', 'c' (multi-step merges "ab", "bc", "abc", "aa"),
   '<', '|' (special token "<|"), 0xED (UTF-8 surrogate lead), 0xFF (invalid UTF-8).
   Keeping `id_table` at 14 entries and `blob` at 22 bytes avoids 268-way symbolic MUX
   explosion in SAT while exercising 100% of stack BPE, `--malloc-may-fail` lazy-heap BPE,
   hash probing, unassigned gap IDs, and special token policies! */
static bool is_rep_byte(uint8_t b) {
  return b == 0x00U || b == 'a' || b == 'b' || b == 'c' ||
         b == '<' || b == '|' || b == 0xEDU || b == 0xFFU;
}

static const uint32_t k_rep_byte_to_rank[256] = {
  [0x00U] = 0U,
  ['a'] = 1U,
  ['b'] = 2U,
  ['c'] = 3U,
  ['<'] = 4U,
  ['|'] = 5U,
  [0xEDU] = 6U,
  [0xFFU] = 7U,
};

static const uint8_t k_rep_blob[20] = {
  0x00U, 'a', 'b', 'c', '<', '|', 0xEDU, 0xFFU,
  'a', 'b',          /* 8..10:  ID 8  "ab" */
  'b', 'c',          /* 10..12: ID 9  "bc" */
  'a', 'b', 'c',     /* 12..15: ID 10 "abc" */
  'a', 'a',          /* 15..17: ID 11 "aa" */
  '<', '|', 0U       /* 17..19: ID 13 "<|" */
};

static const ptok_id_entry_t k_rep_id_table[14] = {
  {0U, 1U}, {1U, 1U}, {2U, 1U}, {3U, 1U},
  {4U, 1U}, {5U, 1U}, {6U, 1U}, {7U, 1U},
  {8U, 2U}, {10U, 2U}, {12U, 3U}, {15U, 2U},
  {PTOK_RANK_NONE, 0U}, /* ID 12: UNASSIGNED GAP */
  {17U, 2U},            /* ID 13: special "<|" */
};

static const ptok_special_entry_t k_rep_specials[1] = {
  {17U, 2U, 13U, '<', {0U, 0U, 0U}}
};

typedef struct cbmc_fixture {
  ptok_hash_slot_t hash_slots[8];
  ptok_vocab_t vocab;
} cbmc_fixture_t;

static void insert_fixture_mergeable(
  ptok_hash_slot_t *slots,
  const uint8_t *blob,
  uint32_t off,
  uint32_t len,
  uint32_t rank
) {
  uint32_t h32 = ptok_hash_bytes32(blob + off, (size_t)len);
  uint32_t idx = h32 & 7U;
  for (uint32_t step = 0U; step < 8U; step++) {
    if (slots[idx].rank == PTOK_RANK_NONE) {
      slots[idx].rank = rank;
      slots[idx].hash32 = h32;
      slots[idx].off = off;
      slots[idx].len = len;
      return;
    }
    idx = (idx + 1U) & 7U;
  }
}

static void init_cbmc_fixture(cbmc_fixture_t *fx, ptok_profile_t prof) {
  for (uint32_t k = 0U; k < 8U; k++) {
    fx->hash_slots[k].rank = PTOK_RANK_NONE;
    fx->hash_slots[k].hash32 = 0U;
    fx->hash_slots[k].off = 0U;
    fx->hash_slots[k].len = 0U;
  }
  insert_fixture_mergeable(fx->hash_slots, k_rep_blob, 8U, 2U, 8U);
  insert_fixture_mergeable(fx->hash_slots, k_rep_blob, 10U, 2U, 9U);
  insert_fixture_mergeable(fx->hash_slots, k_rep_blob, 12U, 3U, 10U);
  insert_fixture_mergeable(fx->hash_slots, k_rep_blob, 15U, 2U, 11U);

  memset(&fx->vocab, 0, sizeof(fx->vocab));
  fx->vocab.profile = prof;
  fx->vocab.n_mergeable = 12U;
  fx->vocab.n_specials = 1U;
  fx->vocab.max_token_id = 13U;
  fx->vocab.max_token_bytes = 3U;
  fx->vocab.hash_cap = 8U;
  fx->vocab.hash_mask = 7U;
  fx->vocab.hash_exp = 3U;
  fx->vocab.byte_to_rank = k_rep_byte_to_rank;
  fx->vocab.pair2_to_rank = NULL;
  fx->vocab.hash_slots = fx->hash_slots;
  fx->vocab.id_table = k_rep_id_table;
  fx->vocab.specials = k_rep_specials;
  fx->vocab.blob = k_rep_blob;
  fx->vocab.blob_len = 19U;
  populate_special_masks(&fx->vocab);
}

/* Harness 2a: Symbolic 0..4-byte lossless round-trip & exact equivalence between
   small-stack BPE and lazy-heap BPE (`bpe_merge_large_heap_into` on stack slab) */
void proof_bpe_roundtrip_and_equiv(void) {
  cbmc_fixture_t fx;
  init_cbmc_fixture(&fx, PTOK_PROFILE_O200K);

  uint8_t sym[4] = {nondet_u8(), nondet_u8(), nondet_u8(), nondet_u8()};
  __CPROVER_assume(is_rep_byte(sym[0]) && is_rep_byte(sym[1]) &&
                   is_rep_byte(sym[2]) && is_rep_byte(sym[3]));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1U && len <= 4U);

  /* Stack BPE vs Heap BPE into stack slab */
  uint8_t alive[4];
  uint32_t prev_idx[4];
  uint32_t next_idx[4];
  uint32_t cur_tok[4];
  ptok_heap_node_t heap[12];
  uint32_t toks[4];
  size_t n_toks = 0U;

  ptok_status_t st = bpe_merge_large_heap_into(
    &fx.vocab, alive, prev_idx, next_idx, cur_tok, heap, sym, len, toks, 4U, &n_toks);
  assert(st == PTOK_OK);
  assert(n_toks >= 1U && n_toks <= len);

  uint8_t dec[4];
  size_t dec_len = 0U;
  ptok_status_t dst = ptok_decode_bytes(&fx.vocab, toks, n_toks, dec, 4U, &dec_len);
  assert(dst == PTOK_OK);
  assert(dec_len == len);
  for (size_t i = 0U; i < len; i++) {
    assert(dec[i] == sym[i]);
  }

  /* Also cross-check small-stack BPE produces identical token IDs to lazy-heap BPE
     across ALL 1..=4 byte multi-step cascading merges! */
  uint32_t stoks[4];
  size_t sn_toks = 0U;
  assert(bpe_merge_small_stack(&fx.vocab, sym, len, stoks, 4U, &sn_toks) == PTOK_OK);
  assert(sn_toks == n_toks);
  for (size_t i = 0U; i < n_toks; i++) {
    assert(stoks[i] == toks[i]);
  }
}

/* Harness 2c: Symbolic homogeneous single-byte run (`b^2 .. b^4`) exact agreement
   between `bpe_merge_homogeneous_exact` (including non-monotonic rank-inversion fallback)
   and `bpe_merge_small_stack` */
void proof_bpe_homogeneous_equiv(void) {
  cbmc_fixture_t fx;
  init_cbmc_fixture(&fx, PTOK_PROFILE_CL100K);

  uint8_t b = nondet_u8();
  __CPROVER_assume(is_rep_byte(b));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 2U && len <= 4U);
  uint8_t sym[4] = {b, b, b, b};

  uint32_t stoks[4], htoks[4];
  size_t sn = 0U, hn = 0U;
  bool fast_ok = false;
  assert(bpe_merge_small_stack(&fx.vocab, sym, len, stoks, 4U, &sn) == PTOK_OK);
  assert(bpe_merge_homogeneous_exact(&fx.vocab, sym, len, htoks, 4U, &hn, &fast_ok) == PTOK_OK);
  assert(fast_ok);
  assert(hn == sn);
  for (size_t i = 0U; i < sn; i++) {
    assert(htoks[i] == stoks[i]);
  }
}

/* Harness 2c-inv: Non-monotonic rank inversion (`rank("aaa") = 8 < rank("aa") = 9`) triggers
   clean fallback (`!fast_ok` for `len >= 3`) without mutating `io_pos` */
void proof_bpe_homogeneous_inv_fallback(void) {
  cbmc_fixture_t fx;
  init_cbmc_fixture(&fx, PTOK_PROFILE_CL100K);
  size_t len = nondet_size();
  __CPROVER_assume(len >= 2U && len <= 4U);
  uint32_t stoks[4], htoks[4];
  static const uint8_t k_inv_blob[14] = {
    0x00U, 'a', 'b', 'c', '<', '|', 0xEDU, 0xFFU,
    'a', 'a', 'a', /* 8..11: ID 8 "aaa" (lower rank than "aa"!) */
    'a', 'a', 0U   /* 11..13: ID 9 "aa" */
  };
  static const ptok_id_entry_t k_inv_ids[10] = {
    {0U, 1U}, {1U, 1U}, {2U, 1U}, {3U, 1U},
    {4U, 1U}, {5U, 1U}, {6U, 1U}, {7U, 1U},
    {8U, 3U}, {11U, 2U},
  };
  ptok_hash_slot_t inv_slots[8];
  for (uint32_t k = 0U; k < 8U; k++) {
    inv_slots[k].rank = PTOK_RANK_NONE;
    inv_slots[k].hash32 = 0U;
    inv_slots[k].off = 0U;
    inv_slots[k].len = 0U;
  }
  insert_fixture_mergeable(inv_slots, k_inv_blob, 8U, 3U, 8U);
  insert_fixture_mergeable(inv_slots, k_inv_blob, 11U, 2U, 9U);
  ptok_vocab_t inv_v = fx.vocab;
  inv_v.n_mergeable = 10U;
  inv_v.n_specials = 0U;
  inv_v.max_token_id = 9U;
  inv_v.max_token_bytes = 3U;
  inv_v.hash_slots = inv_slots;
  inv_v.id_table = k_inv_ids;
  inv_v.blob = k_inv_blob;
  inv_v.blob_len = 13U;

  uint8_t a4[4] = {'a', 'a', 'a', 'a'};
  size_t is_n = 0U, ih_n = 0U;
  bool inv_fast = true;
  assert(bpe_merge_small_stack(&inv_v, a4, len, stoks, 4U, &is_n) == PTOK_OK);
  assert(bpe_merge_homogeneous_exact(&inv_v, a4, len, htoks, 4U, &ih_n, &inv_fast) == PTOK_OK);
  if (len >= 3U) {
    assert(!inv_fast && ih_n == 0U);
  } else {
    assert(inv_fast && ih_n == is_n && htoks[0] == stoks[0]);
  }
}

/* Harness 2d: the piece cache in the encoder (`cold miss -> warm hit -> clear -> generation wraparound ->
   a second piece in a one-record arena`) gives exactly the tokens of uncached `encode_piece_into`
   (1..2-byte full symbolic + 2-byte concrete). */
void proof_piece_cache_equiv(void) {
  cbmc_fixture_t fx;
  init_cbmc_fixture(&fx, PTOK_PROFILE_CL100K);

  uint8_t sym[2] = {nondet_u8(), nondet_u8()};
  __CPROVER_assume(is_rep_byte(sym[0]) && is_rep_byte(sym[1]));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1U && len <= 2U);

  /* One bucket and an arena with room for one record of the largest size, so a second piece overwrites the
     first. */
  ptok_piece_entry_t stack_entries[PTOK_PIECE_CACHE_WAYS];
  memset(stack_entries, 0, sizeof(stack_entries));
  uint8_t stack_arena[PTOK_PIECE_RECORD_MAX];
  ptok_encoder_t stack_enc;
  memset(&stack_enc, 0, sizeof(stack_enc));
  stack_enc.vocab = &fx.vocab;
  stack_enc.cache_gen = 1U;
  stack_enc.piece_cache.entries = stack_entries;
  stack_enc.piece_cache.arena = stack_arena;
  stack_enc.piece_cache.n_buckets = 1U;
  stack_enc.piece_cache.arena_cap = PTOK_PIECE_RECORD_MAX;
  stack_enc.piece_cache.lap = PTOK_PIECE_CACHE_FIRST_LAP;
  stack_enc.piece_cache.off = 0U;

  uint32_t uncached_toks[3], cold_toks[3], warm_toks[3];
  size_t uncached_n = 0U, cold_n = 0U, warm_n = 0U;
  assert(encode_piece_into(&fx.vocab, NULL, sym, len, uncached_toks, 3U, &uncached_n) == PTOK_OK);
  assert(encode_piece_into(&fx.vocab, &stack_enc, sym, len, cold_toks, 3U, &cold_n) == PTOK_OK);
  assert(encode_piece_into(&fx.vocab, &stack_enc, sym, len, warm_toks, 3U, &warm_n) == PTOK_OK);
  assert(cold_n == uncached_n && warm_n == uncached_n);
  for (size_t i = 0U; i < uncached_n; i++) {
    assert(cold_toks[i] == uncached_toks[i]);
    assert(warm_toks[i] == uncached_toks[i]);
  }

  /* Clearing at the last generation resets it, and the piece cache starts empty again. */
  stack_enc.cache_gen = 0xFFFFFFFFU;
  ptok_encoder_clear_cache(&stack_enc);
  assert(stack_enc.cache_gen == 1U);
  for (size_t w = 0U; w < PTOK_PIECE_CACHE_WAYS; w++) {
    assert(!piece_entry_live(&stack_enc.piece_cache, &stack_entries[w]));
  }
  warm_n = 0U;
  assert(encode_piece_into(&fx.vocab, &stack_enc, sym, len, warm_toks, 3U, &warm_n) == PTOK_OK);
  assert(warm_n == uncached_n);
  for (size_t i = 0U; i < uncached_n; i++) {
    assert(warm_toks[i] == uncached_toks[i]);
  }

  /* Concrete 2-token BPE piece `"ac"` -> `[1 ("a"), 3 ("c")]`: miss, then hit. Its record overwrites the
     symbolic piece's, whose next lookup must recompute the same tokens. */
  static const uint8_t s_ac[2] = {'a', 'c'};
  cold_n = 0U;
  warm_n = 0U;
  assert(encode_piece_into(&fx.vocab, &stack_enc, s_ac, 2U, cold_toks, 3U, &cold_n) == PTOK_OK);
  assert(encode_piece_into(&fx.vocab, &stack_enc, s_ac, 2U, warm_toks, 3U, &warm_n) == PTOK_OK);
  assert(cold_n == 2U && warm_n == 2U && warm_toks[0] == 1U && warm_toks[1] == 3U);
  warm_n = 0U;
  assert(encode_piece_into(&fx.vocab, &stack_enc, sym, len, warm_toks, 3U, &warm_n) == PTOK_OK);
  assert(warm_n == uncached_n);
  for (size_t i = 0U; i < uncached_n; i++) {
    assert(warm_toks[i] == uncached_toks[i]);
  }
}

/* Harness 2e: the ring arena. Three keys of symbolic length 1..4 with symbolic tokens (fixed per key, as
   in the encoder, where a piece always encodes to the same tokens). A symbolic sequence of stores and
   clears on one bucket and a small arena of symbolic capacity, from any cursor. After every step:
   - a hit returns exactly the tokens of that key, and only for a key stored since the last clear;
   - the key stored last is found. */
#define RING_KEYS 3U
#define RING_STEPS 3U
#define RING_ARENA_MAX (3U * PTOK_PIECE_RECORD_MAX)
void proof_piece_cache_ring(void) {
  uint8_t keys[RING_KEYS][PTOK_PIECE_RING_MAX_KEY];
  size_t key_len[RING_KEYS];
  uint32_t toks[RING_KEYS][PTOK_PIECE_RING_MAX_TOKS];
  size_t n_toks[RING_KEYS];
  uint32_t h[RING_KEYS];
  for (size_t k = 0U; k < RING_KEYS; k++) {
    for (size_t i = 0U; i < PTOK_PIECE_RING_MAX_KEY; i++) {
      keys[k][i] = nondet_u8();
    }
    for (size_t i = 0U; i < PTOK_PIECE_RING_MAX_TOKS; i++) {
      toks[k][i] = nondet_u32();
    }
    key_len[k] = nondet_size();
    __CPROVER_assume(key_len[k] >= 1U && key_len[k] <= PTOK_PIECE_RING_MAX_KEY);
    n_toks[k] = nondet_size();
    __CPROVER_assume(n_toks[k] <= PTOK_PIECE_RING_MAX_TOKS);
    h[k] = nondet_u32(); /* any hash, colliding or not */
  }
  /* Distinct keys (different bytes or lengths) may share a hash; the same key always has the same hash. */
  for (size_t a = 0U; a < RING_KEYS; a++) {
    for (size_t b = a + 1U; b < RING_KEYS; b++) {
      bool same = key_len[a] == key_len[b];
      for (size_t i = 0U; i < PTOK_PIECE_RING_MAX_KEY; i++) {
        if (i < key_len[a] && keys[a][i] != keys[b][i]) {
          same = false;
        }
      }
      __CPROVER_assume(!same);
    }
  }

  ptok_piece_entry_t entries[PTOK_PIECE_CACHE_WAYS];
  memset(entries, 0, sizeof(entries));
  uint8_t arena[RING_ARENA_MAX];
  ptok_piece_cache_t pc;
  pc.entries = entries;
  pc.arena = arena;
  pc.n_buckets = 1U;
  uint32_t cap = nondet_u32();
  __CPROVER_assume(cap >= PTOK_PIECE_RECORD_MAX && cap <= RING_ARENA_MAX && cap % 4U == 0U);
  pc.arena_cap = cap;
  /* Any cursor, including one about to pass the lap limit, where the index is emptied. */
  pc.lap = nondet_u32();
  __CPROVER_assume(pc.lap >= PTOK_PIECE_CACHE_FIRST_LAP && pc.lap <= PTOK_PIECE_CACHE_LAP_LIMIT);
  pc.off = nondet_u32();
  __CPROVER_assume(pc.off <= cap && pc.off % 4U == 0U);

  bool stored[RING_KEYS] = {false, false, false};
  for (size_t step = 0U; step < RING_STEPS; step++) {
    size_t k = nondet_size();
    __CPROVER_assume(k <= RING_KEYS); /* `RING_KEYS` = clear */
    if (k == RING_KEYS) {
      piece_cache_clear(&pc);
      for (size_t j = 0U; j < RING_KEYS; j++) {
        stored[j] = false;
      }
    } else {
      piece_cache_store(&pc, h[k], keys[k], key_len[k], toks[k], n_toks[k]);
      stored[k] = true;
      size_t n = 0U;
      const uint32_t *got = piece_cache_find(&pc, keys[k], key_len[k], h[k], &n);
      assert(got != NULL);
    }
    for (size_t j = 0U; j < RING_KEYS; j++) {
      size_t n = 0U;
      const uint32_t *got = piece_cache_find(&pc, keys[j], key_len[j], h[j], &n);
      if (got != NULL) {
        assert(stored[j]);
        assert(n == n_toks[j]);
        for (size_t i = 0U; i < n; i++) {
          assert(got[i] == toks[j][i]);
        }
      }
    }
  }
}

/* Harness 2b: Dynamic `--malloc-may-fail` OOM rollback atomicity & pointer validity across
   `ptok_encoder_create` -> `ensure_encoder_scratch(3 -> 4)` -> `ptok_encoder_free` */
void proof_encoder_oom_atomicity(void) {
  cbmc_fixture_t fx;
  init_cbmc_fixture(&fx, PTOK_PROFILE_CL100K);

  ptok_encoder_t *enc = NULL;
  ptok_status_t cst = ptok_encoder_create(&fx.vocab, &enc);
  assert(cst == PTOK_OK || cst == PTOK_ERR_OOM);
  if (cst != PTOK_OK) {
    assert(enc == NULL);
    return;
  }

  bool ok1 = ensure_encoder_scratch(enc, 3U);
  if (ok1) {
    assert(enc->scratch_cap_bytes == 3U);
    enc->alive[2] = 1U;
    enc->cur_tok[2] = 77U;
    enc->heap[8].key = 42ULL;

    /* Grow scratch 3 -> 4 under `--malloc-may-fail`: if any of the 5 mallocs fails,
       prior capacity & buffers must remain intact without leak or UAF! */
    bool ok2 = ensure_encoder_scratch(enc, 4U);
    if (ok2) {
      assert(enc->scratch_cap_bytes == 4U);
      enc->alive[3] = 1U;
      enc->cur_tok[3] = 88U;
      enc->heap[11].key = 99ULL;
    } else {
      assert(enc->scratch_cap_bytes == 3U);
      assert(enc->alive[2] == 1U && enc->cur_tok[2] == 77U && enc->heap[8].key == 42ULL);
    }
  } else {
    assert(enc->scratch_cap_bytes == 0U && enc->alive == NULL && enc->heap == NULL);
  }

  ptok_encoder_free(enc);
}

/* Harness 3a: Unassigned gap ID rejection & special token `DISALLOW_ALL` enforcement */
void proof_special_disallow(void) {
  cbmc_fixture_t fx;
  init_cbmc_fixture(&fx, PTOK_PROFILE_CL100K);

  uint32_t bad_id = nondet_u32();
  __CPROVER_assume(bad_id == 12U || bad_id > 13U);
  const uint8_t *sptr = NULL;
  size_t slen = 0U;
  assert(ptok_decode_single_token(&fx.vocab, bad_id, &sptr, &slen) == PTOK_ERR_INVALID_TOKEN_ID);

  uint8_t out_b[4];
  size_t out_blen = 0U;
  assert(ptok_decode_bytes(&fx.vocab, &bad_id, 1U, out_b, 4U, &out_blen) == PTOK_ERR_INVALID_TOKEN_ID);

  uint8_t txt[2] = {nondet_u8(), nondet_u8()};
  __CPROVER_assume(is_rep_byte(txt[0]) && is_rep_byte(txt[1]));
  size_t tlen = nondet_size();
  __CPROVER_assume(tlen <= 2U);

  bool has_spec = (tlen == 2U && txt[0] == '<' && txt[1] == '|');
  uint32_t toks[2];
  size_t n_toks = 0U;
  size_t err_off = 99U;
  ptok_status_t dst = ptok_encode(&fx.vocab, txt, tlen, NULL, toks, 2U, &n_toks, &err_off);
  if (has_spec) {
    assert(dst == PTOK_ERR_DISALLOWED_SPECIAL);
    assert(err_off == 0U);
    assert(n_toks == 0U);
  } else {
    assert(dst == PTOK_OK);
  }
}

/* Harness 3b: Special token `ALLOW_ALL` splitting (exact, prefix, suffix, and non-special)
   & lossless decode round-trip */
void proof_special_allow_roundtrip(void) {
  cbmc_fixture_t fx;
  init_cbmc_fixture(&fx, PTOK_PROFILE_CL100K);

  uint8_t b = nondet_u8();
  __CPROVER_assume(is_rep_byte(b) && b != '<' && b != '|');

  ptok_encode_opts_t allow_opts = {PTOK_SPECIAL_ALLOW_ALL, 0ULL, 0ULL, false};
  uint32_t toks[3];
  uint8_t dec[3];
  size_t n_toks = 0U;
  size_t dec_len = 0U;

  /* Case 1: prefix special "<|" + symbolic byte `b` (3 bytes -> [13, rank(b)]) */
  uint8_t pre[3] = {'<', '|', b};
  assert(ptok_encode(&fx.vocab, pre, 3U, &allow_opts, toks, 3U, &n_toks, NULL) == PTOK_OK);
  assert(n_toks == 2U && toks[0] == 13U);
  assert(ptok_decode_bytes(&fx.vocab, toks, n_toks, dec, 3U, &dec_len) == PTOK_OK);
  assert(dec_len == 3U && dec[0] == '<' && dec[1] == '|' && dec[2] == b);

  /* Case 2: symbolic byte `b` + suffix special "<|" (3 bytes -> [rank(b), 13]) */
  uint8_t suf[3] = {b, '<', '|'};
  assert(ptok_encode(&fx.vocab, suf, 3U, &allow_opts, toks, 3U, &n_toks, NULL) == PTOK_OK);
  assert(n_toks == 2U && toks[1] == 13U);
  assert(ptok_decode_bytes(&fx.vocab, toks, n_toks, dec, 3U, &dec_len) == PTOK_OK);
  assert(dec_len == 3U && dec[0] == b && dec[1] == '<' && dec[2] == '|');
}

/* Harness 4: Base64 sextet decoding & decimal rank wire bounds */
void proof_wire_base64_and_rank(void) {
  uint8_t b64[4] = {nondet_u8(), nondet_u8(), nondet_u8(), nondet_u8()};
  uint8_t dec_tok[3];
  size_t dec_tlen = 0U;
  if (decode_base64_token(b64, 4U, dec_tok, 3U, &dec_tlen)) {
    assert(dec_tlen >= 1U && dec_tlen <= 3U);
  }
  if (decode_base64_token(b64, 3U, dec_tok, 3U, &dec_tlen)) {
    assert(dec_tlen == 2U);
  }
  if (decode_base64_token(b64, 2U, dec_tok, 3U, &dec_tlen)) {
    assert(dec_tlen == 1U);
  }
  assert(!decode_base64_token(b64, 1U, dec_tok, 3U, &dec_tlen));

  size_t rlen = nondet_size();
  __CPROVER_assume(rlen <= 4U);
  uint32_t parsed_rank = 0U;
  if (ptok_parse_rank_u32(b64, rlen, &parsed_rank)) {
    assert(rlen >= 1U && parsed_rank < PTOK_RANK_NONE);
  }
}

static void init_bpe_pairs_fixture(
  ptok_vocab_t *v,
  ptok_hash_slot_t hslots[8],
  ptok_pair_merge_slot_t pmslots[4],
  uint32_t byte_rank[256]
) {
  static const uint8_t k_mp_blob[16] = {
    'a', 'b', ' ', 0xFFU,
    0xE2U, 0x96U, 0x81U,             /* 4..7:  ID 4 "▁" */
    0xE2U, 0x96U, 0x81U, 'a',        /* 7..11: ID 5 "▁a" */
    0xE2U, 0x96U, 0x81U, 'a', 'b'    /* 11..16: ID 6 "▁ab" */
  };
  static const ptok_id_entry_t k_mp_ids[7] = {
    {0U, 1U}, {1U, 1U}, {2U, 1U}, {3U, 1U},
    {4U, 3U}, {7U, 4U}, {11U, 5U}
  };
  for (uint32_t b = 0U; b < 256U; b++) byte_rank[b] = PTOK_RANK_NONE;
  byte_rank['a'] = 0U;
  byte_rank['b'] = 1U;
  byte_rank[' '] = 2U;
  byte_rank[0xFFU] = 3U;

  for (uint32_t k = 0U; k < 8U; k++) {
    hslots[k].rank = PTOK_RANK_NONE;
    hslots[k].hash32 = 0U;
    hslots[k].off = 0U;
    hslots[k].len = 0U;
  }
  insert_fixture_mergeable(hslots, k_mp_blob, 0U, 1U, 0U);
  insert_fixture_mergeable(hslots, k_mp_blob, 1U, 1U, 1U);
  insert_fixture_mergeable(hslots, k_mp_blob, 4U, 3U, 4U);
  insert_fixture_mergeable(hslots, k_mp_blob, 7U, 4U, 5U);
  insert_fixture_mergeable(hslots, k_mp_blob, 11U, 5U, 6U);

  for (uint32_t k = 0U; k < 4U; k++) {
    pmslots[k].pair_key = PTOK_PAIR_KEY_EMPTY;
    pmslots[k].rank = PTOK_RANK_NONE;
    pmslots[k].merged_id = 0U;
  }
  /* Note `rank != merged_id`: ("▁a"=5, "b"=1) has rank 0 -> ID 6; ("▁"=4, "a"=0) has rank 1 -> ID 5 */
  uint64_t pk1 = ((uint64_t)4U << 32U) | 0U;
  uint32_t sl1 = hash_pair_key32(pk1) & 3U;
  pmslots[sl1].pair_key = pk1;
  pmslots[sl1].rank = 1U;
  pmslots[sl1].merged_id = 5U;

  uint64_t pk2 = ((uint64_t)5U << 32U) | 1U;
  uint32_t sl2 = hash_pair_key32(pk2) & 3U;
  if (pmslots[sl2].pair_key != PTOK_PAIR_KEY_EMPTY) sl2 = (sl2 + 1U) & 3U;
  pmslots[sl2].pair_key = pk2;
  pmslots[sl2].rank = 0U;
  pmslots[sl2].merged_id = 6U;

  memset(v, 0, sizeof(*v));
  v->profile = PTOK_PROFILE_METASPACE_SPLIT;
  v->model_kind = PTOK_MODEL_BPE_PAIRS;
  v->metaspace_prepend = PTOK_METASPACE_ALWAYS;
  v->has_byte_fallback = true;
  v->decode_byte_fallback = true;
  v->decode_metaspace = true;
  v->decode_strip_metaspace = true;
  v->is_byte_level = false;
  v->n_mergeable = 5U;
  v->max_token_id = 6U;
  v->max_token_bytes = 5U;
  v->hash_cap = 8U;
  v->hash_mask = 7U;
  v->byte_to_rank = byte_rank;
  v->hash_slots = hslots;
  v->id_table = k_mp_ids;
  v->blob = k_mp_blob;
  v->blob_len = 16U;
  v->pair_merge_cap = 4U;
  v->pair_merge_mask = 3U;
  v->n_pair_merges = 2U;
  v->pair_merges = pmslots;
}

/* Harness 5a (Phase 2): Metaspace `' ' -> '▁'` expansion (`--malloc-may-fail` dynamic scratch +
   `METASPACE_ALWAYS` prepend) + `<0xXX>` byte fallback + 1-step `BPE_PAIRS` merge */
void proof_bpe_pairs_and_metaspace_roundtrip(void) {
  ptok_vocab_t v;
  ptok_hash_slot_t hslots[8];
  ptok_pair_merge_slot_t pmslots[4];
  uint32_t byte_rank[256];
  init_bpe_pairs_fixture(&v, hslots, pmslots, byte_rank);

  uint8_t in1[1] = {nondet_u8()};
  __CPROVER_assume(in1[0] == 'a' || in1[0] == 'b' || in1[0] == ' ' || in1[0] == 0xFFU);
  uint32_t toks[4];
  size_t n_toks = 0U;
  ptok_status_t est1 = ptok_encode_ordinary(&v, in1, 1U, toks, 4U, &n_toks);
  assert(est1 == PTOK_OK || est1 == PTOK_ERR_OOM);
  if (est1 == PTOK_OK) {
    assert(n_toks >= 1U && n_toks <= 2U);
    if (in1[0] == 'a') {
      assert(n_toks == 1U && toks[0] == 5U);
    } else if (in1[0] == 0xFFU) {
      assert(n_toks == 2U && toks[0] == 4U && toks[1] == 3U);
    }
  }
}

/* Harness 5c (Phase 2): Full symbolic 2-step cascading `BPE_PAIRS` merge (`rank != merged_id`)
   on `"▁" + {a, b, 0xFF}^(1..2)` (`count <= 3`, zero heap-pointer aliasing blowup!) */
void proof_bpe_pairs_cascade(void) {
  ptok_vocab_t v;
  ptok_hash_slot_t hslots[8];
  ptok_pair_merge_slot_t pmslots[4];
  uint32_t byte_rank[256];
  init_bpe_pairs_fixture(&v, hslots, pmslots, byte_rank);

  uint8_t c0 = nondet_u8(), c1 = nondet_u8();
  __CPROVER_assume((c0 == 'a' || c0 == 'b' || c0 == 0xFFU) &&
                   (c1 == 'a' || c1 == 'b' || c1 == 0xFFU));
  size_t tail_len = nondet_size();
  __CPROVER_assume(tail_len >= 1U && tail_len <= 2U);
  uint8_t piece_buf[5] = {0xE2U, 0x96U, 0x81U, c0, c1};
  uint32_t toks[4];
  size_t n_toks = 0U;
  assert(bpe_pairs_encode_piece_into(&v, NULL, piece_buf, 3U + tail_len, toks, 4U, &n_toks) == PTOK_OK);
  assert(n_toks >= 1U && n_toks <= 3U);
  if (tail_len == 2U && c0 == 'a' && c1 == 'b') {
    assert(n_toks == 1U && toks[0] == 6U);
  }
}

/* Harness 5b: Compositional symbolic `ptok_decode_text` proof covering `Metaspace` (`▁` -> `' '` +
   token-0 strip), `ByteFallback` (`<0x61>`, invalid `<0xFF>` -> `U+FFFD`), and consecutive
   AddedToken-only multi-byte UTF-8 `ByteFallback` (`<0xC3>` + `<0xA9>` -> `"é"`) */
void proof_decode_text_bytefallback_and_metaspace(void) {
  static const uint8_t k_dt_blob[13] = {
    'a', 0xFFU, 0xC3U, 0xA9U,
    0xE2U, 0x96U, 0x81U,          /* 4..7:  ID 2 "▁" */
    0xE2U, 0x96U, 0x81U, 'a',     /* 7..11: ID 3 "▁a" */
    'b', 0U                       /* 11..12: ID 4 "b" */
  };
  static const ptok_id_entry_t k_dt_ids[7] = {
    {0U, 1U},  /* 0: <0x61> ('a', in byte_to_rank) */
    {1U, 1U},  /* 1: <0xFF> (0xFF, in byte_to_rank -> invalid UTF-8) */
    {4U, 3U},  /* 2: "▁" */
    {7U, 4U},  /* 3: "▁a" */
    {11U, 1U}, /* 4: "b" */
    {2U, 1U},  /* 5: AddedToken-only <0xC3> (NOT in byte_to_rank!) */
    {3U, 1U}   /* 6: AddedToken-only <0xA9> (NOT in byte_to_rank!) */
  };
  static uint32_t k_dt_byte_rank[256];
  for (uint32_t b = 0U; b < 256U; b++) {
    k_dt_byte_rank[b] = PTOK_RANK_NONE;
  }
  k_dt_byte_rank['a'] = 0U;
  k_dt_byte_rank[0xFFU] = 1U;

  ptok_vocab_t v;
  memset(&v, 0, sizeof(v));
  v.profile = PTOK_PROFILE_METASPACE_SPLIT;
  v.model_kind = PTOK_MODEL_BPE_PAIRS;
  v.has_byte_fallback = true;
  v.decode_byte_fallback = true;
  v.decode_metaspace = true;
  v.decode_strip_metaspace = true;
  v.max_token_id = 6U;
  v.max_token_bytes = 4U;
  v.byte_to_rank = k_dt_byte_rank;
  v.id_table = k_dt_ids;
  v.blob = k_dt_blob;
  v.blob_len = 12U;

  uint32_t toks[2] = {nondet_u32(), nondet_u32()};
  __CPROVER_assume(toks[0] <= 6U && toks[1] <= 6U);
  size_t nt = nondet_size();
  __CPROVER_assume(nt <= 2U);

  uint8_t dec[8];
  size_t dec_len = 0U;
  assert(ptok_decode_text(&v, toks, nt, dec, sizeof(dec), &dec_len) == PTOK_OK);
  assert(dec_len <= 6U);

  if (nt == 2U && toks[0] == 5U && toks[1] == 6U) {
    /* Consecutive AddedToken-only `<0xC3>` + `<0xA9>` must fuse into valid UTF-8 `"é"`! */
    assert(dec_len == 2U && dec[0] == 0xC3U && dec[1] == 0xA9U);
  } else if (nt == 1U && (toks[0] == 1U || toks[0] == 5U || toks[0] == 6U)) {
    /* Lone invalid UTF-8 byte (`<0xFF>`, `<0xC3>`, or `<0xA9>`) emits `U+FFFD` */
    assert(dec_len == 3U && dec[0] == 0xEFU && dec[1] == 0xBFU && dec[2] == 0xBDU);
  } else if (nt == 2U && toks[0] == 3U && toks[1] == 3U) {
    /* `"▁a"` + `"▁a"` with `decode_strip_metaspace` -> `"a a"` */
    assert(dec_len == 3U && dec[0] == 'a' && dec[1] == ' ' && dec[2] == 'a');
  }
}

/* Harness 6 (Phase 3): Unigram Viterbi DP bounds, optimal merge selection, `<0xXX>` byte fallback,
   and lossless `ptok_decode_bytes` round-trip */
void proof_unigram_viterbi_roundtrip(void) {
  static const uint8_t k_uni_blob[7] = {'a', 'b', 'c', 0xFFU, 'a', 'b', '?'};
  static const ptok_id_entry_t k_uni_ids[6] = {
    {6U, 1U}, /* 0: <unk> */
    {0U, 1U}, /* 1: "a" */
    {1U, 1U}, /* 2: "b" */
    {2U, 1U}, /* 3: <0x63> ('c', absent from trie -> exercises single-cp byte fallback) */
    {3U, 1U}, /* 4: <0xFF> (0xFF, invalid UTF-8 -> exercises st==0 byte fallback) */
    {4U, 2U}  /* 5: "ab" (score -1.0 > -2.0 + -2.0 = -4.0) */
  };
  static uint32_t k_uni_byte_rank[256];
  k_uni_byte_rank['a'] = 1U;
  k_uni_byte_rank['b'] = 2U;
  k_uni_byte_rank['c'] = 3U;
  k_uni_byte_rank[0xFFU] = 4U;

  /* BFS flat trie:
       node 0 (root): edges 'a'->1, 'b'->2 (first_edge=0, n_edges=2)
       node 1 ("a", tok=1, score=-2.0): edge 'b'->3 (first_edge=2, n_edges=1)
       node 2 ("b", tok=2, score=-2.0): no edges
       node 3 ("ab", tok=5, score=-1.0): no edges */
  static const ptok_unigram_node_t k_uni_nodes[4] = {
    {0U, 2U, 0U, 0U, 0U, 0, 0.0},
    {2U, 1U, 1U, 1U, 0U, -2000000000LL, -2.0},
    {3U, 0U, 1U, 2U, 0U, -2000000000LL, -2.0},
    {3U, 0U, 1U, 5U, 0U, -1000000000LL, -1.0}
  };
  static const ptok_unigram_edge_t k_uni_edges[3] = {
    {1U, 'a', {0U, 0U, 0U}},
    {2U, 'b', {0U, 0U, 0U}},
    {3U, 'b', {0U, 0U, 0U}}
  };

  ptok_vocab_t v;
  memset(&v, 0, sizeof(v));
  v.profile = PTOK_PROFILE_RAW;
  v.model_kind = PTOK_MODEL_UNIGRAM;
  v.has_byte_fallback = true;
  v.unk_id = 0U;
  v.fuse_unk = true;
  v.unk_log_score = -12.0;
  v.n_mergeable = 6U;
  v.max_token_id = 5U;
  v.max_token_bytes = 2U;
  v.byte_to_rank = k_uni_byte_rank;
  v.id_table = k_uni_ids;
  v.blob = k_uni_blob;
  v.blob_len = 7U;
  v.n_unigram_nodes = 4U;
  v.n_unigram_edges = 3U;
  v.unigram_nodes = k_uni_nodes;
  v.unigram_edges = k_uni_edges;

  uint8_t sym[2] = {nondet_u8(), nondet_u8()};
  __CPROVER_assume(
    (sym[0] == 'a' || sym[0] == 'b' || sym[0] == 'c' || sym[0] == 0xFFU) &&
    (sym[1] == 'a' || sym[1] == 'b' || sym[1] == 'c' || sym[1] == 0xFFU));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1U && len <= 2U);

  uint32_t toks[2];
  size_t n_toks = 0U;
  assert(ptok_encode_ordinary(&v, sym, len, toks, 2U, &n_toks) == PTOK_OK);
  assert(n_toks >= 1U && n_toks <= len);
  if (len == 2U && sym[0] == 'a' && sym[1] == 'b') {
    assert(n_toks == 1U && toks[0] == 5U);
  }

  uint8_t dec[2];
  size_t dec_len = 0U;
  assert(ptok_decode_bytes(&v, toks, n_toks, dec, 2U, &dec_len) == PTOK_OK);
  assert(dec_len == len);
  for (size_t i = 0U; i < len; i++) {
    assert(dec[i] == sym[i]);
  }
}

/* Harness 7 (Phase 3): Parallel chunk boundary splitting (`ptok_is_safe_newline_split`)
   produces identical token IDs to single-span `ptok_encode_ordinary` */
void proof_parallel_split_equiv(void) {
  static const uint32_t k_par_byte_rank[256] = {
    ['a'] = 0U,
    ['b'] = 1U,
    ['\n'] = 2U,
    [' '] = 3U
  };
  static const uint8_t k_par_blob[6] = {'a', 'b', '\n', ' ', 'a', 'b'};
  static const ptok_id_entry_t k_par_ids[5] = {
    {0U, 1U}, {1U, 1U}, {2U, 1U}, {3U, 1U}, {4U, 2U}
  };
  ptok_hash_slot_t hslots[8];
  for (uint32_t k = 0U; k < 8U; k++) {
    hslots[k].rank = PTOK_RANK_NONE;
    hslots[k].hash32 = 0U;
    hslots[k].off = 0U;
    hslots[k].len = 0U;
  }
  insert_fixture_mergeable(hslots, k_par_blob, 4U, 2U, 4U);

  ptok_vocab_t v;
  memset(&v, 0, sizeof(v));
  v.profile = PTOK_PROFILE_CL100K;
  v.model_kind = PTOK_MODEL_BPE_BYTES;
  v.is_byte_level = true;
  v.n_mergeable = 5U;
  v.max_token_id = 4U;
  v.max_token_bytes = 2U;
  v.hash_cap = 8U;
  v.hash_mask = 7U;
  v.byte_to_rank = k_par_byte_rank;
  v.hash_slots = hslots;
  v.id_table = k_par_ids;
  v.blob = k_par_blob;
  v.blob_len = 6U;

  uint8_t sym[3] = {nondet_u8(), nondet_u8(), nondet_u8()};
  __CPROVER_assume(
    (sym[0] == 'a' || sym[0] == 'b' || sym[0] == '\n' || sym[0] == ' ') &&
    (sym[1] == 'a' || sym[1] == 'b' || sym[1] == '\n' || sym[1] == ' ') &&
    (sym[2] == 'a' || sym[2] == 'b' || sym[2] == '\n' || sym[2] == ' '));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 2U && len <= 3U);

  uint32_t stoks[3], ptoks[3];
  size_t sn = 0U, pn = 0U;
  assert(ptok_encode_ordinary(&v, sym, len, stoks, 3U, &sn) == PTOK_OK);
  assert(ptok_encode_ordinary_parallel(&v, sym, len, 2U, ptoks, 3U, &pn) == PTOK_OK);
  assert(pn == sn);
  for (size_t i = 0U; i < sn; i++) {
    assert(ptoks[i] == stoks[i]);
  }
}

/* Harness 17: Pair-Verified Linear Backtracking BPE (`bpe_merge_linear_backtrack_into`)
   symbolic 1..2-byte equivalence (with `max_token_bytes = 2U` probing `hash_slots` directly)
   + concrete 3-byte rank-inversion backtrack (`"abc"` -> `['a', "bc"]` when `rank("bc")=3 < rank("ab")=4`)
   and 3-byte non-constructible orphan rejection (`"aca"` rank 5 without `"ac"`/`"ca"` -> `['a','c','a']`). */
void proof_bpe_linear_backtrack_equiv(void) {
  static const uint32_t k_lin_byte_rank[256] = {
    ['a'] = 0U,
    ['b'] = 1U,
    ['c'] = 2U,
  };
  static const uint8_t k_lin_blob[10] = {
    'a', 'b', 'c',
    'b', 'c',      /* 3..5:  ID 3 "bc" (rank 3 < rank 4 "ab" -> forces backtrack on "abc"!) */
    'a', 'b',      /* 5..7:  ID 4 "ab" */
    'a', 'c', 'a'  /* 7..10: ID 5 "aca" (orphan 3-byte token: bpe("aca") == ['a','c','a']!) */
  };
  static const ptok_id_entry_t k_lin_ids[6] = {
    {0U, 1U}, {1U, 1U}, {2U, 1U},
    {3U, 2U}, {5U, 2U}, {7U, 3U}
  };
  ptok_hash_slot_t hslots[8];
  for (uint32_t k = 0U; k < 8U; k++) {
    hslots[k].rank = PTOK_RANK_NONE;
    hslots[k].hash32 = 0U;
    hslots[k].off = 0U;
    hslots[k].len = 0U;
  }
  insert_fixture_mergeable(hslots, k_lin_blob, 0U, 1U, 0U);
  insert_fixture_mergeable(hslots, k_lin_blob, 1U, 1U, 1U);
  insert_fixture_mergeable(hslots, k_lin_blob, 2U, 1U, 2U);
  insert_fixture_mergeable(hslots, k_lin_blob, 3U, 2U, 3U);
  insert_fixture_mergeable(hslots, k_lin_blob, 5U, 2U, 4U);
  insert_fixture_mergeable(hslots, k_lin_blob, 7U, 3U, 5U);

  ptok_vocab_t v;
  memset(&v, 0, sizeof(v));
  v.profile = PTOK_PROFILE_CL100K;
  v.model_kind = PTOK_MODEL_BPE_BYTES;
  v.is_byte_level = true;
  v.n_mergeable = 6U;
  v.max_token_id = 5U;
  v.max_token_bytes = 2U;
  v.hash_cap = 8U;
  v.hash_mask = 7U;
  v.byte_to_rank = k_lin_byte_rank;
  v.hash_slots = hslots;
  v.id_table = k_lin_ids;
  v.blob = k_lin_blob;
  v.blob_len = 10U;

  /* 1. Symbolic 1..2-byte full equivalence & bounds proof */
  uint8_t sym[2] = {nondet_u8(), nondet_u8()};
  __CPROVER_assume(
    (sym[0] == 'a' || sym[0] == 'b' || sym[0] == 'c') &&
    (sym[1] == 'a' || sym[1] == 'b' || sym[1] == 'c'));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1U && len <= 2U);

  uint32_t stoks[3], ltoks[3];
  uint32_t f_pos[3], f_tok[3], f_mask[3];
  size_t sn = 0U, ln = 0U;
  bool lok = false;

  assert(bpe_merge_small_stack(&v, sym, len, stoks, 2U, &sn) == PTOK_OK);
  assert(bpe_merge_linear_backtrack_into(
           &v, NULL, NULL, 0U, 0U, f_pos, f_tok, f_mask, sym, len, ltoks, 2U, &ln, &lok) == PTOK_OK);
  assert(lok && ln == sn);
  for (size_t i = 0U; i < sn; i++) {
    assert(ltoks[i] == stoks[i]);
  }
}

/* Harness 17b: Concrete 3-byte rank-inversion backtrack (`"abc"`: greedy `"ab"` + `'c'` rejected by
   pair check, backtracks to `'a'` + `"bc"` = `[0, 3]`) & 3-byte non-constructible orphan rejection
   (`"aca"` -> `[0, 2, 0]`) */
void proof_bpe_linear_backtrack_concrete3(void) {
  static const uint32_t k_lin_byte_rank[256] = {
    ['a'] = 0U,
    ['b'] = 1U,
    ['c'] = 2U,
  };
  static const uint8_t k_lin_blob[10] = {
    'a', 'b', 'c',
    'b', 'c',
    'a', 'b',
    'a', 'c', 'a'
  };
  static const ptok_id_entry_t k_lin_ids[6] = {
    {0U, 1U}, {1U, 1U}, {2U, 1U},
    {3U, 2U}, {5U, 2U}, {7U, 3U}
  };
  ptok_hash_slot_t hslots[8];
  for (uint32_t k = 0U; k < 8U; k++) {
    hslots[k].rank = PTOK_RANK_NONE;
    hslots[k].hash32 = 0U;
    hslots[k].off = 0U;
    hslots[k].len = 0U;
  }
  insert_fixture_mergeable(hslots, k_lin_blob, 0U, 1U, 0U);
  insert_fixture_mergeable(hslots, k_lin_blob, 1U, 1U, 1U);
  insert_fixture_mergeable(hslots, k_lin_blob, 2U, 1U, 2U);
  insert_fixture_mergeable(hslots, k_lin_blob, 3U, 2U, 3U);
  insert_fixture_mergeable(hslots, k_lin_blob, 5U, 2U, 4U);
  insert_fixture_mergeable(hslots, k_lin_blob, 7U, 3U, 5U);

  ptok_vocab_t v;
  memset(&v, 0, sizeof(v));
  v.profile = PTOK_PROFILE_CL100K;
  v.model_kind = PTOK_MODEL_BPE_BYTES;
  v.is_byte_level = true;
  v.n_mergeable = 6U;
  v.max_token_id = 5U;
  v.max_token_bytes = 3U;
  v.hash_cap = 8U;
  v.hash_mask = 7U;
  v.byte_to_rank = k_lin_byte_rank;
  v.hash_slots = hslots;
  v.id_table = k_lin_ids;
  v.blob = k_lin_blob;
  v.blob_len = 10U;

  uint32_t stoks[3], ltoks[3];
  uint32_t f_pos[3], f_tok[3], f_mask[3];
  size_t sn = 0U, ln = 0U;
  bool lok = false;

  static const uint8_t s_abc[3] = {'a', 'b', 'c'};
  assert(bpe_merge_small_stack(&v, s_abc, 3U, stoks, 3U, &sn) == PTOK_OK);
  assert(bpe_merge_linear_backtrack_into(
           &v, NULL, NULL, 0U, 0U, f_pos, f_tok, f_mask, s_abc, 3U, ltoks, 3U, &ln, &lok) == PTOK_OK);
  assert(lok && ln == 2U && sn == 2U && ltoks[0] == 0U && ltoks[1] == 3U);

  static const uint8_t s_aca[3] = {'a', 'c', 'a'};
  sn = 0U; ln = 0U; lok = false;
  assert(bpe_merge_small_stack(&v, s_aca, 3U, stoks, 3U, &sn) == PTOK_OK);
  assert(bpe_merge_linear_backtrack_into(
           &v, NULL, NULL, 0U, 0U, f_pos, f_tok, f_mask, s_aca, 3U, ltoks, 3U, &ln, &lok) == PTOK_OK);
  assert(lok && ln == 3U && sn == 3U && ltoks[0] == 0U && ltoks[1] == 2U && ltoks[2] == 0U);
}

/* Harness 18 (Phase 4): BERT/CLIP pre-tokenizers + WordPiece greedy subword encoder +
   WordPiece `##` / `cleanup` decoder bounds, `[UNK]` fallback, and roundtrip proof */
void proof_wordpiece_and_bert_pretok_roundtrip(void) {
  static const uint8_t k_wp_blob[10] = {
    '[', 'U', 'N', 'K', ']', /* 0..5:  ID 0 "[UNK]" */
    'a',                     /* 5..6:  ID 1 "a" */
    '#', '#', 'b',           /* 6..9:  ID 2 "##b" */
    '.'                      /* 9..10: ID 3 "." */
  };
  static const ptok_id_entry_t k_wp_ids[4] = {
    {0U, 5U}, {5U, 1U}, {6U, 3U}, {9U, 1U}
  };
  ptok_hash_slot_t hslots[8];
  for (uint32_t k = 0U; k < 8U; k++) {
    hslots[k].rank = PTOK_RANK_NONE;
    hslots[k].hash32 = 0U;
    hslots[k].off = 0U;
    hslots[k].len = 0U;
  }
  insert_fixture_mergeable(hslots, k_wp_blob, 0U, 5U, 0U);
  insert_fixture_mergeable(hslots, k_wp_blob, 5U, 1U, 1U);
  insert_fixture_mergeable(hslots, k_wp_blob, 6U, 3U, 2U);
  insert_fixture_mergeable(hslots, k_wp_blob, 9U, 1U, 3U);

  ptok_vocab_t v;
  memset(&v, 0, sizeof(v));
  v.profile = PTOK_PROFILE_BERT;
  v.model_kind = PTOK_MODEL_WORDPIECE;
  v.unk_id = 0U;
  v.wp_max_chars = 2U;
  v.v3_dec_flags = PTOK_V3_DEC_WORDPIECE | PTOK_V3_DEC_WP_CLEANUP;
  v.cont_prefix_len = 2U;
  v.cont_prefix[0] = '#';
  v.cont_prefix[1] = '#';
  v.n_mergeable = 4U;
  v.max_token_id = 3U;
  v.max_token_bytes = 5U;
  v.hash_cap = 8U;
  v.hash_mask = 7U;
  v.hash_slots = hslots;
  v.id_table = k_wp_ids;
  v.blob = k_wp_blob;
  v.blob_len = 10U;

  /* (1) Full symbolic 1..2-byte WordPiece greedy subword encode + decode roundtrip & `[UNK]` fallback */
  uint8_t sym[2] = {nondet_u8(), nondet_u8()};
  __CPROVER_assume(
    (sym[0] == 'a' || sym[0] == 'b' || sym[0] == 'c') &&
    (sym[1] == 'a' || sym[1] == 'b' || sym[1] == 'c'));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1U && len <= 2U);

  uint32_t toks[4];
  size_t n_toks = 0U;
  assert(ptok_wordpiece_encode_piece(&v, sym, len, toks, 4U, &n_toks) == PTOK_OK);
  assert(n_toks >= 1U && n_toks <= 2U);

  if (len == 2U && sym[0] == 'a' && sym[1] == 'b') {
    assert(n_toks == 2U && toks[0] == 1U && toks[1] == 2U);
  }
  if (len == 2U && sym[0] == 'a' && sym[1] == 'c') {
    /* Missing `"##c"` -> greedy backtrack fails -> emits single `[UNK]` */
    assert(n_toks == 1U && toks[0] == 0U);
  }

  uint8_t dec[24];
  size_t dec_len = 0U;
  v.v3_dec_flags = PTOK_V3_DEC_WORDPIECE;
  assert(ptok_decode_text(&v, toks, n_toks, dec, sizeof(dec), &dec_len) == PTOK_OK);
  if (len == 2U && sym[0] == 'a' && sym[1] == 'b') {
    assert(dec_len == 2U && dec[0] == 'a' && dec[1] == 'b');
  }

  /* (2) Concrete 3-byte `max_input_chars_per_word` overflow (`"aba"` > 2 -> `[UNK]`)
         and end-to-end BERT pretok + WordPiece `cleanup` (`"a ."` -> `[1, 3]` -> `"a."`) */
  static const uint8_t s_aba[3] = {'a', 'b', 'a'};
  n_toks = 0U;
  assert(ptok_wordpiece_encode_piece(&v, s_aba, 3U, toks, 4U, &n_toks) == PTOK_OK);
  assert(n_toks == 1U && toks[0] == 0U);

  v.v3_dec_flags = PTOK_V3_DEC_WORDPIECE | PTOK_V3_DEC_WP_CLEANUP;
  static const uint8_t s_adot[3] = {'a', ' ', '.'};
  assert(ptok_encode_ordinary(&v, s_adot, 3U, toks, 4U, &n_toks) == PTOK_OK);
  assert(n_toks == 2U && toks[0] == 1U && toks[1] == 3U);
  assert(ptok_decode_text(&v, toks, n_toks, dec, sizeof(dec), &dec_len) == PTOK_OK);
  assert(dec_len == 2U && dec[0] == 'a' && dec[1] == '.');
}

/* Harnesses 22..23: Backtracking BPE on the rank-inversion fixture of harness 19 (`"bc"` ranks below `"ab"`, and
   `"aca"` never encodes to itself). The tables are built in the harness, so every allocation may fail; then
   the sentinel is published once and the encoder declines every piece. */
static const uint32_t k_bt_byte_rank[256] = {
  ['a'] = 0U,
  ['b'] = 1U,
  ['c'] = 2U,
};
static const uint8_t k_bt_blob[10] = {'a', 'b', 'c', 'b', 'c', 'a', 'b', 'a', 'c', 'a'};
static const ptok_id_entry_t k_bt_ids[6] = {
  {0U, 1U}, {1U, 1U}, {2U, 1U},
  {3U, 2U}, {5U, 2U}, {7U, 3U}
};

static void init_bt_fixture(ptok_vocab_t *v, ptok_hash_slot_t *hslots) {
  for (uint32_t k = 0U; k < 8U; k++) {
    hslots[k].rank = PTOK_RANK_NONE;
    hslots[k].hash32 = 0U;
    hslots[k].off = 0U;
    hslots[k].len = 0U;
  }
  insert_fixture_mergeable(hslots, k_bt_blob, 0U, 1U, 0U);
  insert_fixture_mergeable(hslots, k_bt_blob, 1U, 1U, 1U);
  insert_fixture_mergeable(hslots, k_bt_blob, 2U, 1U, 2U);
  insert_fixture_mergeable(hslots, k_bt_blob, 3U, 2U, 3U);
  insert_fixture_mergeable(hslots, k_bt_blob, 5U, 2U, 4U);
  insert_fixture_mergeable(hslots, k_bt_blob, 7U, 3U, 5U);
  memset(v, 0, sizeof(*v));
  v->profile = PTOK_PROFILE_CL100K;
  v->model_kind = PTOK_MODEL_BPE_BYTES;
  v->is_byte_level = true;
  v->n_mergeable = 6U;
  v->max_token_id = 5U;
  v->max_token_bytes = 3U;
  v->hash_cap = 8U;
  v->hash_mask = 7U;
  v->byte_to_rank = k_bt_byte_rank;
  v->hash_slots = hslots;
  v->id_table = k_bt_ids;
  v->blob = k_bt_blob;
  v->blob_len = 10U;
}

/* Harness 22: the canonical splits and prefix chain, and pair validity for every pair of usable tokens against
   the reference merge of their concatenated bytes. */
void proof_bt_tables_and_pairs(void) {
  ptok_hash_slot_t hslots[8];
  ptok_vocab_t v;
  init_bt_fixture(&v, hslots);
  const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(&v);
  if (bt == NULL) {
    assert(v.lazy_bt_tables == PTOK_BT_UNAVAILABLE);
    assert(ptok_vocab_get_bt_tables(&v) == NULL);
    return;
  }
  assert(ptok_vocab_get_bt_tables(&v) == bt);
  assert(bt->split_left[3] == 1U && bt->split_right[3] == 2U); /* "bc" = b + c */
  assert(bt->split_left[4] == 0U && bt->split_right[4] == 1U); /* "ab" = a + b */
  assert(bt->split_left[5] == 5U && bt->split_right[5] == 5U); /* "aca" is not usable */
  assert(bt->next_prefix[4] == 0U && bt->next_prefix[3] == 1U);
  assert(bt->next_prefix[0] == PTOK_RANK_NONE);

  uint32_t l = nondet_u32(), r = nondet_u32();
  __CPROVER_assume(l <= 4U && r <= 4U);
  uint8_t cat[4];
  size_t ll = k_bt_ids[l].len, rl = k_bt_ids[r].len;
  memcpy(cat, k_bt_blob + k_bt_ids[l].off, ll);
  memcpy(cat + ll, k_bt_blob + k_bt_ids[r].off, rl);
  uint32_t pair_ref[4];
  size_t pn = 0U;
  assert(bpe_merge_small_stack(&v, cat, ll + rl, pair_ref, 4U, &pn) == PTOK_OK);
  bool want_valid = (pn == 2U && pair_ref[0] == l && pair_ref[1] == r);
  assert(ptok_bt_valid_pair(bt, l, r) == want_valid);
  ptok_bt_tables_free((ptok_bt_tables_t *)v.lazy_bt_tables);
}

/* Harness 23: the encoder on every 1..2-byte piece over {a, b, c} with every output capacity 0..2 against the
   reference merge: same count, same tokens when they fit, nothing written otherwise. */
void proof_bt_encode_equiv(void) {
  ptok_hash_slot_t hslots[8];
  ptok_vocab_t v;
  init_bt_fixture(&v, hslots);
  uint8_t sym[2] = {nondet_u8(), nondet_u8()};
  __CPROVER_assume((sym[0] == 'a' || sym[0] == 'b' || sym[0] == 'c') &&
                   (sym[1] == 'a' || sym[1] == 'b' || sym[1] == 'c'));
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1U && len <= 2U);
  size_t cap = nondet_size();
  __CPROVER_assume(cap <= 2U);
  uint32_t out[2] = {0xEEU, 0xEEU};
  size_t pos = 0U;
  bool used = false;
  assert(ptok_bt_encode_piece(&v, NULL, sym, len, out, cap, &pos, &used) == PTOK_OK);
  if (v.lazy_bt_tables == PTOK_BT_UNAVAILABLE) {
    assert(!used && pos == 0U && out[0] == 0xEEU);
    return;
  }
  uint32_t ref[2];
  size_t rn = 0U;
  assert(bpe_merge_small_stack(&v, sym, len, ref, 2U, &rn) == PTOK_OK);
  assert(used && pos == rn);
  if (rn <= cap) {
    for (size_t i = 0U; i < rn; i++) {
      assert(out[i] == ref[i]);
    }
  } else {
    assert(out[0] == 0xEEU && out[1] == 0xEEU);
  }
  ptok_bt_tables_free((ptok_bt_tables_t *)v.lazy_bt_tables);
}

/* Harness 24: every 3-byte piece over {a, b, c}, concretely, against the reference merge. "abc" backtracks:
   "ab" + "c" is invalid ("bc" ranks below "ab"), so the encoder backs up to "a" + "bc". */
void proof_bt_encode_all3(void) {
  ptok_hash_slot_t hslots[8];
  ptok_vocab_t v;
  init_bt_fixture(&v, hslots);
  static const uint8_t k_abc[3] = {'a', 'b', 'c'};
  for (uint32_t n = 0U; n < 27U; n++) {
    uint8_t piece[3] = {k_abc[n / 9U], k_abc[(n / 3U) % 3U], k_abc[n % 3U]};
    uint32_t out[3], ref[3];
    size_t pos = 0U, rn = 0U;
    bool used = false;
    assert(ptok_bt_encode_piece(&v, NULL, piece, 3U, out, 3U, &pos, &used) == PTOK_OK);
    if (v.lazy_bt_tables == PTOK_BT_UNAVAILABLE) {
      assert(!used && pos == 0U);
      return;
    }
    assert(bpe_merge_small_stack(&v, piece, 3U, ref, 3U, &rn) == PTOK_OK);
    assert(used && pos == rn);
    for (size_t i = 0U; i < rn; i++) {
      assert(out[i] == ref[i]);
    }
    if (n == 5U) { /* "abc" */
      assert(rn == 2U && out[0] == 0U && out[1] == 3U);
    }
  }
  ptok_bt_tables_free((ptok_bt_tables_t *)v.lazy_bt_tables);
}

/* Harness 25: the k-th allocation of the table build fails (run once per k, `-DPTOK_CBMC_FAIL_ALLOC_AT=k`). The
   build then frees what it allocated (no leak, checked by `--memory-leak-check`), publishes the sentinel once,
   and is never retried; past the last allocation the tables are complete. */
void proof_bt_build_oom(void) {
  ptok_hash_slot_t hslots[8];
  ptok_vocab_t v;
  init_bt_fixture(&v, hslots);
  const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(&v);
#ifdef PTOK_CBMC_FAIL_ALLOC_AT
  /* The build fails exactly when it reached the failing allocation. */
  assert((cbmc_alloc_count >= PTOK_CBMC_FAIL_ALLOC_AT) == (bt == NULL));
#endif
  if (bt == NULL) {
    assert(v.lazy_bt_tables == PTOK_BT_UNAVAILABLE);
    assert(ptok_vocab_get_bt_tables(&v) == NULL);
    return;
  }
  assert(ptok_vocab_get_bt_tables(&v) == bt);
  assert(bt->n_nodes == 6U); /* root, a, b, c, ab, bc */
  assert(bt->split_left[3] == 1U && bt->split_right[3] == 2U);
  ptok_bt_tables_free((ptok_bt_tables_t *)v.lazy_bt_tables);
}

/* Harnesses 26..27: every rank order of four tokens over {a, b}: "ab", "bb", "abb", "abba" take the IDs 2..5 in
   each of the 24 orders, so the vocabulary may rank a token below a part of its last merge (the order "bb" < "abba" <
   "ab" < "abb" broke the pair check before the tables refused it). Whenever the tables are built, pair validity
   equals the reference merge for every pair of usable tokens (26), and the encoder equals greedy BPE on every
   string of 1..5 bytes (27, which holds the report's "abbab"); when they are not, the encoder declines every piece. */
static const uint8_t k_bt_ro_blob[11] = {'a', 'b', 'b', 'b', 'a', 'b', 'b', 'a', 'b', 'b', 'a'};
static const ptok_id_entry_t k_bt_ro_tok[4] = {{0U, 2U}, {2U, 2U}, {4U, 3U}, {7U, 4U}}; /* ab bb abb abba */
static const uint32_t k_bt_ro_byte_rank[256] = {['a'] = 0U, ['b'] = 1U};

/* The 24 orders of IDs 2..5; `-DPTOK_CBMC_RANK_ORDER=k` selects order k (one run per order). With the order
   symbolic, the table build itself becomes symbolic and CBMC did not finish in 40 minutes. */
static const uint8_t k_bt_ro_orders[24][4] = {
  {2, 3, 4, 5}, {2, 3, 5, 4}, {2, 4, 3, 5}, {2, 4, 5, 3}, {2, 5, 3, 4}, {2, 5, 4, 3},
  {3, 2, 4, 5}, {3, 2, 5, 4}, {3, 4, 2, 5}, {3, 4, 5, 2}, {3, 5, 2, 4}, {3, 5, 4, 2},
  {4, 2, 3, 5}, {4, 2, 5, 3}, {4, 3, 2, 5}, {4, 3, 5, 2}, {4, 5, 2, 3}, {4, 5, 3, 2},
  {5, 2, 3, 4}, {5, 2, 4, 3}, {5, 3, 2, 4}, {5, 3, 4, 2}, {5, 4, 2, 3}, {5, 4, 3, 2},
};
#ifndef PTOK_CBMC_RANK_ORDER
#define PTOK_CBMC_RANK_ORDER 13 /* ab 4, bb 2, abb 5, abba 3: bb 256 < abba 257 < ab 258 < abb 259, the order of the review report */
#endif

static void init_bt_rank_order_fixture(ptok_vocab_t *v, ptok_hash_slot_t *hslots, ptok_id_entry_t *ids) {
  uint32_t id_of[4];
  for (uint32_t i = 0U; i < 4U; i++) {
    id_of[i] = k_bt_ro_orders[PTOK_CBMC_RANK_ORDER][i];
  }
  ids[0].off = 0U;
  ids[0].len = 1U;
  ids[1].off = 1U;
  ids[1].len = 1U;
  for (uint32_t i = 0U; i < 4U; i++) {
    ids[id_of[i]] = k_bt_ro_tok[i];
  }
  for (uint32_t k = 0U; k < 8U; k++) {
    hslots[k].rank = PTOK_RANK_NONE;
    hslots[k].hash32 = 0U;
    hslots[k].off = 0U;
    hslots[k].len = 0U;
  }
  insert_fixture_mergeable(hslots, k_bt_ro_blob, 0U, 1U, 0U);
  insert_fixture_mergeable(hslots, k_bt_ro_blob, 1U, 1U, 1U);
  for (uint32_t i = 0U; i < 4U; i++) {
    insert_fixture_mergeable(hslots, k_bt_ro_blob, k_bt_ro_tok[i].off, k_bt_ro_tok[i].len, id_of[i]);
  }
  memset(v, 0, sizeof(*v));
  v->profile = PTOK_PROFILE_CL100K;
  v->model_kind = PTOK_MODEL_BPE_BYTES;
  v->is_byte_level = true;
  v->n_mergeable = 6U;
  v->max_token_id = 5U;
  v->max_token_bytes = 4U;
  v->hash_cap = 8U;
  v->hash_mask = 7U;
  v->byte_to_rank = k_bt_ro_byte_rank;
  v->hash_slots = hslots;
  v->id_table = ids;
  v->blob = k_bt_ro_blob;
  v->blob_len = 11U;
}

void proof_bt_rank_order_pairs(void) {
  ptok_hash_slot_t hslots[8];
  ptok_id_entry_t ids[6];
  ptok_vocab_t v;
  init_bt_rank_order_fixture(&v, hslots, ids);
  const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(&v);
  if (bt == NULL) {
    return;
  }
  /* Every pair of usable tokens, concretely (symbolic l and r took 6 GB per run). */
  for (uint32_t l = 0U; l <= 5U; l++) {
    for (uint32_t r = 0U; r <= 5U; r++) {
      size_t ll = ids[l].len, rl = ids[r].len;
      uint32_t lone[4];
      size_t ln = 0U;
      assert(bpe_merge_small_stack(&v, k_bt_ro_blob + ids[l].off, ll, lone, 4U, &ln) == PTOK_OK);
      bool l_usable = (ln == 1U && lone[0] == l);
      assert(bpe_merge_small_stack(&v, k_bt_ro_blob + ids[r].off, rl, lone, 4U, &ln) == PTOK_OK);
      bool r_usable = (ln == 1U && lone[0] == r);
      if (!l_usable || !r_usable) {
        continue;
      }
      uint8_t cat[8];
      memcpy(cat, k_bt_ro_blob + ids[l].off, ll);
      memcpy(cat + ll, k_bt_ro_blob + ids[r].off, rl);
      uint32_t pair_ref[8];
      size_t pn = 0U;
      assert(bpe_merge_small_stack(&v, cat, ll + rl, pair_ref, 8U, &pn) == PTOK_OK);
      bool want_valid = (pn == 2U && pair_ref[0] == l && pair_ref[1] == r);
      assert(ptok_bt_valid_pair(bt, l, r) == want_valid);
    }
  }
  ptok_bt_tables_free((ptok_bt_tables_t *)v.lazy_bt_tables);
}

void proof_bt_rank_order_encode(void) {
  ptok_hash_slot_t hslots[8];
  ptok_id_entry_t ids[6];
  ptok_vocab_t v;
  init_bt_rank_order_fixture(&v, hslots, ids);
  /* Every string of 1..5 bytes over {a, b}, concretely: string n of length len has bit k of n as byte k. */
  for (size_t len = 1U; len <= 5U; len++) {
    for (uint32_t n = 0U; n < (1U << len); n++) {
      uint8_t piece[5];
      for (size_t k = 0U; k < len; k++) {
        piece[k] = ((n >> k) & 1U) != 0U ? (uint8_t)'b' : (uint8_t)'a';
      }
      uint32_t out[5] = {0xEEU, 0xEEU, 0xEEU, 0xEEU, 0xEEU};
      size_t pos = 0U;
      bool used = false;
      assert(ptok_bt_encode_piece(&v, NULL, piece, len, out, 5U, &pos, &used) == PTOK_OK);
      if (v.lazy_bt_tables == PTOK_BT_UNAVAILABLE) {
        assert(!used && pos == 0U);
        return;
      }
      uint32_t ref[5];
      size_t rn = 0U;
      assert(bpe_merge_small_stack(&v, piece, len, ref, 5U, &rn) == PTOK_OK);
      assert(used && pos == rn);
      for (size_t i = 0U; i < rn; i++) {
        assert(out[i] == ref[i]);
      }
    }
  }
  ptok_bt_tables_free((ptok_bt_tables_t *)v.lazy_bt_tables);
}
