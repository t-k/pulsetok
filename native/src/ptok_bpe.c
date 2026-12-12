#include "ptok_internal.h"

bool ptok_bpe_heap_less(uint32_t r1, uint32_t l1, uint32_t r2, uint32_t l2)
  _ensures(return <==> (r1 < r2 || (r1 == r2 && l1 < l2)))
{
  if (r1 < r2) {
    return true;
  }
  if (r1 > r2) {
    return false;
  }
  return l1 < l2;
}

bool ptok_bpe_find_min_small(_array const uint32_t *ranks, size_t count, _out size_t *out_best_idx)
  _requires(ranks._length >= count)
  _ensures(return ==> (*out_best_idx < count && ranks[*out_best_idx] < 4294967295U))
{
  uint32_t best_rank = 4294967295U;
  size_t best_idx = 0U;
  bool found = false;
  size_t i = 0U;
  while (i < count)
    _invariant(i <= count && ranks._length >= count)
    _invariant(found ==> (best_idx < i && best_rank < 4294967295U && ranks[best_idx] == best_rank))
    _decreases(count - i)
  {
    uint32_t r = ranks[i];
    if (r < best_rank) {
      best_rank = r;
      best_idx = i;
      found = true;
    }
    i = i + 1U;
  }
  *out_best_idx = best_idx;
  return found;
}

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
  _requires(count + 1U <= starts_cap && count <= ranks_cap)
{
  (void)starts_cap;
  (void)ranks_cap;
  size_t k = merge_idx + 1U;
  while (k < count)
    _invariant(k >= merge_idx + 1U && k <= count)
    _invariant(starts._length == starts_cap && ranks._length == ranks_cap)
    _invariant(count + 1U <= starts_cap && count <= ranks_cap)
    _decreases(count - k)
  {
    starts[k] = starts[k + 1U];
    ranks[k] = (k + 1U < count) ? ranks[k + 1U] : 4294967295U;
    k = k + 1U;
  }
  starts[count] = starts[count];
}

bool ptok_bpe_heap_entry_is_valid(
  _array const uint8_t *alive,
  _array const uint32_t *next_idx,
  uint32_t n_bytes,
  uint32_t left,
  uint32_t right,
  uint32_t right_end
)
  _requires(alive._length == (size_t)n_bytes && next_idx._length == (size_t)n_bytes)
  _ensures(return ==> (left < n_bytes && right < n_bytes && right_end <= n_bytes))
{
  if (left >= n_bytes || right >= n_bytes || right_end > n_bytes) {
    return false;
  }
  if (alive[left] == 0U || next_idx[left] != right) {
    return false;
  }
  if (alive[right] == 0U || next_idx[right] != right_end) {
    return false;
  }
  return true;
}

#ifndef C2PULSE

#include <stdlib.h>
#include <string.h>
#ifndef PTOK_CBMC
#include "ptok_simd.h"
#endif
#ifdef PTOK_CBMC
#undef memcpy
#undef memmove
#undef memset
#endif

#ifndef PTOK_SMALL_BPE_MAX
#define PTOK_SMALL_BPE_MAX 64U
#endif

#ifndef PTOK_CBMC
static void encoder_sync_after_fork(ptok_encoder_t *enc);
static void pool_clear_or_abandon_on_fork(ptok_encoder_t *enc);
static void pool_destroy(ptok_thread_pool_t *pool);
#endif

static bool ensure_lin_memo(ptok_encoder_t *enc) {
  if (enc->lin_memo != NULL) {
    return true;
  }
  ptok_lin_bpe_memo_t *m = (ptok_lin_bpe_memo_t *)malloc(sizeof(ptok_lin_bpe_memo_t));
  if (m == NULL) {
    return false;
  }
  for (size_t i = 0U; i < PTOK_LIN_SELF_CAP; i++) {
    m->self_memo[i].gen = 0U;
  }
  for (size_t i = 0U; i < PTOK_LIN_PAIR_CAP; i++) {
    m->pair_memo[i].gen = 0U;
  }
  for (size_t i = 0U; i < PTOK_LIN_TOK8_CAP; i++) {
    m->tok8_memo[i].gen = 0U;
  }
  enc->lin_memo = m;
  return true;
}

#ifndef PTOK_CHECKED_ADD_SZ_DEFINED
#define PTOK_CHECKED_ADD_SZ_DEFINED 1
static inline bool checked_add_sz(size_t a, size_t b, size_t *out) {
  return ptok_checked_add_bounded(a, b, (size_t)-1, out);
}
#endif

static bool ensure_encoder_scratch(ptok_encoder_t *enc, size_t piece_len) {
  if (piece_len <= enc->scratch_cap_bytes) {
    return true;
  }
  /* Compute capacity >= piece_len (rounded up) with proven `3 * cap` heap bound */
  size_t new_cap = enc->scratch_cap_bytes == 0U ? 256U : enc->scratch_cap_bytes;
  while (new_cap < piece_len) {
    if (new_cap > PTOK_MAX_INPUT_BYTES / 2U) {
      new_cap = piece_len;
      break;
    }
    new_cap *= 2U;
  }
#ifdef PTOK_CBMC
  new_cap = piece_len;
#endif
  if (new_cap > PTOK_MAX_INPUT_BYTES || new_cap > ((size_t)-1) / (3U * sizeof(ptok_heap_node_t))) {
    return false;
  }
  size_t heap_cap = 3U * new_cap;

  uint8_t *alive = (uint8_t *)malloc(new_cap * sizeof(uint8_t));
  uint32_t *prev_idx = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
  uint32_t *next_idx = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
  uint32_t *cur_tok = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
  ptok_heap_node_t *heap = (ptok_heap_node_t *)malloc(heap_cap * sizeof(ptok_heap_node_t));

  if (alive == NULL || prev_idx == NULL || next_idx == NULL || cur_tok == NULL || heap == NULL) {
    free(alive);
    free(prev_idx);
    free(next_idx);
    free(cur_tok);
    free(heap);
    return false;
  }

  free(enc->alive);
  free(enc->prev_idx);
  free(enc->next_idx);
  free(enc->cur_tok);
  free(enc->heap);

  enc->alive = alive;
  enc->prev_idx = prev_idx;
  enc->next_idx = next_idx;
  enc->cur_tok = cur_tok;
  enc->heap = heap;
  enc->scratch_cap_bytes = new_cap;
  return true;
}

static bool ensure_meta_scratch(ptok_encoder_t *enc, size_t need_bytes) {
  if (need_bytes <= enc->meta_cap) {
    return true;
  }
  size_t new_cap = enc->meta_cap == 0U ? 512U : enc->meta_cap;
  while (new_cap < need_bytes) {
    if (new_cap > 0x3FFFFFFFU) {
      new_cap = need_bytes;
      break;
    }
    new_cap *= 2U;
  }
#ifdef PTOK_CBMC
  new_cap = need_bytes;
#endif
  uint8_t *nb = (uint8_t *)malloc(new_cap);
  if (nb == NULL) {
    return false;
  }
  free(enc->meta_buf);
  enc->meta_buf = nb;
  enc->meta_cap = new_cap;
  return true;
}

#ifndef PTOK_CBMC
/* Decide whether raw text may be split into independently encoded chunks (see
   `encode_span_bert_chunked`). Each allowed normalizer step maps a code point without looking at
   its neighbours, except that NFD reorders combining marks, which never crosses an ASCII character
   or an ideograph. The steps must appear in BertNormalizer order so that ideographs are isolated
   before any step could change them. */
static uint8_t bert_chunk_mode_for(const ptok_vocab_t *vocab) {
  static const uint8_t k_order[5] = {
    PTOK_NORM_OP_BERT_CLEAN, PTOK_NORM_OP_BERT_CHINESE, PTOK_NORM_OP_NFD,
    PTOK_NORM_OP_STRIP_ACCENTS, PTOK_NORM_OP_LOWERCASE
  };
  if (vocab->model_kind != PTOK_MODEL_WORDPIECE || vocab->profile != PTOK_PROFILE_BERT ||
      vocab->has_nonspecial_added || vocab->byte_level_prefix_space) {
    return 0U;
  }
  size_t next_allowed = 0U;
  bool isolates_cjk = false;
  for (size_t s = 0U; s < PTOK_MAX_NORM_STEPS && vocab->norm_steps[s] != PTOK_NORM_OP_NONE; s++) {
    uint8_t op = vocab->norm_steps[s];
    while (next_allowed < 5U && k_order[next_allowed] != op) {
      next_allowed++;
    }
    if (next_allowed == 5U) {
      return 0U;
    }
    if (op == PTOK_NORM_OP_BERT_CHINESE) {
      isolates_cjk = true;
    }
    next_allowed++;
  }
  return isolates_cjk ? 2U : 1U;
}

/* Build the lookup tables of `bert_wordpiece_ascii_word` from the vocabulary's surface table. */
static ptok_bert_wp_tables_t *bert_build_wordpiece_tables(const ptok_vocab_t *vocab) {
  ptok_bert_wp_tables_t *tab = (ptok_bert_wp_tables_t *)malloc(sizeof(*tab));
  if (tab == NULL) {
    return NULL;
  }
  memset(tab->single_init, 0xFF, sizeof(tab->single_init));
  memset(tab->single_cont, 0xFF, sizeof(tab->single_cont));
  memset(tab->max2_init, 0, sizeof(tab->max2_init));
  memset(tab->max2_cont, 0, sizeof(tab->max2_cont));
  size_t pfx_len = (size_t)vocab->cont_prefix_len;
  for (uint32_t i = 0U; vocab->hash_slots != NULL && i < vocab->hash_cap; i++) {
    const ptok_hash_slot_t *slot = &vocab->hash_slots[i];
    if (slot->rank == PTOK_RANK_NONE || slot->len == 0U) {
      continue;
    }
    const uint8_t *tok = vocab->blob + slot->off;
    size_t len = (size_t)slot->len;
    if (len == 1U) {
      tab->single_init[tok[0]] = slot->rank;
    } else {
      uint8_t *max2 = &tab->max2_init[(size_t)tok[0] | ((size_t)tok[1] << 8U)];
      uint8_t capped = len >= 255U ? 255U : (uint8_t)len;
      if (*max2 < capped) {
        *max2 = capped;
      }
    }
    if (len <= pfx_len || memcmp(tok, vocab->cont_prefix, pfx_len) != 0) {
      continue;
    }
    const uint8_t *rest = tok + pfx_len;
    size_t rest_len = len - pfx_len;
    if (rest_len == 1U) {
      tab->single_cont[rest[0]] = slot->rank;
    } else {
      uint8_t *max2 = &tab->max2_cont[(size_t)rest[0] | ((size_t)rest[1] << 8U)];
      uint8_t capped = rest_len >= 255U ? 255U : (uint8_t)rest_len;
      if (*max2 < capped) {
        *max2 = capped;
      }
    }
  }
  return tab;
}

/* The code point when `bytes` is the shortest UTF-8 form of one BMP scalar value, else `PTOK_RANK_NONE`. */
static inline uint32_t bert_bmp_char(const uint8_t *bytes, size_t len) {
  if (len == 1U && bytes[0] < 0x80U) {
    return bytes[0];
  }
  if (len == 2U && bytes[0] >= 0xC2U && bytes[0] <= 0xDFU && (bytes[1] & 0xC0U) == 0x80U) {
    return (((uint32_t)bytes[0] & 0x1FU) << 6U) | ((uint32_t)bytes[1] & 0x3FU);
  }
  if (len == 3U && (bytes[0] & 0xF0U) == 0xE0U && (bytes[1] & 0xC0U) == 0x80U && (bytes[2] & 0xC0U) == 0x80U) {
    uint32_t cp = (((uint32_t)bytes[0] & 0x0FU) << 12U) | (((uint32_t)bytes[1] & 0x3FU) << 6U) |
                  ((uint32_t)bytes[2] & 0x3FU);
    if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) {
      return cp;
    }
  }
  return PTOK_RANK_NONE;
}

/* Record one vocabulary entry `s` (the part after the continuation prefix for `cont`) in the table by code point. */
static void bert_wp_cp_add(const ptok_vocab_t *vocab, uint32_t *tab, const uint8_t *s, size_t len,
                           const uint8_t *full, size_t full_len) {
  size_t first = 1U;
  while (first < len && (s[first] & 0xC0U) == 0x80U) {
    first++;
  }
  uint32_t cp = bert_bmp_char(s, first > 3U ? 4U : first);
  if (cp == PTOK_RANK_NONE) {
    return;
  }
  if (first < len) {
    tab[cp] |= PTOK_BERT_WP_LONGER;
    return;
  }
  /* The entry is the character itself: take the token the hash lookup gives, as the matcher would. */
  uint32_t id = ptok_vocab_lookup_surface_prehashed(vocab, full, full_len, ptok_hash_bytes32(full, full_len));
  if (id != PTOK_RANK_NONE) {
    tab[cp] = (tab[cp] & PTOK_BERT_WP_LONGER) | (id + 1U);
  }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, cold))
#endif
static ptok_bert_wp_cp_t *bert_build_wp_cp(const ptok_vocab_t *vocab) {
  if (vocab->max_token_id >= PTOK_BERT_WP_LONGER - 1U) {
    return NULL;
  }
  ptok_bert_wp_cp_t *tab = (ptok_bert_wp_cp_t *)calloc(1U, sizeof(*tab));
  if (tab == NULL) {
    return NULL;
  }
  size_t pfx_len = (size_t)vocab->cont_prefix_len;
  for (uint32_t i = 0U; vocab->hash_slots != NULL && i < vocab->hash_cap; i++) {
    const ptok_hash_slot_t *slot = &vocab->hash_slots[i];
    if (slot->rank == PTOK_RANK_NONE || slot->len == 0U) {
      continue;
    }
    const uint8_t *tok = vocab->blob + slot->off;
    size_t len = (size_t)slot->len;
    bert_wp_cp_add(vocab, tab->init, tok, len, tok, len);
    if (pfx_len == 0U) {
      bert_wp_cp_add(vocab, tab->cont, tok, len, tok, len);
    } else if (len > pfx_len && memcmp(tok, vocab->cont_prefix, pfx_len) == 0) {
      bert_wp_cp_add(vocab, tab->cont, tok + pfx_len, len - pfx_len, tok, len);
    }
  }
  return tab;
}

static bool bert_normalizer_lowercases(const ptok_vocab_t *vocab) {
  for (size_t s = 0U; s < PTOK_MAX_NORM_STEPS && vocab->norm_steps[s] != PTOK_NORM_OP_NONE; s++) {
    if (vocab->norm_steps[s] == PTOK_NORM_OP_LOWERCASE) {
      return true;
    }
  }
  return false;
}

static void bert_chunk_cache_reset(ptok_encoder_t *enc) {
  if (enc->bert_chunk_cache != NULL) {
    memset(enc->bert_chunk_cache, 0, PTOK_BERT_CHUNK_CACHE_CAP * sizeof(*enc->bert_chunk_cache));
  }
  if (enc->bert_wide_cache != NULL) {
    for (size_t s = 0U; s < PTOK_BERT_WIDE_CACHE_CAP; s++) {
      enc->bert_wide_cache[s].gen = 0U;
    }
  }
  if (enc->bert_ideo != NULL) {
    memset(enc->bert_ideo, 0, PTOK_BERT_IDEO_SLOTS * sizeof(*enc->bert_ideo));
  }
}

static ptok_status_t encode_span_norm_general(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  uint8_t span_flags,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
);

/* Look up the token of every ASCII punctuation character once. Returns false when one of them
   does not encode to exactly one token, in which case the chunked path is not used. */
static bool bert_init_punct_tokens(ptok_encoder_t *enc, const ptok_vocab_t *vocab) {
  memset(enc->bert_sep_tok, 0, sizeof(enc->bert_sep_tok));
  for (uint32_t b = 33U; b < 127U; b++) {
    if (!ptok_is_bert_punct_cp(b)) {
      continue;
    }
    uint8_t byte = (uint8_t)b;
    uint32_t tok[2] = {0U, 0U};
    size_t n = 0U;
    if (encode_span_norm_general(vocab, NULL, &byte, 1U, 0U, tok, 2U, &n) != PTOK_OK || n != 1U) {
      return false;
    }
    enc->bert_sep_tok[b] = tok[0];
  }
  return true;
}
#endif

/* ---- Piece cache: variable-length records in a ring arena (see `ptok_piece_cache_t`) ---- */

static inline size_t piece_record_bytes(size_t key_len, size_t n_toks) {
  return 4U * n_toks + ((key_len + 3U) & ~(size_t)3U);
}

/* Whether pieces of this length go to the ring cache rather than the large-piece cache. */
static inline bool piece_in_ring(const ptok_encoder_t *enc, size_t piece_len) {
  return enc->piece_cache.entries != NULL && piece_len <= PTOK_PIECE_RING_MAX_KEY;
}

static inline bool piece_entry_live(const ptok_piece_cache_t *pc, const ptok_piece_entry_t *e) {
  return e->lap == pc->lap || (e->lap + 1U == pc->lap && pc->off <= e->off);
}

/* Moves the cursor to the start of lap `lap + by`, emptying the index first when the lap count would
   pass the limit. */
static void piece_cursor_advance_laps(ptok_piece_cache_t *pc, uint32_t by) {
  if (pc->lap > PTOK_PIECE_CACHE_LAP_LIMIT - by) {
    memset(pc->entries, 0, (size_t)pc->n_buckets * PTOK_PIECE_CACHE_WAYS * sizeof(ptok_piece_entry_t));
    pc->lap = PTOK_PIECE_CACHE_FIRST_LAP;
  } else {
    pc->lap += by;
  }
  pc->off = 0U;
}

static inline ptok_piece_entry_t *piece_bucket(const ptok_piece_cache_t *pc, uint32_t h32) {
  size_t b = (size_t)(((uint64_t)h32 * (uint64_t)pc->n_buckets) >> 32U);
  return &pc->entries[b * PTOK_PIECE_CACHE_WAYS];
}

/* The tokens cached for `piece` (and their count in `*out_n`), or NULL. */
static inline const uint32_t *piece_cache_find(
  const ptok_piece_cache_t *pc, const uint8_t *piece, size_t piece_len, uint32_t h32, size_t *out_n
) {
  const ptok_piece_entry_t *b = piece_bucket(pc, h32);
  for (size_t w = 0U; w < PTOK_PIECE_CACHE_WAYS; w++) {
    const ptok_piece_entry_t *e = &b[w];
    if (e->hash32 != h32 || (size_t)e->key_len != piece_len || !piece_entry_live(pc, e)) {
      continue;
    }
    const uint8_t *rec = pc->arena + (size_t)e->off;
    const uint8_t *key = rec + 4U * (size_t)e->n_toks;
    bool eq = true;
#ifdef PTOK_CBMC
    for (size_t i = 0U; i < piece_len; i++) {
      if (key[i] != piece[i]) {
        eq = false;
        break;
      }
    }
#else
    eq = (memcmp(key, piece, piece_len) == 0);
#endif
    if (eq) {
      *out_n = (size_t)e->n_toks;
      return (const uint32_t *)(const void *)rec;
    }
  }
  return NULL;
}

/* Appends a record and points an entry of the piece's bucket at it: a dead entry if there is one, else
   the oldest. */
static void piece_cache_store(
  ptok_piece_cache_t *pc, uint32_t h32, const uint8_t *key, size_t key_len, const uint32_t *toks, size_t n_toks
) {
  if (pc->entries == NULL || key_len > PTOK_PIECE_RING_MAX_KEY || n_toks > PTOK_PIECE_RING_MAX_TOKS) {
    return;
  }
  size_t rec_len = piece_record_bytes(key_len, n_toks);
  ptok_piece_entry_t *b = piece_bucket(pc, h32);
  if ((size_t)pc->off + rec_len > (size_t)pc->arena_cap) {
    piece_cursor_advance_laps(pc, 1U);
  }
  /* A dead entry if there is one, else the oldest: the one the cursor reaches first. */
  size_t victim = 0U;
  uint64_t oldest = UINT64_MAX;
  for (size_t w = 0U; w < PTOK_PIECE_CACHE_WAYS; w++) {
    if (!piece_entry_live(pc, &b[w])) {
      victim = w;
      break;
    }
    uint64_t age = ((uint64_t)b[w].lap << 32U) | (uint64_t)b[w].off;
    if (age < oldest) {
      oldest = age;
      victim = w;
    }
  }
  size_t off = (size_t)pc->off;
  uint32_t *dst = (uint32_t *)(void *)(pc->arena + off);
  for (size_t i = 0U; i < n_toks; i++) {
    dst[i] = toks[i];
  }
  uint8_t *kdst = pc->arena + off + 4U * n_toks;
  for (size_t i = 0U; i < key_len; i++) {
    kdst[i] = key[i];
  }
  b[victim].lap = pc->lap;
  b[victim].off = (uint32_t)off;
  b[victim].hash32 = h32;
  b[victim].key_len = (uint16_t)key_len;
  b[victim].n_toks = (uint16_t)n_toks;
  pc->off = (uint32_t)(off + rec_len);
}

/* Invalidates every record: the cursor moves to the start of the lap after next. */
static void piece_cache_clear(ptok_piece_cache_t *pc) {
  if (pc->entries == NULL) {
    return;
  }
  piece_cursor_advance_laps(pc, 2U);
}

static void piece_cache_release(ptok_piece_cache_t *pc) {
  free(pc->entries);
  free(pc->arena);
  memset(pc, 0, sizeof(*pc));
}

/* Sizes a cache to about `bytes` (`1 / PTOK_PIECE_CACHE_INDEX_SHARE` for the index, the rest for the arena);
   0 turns it off.
   `*out_bytes` is the size allocated. */
static ptok_status_t piece_cache_alloc(ptok_piece_cache_t *pc, size_t bytes, size_t *out_bytes) {
  memset(pc, 0, sizeof(*pc));
  *out_bytes = 0U;
  if (bytes == 0U) {
    return PTOK_OK;
  }
  if (bytes < PTOK_PIECE_CACHE_MIN_BYTES) {
    bytes = PTOK_PIECE_CACHE_MIN_BYTES;
  }
  size_t bucket_bytes = PTOK_PIECE_CACHE_WAYS * sizeof(ptok_piece_entry_t);
  size_t n_buckets = bytes / PTOK_PIECE_CACHE_INDEX_SHARE / bucket_bytes;
  if (n_buckets == 0U) {
    n_buckets = 1U;
  }
  size_t arena_cap = (bytes - n_buckets * bucket_bytes) & ~(size_t)3U;
  if (arena_cap < PTOK_PIECE_RECORD_MAX) {
    arena_cap = PTOK_PIECE_RECORD_MAX;
  }
  ptok_piece_entry_t *entries =
    (ptok_piece_entry_t *)calloc(n_buckets * PTOK_PIECE_CACHE_WAYS, sizeof(ptok_piece_entry_t));
  uint8_t *arena = (uint8_t *)malloc(arena_cap);
  if (entries == NULL || arena == NULL) {
    free(entries);
    free(arena);
    return PTOK_ERR_OOM;
  }
  pc->entries = entries;
  pc->arena = arena;
  pc->n_buckets = (uint32_t)n_buckets;
  pc->arena_cap = (uint32_t)arena_cap;
  pc->lap = PTOK_PIECE_CACHE_FIRST_LAP;
  pc->off = 0U;
  *out_bytes = n_buckets * bucket_bytes + arena_cap;
  return PTOK_OK;
}

ptok_status_t ptok_encoder_create(const ptok_vocab_t *vocab, ptok_encoder_t **out_enc) {
  if (vocab == NULL || out_enc == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  ptok_encoder_t *enc = (ptok_encoder_t *)malloc(sizeof(ptok_encoder_t));
  if (enc == NULL) {
    *out_enc = NULL;
    return PTOK_ERR_OOM;
  }
  memset(enc, 0, sizeof(*enc));
  enc->pair_cache = (ptok_dyn_pair_cache_slot_t *)malloc(
    PTOK_DYN_PAIR_CACHE_CAP * sizeof(ptok_dyn_pair_cache_slot_t));
  if (enc->pair_cache == NULL ||
      piece_cache_alloc(&enc->piece_cache, PTOK_PIECE_CACHE_DEFAULT_BYTES, &enc->piece_cache_bytes) != PTOK_OK) {
    free(enc->pair_cache);
    free(enc);
    *out_enc = NULL;
    return PTOK_ERR_OOM;
  }
  for (size_t s = 0U; s < PTOK_DYN_PAIR_CACHE_CAP; s++) {
    enc->pair_cache[s].gen = 0U;
  }
  enc->vocab = vocab;
  enc->cache_gen = 1U;
  enc->pair_cache_gen = 1U;
#ifndef PTOK_CBMC
  if (vocab->model_kind == PTOK_MODEL_BPE_BYTES &&
      (vocab->profile == PTOK_PROFILE_CL100K || vocab->profile == PTOK_PROFILE_O200K)) {
    enc->short_cache = (ptok_short_piece_slot_t *)calloc(PTOK_SHORT_CACHE_CAP, sizeof(*enc->short_cache));
  }
  enc->bert_wp = NULL;
  enc->bert_cp = NULL;
  enc->bert_chunk_mode = bert_chunk_mode_for(vocab);
  if (enc->bert_chunk_mode != 0U) {
    /* The cache is an optimization: without it the encoder uses the general path. */
    enc->bert_chunk_cache =
      (ptok_bert_chunk_slot_t *)calloc(PTOK_BERT_CHUNK_CACHE_CAP, sizeof(*enc->bert_chunk_cache));
    enc->bert_wide_cache =
      (ptok_piece_cache_slot_t *)calloc(PTOK_BERT_WIDE_CACHE_CAP, sizeof(*enc->bert_wide_cache));
    enc->bert_lowercase = bert_normalizer_lowercases(vocab);
    if (!bert_init_punct_tokens(enc, vocab)) {
      enc->bert_chunk_mode = 0U;
    }
  }
  enc->owner_pid = ptok_getpid();
  ptok_atomic_u32_init(&enc->in_flight_ops, 0U);
#endif
  *out_enc = enc;
  return PTOK_OK;
}

void ptok_encoder_clear_cache(ptok_encoder_t *enc) {
  if (enc == NULL) {
    return;
  }
#ifndef PTOK_CBMC
  encoder_sync_after_fork(enc);
  ptok_atomic_u32_fetch_add(&enc->in_flight_ops, 1U);
#endif
  piece_cache_clear(&enc->piece_cache);
  if (enc->cache_gen == 0xFFFFFFFFU) {
#ifndef PTOK_CBMC
    if (enc->short_cache != NULL) {
      memset(enc->short_cache, 0, PTOK_SHORT_CACHE_CAP * sizeof(*enc->short_cache));
    }
    bert_chunk_cache_reset(enc);
#endif
    for (size_t s = 0U; s < PTOK_LARGE_CACHE_SLOTS; s++) {
      enc->large_cache[s].gen = 0U;
    }
    if (enc->lin_memo != NULL) {
      for (size_t s = 0U; s < PTOK_LIN_TOK8_CAP; s++) {
        enc->lin_memo->tok8_memo[s].gen = 0U;
      }
    }
    enc->cache_gen = 1U;
  } else {
    enc->cache_gen += 1U;
  }
  /* The pair-validity memo of the backtracking encoder is a cache too: a cleared encoder starts cold. */
  free(enc->bt_memo);
  enc->bt_memo = NULL;
#ifndef PTOK_CBMC
  if (enc->pool != NULL) {
    pool_clear_or_abandon_on_fork(enc);
  }
  ptok_atomic_u32_fetch_sub(&enc->in_flight_ops, 1U);
#endif
}

ptok_status_t ptok_encoder_set_cache_bytes(ptok_encoder_t *enc, size_t cache_bytes) {
  if (enc == NULL || cache_bytes > PTOK_PIECE_CACHE_MAX_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
#ifndef PTOK_CBMC
  encoder_sync_after_fork(enc);
  ptok_atomic_u32_fetch_add(&enc->in_flight_ops, 1U);
#endif
  ptok_piece_cache_t fresh;
  size_t got = 0U;
  ptok_status_t st = piece_cache_alloc(&fresh, cache_bytes, &got);
  if (st == PTOK_OK) {
    piece_cache_release(&enc->piece_cache);
    enc->piece_cache = fresh;
    enc->piece_cache_bytes = got;
#ifndef PTOK_CBMC
    /* The worker pool's encoders take the size when the pool is made: make a new pool on the next call. */
    if (enc->pool != NULL) {
      pool_destroy(enc->pool);
      enc->pool = NULL;
    }
#endif
  }
#ifndef PTOK_CBMC
  ptok_atomic_u32_fetch_sub(&enc->in_flight_ops, 1U);
#endif
  return st;
}

size_t ptok_encoder_cache_bytes(const ptok_encoder_t *enc) {
  return enc == NULL ? 0U : enc->piece_cache_bytes;
}

void ptok_encoder_free(ptok_encoder_t *enc) {
  if (enc == NULL) {
    return;
  }
#ifndef PTOK_CBMC
  encoder_sync_after_fork(enc);
  if (enc->pool != NULL) {
    pool_destroy(enc->pool);
    enc->pool = NULL;
  }
  free(enc->short_cache);
  free(enc->bert_chunk_cache);
  free(enc->bert_wide_cache);
  free(enc->bert_ideo);
  free(enc->bert_wp);
  free(enc->bert_wp_cp);
  free(enc->bert_cp);
#endif
  for (size_t s = 0U; s < PTOK_LARGE_CACHE_SLOTS; s++) {
    free(enc->large_cache[s].key);
    free(enc->large_cache[s].toks);
  }
  free(enc->lin_memo);
  free(enc->bt_memo);
  piece_cache_release(&enc->piece_cache);
  free(enc->pair_cache);
  free(enc->alive);
  free(enc->prev_idx);
  free(enc->next_idx);
  free(enc->cur_tok);
  free(enc->heap);
  free(enc->meta_buf);
  free(enc->norm_buf);
  free(enc->viterbi_score);
  free(enc->viterbi_prev);
  free(enc->viterbi_tok);
  free(enc);
}

static inline uint64_t pack_heap_key(uint32_t rank, uint32_t left) {
  return ((uint64_t)rank << 32U) | (uint64_t)left;
}

/* Phase 3: 4-ary (`d=4`) min-heap with O(N) bottom-up Floyd `heapify` */
static inline void heap4_sift_down(ptok_heap_node_t *heap, size_t n, size_t idx) {
  ptok_heap_node_t item = heap[idx];
  uint64_t ik = item.key;
  for (;;) {
    size_t c0 = (idx << 2U) + 1U;
    if (c0 >= n) {
      break;
    }
    size_t best_c = c0;
    uint64_t best_k = heap[c0].key;
    size_t c1 = c0 + 1U;
    if (c1 < n) {
      if (heap[c1].key < best_k) {
        best_c = c1;
        best_k = heap[c1].key;
      }
      size_t c2 = c0 + 2U;
      if (c2 < n) {
        if (heap[c2].key < best_k) {
          best_c = c2;
          best_k = heap[c2].key;
        }
        size_t c3 = c0 + 3U;
        if (c3 < n && heap[c3].key < best_k) {
          best_c = c3;
          best_k = heap[c3].key;
        }
      }
    }
    if (best_k >= ik) {
      break;
    }
    heap[idx] = heap[best_c];
    idx = best_c;
  }
  heap[idx] = item;
}

static inline void heap4_build_floyd(ptok_heap_node_t *heap, size_t n) {
  if (n >= 2U) {
    size_t i = ((n - 2U) >> 2U) + 1U;
    while (i > 0U) {
      i--;
      heap4_sift_down(heap, n, i);
    }
  }
}

static inline void heap4_push(ptok_heap_node_t *heap, size_t *heap_len, ptok_heap_node_t item) {
  size_t idx = *heap_len;
  *heap_len = idx + 1U;
  uint64_t k = item.key;
  while (idx > 0U) {
    size_t parent = (idx - 1U) >> 2U;
    if (k >= heap[parent].key) {
      break;
    }
    heap[idx] = heap[parent];
    idx = parent;
  }
  heap[idx] = item;
}

static inline ptok_heap_node_t heap4_pop(ptok_heap_node_t *heap, size_t *heap_len) {
  ptok_heap_node_t top = heap[0U];
  size_t n = *heap_len - 1U;
  *heap_len = n;
  if (n > 0U) {
    heap[0U] = heap[n];
    heap4_sift_down(heap, n, 0U);
  }
  return top;
}

static inline uint32_t dyn_pair_hash32(uint64_t pk) {
#ifdef PTOK_CBMC
  uint32_t lo = (uint32_t)pk;
  uint32_t hi = (uint32_t)(pk >> 32U);
  return (lo ^ ((hi << 5U) | (hi >> 27U))) + hi;
#else
  uint64_t h = pk * 0x9E3779B97F4A7C15ULL;
  return (uint32_t)((h ^ (h >> 32U)) >> 11U);
#endif
}

static inline uint32_t lookup_bytes_with_pair_cache(
  const ptok_vocab_t *vocab,
  ptok_dyn_pair_cache_slot_t *opt_pair_cache,
  uint32_t pair_cache_gen,
  uint32_t left_tok,
  uint32_t right_tok,
  const uint8_t *slice,
  size_t slice_len
) {
  if (slice_len > (size_t)vocab->max_token_bytes) {
    return PTOK_RANK_NONE;
  }
  if (slice_len == 2U && vocab->pair2_to_rank != NULL) {
    return vocab->pair2_to_rank[((uint32_t)slice[0] << 8U) | (uint32_t)slice[1]];
  }
  if (opt_pair_cache == NULL) {
    return ptok_vocab_lookup_bytes(vocab, slice, slice_len);
  }
  uint64_t pk = ((uint64_t)left_tok << 32U) | (uint64_t)right_tok;
  ptok_dyn_pair_cache_slot_t *slot = &opt_pair_cache[dyn_pair_hash32(pk) & PTOK_DYN_PAIR_CACHE_MASK];
  if (slot->gen == pair_cache_gen && slot->pair_key == pk) {
    return slot->rank;
  }
  uint32_t r = ptok_vocab_lookup_bytes(vocab, slice, slice_len);
  slot->pair_key = pk;
  slot->rank = r;
  slot->gen = pair_cache_gen;
  return r;
}

/* Stack-resident BPE merge for pieces of length 2..=PTOK_SMALL_BPE_MAX (zero heap allocs).
   Optionally copies the produced token sequence (when `<= PTOK_PIECE_CACHE_MAX_TOKS`) into `opt_cache_slot`. */
static ptok_status_t bpe_merge_small_stack_cached(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  ptok_piece_cache_slot_t *opt_cache_slot,
  uint32_t cache_gen,
  uint32_t h32
) {
  uint16_t starts[PTOK_SMALL_BPE_MAX + 1U];
  uint32_t ranks[PTOK_SMALL_BPE_MAX];
  uint32_t tok_ids[PTOK_SMALL_BPE_MAX];

  for (size_t i = 0U; i < piece_len; i++) {
    starts[i] = (uint16_t)i;
    tok_ids[i] = vocab->byte_to_rank[piece[i]];
  }
  starts[piece_len] = (uint16_t)piece_len;

  const uint32_t *pair2 = vocab->pair2_to_rank;
  if (pair2 != NULL) {
    for (size_t i = 0U; i + 1U < piece_len; i++) {
      ranks[i] = pair2[((uint32_t)piece[i] << 8U) | (uint32_t)piece[i + 1U]];
    }
  } else {
    for (size_t i = 0U; i + 1U < piece_len; i++) {
      ranks[i] = ptok_vocab_lookup_bytes(vocab, piece + i, 2U);
    }
  }
  ranks[piece_len - 1U] = PTOK_RANK_NONE;

  size_t count = piece_len;
  while (count >= 2U) {
    size_t best = 0U;
    if (!ptok_bpe_find_min_small(ranks, count - 1U, &best)) {
      break;
    }
    tok_ids[best] = ranks[best];
    for (size_t k = best + 1U; k + 1U < count; k++) {
      tok_ids[k] = tok_ids[k + 1U];
    }
    ptok_bpe_compact_left(starts, PTOK_SMALL_BPE_MAX + 1U, ranks, PTOK_SMALL_BPE_MAX, count, best);
    count--;

    if (best + 1U < count) {
      size_t s = (size_t)starts[best];
      size_t e = (size_t)starts[best + 2U];
      ranks[best] = ptok_vocab_lookup_bytes(vocab, piece + s, e - s);
    } else {
      ranks[best] = PTOK_RANK_NONE;
    }
    if (best > 0U) {
      size_t s = (size_t)starts[best - 1U];
      size_t e = (size_t)starts[best + 1U];
      ranks[best - 1U] = ptok_vocab_lookup_bytes(vocab, piece + s, e - s);
    }
  }

  if (opt_cache_slot != NULL && piece_len <= PTOK_PIECE_CACHE_MAX_KEY && count <= PTOK_PIECE_CACHE_MAX_TOKS) {
    opt_cache_slot->gen = cache_gen;
    opt_cache_slot->hash32 = h32;
    opt_cache_slot->key_len = (uint16_t)piece_len;
    opt_cache_slot->n_toks = (uint16_t)count;
    for (size_t i = 0U; i < piece_len; i++) {
      opt_cache_slot->key[i] = piece[i];
    }
    for (size_t i = 0U; i < count; i++) {
      opt_cache_slot->toks[i] = tok_ids[i];
    }
  }

  size_t wp = *io_pos;
  size_t next_wp = 0U;
  if (!checked_add_sz(wp, count, &next_wp)) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  if (next_wp <= out_cap && out_tokens != NULL) {
    for (size_t i = 0U; i < count; i++) {
      out_tokens[wp + i] = tok_ids[i];
    }
  }
  *io_pos = next_wp;
  return PTOK_OK;
}

#ifdef PTOK_CBMC
static ptok_status_t bpe_merge_small_stack(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  return bpe_merge_small_stack_cached(vocab, piece, piece_len, out_tokens, out_cap, io_pos, NULL, 0U, 0U);
}
#endif

static inline uint32_t homo_lookup_rank(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  size_t byte_k
) {
  if (byte_k == 0U || byte_k > piece_len || byte_k > (size_t)vocab->max_token_bytes) {
    return PTOK_RANK_NONE;
  }
  if (byte_k == 1U) {
    return vocab->byte_to_rank[piece[0]];
  }
  if (byte_k == 2U && vocab->pair2_to_rank != NULL) {
    uint32_t b = (uint32_t)piece[0];
    return vocab->pair2_to_rank[(b << 8U) | b];
  }
  return ptok_vocab_lookup_bytes(vocab, piece, byte_k);
}

static inline bool is_homogeneous_piece(const uint8_t *piece, size_t piece_len) {
  if (piece_len < 2U) {
    return true;
  }
  uint8_t b0 = piece[0];
  if (piece[1] != b0 || piece[piece_len - 1U] != b0 || piece[piece_len >> 1U] != b0) {
    return false;
  }
#ifdef PTOK_CBMC
  for (size_t i = 1U; i < piece_len; i++) {
    if (piece[i] != b0) {
      return false;
    }
  }
  return true;
#else
  return memcmp(piece, piece + 1U, piece_len - 1U) == 0;
#endif
}

static ptok_status_t bpe_merge_homogeneous_exact(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  bool *out_fast_ok
) {
  *out_fast_ok = true;
  size_t q = piece_len;
  size_t cur_len = 1U;
  uint32_t cur_tok = vocab->byte_to_rank[piece[0]];
#ifdef PTOK_CBMC
  size_t tail_len[8];
  uint32_t tail_tok[8];
#else
  size_t tail_len[64];
  uint32_t tail_tok[64];
#endif
  size_t m = 0U;

  for (;;) {
    uint32_t r_tt = (q >= 2U && cur_len <= piece_len / 2U)
      ? homo_lookup_rank(vocab, piece, piece_len, cur_len * 2U)
      : PTOK_RANK_NONE;
    uint32_t r_bd = (q >= 1U && m >= 1U && cur_len <= piece_len - tail_len[0])
      ? homo_lookup_rank(vocab, piece, piece_len, cur_len + tail_len[0])
      : PTOK_RANK_NONE;

    uint32_t best_tail_r = PTOK_RANK_NONE;
    size_t best_tail_idx = 0U;
    if (m >= 2U) {
      for (size_t idx = 0U; idx + 1U < m; idx++) {
        uint32_t r = homo_lookup_rank(vocab, piece, piece_len, tail_len[idx] + tail_len[idx + 1U]);
        if (r < best_tail_r) {
          best_tail_r = r;
          best_tail_idx = idx;
        }
      }
    }

    uint32_t best = r_tt;
    if (r_bd < best) {
      best = r_bd;
    }
    if (best_tail_r < best) {
      best = best_tail_r;
    }
    if (best == PTOK_RANK_NONE) {
      break;
    }

    if (r_tt == best) {
      if (q >= 3U) {
        uint32_t r3 = (cur_len <= piece_len / 3U)
          ? homo_lookup_rank(vocab, piece, piece_len, cur_len * 3U)
          : PTOK_RANK_NONE;
        uint32_t r4 = (q >= 4U && cur_len <= piece_len / 4U)
          ? homo_lookup_rank(vocab, piece, piece_len, cur_len * 4U)
          : PTOK_RANK_NONE;
        if (r3 < r_tt || (q >= 4U && r4 < r_tt)) {
          *out_fast_ok = false;
          return PTOK_OK;
        }
      }
      if ((q & 1U) != 0U) {
        for (size_t k = m; k > 0U; k--) {
          tail_len[k] = tail_len[k - 1U];
          tail_tok[k] = tail_tok[k - 1U];
        }
        tail_len[0] = cur_len;
        tail_tok[0] = cur_tok;
        m++;
      }
      q >>= 1U;
      cur_len <<= 1U;
      cur_tok = r_tt;
    } else if (r_bd == best) {
      q -= 1U;
      tail_len[0] += cur_len;
      tail_tok[0] = r_bd;
    } else {
      tail_len[best_tail_idx] += tail_len[best_tail_idx + 1U];
      tail_tok[best_tail_idx] = best_tail_r;
      for (size_t k = best_tail_idx + 1U; k + 1U < m; k++) {
        tail_len[k] = tail_len[k + 1U];
        tail_tok[k] = tail_tok[k + 1U];
      }
      m--;
    }
  }

  size_t total_out = 0U;
  if (!checked_add_sz(q, m, &total_out)) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  size_t wp = *io_pos;
  size_t next_wp = 0U;
  if (!checked_add_sz(wp, total_out, &next_wp)) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  if (next_wp <= out_cap && out_tokens != NULL) {
    for (size_t i = 0U; i < q; i++) {
      out_tokens[wp + i] = cur_tok;
    }
    for (size_t j = 0U; j < m; j++) {
      out_tokens[wp + q + j] = tail_tok[j];
    }
  }
  *io_pos = next_wp;
  return PTOK_OK;
}

/* Core O(N log_4 N) lazy-deletion 4-ary min-heap BPE operating on caller-supplied scratch arrays
   (proven `pushes <= 3 * N - 3` in `verification/tla/BpeMergeHeap.tla`), accelerated by
   O(N) Floyd heapify and an L1-resident `(left_id, right_id) -> rank` pair memoization cache. */
static ptok_status_t bpe_merge_large_heap_cached_into(
  const ptok_vocab_t *vocab,
  uint8_t *alive,
  uint32_t *prev_idx,
  uint32_t *next_idx,
  uint32_t *cur_tok,
  ptok_heap_node_t *heap,
  ptok_dyn_pair_cache_slot_t *opt_pair_cache,
  uint32_t pair_cache_gen,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  uint32_t n = (uint32_t)piece_len;
  size_t heap_len = 0U;

  for (uint32_t i = 0U; i < n; i++) {
    alive[i] = 1U;
    prev_idx[i] = i == 0U ? PTOK_RANK_NONE : (i - 1U);
    next_idx[i] = i + 1U;
    cur_tok[i] = vocab->byte_to_rank[piece[i]];
  }

  const uint32_t *pair2 = vocab->pair2_to_rank;
  for (uint32_t i = 0U; i + 1U < n; i++) {
    uint32_t r = pair2 != NULL
      ? pair2[((uint32_t)piece[i] << 8U) | (uint32_t)piece[i + 1U]]
      : ptok_vocab_lookup_bytes(vocab, piece + i, 2U);
    if (r != PTOK_RANK_NONE) {
      ptok_heap_node_t node = {pack_heap_key(r, i), i + 1U, i + 2U};
      heap[heap_len++] = node;
    }
  }
  heap4_build_floyd(heap, heap_len);

  while (heap_len > 0U) {
    ptok_heap_node_t top = heap4_pop(heap, &heap_len);
    uint32_t i = (uint32_t)top.key;
    uint32_t top_rank = (uint32_t)(top.key >> 32U);
    if (!ptok_bpe_heap_entry_is_valid(alive, next_idx, n, i, top.right, top.right_end)) {
      continue;
    }
    uint32_t j = top.right;
    uint32_t after_j = top.right_end;

    alive[j] = 0U;
    next_idx[i] = after_j;
    cur_tok[i] = top_rank;
    if (after_j < n) {
      prev_idx[after_j] = i;
    }

    uint32_t p = prev_idx[i];
    if (p != PTOK_RANK_NONE) {
      uint32_t lr = lookup_bytes_with_pair_cache(
        vocab, opt_pair_cache, pair_cache_gen, cur_tok[p], top_rank,
        piece + p, (size_t)(after_j - p));
      if (lr != PTOK_RANK_NONE) {
        ptok_heap_node_t lnode = {pack_heap_key(lr, p), i, after_j};
        heap4_push(heap, &heap_len, lnode);
      }
    }
    if (after_j < n) {
      uint32_t after2 = next_idx[after_j];
      uint32_t rr = lookup_bytes_with_pair_cache(
        vocab, opt_pair_cache, pair_cache_gen, top_rank, cur_tok[after_j],
        piece + i, (size_t)(after2 - i));
      if (rr != PTOK_RANK_NONE) {
        ptok_heap_node_t rnode = {pack_heap_key(rr, i), after_j, after2};
        heap4_push(heap, &heap_len, rnode);
      }
    }
  }

  size_t wp = *io_pos;
  uint32_t cur = 0U;
  while (cur < n) {
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = cur_tok[cur];
    }
    if (!checked_add_sz(wp, 1U, &wp)) {
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    cur = next_idx[cur];
  }
  *io_pos = wp;
  return PTOK_OK;
}

#ifdef PTOK_CBMC
static ptok_status_t bpe_merge_large_heap_into(
  const ptok_vocab_t *vocab,
  uint8_t *alive,
  uint32_t *prev_idx,
  uint32_t *next_idx,
  uint32_t *cur_tok,
  ptok_heap_node_t *heap,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  return bpe_merge_large_heap_cached_into(
    vocab, alive, prev_idx, next_idx, cur_tok, heap, NULL, 0U,
    piece, piece_len, out_tokens, out_cap, io_pos);
}
#endif

static ptok_status_t bpe_merge_large_heap(
  ptok_encoder_t *enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (!ensure_encoder_scratch(enc, piece_len)) {
    return PTOK_ERR_OOM;
  }
  return bpe_merge_large_heap_cached_into(
    enc->vocab, enc->alive, enc->prev_idx, enc->next_idx, enc->cur_tok, enc->heap,
    enc->pair_cache, enc->pair_cache_gen,
    piece, piece_len, out_tokens, out_cap, io_pos);
}

/* ============================================================================
   Phase 3+: Pair-Verified O(N) Linear Backtracking BPE
   Mechanically justified by `PtokBpeSpec.theorem_pair_verified_bpe_encode_piece`:
   any segmentation `[T_0, ..., T_{m-1}]` whose adjacent 2-token byte windows all
   reduce via `bpe_merge_small_stack` to `[T_k, T_{k+1}]` (and `[T_0]` for `m=1`)
   is guaranteed identical to global greedy BPE! Falls back cleanly to 4-ary heap
   BPE (`*out_ok = false`) if a >32B token is present or step budget is exceeded.
   ============================================================================ */

#ifdef PTOK_CBMC
#define PTOK_LIN_MAX_TOK_BYTES (PTOK_SMALL_BPE_MAX / 2U)
#else
#define PTOK_LIN_MAX_TOK_BYTES 32U
#endif

static inline uint32_t lin_step16_hash(uint32_t left_tok, uint64_t b0, uint64_t b1) {
#ifdef PTOK_CBMC
  return ((left_tok ^ (uint32_t)(b0 ^ b1)) ^ (uint32_t)(b0 >> 17U)) & PTOK_LIN_TOK8_MASK;
#else
  uint64_t h = ((uint64_t)left_tok * 0xD6E8FEB86659FD93ULL) ^
               (b0 * 0x9E3779B97F4A7C15ULL) ^
               (b1 * 0xBF58476D1CE4E5B9ULL);
  return (uint32_t)((h ^ (h >> 32U)) >> 13U) & PTOK_LIN_TOK8_MASK;
#endif
}

#ifndef PTOK_CBMC
static inline void lin_record_confirmed_prev_step(
  const ptok_lin_prefix_masks_t *masks,
  ptok_lin_bpe_memo_t *opt_lin,
  uint32_t lin_gen,
  const uint32_t *frame_pos,
  const uint32_t *frame_tok,
  size_t prev_depth,
  size_t cur_pos,
  const uint8_t *piece,
  size_t piece_len
) {
  if (opt_lin == NULL) {
    return;
  }
  size_t ppos = (size_t)frame_pos[prev_depth];
  size_t plen = cur_pos - ppos;
  if (plen == 0U || plen > 16U || piece_len - ppos < 16U) {
    return;
  }
  if (masks != NULL) {
    uint32_t m3 = masks->tri3[ptok_lin_tri3_hash(piece[ppos], piece[ppos + 1U], piece[ppos + 2U])];
    uint32_t m4 = masks->quad4[ptok_lin_quad4_hash(
      piece[ppos], piece[ppos + 1U], piece[ppos + 2U], piece[ppos + 3U])];
    if ((m3 & m4 & 1U) != 0U) {
      return;
    }
  }
  uint64_t pb0 = 0ULL, pb1 = 0ULL;
  memcpy(&pb0, piece + ppos, 8U);
  memcpy(&pb1, piece + ppos + 8U, 8U);
  uint32_t pleft = (prev_depth == 0U) ? PTOK_RANK_NONE : frame_tok[prev_depth - 1U];
  ptok_lin_tok8_slot_t *sl = &opt_lin->tok8_memo[lin_step16_hash(pleft, pb0, pb1)];
  sl->b0 = pb0;
  sl->b1 = pb1;
  sl->left_tok = pleft;
  sl->tok_id = frame_tok[prev_depth];
  sl->tok_len = (uint16_t)plen;
  sl->gen = lin_gen;
}
#endif

static bool is_token_self_valid_bpe_bytes(
  const ptok_vocab_t *vocab,
  ptok_lin_bpe_memo_t *opt_lin,
  uint32_t lin_gen,
  uint32_t tid
) {
  if (tid > vocab->max_token_id) {
    return false;
  }
  uint32_t toff = vocab->id_table[tid].off;
  uint32_t tlen = vocab->id_table[tid].len;
  if (toff == PTOK_RANK_NONE || tlen == 0U || (size_t)tlen > PTOK_SMALL_BPE_MAX) {
    return false;
  }
  if (tlen <= 2U) {
    return true;
  }
  ptok_lin_self_slot_t *slot = NULL;
  if (opt_lin != NULL) {
    slot = &opt_lin->self_memo[tid & PTOK_LIN_SELF_MASK];
    if (slot->gen == lin_gen && slot->tok_id == tid) {
      return slot->valid != 0U;
    }
  }
  uint32_t tmp[2];
  size_t n_out = 0U;
  (void)bpe_merge_small_stack_cached(
    vocab, vocab->blob + toff, (size_t)tlen, tmp, 2U, &n_out, NULL, 0U, 0U);
  bool ok = (n_out == 1U && tmp[0] == tid);
  if (slot != NULL) {
    slot->tok_id = tid;
    slot->gen = lin_gen;
    slot->valid = ok ? 1U : 0U;
  }
  return ok;
}

static bool is_pair_boundary_valid_bpe_bytes(
  const ptok_vocab_t *vocab,
  ptok_lin_bpe_memo_t *opt_lin,
  uint32_t lin_gen,
  uint32_t left_tid,
  uint32_t right_tid
) {
  if (left_tid > vocab->max_token_id || right_tid > vocab->max_token_id) {
    return false;
  }
  uint32_t l_off = vocab->id_table[left_tid].off;
  uint32_t l_len = vocab->id_table[left_tid].len;
  uint32_t r_off = vocab->id_table[right_tid].off;
  uint32_t r_len = vocab->id_table[right_tid].len;
  if (l_off == PTOK_RANK_NONE || r_off == PTOK_RANK_NONE || l_len == 0U || r_len == 0U) {
    return false;
  }
  size_t sum_len = (size_t)l_len + (size_t)r_len;
  if (sum_len > PTOK_SMALL_BPE_MAX) {
    return false;
  }
  const uint8_t *blob = vocab->blob;
  if (sum_len == 2U) {
    uint8_t pair2_buf[2] = {blob[l_off], blob[r_off]};
    uint32_t r2 = (vocab->pair2_to_rank != NULL)
      ? vocab->pair2_to_rank[((uint32_t)pair2_buf[0] << 8U) | (uint32_t)pair2_buf[1]]
      : ptok_vocab_lookup_bytes(vocab, pair2_buf, 2U);
    return (r2 == PTOK_RANK_NONE);
  }
  ptok_lin_pair_slot_t *slot = NULL;
  uint64_t pk = ((uint64_t)left_tid << 32U) | (uint64_t)right_tid;
  if (opt_lin != NULL) {
    slot = &opt_lin->pair_memo[dyn_pair_hash32(pk) & PTOK_LIN_PAIR_MASK];
    if (slot->gen == lin_gen && slot->pair_key == pk) {
      return slot->valid != 0U;
    }
  }
  uint8_t pair_buf[PTOK_SMALL_BPE_MAX];
#ifdef PTOK_CBMC
  for (uint32_t i = 0U; i < l_len; i++) {
    pair_buf[i] = blob[l_off + i];
  }
  for (uint32_t j = 0U; j < r_len; j++) {
    pair_buf[l_len + j] = blob[r_off + j];
  }
#else
  memcpy(pair_buf, blob + l_off, (size_t)l_len);
  memcpy(pair_buf + l_len, blob + r_off, (size_t)r_len);
#endif
  bool ok = false;
  if (sum_len > (size_t)vocab->max_token_bytes ||
      ptok_vocab_lookup_bytes(vocab, pair_buf, sum_len) == PTOK_RANK_NONE) {
    uint32_t two_toks[3];
    size_t n_out = 0U;
    (void)bpe_merge_small_stack_cached(
      vocab, pair_buf, sum_len, two_toks, 3U, &n_out, NULL, 0U, 0U);
    ok = (n_out == 2U && two_toks[0] == left_tid && two_toks[1] == right_tid);
  }
  if (slot != NULL) {
    slot->pair_key = pk;
    slot->gen = lin_gen;
    slot->valid = ok ? 1U : 0U;
  }
  return ok;
}

static inline uint32_t lin_compute_cand_mask(
  const ptok_vocab_t *vocab,
  const ptok_lin_prefix_masks_t *masks,
  const uint8_t *piece,
  size_t piece_len,
  size_t pos,
  bool *out_bail,
  bool *out_no_gt32
) {
  *out_bail = false;
  *out_no_gt32 = false;
  size_t rem = piece_len - pos;
  size_t max_l = rem < (size_t)vocab->max_token_bytes ? rem : (size_t)vocab->max_token_bytes;
  uint32_t mask = 1U;
  if (max_l >= 2U) {
    if (vocab->pair2_to_rank != NULL) {
      uint32_t p2 = ((uint32_t)piece[pos] << 8U) | (uint32_t)piece[pos + 1U];
      if (vocab->pair2_to_rank[p2] != PTOK_RANK_NONE) {
        mask |= (1U << 1U);
      }
    } else {
      mask |= (1U << 1U);
    }
  }
  if (max_l >= 3U) {
    if (masks != NULL) {
      uint32_t m3 = masks->tri3[ptok_lin_tri3_hash(piece[pos], piece[pos + 1U], piece[pos + 2U])];
      if (max_l >= 3U && PTOK_LIN_MAX_TOK_BYTES >= 3U) {
        mask |= (m3 & (1U << 2U));
      }
      if (max_l >= 4U && PTOK_LIN_MAX_TOK_BYTES >= 4U) {
        uint32_t m4 = masks->quad4[ptok_lin_quad4_hash(
          piece[pos], piece[pos + 1U], piece[pos + 2U], piece[pos + 3U])];
        bool has_gt32 = ((m3 & m4 & 1U) != 0U);
        *out_no_gt32 = !has_gt32;
        if (max_l > PTOK_LIN_MAX_TOK_BYTES && has_gt32) {
          for (size_t bl = PTOK_LIN_MAX_TOK_BYTES + 1U; bl <= max_l; bl++) {
            if (ptok_vocab_lookup_bytes(vocab, piece + pos, bl) != PTOK_RANK_NONE) {
              *out_bail = true;
              return 0U;
            }
          }
        }
        uint32_t hi = (m3 & m4) & ~7U;
        size_t cap_l = max_l < PTOK_LIN_MAX_TOK_BYTES ? max_l : PTOK_LIN_MAX_TOK_BYTES;
        if (cap_l < 32U) {
          hi &= ((1U << cap_l) - 1U);
        }
        mask |= hi;
      }
    } else {
      if (max_l > PTOK_LIN_MAX_TOK_BYTES) {
        *out_bail = true;
        return 0U;
      }
      if (max_l == 32U) {
        mask |= ~3U;
      } else {
        mask |= (((1U << max_l) - 1U) & ~3U);
      }
    }
  }
  return mask;
}

static ptok_status_t bpe_merge_linear_backtrack_into(
  const ptok_vocab_t *vocab,
  const ptok_lin_prefix_masks_t *masks,
  ptok_lin_bpe_memo_t *opt_lin,
  uint32_t vocab_pair_gen,
  uint32_t input_step_gen,
  uint32_t *frame_pos,
  uint32_t *frame_tok,
  uint32_t *frame_rem_mask,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  bool *out_ok
) {
  *out_ok = false;
  if (piece_len == 0U) {
    *out_ok = true;
    return PTOK_OK;
  }

  size_t step_budget = piece_len * 4U + 16U;
  size_t steps = 0U;
  size_t depth = 0U;
  size_t pos = 0U;
  bool entering_pos = true;

  for (;;) {
    if (entering_pos) {
      if (pos == piece_len) {
        /* Complete verified segmentation `frame_tok[0 .. depth - 1]`! */
        size_t wp = *io_pos;
        size_t next_wp = 0U;
        if (!checked_add_sz(wp, depth, &next_wp)) {
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
        if (next_wp <= out_cap && out_tokens != NULL) {
          for (size_t i = 0U; i < depth; i++) {
            out_tokens[wp + i] = frame_tok[i];
          }
        }
        *io_pos = next_wp;
        *out_ok = true;
        return PTOK_OK;
      }

#ifndef PTOK_CBMC
      if (opt_lin != NULL && piece_len - pos >= 16U) {
        uint64_t b0 = 0ULL, b1 = 0ULL;
        memcpy(&b0, piece + pos, 8U);
        memcpy(&b1, piece + pos + 8U, 8U);
        uint32_t ltok = (depth == 0U) ? PTOK_RANK_NONE : frame_tok[depth - 1U];
        ptok_lin_tok8_slot_t *s16 = &opt_lin->tok8_memo[lin_step16_hash(ltok, b0, b1)];
        if (s16->gen == input_step_gen && s16->left_tok == ltok && s16->b0 == b0 && s16->b1 == b1) {
          uint32_t tid16 = s16->tok_id;
          uint32_t len16 = (uint32_t)s16->tok_len;
          steps++;
          if (steps > step_budget) {
            return PTOK_OK;
          }
          if (depth > 0U && (frame_rem_mask[depth - 1U] & 0x80000000U) == 0U) {
            lin_record_confirmed_prev_step(
              masks, opt_lin, input_step_gen, frame_pos, frame_tok, depth - 1U, pos, piece, piece_len);
          }
          frame_pos[depth] = (uint32_t)pos;
          frame_tok[depth] = tid16;
          frame_rem_mask[depth] = 0x80000000U | (len16 - 1U);
          depth++;
          pos += (size_t)len16;
          continue;
        }
      }
#endif

      bool bail = false;
      bool no_gt32 = false;
      uint32_t cmask = lin_compute_cand_mask(vocab, masks, piece, piece_len, pos, &bail, &no_gt32);
      (void)no_gt32;
      if (bail) {
        return PTOK_OK;
      }
      frame_pos[depth] = (uint32_t)pos;
      frame_rem_mask[depth] = cmask;
      entering_pos = false;
    }

    uint32_t rem_mask = frame_rem_mask[depth];
    bool advanced = false;
    while (rem_mask != 0U) {
      steps++;
      if (steps > step_budget) {
        return PTOK_OK;
      }
      uint32_t bit = 31U - ptok_clz32_nonzero(rem_mask);
      uint32_t cand_len = bit + 1U;
      rem_mask ^= (1U << bit);

      uint32_t tid = PTOK_RANK_NONE;
      if (cand_len == 1U) {
        tid = vocab->byte_to_rank[piece[pos]];
      } else if (cand_len == 2U && vocab->pair2_to_rank != NULL) {
        tid = vocab->pair2_to_rank[((uint32_t)piece[pos] << 8U) | (uint32_t)piece[pos + 1U]];
      } else {
        tid = ptok_vocab_lookup_bytes(vocab, piece + pos, (size_t)cand_len);
      }
      if (tid == PTOK_RANK_NONE) {
        continue;
      }
      if (!is_token_self_valid_bpe_bytes(vocab, opt_lin, vocab_pair_gen, tid)) {
        continue;
      }
      if (depth > 0U &&
          !is_pair_boundary_valid_bpe_bytes(vocab, opt_lin, vocab_pair_gen, frame_tok[depth - 1U], tid)) {
        continue;
      }
#ifndef PTOK_CBMC
      if (depth > 0U && (frame_rem_mask[depth - 1U] & 0x80000000U) == 0U) {
        lin_record_confirmed_prev_step(
          masks, opt_lin, input_step_gen, frame_pos, frame_tok, depth - 1U, pos, piece, piece_len);
      }
#endif
      frame_tok[depth] = tid;
      frame_rem_mask[depth] = rem_mask;
      depth++;
      pos += (size_t)cand_len;
      entering_pos = true;
      advanced = true;
      break;
    }

    if (!advanced) {
      if (depth == 0U) {
        return PTOK_OK;
      }
      depth--;
      pos = (size_t)frame_pos[depth];
#ifndef PTOK_CBMC
      if ((frame_rem_mask[depth] & 0x80000000U) != 0U) {
        uint32_t tried_bit = frame_rem_mask[depth] & 31U;
        bool bail = false;
        bool no_gt32 = false;
        uint32_t full_m = lin_compute_cand_mask(vocab, masks, piece, piece_len, pos, &bail, &no_gt32);
        if (bail) {
          return PTOK_OK;
        }
        frame_rem_mask[depth] = full_m & ~(1U << tried_bit);
      }
#endif
    }
  }
}

#ifndef PTOK_CBMC
static ptok_status_t bpe_merge_linear_backtrack(
  ptok_encoder_t *enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  bool *out_ok
) {
  *out_ok = false;
  if (!ensure_encoder_scratch(enc, piece_len)) {
    return PTOK_ERR_OOM;
  }
  (void)ensure_lin_memo(enc);
  const ptok_lin_prefix_masks_t *masks = ptok_vocab_get_lin_masks(enc->vocab);
  return bpe_merge_linear_backtrack_into(
    enc->vocab, masks, enc->lin_memo, enc->pair_cache_gen, enc->cache_gen,
    enc->prev_idx, enc->cur_tok, enc->next_idx,
    piece, piece_len, out_tokens, out_cap, io_pos, out_ok);
}
#endif

/* ============================================================================
   Exact backtracking BPE for `PTOK_MODEL_BPE_BYTES` (the algorithm of github/rust-gems `bpe`).
   By `PtokBpeSpec.theorem_pair_verified_bpe_encode_piece`, a token sequence that spells the piece is its greedy
   BPE encoding when every adjacent pair is valid (the two tokens' bytes encode back to the same two tokens) and,
   for a single token, the token encodes to itself. This encoder searches for such a sequence:
   - at each position it takes the longest usable token from a byte trie, then shorter prefix tokens through
     `next_prefix` while the pair with the previous token is invalid;
   - when no candidate fits, it marks the position dead and retries the previous position with a shorter token.
   Pair validity is decided by walking the two tokens' canonical splits (`ptok_bt_valid_pair`) instead of
   encoding their bytes again, and is memoized per encoder. Text without spaces (Japanese, Chinese, Thai) makes
   long pieces, where this is several times faster than merging. ASCII pieces keep the merge paths above.
   ============================================================================ */

/* Marks a failed build so it is not retried; never dereferenced. */
static const uint32_t ptok_bt_unavailable_tag = 0U;
#define PTOK_BT_UNAVAILABLE ((void *)&ptok_bt_unavailable_tag)

void ptok_bt_tables_free(ptok_bt_tables_t *bt) {
  if (bt == NULL || (void *)bt == PTOK_BT_UNAVAILABLE) {
    return;
  }
  free(bt->split_left);
  free(bt->split_right);
  free(bt->next_prefix);
  free(bt->node_tok);
  free(bt->canon);
  free(bt->edges);
  free(bt->utf8_3_node);
  free(bt->utf8_3_best);
  free(bt->char_edges);
  free(bt->canon_filter);
  free(bt);
}

static inline uint32_t bt_mix32(uint64_t k) {
#ifdef PTOK_CBMC
  /* Any function of the key places entries correctly (the build and the lookups share it); CBMC gets one without
     a 64-bit multiplier, which made the encoder harness intractable. */
  return (uint32_t)(k ^ (k >> 32U) ^ (k >> 8U));
#else
  return (uint32_t)((k * 0x9E3779B97F4A7C15ULL) >> 32U);
#endif
}

/* Almost every pair the encoder looks up is not a canonical split, so a small filter in front of the pair table
   answers most lookups from one word (8 bytes per 6 pairs or so: 256 KiB for o200k_base, where the table has
   6 MiB). The build and the lookups share this hash, so a canonical split always has its three bits. */
static inline uint64_t bt_canon_filter_hash(uint64_t k) {
#ifdef PTOK_CBMC
  return k ^ (k >> 29U) ^ (k << 7U);
#else
  k *= 0xBF58476D1CE4E5B9ULL;
  k ^= k >> 31U;
  k *= 0x94D049BB133111EBULL;
  return k ^ (k >> 29U);
#endif
}

static inline uint64_t bt_canon_filter_bits(uint64_t h) {
  return (1ULL << (h & 63U)) | (1ULL << ((h >> 6U) & 63U)) | (1ULL << ((h >> 12U) & 63U));
}

static inline bool bt_canon_filter_has(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right) {
  uint64_t fh = bt_canon_filter_hash(((uint64_t)left << 32U) | (uint64_t)right);
  uint64_t bits = bt_canon_filter_bits(fh);
  return (bt->canon_filter[(uint32_t)(fh >> 32U) & bt->canon_filter_mask] & bits) == bits;
}

bool ptok_bt_canon_filter_may_contain(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right) {
  return bt_canon_filter_has(bt, left, right);
}

static uint32_t bt_canon_get(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right) {
  if (!bt_canon_filter_has(bt, left, right)) {
    return PTOK_RANK_NONE;
  }
  uint32_t h = bt_mix32(((uint64_t)left << 32U) | (uint64_t)right) & bt->canon_mask;
  for (;;) {
    const ptok_bt_pair_slot_t *s = &bt->canon[h];
    if (s->merged == PTOK_RANK_NONE) {
      return PTOK_RANK_NONE;
    }
    if (s->left == left && s->right == right) {
      return s->merged;
    }
    h = (h + 1U) & bt->canon_mask;
  }
}

/* Trie edges live in buckets of `PTOK_BT_EDGE_BUCKET` slots (32 bytes). A key goes to the first bucket with a
   free slot, starting at its home bucket, and slots are never removed, so a lookup can stop at the first bucket
   that has a free slot. One bucket is read per lookup almost always, which keeps misses (one ends every
   longest-match walk) as cheap as hits. */
#define PTOK_BT_EDGE_BUCKET 4U

static inline uint32_t bt_edge_home(uint32_t key, uint32_t edge_mask) {
  return (bt_mix32(key) & edge_mask) & ~(PTOK_BT_EDGE_BUCKET - 1U);
}

static inline uint32_t bt_edge_get(const ptok_bt_tables_t *bt, uint32_t node, uint8_t byte) {
  node &= PTOK_BT_NODE_MASK;
  if (node == 0U) {
    return bt->root_child[byte];
  }
  uint32_t key = node * 256U + (uint32_t)byte + 1U;
  uint32_t b = bt_edge_home(key, bt->edge_mask);
  for (;;) {
    const ptok_bt_edge_t *e = &bt->edges[b];
    uint32_t found = 0U;
    bool has_free = false;
    for (uint32_t k = 0U; k < PTOK_BT_EDGE_BUCKET; k++) {
      found |= (e[k].key == key) ? e[k].child : 0U;
      has_free |= (e[k].key == 0U);
    }
    if (found != 0U || has_free) {
      return found;
    }
    b = (b + PTOK_BT_EDGE_BUCKET) & bt->edge_mask;
  }
}

uint32_t ptok_bt_canonical_merge(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right) {
  return bt_canon_get(bt, left, right);
}

uint32_t ptok_bt_child(const ptok_bt_tables_t *bt, uint32_t node, uint8_t byte) {
  return bt_edge_get(bt, node, byte);
}

static void bt_edge_put(ptok_bt_edge_t *edges, uint32_t edge_mask, uint32_t key, uint32_t child) {
  uint32_t b = bt_edge_home(key, edge_mask);
  for (;;) {
    for (uint32_t k = 0U; k < PTOK_BT_EDGE_BUCKET; k++) {
      if (edges[b + k].key == 0U) {
        edges[b + k].key = key;
        edges[b + k].child = child;
        return;
      }
    }
    b = (b + PTOK_BT_EDGE_BUCKET) & edge_mask;
  }
}

/* True when `left` followed by `right` is how BPE encodes their concatenated bytes (github/rust-gems
   `is_valid_token_pair`). It descends the right spine of `left` and the left spine of `right` from the top,
   and fails as soon as two adjacent parts would merge into a token ranked below the merge that formed the part
   they belong to (`limit`; the `+ 1` on the right side lets an equal rank on the left win, as the leftmost pair
   does in BPE). */
bool ptok_bt_valid_pair(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right) {
  uint32_t limit = UINT32_MAX;
  for (;;) {
    uint32_t merged = bt_canon_get(bt, left, right);
    if (merged != PTOK_RANK_NONE && merged < limit) {
      return false;
    }
    if (left > right) {
      limit = left;
      left = bt->split_right[left];
      if (left == limit) {
        limit = right + 1U;
        right = bt->split_left[right];
        if (right + 1U == limit) {
          return true;
        }
      }
    } else {
      limit = right + 1U;
      right = bt->split_left[right];
      if (right + 1U == limit) {
        limit = left;
        left = bt->split_right[left];
        if (left == limit) {
          return true;
        }
      }
    }
  }
}

#if PTOK_BT_UTF8_TABLES
static inline bool bt_is_utf8_3(const uint8_t *p) {
  return (p[0] & 0xF0U) == 0xE0U && (p[1] & 0xC0U) == 0x80U && (p[2] & 0xC0U) == 0x80U;
}

static inline uint32_t bt_utf8_3_idx(const uint8_t *p) {
  return (((uint32_t)p[0] & 0x0FU) << 12U) | (((uint32_t)p[1] & 0x3FU) << 6U) | ((uint32_t)p[2] & 0x3FU);
}

/* Character edges live in buckets of two 16-byte slots, like the byte edges. */
static inline uint32_t bt_char_home(uint32_t node, uint32_t idx, uint32_t char_mask) {
  return (bt_mix32(((uint64_t)node << 16U) ^ (uint64_t)idx) & char_mask) & ~1U;
}

static inline const ptok_bt_char_edge_t *bt_char_get(const ptok_bt_tables_t *bt, uint32_t node, uint32_t idx) {
  uint32_t b = bt_char_home(node, idx, bt->char_mask);
  for (;;) {
    const ptok_bt_char_edge_t *e = &bt->char_edges[b];
    for (uint32_t k = 0U; k < 2U; k++) {
      if (e[k].node_plus1 == node + 1U && e[k].idx == idx) {
        return &e[k];
      }
    }
    if (e[0].node_plus1 == 0U || e[1].node_plus1 == 0U) {
      return NULL;
    }
    b = (b + 2U) & bt->char_mask;
  }
}

#endif

uint32_t ptok_bt_longest_prefix(const ptok_bt_tables_t *bt, const uint8_t *bytes, size_t len) {
  size_t i = 0U;
  uint32_t node = 0U;
  uint32_t best = PTOK_RANK_NONE;
#if PTOK_BT_UTF8_TABLES
  if (len >= 3U && bt_is_utf8_3(bytes)) {
    uint32_t idx = bt_utf8_3_idx(bytes);
    best = bt->utf8_3_best[idx];
    node = bt->utf8_3_node[idx];
    if (node == 0U) {
      return best;
    }
    i = 3U;
  }
#endif
  while (i < len) {
#if PTOK_BT_UTF8_TABLES
    /* A whole 3-byte character in one lookup when the trie has its full path; otherwise one byte at a time. The
       node's filter rules out most characters without a lookup. Without the character edge, the bytes of the
       character can only reach a token ending inside it, and with no such token below the node the walk ends. */
    if (len - i >= 3U && bt_is_utf8_3(bytes + i)) {
      uint32_t idx = bt_utf8_3_idx(bytes + i);
      if ((node & ptok_bt_char_filter_bit(idx)) != 0U) {
        const ptok_bt_char_edge_t *ce = bt_char_get(bt, node & PTOK_BT_NODE_MASK, idx);
        if (ce != NULL) {
          if (ce->best != PTOK_RANK_NONE) {
            best = ce->best;
          }
          node = ce->child;
          i += 3U;
          continue;
        }
      }
      if ((node & PTOK_BT_FLAG_PARTIAL) == 0U) {
        break;
      }
    }
#endif
    node = bt_edge_get(bt, node, bytes[i]);
    if (node == 0U) {
      break;
    }
    uint32_t t = bt->node_tok[node & PTOK_BT_NODE_MASK];
    if (t != PTOK_RANK_NONE) {
      best = t;
    }
    i++;
  }
  return best;
}

/* Greedy BPE of one token's bytes, reporting the last merge: `*out_single` is true when the bytes end as the one
   token `want`, and then `(*out_left, *out_right)` is the pair merged last. `tok` and `rk` hold `len` entries. */
static void bt_last_merge(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t want,
  uint32_t *tok,
  uint32_t *rk,
  bool *out_single,
  uint32_t *out_left,
  uint32_t *out_right
) {
  *out_single = false;
  *out_left = PTOK_RANK_NONE;
  *out_right = PTOK_RANK_NONE;
  /* Byte offsets of each current token, so a pair's bytes are `bytes[starts[i] .. starts[i + 2])`. */
  size_t count = len;
  for (size_t i = 0U; i < len; i++) {
    tok[i] = vocab->byte_to_rank[bytes[i]];
    rk[i] = (uint32_t)i; /* reused below as start offsets */
  }
  uint32_t *starts = rk;
  uint32_t last_l = PTOK_RANK_NONE, last_r = PTOK_RANK_NONE;
  while (count >= 2U) {
    size_t best = 0U;
    uint32_t best_rank = PTOK_RANK_NONE;
    for (size_t i = 0U; i + 1U < count; i++) {
      size_t s = (size_t)starts[i];
      size_t e = (i + 2U < count) ? (size_t)starts[i + 2U] : len;
      uint32_t r = ptok_vocab_lookup_bytes(vocab, bytes + s, e - s);
      if (r < best_rank) {
        best_rank = r;
        best = i;
      }
    }
    if (best_rank == PTOK_RANK_NONE) {
      break;
    }
    last_l = tok[best];
    last_r = tok[best + 1U];
    tok[best] = best_rank;
    for (size_t k = best + 1U; k + 1U < count; k++) {
      tok[k] = tok[k + 1U];
      starts[k] = starts[k + 1U];
    }
    count--;
  }
  if (count == 1U && tok[0] == want) {
    *out_single = true;
    *out_left = last_l;
    *out_right = last_r;
  }
}

static ptok_bt_tables_t *bt_build_tables(const ptok_vocab_t *vocab) {
  if (vocab->model_kind != PTOK_MODEL_BPE_BYTES || vocab->id_table == NULL || vocab->byte_to_rank == NULL ||
      vocab->max_token_id >= 0x7FFFFFFFU || vocab->max_token_bytes == 0U) {
    return NULL;
  }
  for (uint32_t b = 0U; b < 256U; b++) {
    if (vocab->byte_to_rank[b] == PTOK_RANK_NONE) {
      return NULL;
    }
  }
  ptok_bt_tables_t *bt = (ptok_bt_tables_t *)calloc(1U, sizeof(ptok_bt_tables_t));
  if (bt == NULL) {
    return NULL;
  }
  uint32_t n_ids = vocab->max_token_id + 1U;
  bt->n_ids = n_ids;
  size_t mtb = (size_t)vocab->max_token_bytes;
  bt->split_left = (uint32_t *)malloc((size_t)n_ids * sizeof(uint32_t));
  bt->split_right = (uint32_t *)malloc((size_t)n_ids * sizeof(uint32_t));
  bt->next_prefix = (uint32_t *)malloc((size_t)n_ids * sizeof(uint32_t));
#if PTOK_BT_UTF8_TABLES
  bt->utf8_3_node = (uint32_t *)calloc(65536U, sizeof(uint32_t));
  bt->utf8_3_best = (uint32_t *)malloc(65536U * sizeof(uint32_t));
  bool utf8_ok = bt->utf8_3_node != NULL && bt->utf8_3_best != NULL;
#else
  bool utf8_ok = true;
#endif
  uint8_t *usable = (uint8_t *)calloc((size_t)n_ids, 1U);
  uint32_t *tok = (uint32_t *)malloc(mtb * sizeof(uint32_t));
  uint32_t *rk = (uint32_t *)malloc(mtb * sizeof(uint32_t));
  bool ok = bt->split_left != NULL && bt->split_right != NULL && bt->next_prefix != NULL && utf8_ok &&
            usable != NULL && tok != NULL && rk != NULL;

  /* 1. Usable tokens and canonical splits. */
  uint32_t n_split = 0U;
  for (uint32_t id = 0U; ok && id < n_ids; id++) {
    bt->split_left[id] = id;
    bt->split_right[id] = id;
    bt->next_prefix[id] = PTOK_RANK_NONE;
    uint32_t off = vocab->id_table[id].off;
    uint32_t len = vocab->id_table[id].len;
    if (off == PTOK_RANK_NONE || len == 0U || (size_t)len > mtb) {
      continue;
    }
    if (len == 1U) {
      usable[id] = (vocab->byte_to_rank[vocab->blob[off]] == id) ? 1U : 0U;
      continue;
    }
    bool single = false;
    uint32_t l = PTOK_RANK_NONE, r = PTOK_RANK_NONE;
    bt_last_merge(vocab, vocab->blob + off, (size_t)len, id, tok, rk, &single, &l, &r);
    if (single) {
      usable[id] = 1U;
      bt->split_left[id] = l;
      bt->split_right[id] = r;
      n_split++;
      /* `ptok_bt_valid_pair` uses a token's rank as the limit for the merges inside its parts, which holds only
         when the token ranks above both parts of its last merge. A vocabulary that ranks a token below one of
         its parts (tiktoken accepts it: the merge just happens later) gets no tables, and every piece takes the
         merge paths. */
      /* A part is a shorter token, so it never equals `id`: `>` and `>=` agree here. */
      if (l >= id || r >= id) { // tmt:ignore[comparison-boundary]
        ok = false;
      }
    }
  }

  /* 2. Canonical pair table at load factor <= 1/2, and its filter with at least 8 words per 48 pairs (10 bits a
     pair or more). */
  if (ok) {
    uint32_t cap = 16U;
    while (cap < 2U * n_split + 2U) {
      cap *= 2U;
    }
    uint32_t words = 1U;
    while (words * 6U < n_split) {
      words *= 2U;
    }
    bt->canon = (ptok_bt_pair_slot_t *)malloc((size_t)cap * sizeof(ptok_bt_pair_slot_t));
    bt->canon_filter = (uint64_t *)calloc((size_t)words, sizeof(uint64_t));
    ok = bt->canon != NULL && bt->canon_filter != NULL;
    if (ok) {
      bt->canon_filter_mask = words - 1U;
      bt->canon_mask = cap - 1U;
      for (uint32_t i = 0U; i < cap; i++) {
        bt->canon[i].merged = PTOK_RANK_NONE;
      }
      for (uint32_t id = 0U; id < n_ids; id++) {
        if (usable[id] == 0U || bt->split_left[id] == id) {
          continue;
        }
        uint32_t h = bt_mix32(((uint64_t)bt->split_left[id] << 32U) | (uint64_t)bt->split_right[id]) & bt->canon_mask;
        while (bt->canon[h].merged != PTOK_RANK_NONE) {
          h = (h + 1U) & bt->canon_mask;
        }
        bt->canon[h].left = bt->split_left[id];
        bt->canon[h].right = bt->split_right[id];
        bt->canon[h].merged = id;
        uint64_t fh = bt_canon_filter_hash(((uint64_t)bt->split_left[id] << 32U) | (uint64_t)bt->split_right[id]);
        bt->canon_filter[(uint32_t)(fh >> 32U) & bt->canon_filter_mask] |= bt_canon_filter_bits(fh);
      }
    }
  }

  /* 3. Byte trie of usable tokens. The edge table doubles when it passes half full. */
  uint32_t node_cap = PTOK_BT_EDGE_INIT_CAP;
  if (ok) {
    bt->node_tok = (uint32_t *)malloc((size_t)node_cap * sizeof(uint32_t));
    bt->edge_mask = PTOK_BT_EDGE_INIT_CAP - 1U;
    bt->edges = (ptok_bt_edge_t *)calloc(PTOK_BT_EDGE_INIT_CAP, sizeof(ptok_bt_edge_t));
    ok = bt->node_tok != NULL && bt->edges != NULL;
    if (ok) {
      bt->n_nodes = 1U;
      bt->node_tok[0] = PTOK_RANK_NONE;
    }
  }
  for (uint32_t id = 0U; ok && id < n_ids; id++) {
    if (usable[id] == 0U) {
      continue;
    }
    const uint8_t *b = vocab->blob + vocab->id_table[id].off;
    uint32_t len = vocab->id_table[id].len;
    uint32_t node = 0U;
    for (uint32_t i = 0U; ok && i < len; i++) {
      uint32_t child = bt_edge_get(bt, node, b[i]);
      if (child == 0U) {
        if (bt->n_nodes >= PTOK_BT_MAX_NODES) {
          ok = false;
          break;
        }
        if (bt->n_nodes == node_cap) {
          uint32_t *grown = (uint32_t *)realloc(bt->node_tok, (size_t)node_cap * 2U * sizeof(uint32_t));
          if (grown == NULL) {
            ok = false;
            break;
          }
          bt->node_tok = grown;
          node_cap *= 2U;
        }
        child = bt->n_nodes++;
        bt->node_tok[child] = PTOK_RANK_NONE;
        if (node == 0U) {
          bt->root_child[b[i]] = child;
        } else {
          uint32_t used_edges = bt->n_nodes - 1U; /* upper bound on the edges in the table */
          if (2U * used_edges > bt->edge_mask + 1U) {
            uint32_t new_cap = (bt->edge_mask + 1U) * 2U;
            ptok_bt_edge_t *ne = (ptok_bt_edge_t *)calloc((size_t)new_cap, sizeof(ptok_bt_edge_t));
            if (ne == NULL) {
              ok = false;
              break;
            }
            for (uint32_t k = 0U; k <= bt->edge_mask; k++) {
              if (bt->edges[k].key != 0U) {
                bt_edge_put(ne, new_cap - 1U, bt->edges[k].key, bt->edges[k].child);
              }
            }
            free(bt->edges);
            bt->edges = ne;
            bt->edge_mask = new_cap - 1U;
          }
          bt_edge_put(bt->edges, bt->edge_mask, node * 256U + (uint32_t)b[i] + 1U, child);
        }
      }
      node = child;
    }
    if (ok) {
      bt->node_tok[node] = id;
    }
  }

  /* 4. Next shorter prefix of each usable token, and the 3-byte UTF-8 table. */
  for (uint32_t id = 0U; ok && id < n_ids; id++) {
    uint32_t len = vocab->id_table[id].len;
    if (usable[id] == 0U || len < 2U) {
      continue;
    }
    const uint8_t *b = vocab->blob + vocab->id_table[id].off;
    uint32_t node = 0U;
    for (uint32_t i = 0U; i + 1U < len; i++) {
      node = bt_edge_get(bt, node, b[i]);
      if (bt->node_tok[node] != PTOK_RANK_NONE) {
        bt->next_prefix[id] = bt->node_tok[node];
      }
    }
  }
#if PTOK_BT_UTF8_TABLES
  for (uint32_t b0 = 0xE0U; ok && b0 <= 0xEFU; b0++) {
    for (uint32_t b1 = 0x80U; b1 <= 0xBFU; b1++) {
      for (uint32_t b2 = 0x80U; b2 <= 0xBFU; b2++) {
        uint32_t idx = ((b0 & 0x0FU) << 12U) | ((b1 & 0x3FU) << 6U) | (b2 & 0x3FU);
        uint32_t n1 = bt->root_child[b0];
        uint32_t best = bt->node_tok[n1];
        uint32_t n2 = bt_edge_get(bt, n1, (uint8_t)b1);
        uint32_t n3 = 0U;
        if (n2 != 0U) {
          if (bt->node_tok[n2] != PTOK_RANK_NONE) {
            best = bt->node_tok[n2];
          }
          n3 = bt_edge_get(bt, n2, (uint8_t)b2);
          if (n3 != 0U && bt->node_tok[n3] != PTOK_RANK_NONE) {
            best = bt->node_tok[n3];
          }
        }
        bt->utf8_3_node[idx] = n3;
        bt->utf8_3_best[idx] = best;
      }
    }
  }

  /* 5. Character edges: every non-root node with a full 3-byte UTF-8 path below it. Counted first, then placed
     at load factor <= 1/2. The second pass also collects each node's walk flags. */
  uint32_t *flags = NULL;
  if (ok) {
    flags = (uint32_t *)calloc(bt->n_nodes, sizeof(uint32_t));
    ok = flags != NULL;
  }
  for (int pass = 0; ok && pass < 2; pass++) {
    uint32_t count = 0U;
    for (uint32_t k = 0U; k <= bt->edge_mask; k++) {
      uint32_t key = bt->edges[k].key;
      if (key == 0U || ((key - 1U) & 0xF0U) != 0xE0U) {
        continue;
      }
      uint32_t parent = (key - 1U) >> 8U;
      uint32_t b0 = (key - 1U) & 0xFFU;
      uint32_t n1 = bt->edges[k].child;
      if (bt->node_tok[n1] != PTOK_RANK_NONE) {
        flags[parent] |= PTOK_BT_FLAG_PARTIAL;
      }
      for (uint32_t b1 = 0x80U; b1 <= 0xBFU; b1++) {
        uint32_t n2 = bt_edge_get(bt, n1, (uint8_t)b1);
        if (n2 == 0U) {
          continue;
        }
        if (bt->node_tok[n2] != PTOK_RANK_NONE) {
          flags[parent] |= PTOK_BT_FLAG_PARTIAL;
        }
        for (uint32_t b2 = 0x80U; b2 <= 0xBFU; b2++) {
          uint32_t n3 = bt_edge_get(bt, n2, (uint8_t)b2);
          if (n3 == 0U) {
            continue;
          }
          count++;
          if (pass == 1) {
            uint32_t best = bt->node_tok[n3];
            if (best == PTOK_RANK_NONE) {
              best = (bt->node_tok[n2] != PTOK_RANK_NONE) ? bt->node_tok[n2] : bt->node_tok[n1];
            }
            uint32_t idx = ((b0 & 0x0FU) << 12U) | ((b1 & 0x3FU) << 6U) | (b2 & 0x3FU);
            uint32_t b = bt_char_home(parent, idx, bt->char_mask);
            for (;;) {
              if (bt->char_edges[b].node_plus1 == 0U) {
                break;
              }
              if (bt->char_edges[b + 1U].node_plus1 == 0U) {
                b++;
                break;
              }
              b = (b + 2U) & bt->char_mask;
            }
            flags[parent] |= ptok_bt_char_filter_bit(idx);
            bt->char_edges[b].node_plus1 = parent + 1U;
            bt->char_edges[b].idx = idx;
            bt->char_edges[b].child = n3;
            bt->char_edges[b].best = best;
          }
        }
      }
    }
    if (pass == 0) {
      uint32_t cap = 16U;
      while (cap < 2U * count + 2U) {
        cap *= 2U;
      }
      bt->char_edges = (ptok_bt_char_edge_t *)calloc((size_t)cap, sizeof(ptok_bt_char_edge_t));
      ok = bt->char_edges != NULL;
      bt->char_mask = cap - 1U;
    }
  }

  /* 6. Every stored node value carries the flags of its node. */
  if (ok) {
    for (uint32_t b = 0U; b < 256U; b++) {
      bt->root_child[b] |= flags[bt->root_child[b]];
    }
    for (uint32_t k = 0U; k <= bt->edge_mask; k++) {
      if (bt->edges[k].key != 0U) {
        bt->edges[k].child |= flags[bt->edges[k].child];
      }
    }
    for (uint32_t idx = 0U; idx < 65536U; idx++) {
      bt->utf8_3_node[idx] |= flags[bt->utf8_3_node[idx]];
    }
    for (uint32_t k = 0U; k <= bt->char_mask; k++) {
      if (bt->char_edges[k].node_plus1 != 0U) {
        bt->char_edges[k].child |= flags[bt->char_edges[k].child];
      }
    }
  }
  free(flags);
#endif

  free(usable);
  free(tok);
  free(rk);
  if (!ok) {
    ptok_bt_tables_free(bt);
    return NULL;
  }
  return bt;
}

const ptok_bt_tables_t *ptok_vocab_get_bt_tables(const ptok_vocab_t *vocab) {
  if (vocab == NULL) {
    return NULL;
  }
#ifdef PTOK_CBMC
  if (vocab->lazy_bt_tables == NULL) {
    ptok_bt_tables_t *built = bt_build_tables(vocab);
    ((ptok_vocab_t *)vocab)->lazy_bt_tables = (built != NULL) ? (void *)built : PTOK_BT_UNAVAILABLE;
  }
  void *cur = vocab->lazy_bt_tables;
#else
  void *cur = ptok_atomic_ptr_load_acq(&vocab->lazy_bt_tables);
  if (cur == NULL) {
    ptok_bt_tables_t *built = bt_build_tables(vocab);
    void *mine = (built != NULL) ? (void *)built : PTOK_BT_UNAVAILABLE;
    void *actual = NULL;
    ptok_vocab_t *mut_v = (ptok_vocab_t *)vocab;
    if (ptok_atomic_ptr_cas_null(&mut_v->lazy_bt_tables, mine, &actual)) {
      cur = mine;
    } else {
      ptok_bt_tables_free(built); /* another thread published first */
      cur = actual;
    }
  }
#endif
  return (cur == PTOK_BT_UNAVAILABLE) ? NULL : (const ptok_bt_tables_t *)cur;
}

static inline bool bt_valid_pair_memo(const ptok_bt_tables_t *bt, uint64_t *memo, uint32_t left, uint32_t right) {
  if (memo == NULL) {
    return ptok_bt_valid_pair(bt, left, right);
  }
  /* IDs are below 2^31, so the key fits in 62 bits; bit 1 marks a filled slot and bit 0 holds the answer. */
  uint64_t key = ((uint64_t)left << 31U) | (uint64_t)right;
  size_t h = (size_t)((key * 0x9E3779B97F4A7C15ULL) >> (64U - PTOK_BT_MEMO_BITS));
  uint64_t e = memo[h];
  if ((e & 2U) != 0U && (e >> 2U) == key) {
    return (e & 1U) != 0U;
  }
  bool valid = ptok_bt_valid_pair(bt, left, right);
  memo[h] = (key << 2U) | 2U | (valid ? 1U : 0U);
  return valid;
}

ptok_status_t ptok_bt_encode_piece(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  bool *out_used
) {
  *out_used = false;
  if (piece_len == 0U) {
    *out_used = true;
    return PTOK_OK;
  }
  const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(vocab);
  if (bt == NULL) {
    return PTOK_OK;
  }

  /* `stack` holds the chosen tokens; `dead[p]` marks a position from which the rest cannot be encoded. */
  enum { BT_STACK_BYTES = PTOK_BT_STACK_BYTES };
  uint32_t stack_buf[BT_STACK_BYTES];
  uint8_t dead_buf[BT_STACK_BYTES];
  uint32_t *stack = stack_buf;
  uint8_t *dead = dead_buf;
  uint32_t *heap_stack = NULL;
  uint8_t *heap_dead = NULL;
  uint64_t *memo = NULL;
  if (opt_enc != NULL) {
    if (opt_enc->bt_memo == NULL) {
      opt_enc->bt_memo = (uint64_t *)calloc((size_t)1U << PTOK_BT_MEMO_BITS, sizeof(uint64_t));
    }
    memo = opt_enc->bt_memo;
  }
  if (piece_len > (size_t)BT_STACK_BYTES) {
    if (opt_enc != NULL && ensure_encoder_scratch(opt_enc, piece_len)) {
      stack = opt_enc->cur_tok;
      dead = opt_enc->alive;
    } else {
      heap_stack = (uint32_t *)malloc(piece_len * sizeof(uint32_t));
      heap_dead = (uint8_t *)malloc(piece_len);
      if (heap_stack == NULL || heap_dead == NULL) {
        free(heap_stack);
        free(heap_dead);
        return PTOK_OK; /* the caller falls back to merging */
      }
      stack = heap_stack;
      dead = heap_dead;
    }
  }
  memset(dead, 0, piece_len);

  size_t depth = 0U;
  size_t pos = 0U;
  uint32_t next = ptok_bt_longest_prefix(bt, piece, piece_len);
  bool failed = false;
  while (next != PTOK_RANK_NONE) {
    uint32_t cand = next;
    uint32_t last = (depth > 0U) ? stack[depth - 1U] : PTOK_RANK_NONE;
    for (;;) {
      size_t end = pos + (size_t)vocab->id_table[cand].len;
      if ((end == piece_len || dead[end] == 0U) &&
          (last == PTOK_RANK_NONE || bt_valid_pair_memo(bt, memo, last, cand))) {
        stack[depth++] = cand;
        pos = end;
        next = (pos < piece_len) ? ptok_bt_longest_prefix(bt, piece + pos, piece_len - pos) : PTOK_RANK_NONE;
        break;
      }
      uint32_t shorter = bt->next_prefix[cand];
      if (shorter != PTOK_RANK_NONE) {
        cand = shorter;
        continue;
      }
      /* Nothing fits here: give up this position and retry the previous one with a shorter token. */
      dead[pos] = 1U;
      if (depth == 0U) {
        failed = true;
        next = PTOK_RANK_NONE;
        break;
      }
      depth--;
      pos -= (size_t)vocab->id_table[last].len;
      next = last; /* its end is now dead, so the loop moves on to its shorter prefixes */
      break;
    }
  }
  ptok_status_t st = PTOK_OK;
  if (!failed && pos == piece_len) {
    size_t wp = *io_pos;
    size_t next_wp = 0U;
    if (!checked_add_sz(wp, depth, &next_wp)) {
      st = PTOK_ERR_BUFFER_TOO_SMALL;
    } else {
      if (next_wp <= out_cap && out_tokens != NULL) {
        /* A loop rather than memcpy: CBMC 6.11's memcpy model dropped this symbolic-length copy into a uint32_t
           array (the harness saw the buffer unchanged); clang emits memcpy for the loop anyway. */
        for (size_t i = 0U; i < depth; i++) {
          out_tokens[wp + i] = stack[i];
        }
      }
      *io_pos = next_wp;
      *out_used = true;
    }
  }
  free(heap_stack);
  free(heap_dead);
  return st;
}

ptok_status_t ptok_bpe_merge_reference(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (piece_len == 0U) {
    return PTOK_OK;
  }
  if (piece_len <= PTOK_SMALL_BPE_MAX) {
    return bpe_merge_small_stack_cached(vocab, piece, piece_len, out_tokens, out_cap, io_pos, NULL, 0U, 0U);
  }
  ptok_encoder_t tmp_enc;
  memset(&tmp_enc, 0, sizeof(tmp_enc));
  tmp_enc.vocab = vocab;
  tmp_enc.cache_gen = 1U;
  tmp_enc.pair_cache_gen = 1U;
  ptok_status_t st = bpe_merge_large_heap(&tmp_enc, piece, piece_len, out_tokens, out_cap, io_pos);
  free(tmp_enc.alive);
  free(tmp_enc.prev_idx);
  free(tmp_enc.next_idx);
  free(tmp_enc.cur_tok);
  free(tmp_enc.heap);
  return st;
}

#ifndef PTOK_CBMC
static inline uint64_t large_piece_fp64(const uint8_t *piece, size_t piece_len) {
  uint64_t w0 = 0ULL, wm = 0ULL, we = 0ULL;
  memcpy(&w0, piece, 8U);
  memcpy(&wm, piece + (piece_len >> 1U), 8U);
  memcpy(&we, piece + (piece_len - 8U), 8U);
  uint64_t h = (uint64_t)piece_len * 0x9E3779B97F4A7C15ULL;
  h ^= w0 * 0xBF58476D1CE4E5B9ULL;
  h ^= wm * 0x94D049BB133111EBULL;
  h ^= we;
  return h ^ (h >> 29U);
}

static bool large_cache_lookup(
  ptok_encoder_t *enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  ptok_status_t *out_status,
  bool whole_input_only
) {
  if (enc == NULL || piece_len <= PTOK_PIECE_CACHE_MAX_KEY || piece_len > PTOK_LARGE_CACHE_MAX_KEY ||
      (!whole_input_only && piece_in_ring(enc, piece_len))) {
    return false;
  }
  uint32_t cgen = enc->cache_gen;
  uint64_t fp = large_piece_fp64(piece, piece_len);
  for (size_t s = 0U; s < PTOK_LARGE_CACHE_SLOTS; s++) {
    const ptok_large_piece_slot_t *sl = &enc->large_cache[s];
    if (sl->gen == cgen && (size_t)sl->key_len == piece_len && sl->hash64 == fp &&
        sl->key != NULL && (!whole_input_only || sl->whole_input) &&
        memcmp(sl->key, piece, piece_len) == 0) {
      size_t nt = (size_t)sl->n_toks;
      size_t wp = *io_pos;
      size_t next_wp = 0U;
      if (!checked_add_sz(wp, nt, &next_wp)) {
        *out_status = PTOK_ERR_BUFFER_TOO_SMALL;
        return true;
      }
      if (next_wp <= out_cap && out_tokens != NULL && nt > 0U) {
        memcpy(out_tokens + wp, sl->toks, nt * sizeof(uint32_t));
      }
      *io_pos = next_wp;
      *out_status = PTOK_OK;
      return true;
    }
  }
  return false;
}

static void large_cache_store(
  ptok_encoder_t *enc,
  const uint8_t *piece,
  size_t piece_len,
  const uint32_t *out_tokens,
  size_t out_cap,
  size_t start_wp,
  size_t end_wp,
  bool whole_input
) {
  if (enc == NULL || out_tokens == NULL || end_wp > out_cap || end_wp < start_wp ||
      piece_len <= PTOK_PIECE_CACHE_MAX_KEY || piece_len > PTOK_LARGE_CACHE_MAX_KEY ||
      (!whole_input && piece_in_ring(enc, piece_len))) {
    return;
  }
  size_t nt = end_wp - start_wp;
  size_t need_bytes = piece_len + nt * sizeof(uint32_t);
  if (need_bytes > PTOK_LARGE_CACHE_MAX_TOTAL_BYTES) {
    return;
  }
  uint32_t idx = PTOK_LARGE_CACHE_SLOTS;
  for (uint32_t s = 0U; s < PTOK_LARGE_CACHE_SLOTS; s++) {
    if (enc->large_cache[s].gen != enc->cache_gen) {
      idx = s;
      break;
    }
  }
  if (idx == PTOK_LARGE_CACHE_SLOTS) {
    idx = enc->large_cache_hand & (PTOK_LARGE_CACHE_SLOTS - 1U);
    enc->large_cache_hand++;
  }
  ptok_large_piece_slot_t *sl = &enc->large_cache[idx];

  /* Evict slot buffers if needed to stay strictly within 2 MiB per encoder */
  size_t sl_old_bytes = (size_t)sl->cap_bytes + (size_t)sl->cap_toks * sizeof(uint32_t);
  size_t base_alloc = enc->large_cache_alloc_bytes >= sl_old_bytes
    ? (enc->large_cache_alloc_bytes - sl_old_bytes)
    : 0U;
  size_t retained_k = piece_len > (size_t)sl->cap_bytes ? piece_len : (size_t)sl->cap_bytes;
  size_t retained_t = nt > (size_t)sl->cap_toks ? nt : (size_t)sl->cap_toks;
  if ((size_t)sl->cap_bytes > piece_len * 2U ||
      base_alloc + retained_k + retained_t * sizeof(uint32_t) > PTOK_LARGE_CACHE_MAX_TOTAL_BYTES) {
    free(sl->key);
    free(sl->toks);
    memset(sl, 0, sizeof(*sl));
    enc->large_cache_alloc_bytes = base_alloc;
  }
  for (uint32_t step = 1U;
       base_alloc + need_bytes > PTOK_LARGE_CACHE_MAX_TOTAL_BYTES && step < PTOK_LARGE_CACHE_SLOTS;
       step++) {
    ptok_large_piece_slot_t *ev = &enc->large_cache[(idx + step) & (PTOK_LARGE_CACHE_SLOTS - 1U)];
    size_t ev_bytes = (size_t)ev->cap_bytes + (size_t)ev->cap_toks * sizeof(uint32_t);
    free(ev->key);
    free(ev->toks);
    memset(ev, 0, sizeof(*ev));
    base_alloc = base_alloc >= ev_bytes ? (base_alloc - ev_bytes) : 0U;
  }
  enc->large_cache_alloc_bytes =
    base_alloc + (size_t)sl->cap_bytes + (size_t)sl->cap_toks * sizeof(uint32_t);
  if (base_alloc + need_bytes > PTOK_LARGE_CACHE_MAX_TOTAL_BYTES) {
    return;
  }

  uint8_t *nk = sl->key;
  uint32_t nk_cap = sl->cap_bytes;
  if (piece_len > (size_t)nk_cap) {
    uint8_t *tmp = (uint8_t *)realloc(nk, piece_len);
    if (tmp == NULL) {
      return;
    }
    nk = tmp;
    nk_cap = (uint32_t)piece_len;
  }
  uint32_t *ntoks = sl->toks;
  uint32_t ntoks_cap = sl->cap_toks;
  if (nt > (size_t)ntoks_cap) {
    uint32_t *tmp = (uint32_t *)realloc(ntoks, (nt == 0U ? 1U : nt) * sizeof(uint32_t));
    if (tmp == NULL) {
      sl->key = nk;
      sl->cap_bytes = nk_cap;
      enc->large_cache_alloc_bytes = base_alloc + (size_t)nk_cap + (size_t)ntoks_cap * sizeof(uint32_t);
      return;
    }
    ntoks = tmp;
    ntoks_cap = (uint32_t)nt;
  }

  sl->key = nk;
  sl->cap_bytes = nk_cap;
  sl->toks = ntoks;
  sl->cap_toks = ntoks_cap;
  enc->large_cache_alloc_bytes = base_alloc + (size_t)nk_cap + (size_t)ntoks_cap * sizeof(uint32_t);

  memcpy(sl->key, piece, piece_len);
  if (nt > 0U) {
    memcpy(sl->toks, out_tokens + start_wp, nt * sizeof(uint32_t));
  }
  sl->hash64 = large_piece_fp64(piece, piece_len);
  sl->key_len = (uint32_t)piece_len;
  sl->n_toks = (uint32_t)nt;
  sl->whole_input = whole_input;
  sl->gen = enc->cache_gen;
}
#endif

static uint32_t lookup_bpe_initial_sym(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  bool is_first,
  bool is_last
) {
  size_t pfx = (!is_first && vocab->cont_prefix_len > 0U) ? (size_t)vocab->cont_prefix_len : 0U;
  size_t sfx = (is_last && vocab->end_suffix_len > 0U) ? (size_t)vocab->end_suffix_len : 0U;
  if (pfx == 0U && sfx == 0U) {
    if (vocab->is_byte_level && len == 1U) {
      return vocab->byte_to_rank[bytes[0]];
    }
    return ptok_vocab_lookup_bytes(vocab, bytes, len);
  }
  uint8_t buf[64];
  size_t tot = pfx + len + sfx;
  if (tot > sizeof(buf) || tot > (size_t)vocab->max_token_bytes) {
    return PTOK_RANK_NONE;
  }
  if (pfx > 0U) {
    memcpy(buf, vocab->cont_prefix, pfx);
  }
  memcpy(buf + pfx, bytes, len);
  if (sfx > 0U) {
    memcpy(buf + pfx + len, vocab->end_suffix, sfx);
  }
  uint32_t h32 = ptok_hash_bytes32(buf, tot);
  return ptok_vocab_lookup_surface_prehashed(vocab, buf, tot, h32);
}

/* Phase 2: Explicit `(left_id, right_id) -> (rank, merged_id)` BPE for HuggingFace `tokenizer.json`
   (`PTOK_MODEL_BPE_PAIRS`, supporting both `ByteLevel` byte-initial and `Metaspace`/char-initial models,
   plus `continuing_subword_prefix` and `end_of_word_suffix`) */
static size_t bpe_pairs_init_symbols(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_syms
) {
  bool has_affix = (vocab->cont_prefix_len > 0U || vocab->end_suffix_len > 0U);
  if (vocab->is_byte_level) {
    size_t out_n = 0U;
    bool prev_unk = false;
    for (size_t i = 0U; i < piece_len; i++) {
      uint32_t tid = has_affix
        ? lookup_bpe_initial_sym(vocab, piece + i, 1U, i == 0U, i + 1U == piece_len)
        : vocab->byte_to_rank[piece[i]];
      if (tid != PTOK_RANK_NONE) {
        out_syms[out_n++] = tid;
        prev_unk = false;
      } else if (vocab->unk_id != PTOK_RANK_NONE) {
        if (!prev_unk || !vocab->fuse_unk) {
          out_syms[out_n++] = vocab->unk_id;
        }
        prev_unk = true;
      }
    }
    return out_n;
  }

  size_t count = 0U;
  size_t pos = 0U;
  bool has_pending_unk = false;
  bool is_first_cp = true;
  while (pos < piece_len) {
    uint32_t cp = 0U;
    uint8_t cat = 0U;
    uint8_t st = ptok_utf8_cat_step(piece, piece_len, pos, &cp, &cat);
    if (st > 0U) {
      bool is_last_cp = (pos + (size_t)st == piece_len);
      uint32_t cid = has_affix
        ? lookup_bpe_initial_sym(vocab, piece + pos, (size_t)st, is_first_cp, is_last_cp)
        : ptok_vocab_lookup_bytes(vocab, piece + pos, (size_t)st);
      is_first_cp = false;
      if (cid != PTOK_RANK_NONE) {
        if (has_pending_unk) {
          out_syms[count++] = vocab->unk_id;
          has_pending_unk = false;
        }
        out_syms[count++] = cid;
        pos += (size_t)st;
        continue;
      }
      if (vocab->has_byte_fallback) {
        bool all_bf = true;
        for (uint8_t k = 0U; k < st; k++) {
          if (vocab->byte_to_rank[piece[pos + (size_t)k]] == PTOK_RANK_NONE) {
            all_bf = false;
            break;
          }
        }
        if (all_bf) {
          for (uint8_t k = 0U; k < st; k++) {
            out_syms[count++] = vocab->byte_to_rank[piece[pos + (size_t)k]];
          }
          pos += (size_t)st;
          continue;
        }
      }
      if (vocab->unk_id != PTOK_RANK_NONE) {
        if (has_pending_unk && !vocab->fuse_unk) {
          out_syms[count++] = vocab->unk_id;
        }
        has_pending_unk = true;
      }
      pos += (size_t)st;
    } else {
      is_first_cp = false;
      if (vocab->has_byte_fallback && vocab->byte_to_rank[piece[pos]] != PTOK_RANK_NONE) {
        out_syms[count++] = vocab->byte_to_rank[piece[pos]];
      } else if (vocab->unk_id != PTOK_RANK_NONE) {
        if (has_pending_unk && !vocab->fuse_unk) {
          out_syms[count++] = vocab->unk_id;
        }
        has_pending_unk = true;
      }
      pos += 1U;
    }
  }
  if (has_pending_unk) {
    out_syms[count++] = vocab->unk_id;
  }
  return count;
}

static ptok_status_t bpe_pairs_merge_syms_heap(
  const ptok_vocab_t *vocab,
  uint8_t *alive,
  uint32_t *prev_idx,
  uint32_t *next_idx,
  uint32_t *cur_tok,
  ptok_heap_node_t *heap,
  size_t n_syms,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  uint32_t n = (uint32_t)n_syms;
  size_t heap_len = 0U;

  for (uint32_t i = 0U; i < n; i++) {
    alive[i] = 1U;
    prev_idx[i] = i == 0U ? PTOK_RANK_NONE : (i - 1U);
    next_idx[i] = i + 1U;
  }
  for (uint32_t i = 0U; i + 1U < n; i++) {
    uint32_t r = PTOK_RANK_NONE, mid = 0U;
    if (ptok_vocab_lookup_pair_merge(vocab, cur_tok[i], cur_tok[i + 1U], &r, &mid)) {
      ptok_heap_node_t node = {pack_heap_key(r, i), i + 1U, i + 2U};
      heap[heap_len++] = node;
    }
  }
  heap4_build_floyd(heap, heap_len);

  while (heap_len > 0U) {
    ptok_heap_node_t top = heap4_pop(heap, &heap_len);
    uint32_t i = (uint32_t)top.key;
    if (!ptok_bpe_heap_entry_is_valid(alive, next_idx, n, i, top.right, top.right_end)) {
      continue;
    }
    uint32_t j = top.right;
    uint32_t after_j = top.right_end;
    uint32_t check_r = PTOK_RANK_NONE, merged_id = 0U;
    if (!ptok_vocab_lookup_pair_merge(vocab, cur_tok[i], cur_tok[j], &check_r, &merged_id)) {
      continue;
    }

    alive[j] = 0U;
    next_idx[i] = after_j;
    cur_tok[i] = merged_id;
    if (after_j < n) {
      prev_idx[after_j] = i;
    }

    uint32_t p = prev_idx[i];
    if (p != PTOK_RANK_NONE) {
      uint32_t lr = PTOK_RANK_NONE, lmid = 0U;
      if (ptok_vocab_lookup_pair_merge(vocab, cur_tok[p], merged_id, &lr, &lmid)) {
        ptok_heap_node_t lnode = {pack_heap_key(lr, p), i, after_j};
        heap4_push(heap, &heap_len, lnode);
      }
    }
    if (after_j < n) {
      uint32_t after2 = next_idx[after_j];
      uint32_t rr = PTOK_RANK_NONE, rmid = 0U;
      if (ptok_vocab_lookup_pair_merge(vocab, merged_id, cur_tok[after_j], &rr, &rmid)) {
        ptok_heap_node_t rnode = {pack_heap_key(rr, i), after_j, after2};
        heap4_push(heap, &heap_len, rnode);
      }
    }
  }

  size_t wp = *io_pos;
  uint32_t cur = 0U;
  while (cur < n) {
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = cur_tok[cur];
    }
    if (!checked_add_sz(wp, 1U, &wp)) {
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    cur = next_idx[cur];
  }
  *io_pos = wp;
  return PTOK_OK;
}

static ptok_status_t bpe_pairs_encode_piece_into(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
#ifdef PTOK_CBMC
  (void)opt_enc;
  assert(piece_len <= PTOK_SMALL_BPE_MAX);
#endif
  if (piece_len <= PTOK_SMALL_BPE_MAX) {
    uint32_t syms[PTOK_SMALL_BPE_MAX];
    uint32_t ranks[PTOK_SMALL_BPE_MAX];
    uint32_t mids[PTOK_SMALL_BPE_MAX];
    size_t count = bpe_pairs_init_symbols(vocab, piece, piece_len, syms);
    if (count == 0U) {
      return PTOK_OK;
    }
    if (count >= 2U && vocab->n_pair_merges > 0U) {
      for (size_t i = 0U; i + 1U < count; i++) {
        uint32_t r = PTOK_RANK_NONE, mid = 0U;
        if (ptok_vocab_lookup_pair_merge(vocab, syms[i], syms[i + 1U], &r, &mid)) {
          ranks[i] = r;
          mids[i] = mid;
        } else {
          ranks[i] = PTOK_RANK_NONE;
          mids[i] = 0U;
        }
      }
      ranks[count - 1U] = PTOK_RANK_NONE;

      while (count >= 2U) {
        size_t best = 0U;
        if (!ptok_bpe_find_min_small(ranks, count - 1U, &best)) {
          break;
        }
        syms[best] = mids[best];
        for (size_t k = best + 1U; k + 1U < count; k++) {
          syms[k] = syms[k + 1U];
          ranks[k] = (k + 1U < count - 1U) ? ranks[k + 1U] : PTOK_RANK_NONE;
          mids[k] = (k + 1U < count - 1U) ? mids[k + 1U] : 0U;
        }
        count--;
        ranks[count - 1U] = PTOK_RANK_NONE;

        if (best + 1U < count) {
          uint32_t r = PTOK_RANK_NONE, mid = 0U;
          if (ptok_vocab_lookup_pair_merge(vocab, syms[best], syms[best + 1U], &r, &mid)) {
            ranks[best] = r;
            mids[best] = mid;
          } else {
            ranks[best] = PTOK_RANK_NONE;
            mids[best] = 0U;
          }
        }
        if (best > 0U) {
          uint32_t r = PTOK_RANK_NONE, mid = 0U;
          if (ptok_vocab_lookup_pair_merge(vocab, syms[best - 1U], syms[best], &r, &mid)) {
            ranks[best - 1U] = r;
            mids[best - 1U] = mid;
          } else {
            ranks[best - 1U] = PTOK_RANK_NONE;
            mids[best - 1U] = 0U;
          }
        }
      }
    }

    size_t wp = *io_pos;
    size_t next_wp = 0U;
    if (!checked_add_sz(wp, count, &next_wp)) {
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    if (next_wp <= out_cap && out_tokens != NULL) {
      for (size_t i = 0U; i < count; i++) {
        out_tokens[wp + i] = syms[i];
      }
    }
    *io_pos = next_wp;
    return PTOK_OK;
  }

#ifndef PTOK_CBMC
  if (opt_enc != NULL) {
    if (!ensure_encoder_scratch(opt_enc, piece_len)) {
      return PTOK_ERR_OOM;
    }
    size_t count = bpe_pairs_init_symbols(vocab, piece, piece_len, opt_enc->cur_tok);
    if (count == 0U) return PTOK_OK;
    return bpe_pairs_merge_syms_heap(
      vocab, opt_enc->alive, opt_enc->prev_idx, opt_enc->next_idx,
      opt_enc->cur_tok, opt_enc->heap, count, out_tokens, out_cap, io_pos);
  }

  ptok_encoder_t tmp_enc;
  memset(&tmp_enc, 0, sizeof(tmp_enc));
  tmp_enc.vocab = vocab;
  if (!ensure_encoder_scratch(&tmp_enc, piece_len)) {
    return PTOK_ERR_OOM;
  }
  size_t count = bpe_pairs_init_symbols(vocab, piece, piece_len, tmp_enc.cur_tok);
  ptok_status_t st = count == 0U
    ? PTOK_OK
    : bpe_pairs_merge_syms_heap(
        vocab, tmp_enc.alive, tmp_enc.prev_idx, tmp_enc.next_idx,
        tmp_enc.cur_tok, tmp_enc.heap, count, out_tokens, out_cap, io_pos);
  free(tmp_enc.alive);
  free(tmp_enc.prev_idx);
  free(tmp_enc.next_idx);
  free(tmp_enc.cur_tok);
  free(tmp_enc.heap);
  return st;
#else
  return PTOK_ERR_INVALID_ARG;
#endif
}

static inline void populate_piece_cache_from_out(
  ptok_piece_cache_slot_t *cache_slot,
  uint32_t cgen,
  uint32_t h32,
  const uint8_t *piece,
  size_t piece_len,
  const uint32_t *out_tokens,
  size_t out_cap,
  size_t start_wp,
  size_t end_wp
) {
  if (cache_slot == NULL || out_tokens == NULL || end_wp > out_cap || end_wp < start_wp) {
    return;
  }
  size_t produced = end_wp - start_wp;
  if (piece_len <= PTOK_PIECE_CACHE_MAX_KEY && produced <= PTOK_PIECE_CACHE_MAX_TOKS) {
    cache_slot->gen = cgen;
    cache_slot->hash32 = h32;
    cache_slot->key_len = (uint16_t)piece_len;
    cache_slot->n_toks = (uint16_t)produced;
    for (size_t i = 0U; i < piece_len; i++) {
      cache_slot->key[i] = piece[i];
    }
    for (size_t i = 0U; i < produced; i++) {
      cache_slot->toks[i] = out_tokens[start_wp + i];
    }
  }
}

static inline bool piece_has_high_byte(const uint8_t *piece, size_t piece_len) {
  for (size_t i = 0U; i < piece_len; i++) {
    if (piece[i] >= 0x80U) {
      return true;
    }
  }
  return false;
}

/* Encodes a piece that missed the caches. When `cache_slot` is not NULL, a result that fits the piece
   cache is also written there with `gen = cgen`, for the caller to store. */
static ptok_status_t encode_piece_compute(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  ptok_piece_cache_slot_t *cache_slot,
  uint32_t cgen,
  uint32_t h32,
  bool have_h32
) {
  ptok_model_kind_t mkind = vocab->model_kind;
#ifndef PTOK_CBMC_NO_WORDPIECE
  /* Dispatch Phase 4 WordPiece greedy longest-match-first subword encoder */
  if (mkind == PTOK_MODEL_WORDPIECE) {
    size_t start_wp = *io_pos;
    ptok_status_t wst = ptok_wordpiece_encode_piece(
      vocab, piece, piece_len, out_tokens, out_cap, io_pos);
    if (wst == PTOK_OK) {
      populate_piece_cache_from_out(
        cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
#ifndef PTOK_CBMC
      large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos, false);
#endif
    }
    return wst;
  }
#endif

#ifndef PTOK_CBMC_NO_UNIGRAM
  /* Dispatch Phase 3 Unigram Viterbi DP */
  if (mkind == PTOK_MODEL_UNIGRAM) {
    size_t start_wp = *io_pos;
    ptok_status_t ust = ptok_unigram_encode_piece(
      vocab, opt_enc, piece, piece_len, out_tokens, out_cap, io_pos);
    if (ust == PTOK_OK) {
      populate_piece_cache_from_out(
        cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
#ifndef PTOK_CBMC
      large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos, false);
#endif
    }
    return ust;
  }
#endif

#ifndef PTOK_CBMC_NO_BPE_PAIRS
  /* Dispatch Phase 2 HuggingFace `BPE_PAIRS` (`ignore_merges` whole-piece lookup when enabled) */
  if (mkind == PTOK_MODEL_BPE_PAIRS) {
    if (vocab->ignore_merges && piece_len <= (size_t)vocab->max_token_bytes) {
      uint32_t whole_h = have_h32 ? h32 : ptok_hash_bytes32(piece, piece_len);
      uint32_t whole = ptok_vocab_lookup_surface_prehashed(vocab, piece, piece_len, whole_h);
      if (whole != PTOK_RANK_NONE) {
        if (cache_slot != NULL) {
          cache_slot->gen = cgen;
          cache_slot->hash32 = h32;
          cache_slot->key_len = (uint16_t)piece_len;
          cache_slot->n_toks = 1U;
          for (size_t i = 0U; i < piece_len; i++) {
            cache_slot->key[i] = piece[i];
          }
          cache_slot->toks[0] = whole;
        }
        size_t wp = *io_pos;
        if (wp < out_cap && out_tokens != NULL) {
          out_tokens[wp] = whole;
        }
        if (!checked_add_sz(wp, 1U, io_pos)) {
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
#ifndef PTOK_CBMC
        large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, wp, *io_pos, false);
#endif
        return PTOK_OK;
      }
    }
    size_t start_wp = *io_pos;
    ptok_status_t pst = bpe_pairs_encode_piece_into(
      vocab, opt_enc, piece, piece_len, out_tokens, out_cap, io_pos);
    if (pst == PTOK_OK) {
      populate_piece_cache_from_out(
        cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
#ifndef PTOK_CBMC
      large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos, false);
#endif
    }
    return pst;
  }
#endif

#ifndef PTOK_CBMC_ONLY_NON_BPE_BYTES
  /* Whole-piece vocabulary shortcut for `BPE_BYTES` (reusing `h32` when already computed) */
  if (piece_len <= (size_t)vocab->max_token_bytes) {
    uint32_t whole = have_h32
      ? ptok_vocab_lookup_bytes_prehashed(vocab, piece, piece_len, h32)
      : ptok_vocab_lookup_bytes(vocab, piece, piece_len);
    if (whole != PTOK_RANK_NONE) {
      if (cache_slot != NULL) {
        cache_slot->gen = cgen;
        cache_slot->hash32 = h32;
        cache_slot->key_len = (uint16_t)piece_len;
        cache_slot->n_toks = 1U;
        for (size_t i = 0U; i < piece_len; i++) {
          cache_slot->key[i] = piece[i];
        }
        cache_slot->toks[0] = whole;
      }
      size_t wp = *io_pos;
      if (wp < out_cap && out_tokens != NULL) {
        out_tokens[wp] = whole;
      }
      if (!checked_add_sz(wp, 1U, io_pos)) {
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
#ifndef PTOK_CBMC
      large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, wp, *io_pos, false);
#endif
      return PTOK_OK;
    }
  }

#ifdef PTOK_CBMC
  assert(piece_len <= PTOK_SMALL_BPE_MAX);
  return bpe_merge_small_stack_cached(
    vocab, piece, piece_len, out_tokens, out_cap, io_pos, cache_slot, cgen, h32);
#else
  size_t start_wp = *io_pos;
  /* Pieces with non-ASCII bytes (long runs of text without spaces) take the backtracking encoder; it reports
     `bt_used == false` when its tables are unavailable, and the merge paths below run instead. */
  if (piece_has_high_byte(piece, piece_len)) {
    bool bt_used = false;
    ptok_status_t bst = ptok_bt_encode_piece(
      vocab, opt_enc, piece, piece_len, out_tokens, out_cap, io_pos, &bt_used);
    if (bst != PTOK_OK) {
      return bst;
    }
    if (bt_used) {
      populate_piece_cache_from_out(
        cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
      large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos, false);
      return PTOK_OK;
    }
  }
  if (piece_len <= PTOK_SMALL_BPE_MAX) {
    return bpe_merge_small_stack_cached(
      vocab, piece, piece_len, out_tokens, out_cap, io_pos, cache_slot, cgen, h32);
  }
  if (is_homogeneous_piece(piece, piece_len)) {
    bool fast_ok = true;
    ptok_status_t hst = bpe_merge_homogeneous_exact(
      vocab, piece, piece_len, out_tokens, out_cap, io_pos, &fast_ok);
    if (fast_ok) {
      if (hst == PTOK_OK) {
        populate_piece_cache_from_out(
          cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
        large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos, false);
      }
      return hst;
    }
  }

  if (opt_enc != NULL) {
    bool lin_ok = false;
    ptok_status_t lst = bpe_merge_linear_backtrack(
      opt_enc, piece, piece_len, out_tokens, out_cap, io_pos, &lin_ok);
    if (lst != PTOK_OK) {
      return lst;
    }
    if (!lin_ok) {
      lst = bpe_merge_large_heap(opt_enc, piece, piece_len, out_tokens, out_cap, io_pos);
    }
    if (lst == PTOK_OK) {
      populate_piece_cache_from_out(
        cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
      large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos, false);
    }
    return lst;
  }

  ptok_encoder_t tmp_enc;
  memset(&tmp_enc, 0, sizeof(tmp_enc));
  tmp_enc.vocab = vocab;
  tmp_enc.cache_gen = 1U;
  tmp_enc.pair_cache_gen = 1U;
  bool lin_ok = false;
  ptok_status_t st = bpe_merge_linear_backtrack(
    &tmp_enc, piece, piece_len, out_tokens, out_cap, io_pos, &lin_ok);
  if (st == PTOK_OK && !lin_ok) {
    st = bpe_merge_large_heap(&tmp_enc, piece, piece_len, out_tokens, out_cap, io_pos);
  }
  free(tmp_enc.lin_memo);
  free(tmp_enc.alive);
  free(tmp_enc.prev_idx);
  free(tmp_enc.next_idx);
  free(tmp_enc.cur_tok);
  free(tmp_enc.heap);
  return st;
#endif
#else
  return PTOK_ERR_INVALID_ARG;
#endif
}

static inline ptok_status_t encode_piece_into(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (piece_len == 0U) {
    return PTOK_OK;
  }

  ptok_model_kind_t mkind = vocab->model_kind;

  /* Fast O(1) 1-byte and 2-byte piece paths for tiktoken-style `PTOK_MODEL_BPE_BYTES` */
  if (mkind == PTOK_MODEL_BPE_BYTES) {
    if (piece_len == 1U) {
      size_t wp = *io_pos;
      if (wp < out_cap && out_tokens != NULL) {
        out_tokens[wp] = vocab->byte_to_rank[piece[0]];
      }
      if (!checked_add_sz(wp, 1U, io_pos)) {
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      return PTOK_OK;
    }
    if (piece_len == 2U && vocab->pair2_to_rank != NULL) {
      uint32_t r2 = vocab->pair2_to_rank[((uint32_t)piece[0] << 8U) | (uint32_t)piece[1]];
      size_t wp = *io_pos;
      if (r2 != PTOK_RANK_NONE) {
        if (wp < out_cap && out_tokens != NULL) {
          out_tokens[wp] = r2;
        }
        if (!checked_add_sz(wp, 1U, io_pos)) {
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
        return PTOK_OK;
      }
      size_t next_wp = 0U;
      if (!checked_add_sz(wp, 2U, &next_wp)) {
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      if (next_wp <= out_cap && out_tokens != NULL) {
        out_tokens[wp] = vocab->byte_to_rank[piece[0]];
        out_tokens[wp + 1U] = vocab->byte_to_rank[piece[1]];
      }
      *io_pos = next_wp;
      return PTOK_OK;
    }
  } else if (mkind == PTOK_MODEL_BPE_PAIRS && vocab->is_byte_level &&
             vocab->end_suffix_len == 0U && piece_len == 1U) {
    uint32_t b0_id = vocab->byte_to_rank[piece[0]];
    if (b0_id == PTOK_RANK_NONE) {
      if (vocab->unk_id == PTOK_RANK_NONE) {
        return PTOK_OK;
      }
      b0_id = vocab->unk_id;
    }
    size_t wp = *io_pos;
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = b0_id;
    }
    if (!checked_add_sz(wp, 1U, io_pos)) {
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    return PTOK_OK;
  }

  /* The piece cache, shared by every model kind. A miss computes into a staging slot first. */
  ptok_piece_cache_slot_t staging;
  staging.gen = 0U;
  ptok_piece_cache_slot_t *cache_slot = NULL;
  bool store_from_out = false;
  uint32_t h32 = 0U;
  bool have_h32 = false;
  if (opt_enc != NULL && piece_in_ring(opt_enc, piece_len)) {
    h32 = ptok_hash_bytes32(piece, piece_len);
    have_h32 = true;
    size_t nt = 0U;
    const uint32_t *hit = piece_cache_find(&opt_enc->piece_cache, piece, piece_len, h32, &nt);
    if (hit != NULL) {
      size_t wp = *io_pos;
      size_t next_wp = 0U;
      if (!checked_add_sz(wp, nt, &next_wp)) {
        return PTOK_ERR_BUFFER_TOO_SMALL;
      }
      if (next_wp <= out_cap && out_tokens != NULL) {
        for (size_t i = 0U; i < nt; i++) {
          out_tokens[wp + i] = hit[i];
        }
      }
      *io_pos = next_wp;
      return PTOK_OK;
    }
    /* Pieces that fit the staging slot are staged by the encoder (also when only counting). Longer ones, and
       those with more tokens than the slot holds, are copied from the output. */
    if (piece_len <= PTOK_PIECE_CACHE_MAX_KEY) {
      cache_slot = &staging;
    }
    store_from_out = true;
  }
#ifndef PTOK_CBMC
  else if (opt_enc != NULL && piece_len > PTOK_PIECE_CACHE_MAX_KEY &&
           piece_len <= PTOK_LARGE_CACHE_MAX_KEY) {
    ptok_status_t l_st = PTOK_OK;
    if (large_cache_lookup(opt_enc, piece, piece_len, out_tokens, out_cap, io_pos, &l_st, false)) {
      return l_st;
    }
  }
#endif

  size_t start_wp = *io_pos;
  ptok_status_t st = encode_piece_compute(
    vocab, opt_enc, piece, piece_len, out_tokens, out_cap, io_pos, cache_slot, 1U, h32, have_h32);
  if (st == PTOK_OK) {
    if (cache_slot != NULL && staging.gen == 1U) {
      piece_cache_store(&opt_enc->piece_cache, h32, piece, piece_len, staging.toks, (size_t)staging.n_toks);
    } else if (store_from_out && out_tokens != NULL && *io_pos <= out_cap) {
      piece_cache_store(&opt_enc->piece_cache, h32, piece, piece_len, out_tokens + start_wp, *io_pos - start_wp);
    }
  }
  return st;
}

static void expand_metaspace_bytes(
  const uint8_t *src,
  size_t src_len,
  bool prepend_meta,
  uint8_t *dst
) {
  size_t wp = 0U;
  if (prepend_meta) {
    dst[wp++] = 0xE2U;
    dst[wp++] = 0x96U;
    dst[wp++] = 0x81U;
  }
  for (size_t i = 0U; i < src_len; i++) {
    uint8_t b = src[i];
    if (b == 0x20U) {
      dst[wp++] = 0xE2U;
      dst[wp++] = 0x96U;
      dst[wp++] = 0x81U;
    } else {
      dst[wp++] = b;
    }
  }
}

#ifndef PTOK_CBMC
/* Only 3–7 bytes reach this path. The top byte in the key tags the length. */
static inline uint64_t short_piece_key(const uint8_t *piece, size_t length, size_t available) {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  if (available >= 8U) {
    uint64_t word;
    memcpy(&word, piece, sizeof(word));
    return (word & (UINT64_MAX >> (8U * (8U - length)))) | ((uint64_t)length << 56U);
  }
#else
  (void)available;
#endif
  uint64_t key = 0U;
  uint8_t *bytes = (uint8_t *)&key;
  if (length == 3U) {
    memcpy(bytes, piece, 2U);
    bytes[2] = piece[2];
  } else {
    memcpy(bytes, piece, 4U);
    if (length >= 6U) {
      memcpy(bytes + 4U, piece + 4U, 2U);
    }
    if ((length & 1U) != 0U) {
      bytes[length - 1U] = piece[length - 1U];
    }
  }
  bytes[7] = (uint8_t)length;
  return key;
}

static inline ptok_status_t encode_short_piece(
  const ptok_vocab_t *vocab, ptok_encoder_t *enc, const uint8_t *piece,
  size_t length, size_t available, uint32_t *out_tokens, size_t out_cap, size_t *io_pos
) {
  uint64_t key = short_piece_key(piece, length, available);
  uint64_t hash = key * 0x9E3779B97F4A7C15ULL;
  size_t index = (size_t)(hash >> 52U);
  ptok_short_piece_slot_t *slot = &enc->short_cache[index];
  size_t start = *io_pos;
  if (slot->gen == enc->cache_gen && slot->key == key) {
    size_t count = slot->count;
    if (count == 1U) {
      out_tokens[start] = slot->tokens[0];
    } else {
      memcpy(out_tokens + start, slot->tokens, count * sizeof(uint32_t));
    }
    *io_pos = start + count;
    return PTOK_OK;
  }
  ptok_status_t st = encode_piece_into(vocab, enc, piece, length, out_tokens, out_cap, io_pos);
  if (st == PTOK_OK && *io_pos - start <= 4U) {
    size_t count = *io_pos - start;
    for (size_t i = 0U; i < count; i++) {
      slot->tokens[i] = out_tokens[start + i];
    }
    slot->key = key;
    slot->gen = enc->cache_gen;
    slot->count = (uint32_t)count;
  }
  return st;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
static ptok_status_t encode_pretok_bytes(
  const ptok_vocab_t *vocab, ptok_encoder_t *enc, const uint8_t *text, size_t text_len,
  uint32_t *out_tokens, size_t out_cap, size_t *io_pos,
  size_t (*next_piece)(const uint8_t *, size_t, size_t)
) {
  size_t pos = 0U;
  size_t wp = *io_pos;
  const uint32_t *byte_ranks = vocab->byte_to_rank;
  const uint32_t *pair_ranks = vocab->pair2_to_rank;
  /* A byte-BPE piece emits at most one token for each input byte. */
  while (pos < text_len) {
    size_t length = next_piece(text, text_len, pos);
    const uint8_t *piece = text + pos;
    if (length == 1U) {
      out_tokens[wp++] = byte_ranks[piece[0]];
    } else if (length == 2U && pair_ranks != NULL) {
      uint32_t rank = pair_ranks[((uint32_t)piece[0] << 8U) | (uint32_t)piece[1]];
      if (rank == PTOK_RANK_NONE) {
        out_tokens[wp++] = byte_ranks[piece[0]];
        out_tokens[wp++] = byte_ranks[piece[1]];
      } else {
        out_tokens[wp++] = rank;
      }
    } else {
      ptok_status_t st = length <= 7U && length >= 3U && enc != NULL && enc->short_cache != NULL
        ? encode_short_piece(vocab, enc, piece, length, text_len - pos, out_tokens, out_cap, &wp)
        : encode_piece_into(vocab, enc, piece, length, out_tokens, out_cap, &wp);
      if (st != PTOK_OK) {
        *io_pos = wp;
        return st;
      }
    }
    pos += length;
  }
  *io_pos = wp;
  return PTOK_OK;
}
#endif

static ptok_status_t encode_pretok_loop(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  ptok_profile_t prof,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
#ifndef PTOK_CBMC
  if (vocab->model_kind == PTOK_MODEL_BPE_BYTES && out_tokens != NULL &&
      *io_pos <= out_cap && out_cap - *io_pos >= text_len) {
    if (prof == PTOK_PROFILE_CL100K || prof == PTOK_PROFILE_O200K) {
      return encode_pretok_bytes(
        vocab, opt_enc, text, text_len, out_tokens, out_cap, io_pos,
        prof == PTOK_PROFILE_CL100K ? ptok_pretok_next_cl100k_bytes : ptok_pretok_next_o200k_bytes);
    }
  }
#endif
  size_t pos = 0U;
  bool raw_byte_fallback = (vocab->model_kind == PTOK_MODEL_BPE_BYTES || vocab->is_byte_level);
  while (pos < text_len) {
    bool valid_utf8 = true;
    size_t step = ptok_pretok_next_piece(prof, text, text_len, pos, &valid_utf8);
    if (!valid_utf8) {
      if (raw_byte_fallback) {
        size_t wp = *io_pos;
        if (wp < out_cap && out_tokens != NULL) {
          out_tokens[wp] = vocab->byte_to_rank[text[pos]];
        }
        if (!checked_add_sz(wp, 1U, io_pos)) {
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
        pos += 1U;
        continue;
      }
      /* Group contiguous ill-formed UTF-8 bytes so `<0xXX>` byte_fallback or `fuse_unk` applies cleanly */
      size_t bad_end = pos + 1U;
      while (bad_end < text_len) {
        uint32_t cp_chk = 0U;
        uint8_t cat_chk = 0U;
        if (ptok_utf8_cat_step(text, text_len, bad_end, &cp_chk, &cat_chk) > 0U) {
          break;
        }
        bad_end++;
      }
      ptok_status_t bst = encode_piece_into(
        vocab, opt_enc, text + pos, bad_end - pos, out_tokens, out_cap, io_pos);
      if (bst != PTOK_OK) {
        return bst;
      }
      pos = bad_end;
      continue;
    }
    if (prof >= PTOK_PROFILE_BERT && prof <= PTOK_PROFILE_CLIP) {
      uint32_t cp0 = 0U;
      uint8_t cat0 = 0U;
      if (text[pos] < 0x80U) {
        cp0 = (uint32_t)text[pos];
      } else {
        (void)ptok_utf8_cat_step(text, text_len, pos, &cp0, &cat0);
      }
      if (ptok_is_rust_ws_cp(cp0)) {
        pos += step;
        continue;
      }
    }
    ptok_status_t st = encode_piece_into(vocab, opt_enc, text + pos, step, out_tokens, out_cap, io_pos);
    if (st != PTOK_OK) {
      return st;
    }
    pos += step;
  }
  return PTOK_OK;
}

static inline bool special_first_byte_hit(const ptok_vocab_t *v, uint8_t b) {
  if (b < 64U) {
    return ((v->special_first_mask_lo >> b) & 1ULL) != 0ULL;
  }
  if (b < 128U) {
    return ((v->special_first_mask_hi >> (b - 64U)) & 1ULL) != 0ULL;
  }
  return v->has_high_byte_special;
}

/* Find earliest (and on tie, longest) non-special `AddedToken` matching `target_kind`
   (`1` = pre-normalizer raw, `2` = post-normalizer) */
static bool find_earliest_nonspecial_added(
  const ptok_vocab_t *vocab,
  uint8_t target_kind,
  const uint8_t *text,
  size_t start_pos,
  size_t text_len,
  size_t *out_pos,
  size_t *out_match_len,
  uint32_t *out_token_id
) {
  if (!vocab->has_nonspecial_added || vocab->n_specials == 0U || start_pos >= text_len) {
    return false;
  }
  const uint8_t *blob = vocab->blob;
  size_t p = start_pos;
  while (p < text_len) {
    if (!special_first_byte_hit(vocab, text[p])) {
      p++;
      continue;
    }
    uint8_t fb = text[p];
    size_t best_len = 0U;
    uint32_t best_tid = 0U;
    for (uint32_t s = 0U; s < vocab->n_specials; s++) {
      if (vocab->specials[s].pad[0] != target_kind || vocab->specials[s].first_byte != fb) {
        continue;
      }
      size_t slen = (size_t)vocab->specials[s].len;
      if (slen > best_len && text_len - p >= slen &&
          PtokWire_slice_memeq((uint8_t *)text, (uint8_t *)blob, (uint32_t)p, vocab->specials[s].off, (uint32_t)slen)) {
        best_len = slen;
        best_tid = vocab->specials[s].token_id;
      }
    }
    if (best_len > 0U) {
      *out_pos = p;
      *out_match_len = best_len;
      *out_token_id = best_tid;
      return true;
    }
    p++;
  }
  return false;
}

static ptok_status_t encode_span_post_norm_leaf(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  uint8_t span_flags,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (text_len == 0U) {
    return PTOK_OK;
  }
  ptok_profile_t prof = vocab->profile;
  if (prof == PTOK_PROFILE_METASPACE_SPLIT || prof == PTOK_PROFILE_METASPACE_NOSPLIT) {
    bool prepend_meta = false;
    if (vocab->metaspace_prepend == PTOK_METASPACE_UNCONDITIONAL) {
      /* `Prepend` + `Replace` normalizer folded into this profile: once per normalizer segment. */
      prepend_meta = (span_flags & PTOK_SPAN_NORM_START) != 0U;
    } else {
      bool want_prepend =
        (vocab->metaspace_prepend == PTOK_METASPACE_ALWAYS && (span_flags & PTOK_SPAN_SPLIT_START) != 0U) ||
        (vocab->metaspace_prepend == PTOK_METASPACE_FIRST && (span_flags & PTOK_SPAN_AT_ORIGIN) != 0U);
      bool already_meta = (text[0] == 0x20U) ||
                          (text_len >= 3U && text[0] == 0xE2U && text[1] == 0x96U && text[2] == 0x81U);
      prepend_meta = want_prepend && !already_meta;
    }
    size_t exp_len = 0U;
    const size_t max_exp = (size_t)PTOK_MAX_INPUT_BYTES * 3U + 3U;
    if (!ptok_metaspace_expanded_len(text, text_len, prepend_meta, max_exp, &exp_len)) {
      return PTOK_ERR_INVALID_ARG;
    }
#ifdef PTOK_CBMC
    (void)opt_enc;
    uint8_t s_meta[16];
    assert(exp_len <= sizeof(s_meta));
    expand_metaspace_bytes(text, text_len, prepend_meta, s_meta);
    return encode_pretok_loop(vocab, NULL, prof, s_meta, exp_len, out_tokens, out_cap, io_pos);
#else
    uint8_t s_meta[256];
    if (exp_len <= sizeof(s_meta)) {
      expand_metaspace_bytes(text, text_len, prepend_meta, s_meta);
      return encode_pretok_loop(vocab, opt_enc, prof, s_meta, exp_len, out_tokens, out_cap, io_pos);
    }
    if (opt_enc != NULL) {
      if (!ensure_meta_scratch(opt_enc, exp_len)) {
        return PTOK_ERR_OOM;
      }
      expand_metaspace_bytes(text, text_len, prepend_meta, opt_enc->meta_buf);
      return encode_pretok_loop(
        vocab, opt_enc, prof, opt_enc->meta_buf, exp_len, out_tokens, out_cap, io_pos);
    }
    uint8_t *tmp_meta = (uint8_t *)malloc(exp_len);
    if (tmp_meta == NULL) {
      return PTOK_ERR_OOM;
    }
    expand_metaspace_bytes(text, text_len, prepend_meta, tmp_meta);
    ptok_status_t mst = encode_pretok_loop(
      vocab, NULL, prof, tmp_meta, exp_len, out_tokens, out_cap, io_pos);
    free(tmp_meta);
    return mst;
#endif
  }

  if (vocab->byte_level_prefix_space && (span_flags & PTOK_SPAN_SPLIT_START) != 0U && text[0] != 0x20U) {
    size_t exp_len = 0U;
    if (!checked_add_sz(text_len, 1U, &exp_len)) {
      return PTOK_ERR_INVALID_ARG;
    }
#ifndef PTOK_CBMC
    uint8_t s_bl[256];
    if (exp_len <= sizeof(s_bl)) {
      s_bl[0] = 0x20U;
      memcpy(s_bl + 1U, text, text_len);
      return encode_pretok_loop(vocab, opt_enc, prof, s_bl, exp_len, out_tokens, out_cap, io_pos);
    }
    if (opt_enc != NULL) {
      if (!ensure_meta_scratch(opt_enc, exp_len)) {
        return PTOK_ERR_OOM;
      }
      opt_enc->meta_buf[0] = 0x20U;
      memcpy(opt_enc->meta_buf + 1U, text, text_len);
      return encode_pretok_loop(
        vocab, opt_enc, prof, opt_enc->meta_buf, exp_len, out_tokens, out_cap, io_pos);
    }
    uint8_t *tmp_bl = (uint8_t *)malloc(exp_len);
    if (tmp_bl == NULL) {
      return PTOK_ERR_OOM;
    }
    tmp_bl[0] = 0x20U;
    memcpy(tmp_bl + 1U, text, text_len);
    ptok_status_t blst = encode_pretok_loop(
      vocab, NULL, prof, tmp_bl, exp_len, out_tokens, out_cap, io_pos);
    free(tmp_bl);
    return blst;
#endif
  }

  return encode_pretok_loop(vocab, opt_enc, prof, text, text_len, out_tokens, out_cap, io_pos);
}

static ptok_status_t encode_span_norm_general(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  uint8_t span_flags,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (text_len == 0U) {
    return PTOK_OK;
  }
  const uint8_t *norm_ptr = text;
  size_t norm_len = text_len;
  uint8_t *owned_norm = NULL;
  if (vocab->norm_steps[0] != PTOK_NORM_OP_NONE) {
    if ((span_flags & PTOK_SPAN_AT_ORIGIN) != 0U && vocab->metaspace_prepend == PTOK_METASPACE_FIRST) {
      /* Text whose first code point the normalizer deletes no longer starts at offset 0 of the input. */
      bool keeps = true;
      ptok_status_t kst = ptok_normalize_keeps_first_cp(vocab, text, text_len, &keeps);
      if (kst != PTOK_OK) {
        return kst;
      }
      if (!keeps) {
        span_flags = (uint8_t)(span_flags & ~PTOK_SPAN_AT_ORIGIN);
      }
    }
    ptok_status_t nst = ptok_normalize_span(
      vocab, opt_enc, text, text_len, (span_flags & PTOK_SPAN_NORM_START) != 0U, &norm_ptr, &norm_len, &owned_norm);
    if (nst != PTOK_OK) {
      return nst;
    }
    if (norm_len == 0U) {
      free(owned_norm);
      return PTOK_OK;
    }
  }

  ptok_status_t st = PTOK_OK;
  if (!vocab->has_nonspecial_added) {
    st = encode_span_post_norm_leaf(
      vocab, opt_enc, norm_ptr, norm_len, span_flags, out_tokens, out_cap, io_pos);
    free(owned_norm);
    return st;
  }

  size_t cur = 0U;
  while (cur < norm_len) {
    size_t hit_pos = 0U, hit_len = 0U;
    uint32_t hit_tid = 0U;
    if (!find_earliest_nonspecial_added(
          vocab, 2U, norm_ptr, cur, norm_len, &hit_pos, &hit_len, &hit_tid)) {
      st = encode_span_post_norm_leaf(
        vocab, opt_enc, norm_ptr + cur, norm_len - cur,
        cur == 0U ? span_flags : (uint8_t)PTOK_SPAN_SPLIT_START, out_tokens, out_cap, io_pos);
      break;
    }
    if (hit_pos > cur) {
      st = encode_span_post_norm_leaf(
        vocab, opt_enc, norm_ptr + cur, hit_pos - cur,
        cur == 0U ? span_flags : (uint8_t)PTOK_SPAN_SPLIT_START, out_tokens, out_cap, io_pos);
      if (st != PTOK_OK) {
        break;
      }
    }
    size_t wp = *io_pos;
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = hit_tid;
    }
    if (!checked_add_sz(wp, 1U, io_pos)) {
      st = PTOK_ERR_BUFFER_TOO_SMALL;
      break;
    }
    cur = hit_pos + hit_len;
  }
  free(owned_norm);
  return st;
}

#ifndef PTOK_CBMC
enum {
  /* The two separator classes are numbered by how many tokens the byte produces. */
  BERT_BYTE_WS = 0,    /* space, tab, LF, CR: separates words and produces no token */
  BERT_BYTE_PUNCT = 1, /* ASCII punctuation: always a piece of its own */
  BERT_BYTE_ALNUM = 2, /* ASCII letter or digit */
  BERT_BYTE_OTHER = 3, /* remaining ASCII bytes, all control characters */
  BERT_BYTE_HIGH = 4   /* part of a multi-byte sequence */
};

#define BW BERT_BYTE_WS
#define BP BERT_BYTE_PUNCT
#define BA BERT_BYTE_ALNUM
#define BO BERT_BYTE_OTHER
#define BH BERT_BYTE_HIGH
#define BH16 BH, BH, BH, BH, BH, BH, BH, BH, BH, BH, BH, BH, BH, BH, BH, BH
static const uint8_t k_bert_byte_class[256] = {
  BO, BO, BO, BO, BO, BO, BO, BO, BO, BW, BW, BO, BO, BW, BO, BO, /* 0x00: tab, LF, CR */
  BO, BO, BO, BO, BO, BO, BO, BO, BO, BO, BO, BO, BO, BO, BO, BO,
  BW, BP, BP, BP, BP, BP, BP, BP, BP, BP, BP, BP, BP, BP, BP, BP, /* 0x20: space, ! to / */
  BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BP, BP, BP, BP, BP, BP, /* 0x30: digits, : to ? */
  BP, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, /* 0x40: @, A to O */
  BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BP, BP, BP, BP, BP, /* 0x50: P to Z, [ to _ */
  BP, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, /* 0x60: `, a to o */
  BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BA, BP, BP, BP, BP, BO, /* 0x70: p to z, { to ~, DEL */
  BH16, BH16, BH16, BH16, BH16, BH16, BH16, BH16
};
#undef BW
#undef BP
#undef BA
#undef BO
#undef BH
#undef BH16

static inline uint8_t bert_byte_class(uint8_t b) {
  return k_bert_byte_class[b];
}

static inline ptok_status_t bert_emit_tokens(
  const uint32_t *toks,
  size_t n_toks,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  size_t wp = *io_pos;
  size_t next_wp = 0U;
  if (!checked_add_sz(wp, n_toks, &next_wp)) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  if (next_wp <= out_cap && out_tokens != NULL) {
    for (size_t i = 0U; i < n_toks; i++) {
      out_tokens[wp + i] = toks[i];
    }
  }
  *io_pos = next_wp;
  return PTOK_OK;
}

/* Greedy longest-match-first WordPiece for a word of ASCII letters and digits, where every
   character is one byte. Same result as `ptok_wordpiece_encode_piece`; the tables rule out
   candidates that cannot be in the vocabulary before any lookup. */
static ptok_status_t bert_wordpiece_ascii_word(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *word,
  size_t word_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  size_t pfx_len = (size_t)vocab->cont_prefix_len;
  if (vocab->unk_id == PTOK_RANK_NONE || vocab->unk_id > vocab->max_token_id ||
      vocab->id_table[vocab->unk_id].off == PTOK_RANK_NONE ||
      pfx_len > PTOK_MAX_AFFIX_BYTES) {
    return ptok_wordpiece_encode_piece(vocab, word, word_len, out_tokens, out_cap, io_pos);
  }
  uint32_t unk = vocab->unk_id;
  if (word_len > (size_t)vocab->wp_max_chars) {
    return bert_emit_tokens(&unk, 1U, out_tokens, out_cap, io_pos);
  }
  if (enc->bert_wp == NULL) {
    enc->bert_wp = bert_build_wordpiece_tables(vocab);
    if (enc->bert_wp == NULL) {
      return ptok_wordpiece_encode_piece(vocab, word, word_len, out_tokens, out_cap, io_pos);
    }
  }
  const ptok_bert_wp_tables_t *tab = enc->bert_wp;
  uint32_t sub_toks[PTOK_PIECE_CACHE_MAX_KEY];
  uint8_t key[PTOK_MAX_AFFIX_BYTES + PTOK_PIECE_CACHE_MAX_KEY];
  memcpy(key, vocab->cont_prefix, pfx_len);
  size_t n_sub = 0U;
  size_t cur = 0U;
  while (cur < word_len) {
    size_t need_pfx = cur > 0U ? pfx_len : 0U;
    size_t rem = word_len - cur;
    uint32_t matched = PTOK_RANK_NONE;
    size_t matched_len = 0U;
    if (rem >= 2U) {
      size_t first2 = (size_t)word[cur] | ((size_t)word[cur + 1U] << 8U);
      uint8_t bound = cur > 0U ? tab->max2_cont[first2] : tab->max2_init[first2];
      size_t max_len = (bound != 255U && (size_t)bound < rem) ? (size_t)bound : rem;
      for (size_t slen = max_len; slen >= 2U; slen--) {
        if (need_pfx + slen > (size_t)vocab->max_token_bytes) {
          continue;
        }
        uint32_t cand = PTOK_RANK_NONE;
        if (need_pfx == 0U) {
          cand = ptok_vocab_lookup_surface_prehashed(
            vocab, word + cur, slen, ptok_hash_bytes32(word + cur, slen));
        } else {
          memcpy(key + pfx_len, word + cur, slen);
          cand = ptok_vocab_lookup_surface_prehashed(
            vocab, key, pfx_len + slen, ptok_hash_bytes32(key, pfx_len + slen));
        }
        if (cand != PTOK_RANK_NONE) {
          matched = cand;
          matched_len = slen;
          break;
        }
      }
    }
    if (matched == PTOK_RANK_NONE) {
      matched = cur > 0U ? tab->single_cont[word[cur]] : tab->single_init[word[cur]];
      matched_len = 1U;
    }
    if (matched == PTOK_RANK_NONE) {
      return bert_emit_tokens(&unk, 1U, out_tokens, out_cap, io_pos);
    }
    sub_toks[n_sub++] = matched;
    cur += matched_len;
  }
  return bert_emit_tokens(sub_toks, n_sub, out_tokens, out_cap, io_pos);
}

/* Classify one code point (U+0000..U+FFFF) by running the exact normalizer on it alone. The
   BERT normalizer steps act on each code point separately, except that NFD reorders combining
   marks; a code point whose result keeps a mark with a nonzero combining class is COMPLEX, so
   concatenating per-code-point results equals normalizing the whole chunk. */
static uint8_t bert_cp_classify(const ptok_vocab_t *vocab, ptok_bert_cp_memo_t *memo, uint32_t cp) {
  uint8_t src[3];
  size_t src_len;
  if (cp < 0x80U) {
    src[0] = (uint8_t)cp;
    src_len = 1U;
  } else if (cp < 0x800U) {
    src[0] = (uint8_t)(0xC0U | (cp >> 6U));
    src[1] = (uint8_t)(0x80U | (cp & 0x3FU));
    src_len = 2U;
  } else {
    src[0] = (uint8_t)(0xE0U | (cp >> 12U));
    src[1] = (uint8_t)(0x80U | ((cp >> 6U) & 0x3FU));
    src[2] = (uint8_t)(0x80U | (cp & 0x3FU));
    src_len = 3U;
  }
  const uint8_t *norm = NULL;
  size_t norm_len = 0U;
  uint8_t *owned = NULL;
  uint8_t kind = PTOK_BERT_CP_COMPLEX;
  if (ptok_normalize_span(vocab, NULL, src, src_len, false, &norm, &norm_len, &owned) == PTOK_OK) {
    if (norm_len == 0U) {
      kind = PTOK_BERT_CP_DROP;
    } else if (norm_len <= 4U) {
      uint32_t cps[4];
      size_t n_cps = 0U;
      size_t pos = 0U;
      bool ok = true;
      while (pos < norm_len) {
        uint32_t ocp = 0U;
        uint32_t win = (uint32_t)(norm_len - pos);
        uint8_t dlen = PtokWire_utf8_decode_step((uint8_t *)(norm + pos), win > 4U ? 4U : win, 0U, &ocp);
        if (dlen == 0U) {
          ok = false;
          break;
        }
        cps[n_cps++] = ocp;
        pos += (size_t)dlen;
      }
      if (ok && n_cps == 1U && ptok_is_rust_ws_cp(cps[0])) {
        kind = PTOK_BERT_CP_SPACE;
      } else if (ok && n_cps == 1U && ptok_is_bert_punct_cp(cps[0])) {
        kind = PTOK_BERT_CP_PUNCT;
      } else if (ok) {
        kind = PTOK_BERT_CP_WORD;
        for (size_t i = 0U; i < n_cps; i++) {
          if (ptok_is_rust_ws_cp(cps[i]) || ptok_is_bert_punct_cp(cps[i]) || ptok_unorm_ccc(cps[i]) != 0U) {
            kind = PTOK_BERT_CP_COMPLEX;
            break;
          }
        }
      }
      if (kind == PTOK_BERT_CP_WORD || kind == PTOK_BERT_CP_PUNCT) {
        memcpy(memo->bytes[cp], norm, norm_len);
        memo->len[cp] = (uint8_t)norm_len;
      }
    }
  }
  free(owned);
  memo->kind[cp] = kind;
  return kind;
}

/* `bert_encode_chunk` sends longer chunks to the general path, so this is a defensive bound. */
enum { BERT_FUSED_MAX_CHUNK = PTOK_PIECE_CACHE_MAX_KEY };

/* Greedy longest-match WordPiece on a normalized UTF-8 word, as `ptok_wordpiece_encode_piece`
   does, but trying only lengths up to the longest vocabulary entry that starts with the same two
   bytes and ending on a character boundary. */
static ptok_status_t bert_wordpiece_utf8_word(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *word,
  size_t word_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  size_t pfx_len = (size_t)vocab->cont_prefix_len;
  if (vocab->unk_id == PTOK_RANK_NONE || vocab->unk_id > vocab->max_token_id ||
      vocab->id_table[vocab->unk_id].off == PTOK_RANK_NONE || pfx_len > PTOK_MAX_AFFIX_BYTES ||
      word_len > (size_t)BERT_FUSED_MAX_CHUNK * 4U) {
    return ptok_wordpiece_encode_piece(vocab, word, word_len, out_tokens, out_cap, io_pos);
  }
  uint32_t unk = vocab->unk_id;
  size_t n_chars = 0U;
  for (size_t i = 0U; i < word_len; i++) {
    n_chars += (word[i] & 0xC0U) != 0x80U;
  }
  if (n_chars > (size_t)vocab->wp_max_chars) {
    return bert_emit_tokens(&unk, 1U, out_tokens, out_cap, io_pos);
  }
  if (enc->bert_wp == NULL) {
    enc->bert_wp = bert_build_wordpiece_tables(vocab);
    if (enc->bert_wp == NULL) {
      return ptok_wordpiece_encode_piece(vocab, word, word_len, out_tokens, out_cap, io_pos);
    }
  }
  const ptok_bert_wp_tables_t *tab = enc->bert_wp;
  if (enc->bert_wp_cp == NULL) {
    enc->bert_wp_cp = bert_build_wp_cp(vocab); /* stays NULL if it cannot be built: every position probes */
  }
  const ptok_bert_wp_cp_t *by_cp = enc->bert_wp_cp;
  uint32_t sub_toks[BERT_FUSED_MAX_CHUNK * 4U];
  uint8_t key[PTOK_MAX_AFFIX_BYTES + BERT_FUSED_MAX_CHUNK * 4U];
  memcpy(key, vocab->cont_prefix, pfx_len);
  size_t n_sub = 0U;
  size_t cur = 0U;
  while (cur < word_len) {
    size_t need_pfx = cur > 0U ? pfx_len : 0U;
    size_t rem = word_len - cur;
    size_t first_len = 1U;
    while (first_len < rem && (word[cur + first_len] & 0xC0U) == 0x80U) {
      first_len++;
    }
    if (by_cp != NULL && word[cur] >= 0x80U) {
      /* ASCII characters keep the probing below, which their small tables make cheap. No longer entry starts
         with this character: the greedy match here is the entry that is the character,
         and without one no entry matches here, so the word is unknown. */
      uint32_t cp = bert_bmp_char(word + cur, first_len > 3U ? 4U : first_len);
      uint32_t e = cp == PTOK_RANK_NONE ? PTOK_BERT_WP_LONGER : (cur > 0U ? by_cp->cont[cp] : by_cp->init[cp]);
      if ((e & PTOK_BERT_WP_LONGER) == 0U) {
        if (e == 0U) {
          return bert_emit_tokens(&unk, 1U, out_tokens, out_cap, io_pos);
        }
        sub_toks[n_sub++] = e - 1U;
        cur += first_len;
        continue;
      }
    }
    size_t max_len = rem;
    if (rem >= 2U) {
      size_t first2 = (size_t)word[cur] | ((size_t)word[cur + 1U] << 8U);
      uint8_t bound = cur > 0U ? tab->max2_cont[first2] : tab->max2_init[first2];
      if (bound != 255U && (size_t)bound < rem) {
        /* The table covers entries of two or more bytes; the first character is always tried. */
        max_len = (size_t)bound > first_len ? (size_t)bound : first_len;
      }
    }
    uint32_t matched = PTOK_RANK_NONE;
    size_t matched_len = 0U;
    for (size_t slen = max_len; slen >= first_len && slen > 0U; slen--) {
      if (slen < rem && (word[cur + slen] & 0xC0U) == 0x80U) {
        continue; /* not a character boundary */
      }
      if (need_pfx + slen > (size_t)vocab->max_token_bytes) {
        continue;
      }
      uint32_t cand;
      if (need_pfx == 0U) {
        cand = ptok_vocab_lookup_surface_prehashed(vocab, word + cur, slen, ptok_hash_bytes32(word + cur, slen));
      } else {
        memcpy(key + pfx_len, word + cur, slen);
        cand = ptok_vocab_lookup_surface_prehashed(vocab, key, pfx_len + slen, ptok_hash_bytes32(key, pfx_len + slen));
      }
      if (cand != PTOK_RANK_NONE) {
        matched = cand;
        matched_len = slen;
        break;
      }
    }
    if (matched == PTOK_RANK_NONE) {
      return bert_emit_tokens(&unk, 1U, out_tokens, out_cap, io_pos);
    }
    sub_toks[n_sub++] = matched;
    cur += matched_len;
  }
  return bert_emit_tokens(sub_toks, n_sub, out_tokens, out_cap, io_pos);
}

/* WordPiece for one normalized word of the fused path. */
static ptok_status_t bert_fused_word(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *word,
  size_t word_len,
  bool ascii,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (word_len == 0U) {
    return PTOK_OK;
  }
  if (ascii && word_len <= PTOK_PIECE_CACHE_MAX_KEY) {
    return bert_wordpiece_ascii_word(vocab, enc, word, word_len, out_tokens, out_cap, io_pos);
  }
  return bert_wordpiece_utf8_word(vocab, enc, word, word_len, out_tokens, out_cap, io_pos);
}

/* Tokens of a chunk that is not all ASCII letters and digits, without the general path: each
   code point is normalized through the memo, words are split at whitespace and punctuation as
   `BertPreTokenizer` splits the normalized text, and each word goes to WordPiece. Returns false,
   having written nothing, when some code point needs the general path. */
static bool bert_encode_chunk_fused(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *chunk,
  size_t chunk_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  ptok_status_t *out_status
) {
  if (chunk_len > BERT_FUSED_MAX_CHUNK) {
    return false;
  }
  if (enc->bert_cp == NULL) {
    enc->bert_cp = (ptok_bert_cp_memo_t *)calloc(1U, sizeof(ptok_bert_cp_memo_t));
    if (enc->bert_cp == NULL) {
      return false;
    }
  }
  ptok_bert_cp_memo_t *memo = enc->bert_cp;
  /* Pass 1: every code point must have a context-free result. */
  for (size_t pos = 0U; pos < chunk_len;) {
    uint32_t cp = chunk[pos];
    uint8_t dlen = 1U;
    if (cp >= 0x80U) {
      uint32_t rem = (uint32_t)(chunk_len - pos);
      dlen = PtokWire_utf8_decode_step((uint8_t *)(chunk + pos), rem > 4U ? 4U : rem, 0U, &cp);
      if (dlen == 0U || cp > 0xFFFFU) {
        return false;
      }
    }
    uint8_t kind = memo->kind[cp];
    if (kind == PTOK_BERT_CP_UNKNOWN) {
      kind = bert_cp_classify(vocab, memo, cp);
    }
    if (kind == PTOK_BERT_CP_COMPLEX) {
      return false;
    }
    pos += (size_t)dlen;
  }
  /* Pass 2: build words from the normalized bytes and encode them. */
  uint8_t word[BERT_FUSED_MAX_CHUNK * 4U];
  size_t word_len = 0U;
  bool word_ascii = true;
  ptok_status_t st = PTOK_OK;
  for (size_t pos = 0U; pos < chunk_len && st == PTOK_OK;) {
    uint32_t cp = chunk[pos];
    uint8_t dlen = 1U;
    if (cp >= 0x80U) {
      uint32_t rem = (uint32_t)(chunk_len - pos);
      dlen = PtokWire_utf8_decode_step((uint8_t *)(chunk + pos), rem > 4U ? 4U : rem, 0U, &cp);
    }
    pos += (size_t)dlen;
    uint8_t kind = memo->kind[cp];
    if (kind == PTOK_BERT_CP_WORD) {
      size_t n = (size_t)memo->len[cp];
      memcpy(word + word_len, memo->bytes[cp], n);
      for (size_t i = 0U; i < n; i++) {
        word_ascii = word_ascii && memo->bytes[cp][i] < 0x80U;
      }
      word_len += n;
    } else if (kind == PTOK_BERT_CP_SPACE || kind == PTOK_BERT_CP_PUNCT) {
      st = bert_fused_word(vocab, enc, word, word_len, word_ascii, out_tokens, out_cap, io_pos);
      word_len = 0U;
      word_ascii = true;
      if (st == PTOK_OK && kind == PTOK_BERT_CP_PUNCT) {
        st = bert_fused_word(vocab, enc, memo->bytes[cp], (size_t)memo->len[cp], memo->bytes[cp][0] < 0x80U,
                             out_tokens, out_cap, io_pos);
      }
    }
  }
  if (st == PTOK_OK) {
    st = bert_fused_word(vocab, enc, word, word_len, word_ascii, out_tokens, out_cap, io_pos);
  }
  *out_status = st;
  return true;
}

/* Tokens of a chunk on a cache miss. A chunk of ASCII letters and digits is one word that the
   normalizer at most lower-cases, so it goes straight to the WordPiece matcher. */
static ptok_status_t bert_encode_chunk_uncached(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *chunk,
  size_t chunk_len,
  bool ascii_alnum,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (ascii_alnum && chunk_len <= PTOK_PIECE_CACHE_MAX_KEY) {
    uint8_t word[PTOK_PIECE_CACHE_MAX_KEY];
    bool lower = enc->bert_lowercase;
    for (size_t i = 0U; i < chunk_len; i++) {
      uint8_t b = chunk[i];
      word[i] = (lower && b >= 'A' && b <= 'Z') ? (uint8_t)(b + 32U) : b;
    }
    return bert_wordpiece_ascii_word(vocab, enc, word, chunk_len, out_tokens, out_cap, io_pos);
  }
  if (!ascii_alnum) {
    ptok_status_t st = PTOK_OK;
    if (bert_encode_chunk_fused(vocab, enc, chunk, chunk_len, out_tokens, out_cap, io_pos, &st)) {
      return st;
    }
  }
  return encode_span_norm_general(vocab, enc, chunk, chunk_len, 0U, out_tokens, out_cap, io_pos);
}

/* Reading 16 bytes at offset `16 - n` gives a mask that keeps the first `n` bytes in memory. */
static const uint8_t k_bert_keep_bytes[32] = {
  0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
  0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
  0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U
};

#if !defined(C2PULSE) && !defined(__AARCH64EB__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)) && \
    (!defined(_MSC_VER) || defined(__clang__) || defined(_M_X64) || defined(_M_ARM64))
#define PTOK_BERT_WORD_SCAN_SWAR 1
/* 0x80 in every byte of `w` that is not an ASCII letter or digit, and 0 in the other bytes.
   For a byte below 0x80, `(b + 0x80 - lo) & ~(b + 0x7F - hi)` has its top bit set exactly when
   `lo <= b <= hi`, and neither sum carries into the next byte. */
static inline uint64_t bert_non_alnum_bytes(uint64_t w) {
  const uint64_t ones = 0x0101010101010101ULL;
  const uint64_t tops = 0x8080808080808080ULL;
  uint64_t low7 = w & ~tops;
  uint64_t folded = low7 | (0x20ULL * ones); /* upper-case letters onto lower-case */
  uint64_t letter = (folded + (0x80ULL - 'a') * ones) & ~(folded + (0x7FULL - 'z') * ones);
  uint64_t digit = (low7 + (0x80ULL - '0') * ones) & ~(low7 + (0x7FULL - '9') * ones);
  return ~((letter | digit) & ~w) & tops;
}
#endif

/* Load a chunk of at most 16 bytes as two zero-padded words. */
static inline void bert_chunk_key(const uint8_t *chunk, size_t chunk_len, bool readable_16, uint64_t key[2]) {
  if (readable_16) {
    /* 16 input bytes are readable from `chunk`: load two words and keep `chunk_len` bytes. */
    uint64_t mask[2];
    memcpy(key, chunk, 16U);
    memcpy(mask, k_bert_keep_bytes + (16U - chunk_len), 16U);
    key[0] &= mask[0];
    key[1] &= mask[1];
  } else {
    key[0] = 0ULL;
    key[1] = 0ULL;
    memcpy(key, chunk, chunk_len);
  }
}

/* The two-slot set a small chunk belongs to. */
static inline ptok_bert_chunk_slot_t *bert_chunk_set(ptok_encoder_t *enc, const uint64_t key[2], size_t chunk_len) {
  uint64_t h = (key[0] ^ ((uint64_t)chunk_len * 0x9E3779B97F4A7C15ULL)) * 0x94D049BB133111EBULL;
  h ^= h >> 29U;
  h = (h ^ key[1]) * 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 32U;
  return &enc->bert_chunk_cache[((size_t)h & (PTOK_BERT_CHUNK_CACHE_CAP / 2U - 1U)) * 2U];
}

/* The slot of `set` that holds the chunk, or NULL. Both slots are compared without branching. */
static inline const ptok_bert_chunk_slot_t *bert_chunk_find(
  const ptok_bert_chunk_slot_t *set,
  const uint64_t key[2],
  size_t chunk_len,
  uint32_t gen
) {
  unsigned hit0 = (unsigned)(set[0].key[0] == key[0]) & (unsigned)(set[0].key[1] == key[1]) &
                  (unsigned)(set[0].gen == gen) & (unsigned)((size_t)set[0].key_len == chunk_len);
  unsigned hit1 = (unsigned)(set[1].key[0] == key[0]) & (unsigned)(set[1].key[1] == key[1]) &
                  (unsigned)(set[1].gen == gen) & (unsigned)((size_t)set[1].key_len == chunk_len);
  const ptok_bert_chunk_slot_t *cand = &set[hit0 ^ 1U];
  return (hit0 | hit1) != 0U ? cand : NULL;
}

/* Encode a chunk that has no tokens in the small tier, and remember the result. `set` is the
   chunk's small-tier set, or NULL when the key is too long for it; `in_wide` tells whether the
   small tier says the tokens are in the wide tier. */
static ptok_status_t bert_encode_chunk_miss(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *chunk,
  size_t chunk_len,
  bool ascii_alnum,
  const uint64_t key[2],
  ptok_bert_chunk_slot_t *set,
  bool in_wide,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  uint32_t gen = enc->cache_gen;
  ptok_piece_cache_slot_t *wide = NULL;
  uint32_t wide_h32 = 0U;
  if (enc->bert_wide_cache != NULL && (set == NULL || in_wide)) {
    wide_h32 = ptok_hash_bytes32(chunk, chunk_len);
    wide = &enc->bert_wide_cache[wide_h32 & (PTOK_BERT_WIDE_CACHE_CAP - 1U)];
    if (wide->gen == gen && wide->hash32 == wide_h32 && (size_t)wide->key_len == chunk_len &&
        memcmp(wide->key, chunk, chunk_len) == 0) {
      return bert_emit_tokens(wide->toks, (size_t)wide->n_toks, out_tokens, out_cap, io_pos);
    }
  }

  uint32_t tmp[PTOK_PIECE_CACHE_MAX_TOKS];
  size_t n_tmp = 0U;
  ptok_status_t st = bert_encode_chunk_uncached(
    vocab, enc, chunk, chunk_len, ascii_alnum, tmp, PTOK_PIECE_CACHE_MAX_TOKS, &n_tmp);
  if (st != PTOK_OK) {
    return st;
  }
  if (n_tmp > PTOK_PIECE_CACHE_MAX_TOKS) {
    /* More tokens than the scratch holds: encode again straight into the output. */
    return bert_encode_chunk_uncached(
      vocab, enc, chunk, chunk_len, ascii_alnum, out_tokens, out_cap, io_pos);
  }
  bool fits_small = (n_tmp <= PTOK_BERT_CHUNK_MAX_TOKS);
  if (set != NULL && !in_wide) {
    /* The newest entry takes the first slot and the previous one moves to the second. */
    if (set[0].gen == gen) {
      set[1] = set[0];
    }
    set[0].key[0] = key[0];
    set[0].key[1] = key[1];
    set[0].gen = gen;
    set[0].key_len = (uint8_t)chunk_len;
    set[0].n_toks = fits_small ? (uint8_t)n_tmp : (uint8_t)PTOK_BERT_CHUNK_IN_WIDE;
    for (size_t i = 0U; i < PTOK_BERT_CHUNK_MAX_TOKS; i++) {
      set[0].toks[i] = (fits_small && i < n_tmp) ? tmp[i] : 0U;
    }
  }
  if ((set == NULL || !fits_small) && enc->bert_wide_cache != NULL) {
    if (wide == NULL) {
      wide_h32 = ptok_hash_bytes32(chunk, chunk_len);
      wide = &enc->bert_wide_cache[wide_h32 & (PTOK_BERT_WIDE_CACHE_CAP - 1U)];
    }
    wide->gen = gen;
    wide->hash32 = wide_h32;
    wide->key_len = (uint16_t)chunk_len;
    wide->n_toks = (uint16_t)n_tmp;
    memcpy(wide->key, chunk, chunk_len);
    for (size_t i = 0U; i < n_tmp; i++) {
      wide->toks[i] = tmp[i];
    }
  }
  return bert_emit_tokens(tmp, n_tmp, out_tokens, out_cap, io_pos);
}

/* Encode one chunk through the cache. Chunks of at most 16 bytes and 10 tokens use a
   one-cache-line slot; other chunks of at most 128 bytes use the wide tier. */
static ptok_status_t bert_encode_chunk(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *chunk,
  size_t chunk_len,
  bool ascii_alnum,
  bool readable_16,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (chunk_len > PTOK_PIECE_CACHE_MAX_KEY) {
    return encode_span_norm_general(vocab, enc, chunk, chunk_len, 0U, out_tokens, out_cap, io_pos);
  }
  uint64_t key[2] = {0ULL, 0ULL};
  ptok_bert_chunk_slot_t *set = NULL;
  bool in_wide = false;
  if (chunk_len <= PTOK_BERT_CHUNK_MAX_KEY) {
    bert_chunk_key(chunk, chunk_len, readable_16, key);
    set = bert_chunk_set(enc, key, chunk_len);
    const ptok_bert_chunk_slot_t *hit = bert_chunk_find(set, key, chunk_len, enc->cache_gen);
    if (hit != NULL && hit->n_toks != PTOK_BERT_CHUNK_IN_WIDE) {
      return bert_emit_tokens(hit->toks, (size_t)hit->n_toks, out_tokens, out_cap, io_pos);
    }
    in_wide = (hit != NULL);
  }
  return bert_encode_chunk_miss(
    vocab, enc, chunk, chunk_len, ascii_alnum, key, set, in_wide, out_tokens, out_cap, io_pos);
}

/* End of the chunk that starts at `start`, which must not be a separator byte. The chunk runs to
   the next ASCII whitespace or punctuation byte, and with `split_cjk` an ideograph is a chunk of
   its own. `*out_ascii_alnum` tells whether the chunk is only ASCII letters and digits. */
/* Ideographs among 3-byte UTF-8 sequences, by lead byte (low four bits) and the low six bits of the second
   byte: bit `j` of entry `n` covers U+n000 + 64j .. + 63. Every BMP range of `ptok_is_bert_cjk_cp` starts and ends
   on such a block (3400-4DBF, 4E00-9FFF, F900-FAFF), so the two bytes decide it exactly. */
static const uint64_t k_bert_cjk3[16] = {
  0U, 0U, 0U,
  0xFFFFFFFFFFFF0000ULL, /* U+3400.. */
  0xFF7FFFFFFFFFFFFFULL, /* ..U+4DBF, U+4E00.. (U+4DC0-4DFF are hexagrams) */
  ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, /* ..U+9FFF */
  0U, 0U, 0U, 0U, 0U,
  0x00000FF000000000ULL, /* U+F900-FAFF */
};

static inline size_t bert_chunk_end(
  const uint8_t *text,
  size_t text_len,
  size_t start,
  bool split_cjk,
  bool *out_ascii_alnum
) {
  size_t pos = start;
  bool ascii_alnum = true;
  while (pos < text_len) {
    uint8_t cls = bert_byte_class(text[pos]);
    if (cls == BERT_BYTE_ALNUM) {
      pos++;
      continue;
    }
    if (cls <= BERT_BYTE_PUNCT) {
      break;
    }
    ascii_alnum = false;
    if (cls == BERT_BYTE_OTHER || !split_cjk) {
      pos++;
      continue;
    }
    /* A lead byte 0xE0..0xEF and two continuation bytes: one character, never the start of another, decided by
       the table. Its entries for the leads with overlong and surrogate forms (0xE0, 0xED) are zero, so those
       are only stepped over, as the general path does byte by byte. */
    if ((text[pos] & 0xF0U) == 0xE0U && text_len - pos >= 3U && (text[pos + 1U] & 0xC0U) == 0x80U &&
        (text[pos + 2U] & 0xC0U) == 0x80U) {
      if (((k_bert_cjk3[text[pos] & 0x0FU] >> (text[pos + 1U] & 0x3FU)) & 1U) != 0U) {
        if (pos == start) {
          pos += 3U;
        }
        break;
      }
      pos += 3U;
      continue;
    }
    size_t rem = text_len - pos;
    uint32_t win = rem > 4U ? 4U : (uint32_t)rem;
    uint32_t cp = 0U;
    uint8_t dlen = PtokWire_utf8_decode_step((uint8_t *)(text + pos), win, 0U, &cp);
    if (dlen == 0U) {
      pos++;
      continue;
    }
    if (ptok_is_bert_cjk_cp(cp)) {
      if (pos == start) {
        pos += (size_t)dlen;
      }
      break;
    }
    pos += (size_t)dlen;
  }
  *out_ascii_alnum = ascii_alnum;
  return pos;
}

/* The code point of the 3-byte ideograph that `text` starts with, or `PTOK_RANK_NONE`. */
static inline uint32_t bert_ideograph_at(const uint8_t *text, size_t rem) {
  if (rem < 3U || (text[0] & 0xF0U) != 0xE0U || (text[1] & 0xC0U) != 0x80U || (text[2] & 0xC0U) != 0x80U ||
      ((k_bert_cjk3[text[0] & 0x0FU] >> (text[1] & 0x3FU)) & 1U) == 0U) {
    return PTOK_RANK_NONE;
  }
  return (((uint32_t)text[0] & 0x0FU) << 12U) | (((uint32_t)text[1] & 0x3FU) << 6U) | ((uint32_t)text[2] & 0x3FU);
}

/* Encode a 3-byte ideograph, a chunk of its own when chunks end at ideographs. It normalizes to one character,
   which WordPiece makes one token (the character or the unknown token), so its token is kept in a table by code
   point rather than in the chunk cache, which then keeps its room for longer chunks. */
static ptok_status_t bert_encode_ideograph(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *chunk,
  uint32_t cp,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  uint32_t gen = enc->cache_gen;
  if (enc->bert_ideo != NULL && enc->bert_ideo[cp].gen == gen) {
    return bert_emit_tokens(&enc->bert_ideo[cp].tok, 1U, out_tokens, out_cap, io_pos);
  }
  uint32_t tmp[PTOK_PIECE_CACHE_MAX_TOKS];
  size_t n_tmp = 0U;
  ptok_status_t st = bert_encode_chunk_uncached(vocab, enc, chunk, 3U, false, tmp, PTOK_PIECE_CACHE_MAX_TOKS, &n_tmp);
  if (st != PTOK_OK) {
    return st;
  }
  if (n_tmp > PTOK_PIECE_CACHE_MAX_TOKS) {
    return bert_encode_chunk_uncached(vocab, enc, chunk, 3U, false, out_tokens, out_cap, io_pos);
  }
  if (n_tmp == 1U) {
    if (enc->bert_ideo == NULL) {
      enc->bert_ideo = (ptok_bert_ideo_slot_t *)calloc(PTOK_BERT_IDEO_SLOTS, sizeof(ptok_bert_ideo_slot_t));
    }
    if (enc->bert_ideo != NULL) {
      enc->bert_ideo[cp].gen = gen;
      enc->bert_ideo[cp].tok = tmp[0];
    }
  }
  return bert_emit_tokens(tmp, n_tmp, out_tokens, out_cap, io_pos);
}

/* Chunked encoding that makes no assumption about the output buffer: it counts tokens when
   there is no buffer and keeps counting past the end of a short one. */
static ptok_status_t encode_span_bert_chunked_any_buffer(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  bool split_cjk = (enc->bert_chunk_mode == 2U);
  size_t pos = 0U;
  while (pos < text_len) {
    uint8_t cls = bert_byte_class(text[pos]);
    if (cls == BERT_BYTE_WS) {
      pos++;
      continue;
    }
    if (cls == BERT_BYTE_PUNCT) {
      ptok_status_t pst = bert_emit_tokens(&enc->bert_sep_tok[text[pos]], 1U, out_tokens, out_cap, io_pos);
      if (pst != PTOK_OK) {
        return pst;
      }
      pos++;
      continue;
    }
    uint32_t ideo = split_cjk ? bert_ideograph_at(text + pos, text_len - pos) : PTOK_RANK_NONE;
    if (ideo != PTOK_RANK_NONE) {
      ptok_status_t ist = bert_encode_ideograph(vocab, enc, text + pos, ideo, out_tokens, out_cap, io_pos);
      if (ist != PTOK_OK) {
        return ist;
      }
      pos += 3U;
      continue;
    }
    bool ascii_alnum = false;
    size_t end = bert_chunk_end(text, text_len, pos, split_cjk, &ascii_alnum);
    ptok_status_t cst = bert_encode_chunk(
      vocab, enc, text + pos, end - pos, ascii_alnum, text_len - pos >= 16U, out_tokens, out_cap, io_pos);
    if (cst != PTOK_OK) {
      return cst;
    }
    pos = end;
  }
  return PTOK_OK;
}

/* Encode a span of raw text for the BERT profile by splitting it into chunks that the general path
   would tokenize independently, and encoding each chunk on its own.

   A chunk boundary is placed only where the general path always has a piece boundary:
   - at an ASCII space, tab, LF, or CR, which every allowed normalizer step keeps as whitespace;
   - around an ASCII punctuation character, which no step changes and the pre-tokenizer isolates;
   - around an ideograph, when the normalizer surrounds ideographs with spaces.
   Everything else, including control characters, accents, and malformed UTF-8, stays inside a
   chunk. A chunk is encoded by the general path unless it is a plain ASCII word.

   While the output buffer has room for one token per remaining input byte plus one full cache
   slot, separators and cache hits are written without per-token bounds checks. */
static ptok_status_t encode_span_bert_chunked(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  bool split_cjk = (enc->bert_chunk_mode == 2U);
  const uint32_t *sep_tok = enc->bert_sep_tok;
  uint32_t gen = enc->cache_gen;
  size_t pos = 0U;
  size_t wp = *io_pos;
  while (pos < text_len) {
    if (out_tokens == NULL || wp > out_cap ||
        out_cap - wp < (text_len - pos) + PTOK_BERT_CHUNK_MAX_TOKS) {
      *io_pos = wp;
      return encode_span_bert_chunked_any_buffer(
        vocab, enc, text + pos, text_len - pos, out_tokens, out_cap, io_pos);
    }
    /* A separator byte stores its token and advances the output by its class: 0 or 1. */
    uint8_t cls = bert_byte_class(text[pos]);
    while (cls <= BERT_BYTE_PUNCT) {
      out_tokens[wp] = sep_tok[text[pos]];
      wp += (size_t)cls;
      pos++;
      if (pos == text_len) {
        *io_pos = wp;
        return PTOK_OK;
      }
      cls = bert_byte_class(text[pos]);
    }

    bool ascii_alnum = false;
    bool readable_16 = (text_len - pos >= 16U);
    size_t end = 0U;
    uint64_t key[2] = {0ULL, 0ULL};
    bool have_key = false;
#ifdef PTOK_BERT_WORD_SCAN_SWAR
    if (readable_16) {
      /* Find the end of a run of ASCII letters and digits in the next 16 bytes at once. */
      uint64_t w[2];
      memcpy(w, text + pos, 16U);
      uint64_t stop0 = bert_non_alnum_bytes(w[0]);
      uint64_t stop1 = bert_non_alnum_bytes(w[1]);
      size_t run = stop0 != 0ULL
        ? (size_t)(ptok_simd_ctz64(stop0) >> 3U)
        : 8U + (stop1 != 0ULL ? (size_t)(ptok_simd_ctz64(stop1) >> 3U) : 8U);
      if (run < 16U && bert_byte_class(text[pos + run]) <= BERT_BYTE_PUNCT) {
        /* The run ends at a separator, so it is the whole chunk (`run > 0` because the byte at
           `pos` is not a separator). */
        uint64_t keep[2];
        memcpy(keep, k_bert_keep_bytes + (16U - run), 16U);
        key[0] = w[0] & keep[0];
        key[1] = w[1] & keep[1];
        end = pos + run;
        ascii_alnum = true;
        have_key = true;
      }
    }
#endif
    uint32_t ideo = (!have_key && split_cjk) ? bert_ideograph_at(text + pos, text_len - pos) : PTOK_RANK_NONE;
    if (ideo != PTOK_RANK_NONE) {
      if (enc->bert_ideo != NULL && enc->bert_ideo[ideo].gen == gen) {
        out_tokens[wp++] = enc->bert_ideo[ideo].tok;
      } else {
        *io_pos = wp;
        ptok_status_t st = bert_encode_ideograph(vocab, enc, text + pos, ideo, out_tokens, out_cap, io_pos);
        if (st != PTOK_OK) {
          return st;
        }
        wp = *io_pos;
      }
      pos += 3U;
      continue;
    }
    if (!have_key) {
      end = bert_chunk_end(text, text_len, pos, split_cjk, &ascii_alnum);
      if (end - pos <= PTOK_BERT_CHUNK_MAX_KEY) {
        bert_chunk_key(text + pos, end - pos, readable_16, key);
        have_key = true;
      }
    }
    size_t chunk_len = end - pos;
    ptok_bert_chunk_slot_t *set = NULL;
    bool in_wide = false;
    if (have_key) {
      set = bert_chunk_set(enc, key, chunk_len);
      const ptok_bert_chunk_slot_t *hit = bert_chunk_find(set, key, chunk_len, gen);
      if (hit != NULL && hit->n_toks != PTOK_BERT_CHUNK_IN_WIDE) {
        memcpy(out_tokens + wp, hit->toks, sizeof(hit->toks));
        wp += (size_t)hit->n_toks;
        pos = end;
        continue;
      }
      in_wide = (hit != NULL);
    }
    *io_pos = wp;
    ptok_status_t st = chunk_len > PTOK_PIECE_CACHE_MAX_KEY
      ? encode_span_norm_general(vocab, enc, text + pos, chunk_len, 0U, out_tokens, out_cap, io_pos)
      : bert_encode_chunk_miss(
          vocab, enc, text + pos, chunk_len, ascii_alnum, key, set, in_wide, out_tokens, out_cap, io_pos);
    if (st != PTOK_OK) {
      return st;
    }
    wp = *io_pos;
    pos = end;
  }
  *io_pos = wp;
  return PTOK_OK;
}
#endif

static ptok_status_t encode_span_norm_and_postadded(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  uint8_t span_flags,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
#ifndef PTOK_CBMC
  if (opt_enc != NULL && opt_enc->bert_chunk_mode != 0U && opt_enc->bert_chunk_cache != NULL) {
    return encode_span_bert_chunked(vocab, opt_enc, text, text_len, out_tokens, out_cap, io_pos);
  }
#endif
  return encode_span_norm_general(
    vocab, opt_enc, text, text_len, span_flags, out_tokens, out_cap, io_pos);
}

static ptok_status_t encode_span_ordinary_ex(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  uint8_t span_flags,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  if (text_len == 0U) {
    return PTOK_OK;
  }
  if (!vocab->has_nonspecial_added && vocab->norm_steps[0] == PTOK_NORM_OP_NONE) {
    return encode_span_post_norm_leaf(
      vocab, opt_enc, text, text_len, span_flags, out_tokens, out_cap, io_pos);
  }
  if (!vocab->has_nonspecial_added) {
    return encode_span_norm_and_postadded(
      vocab, opt_enc, text, text_len, span_flags, out_tokens, out_cap, io_pos);
  }

  size_t cur = 0U;
  while (cur < text_len) {
    size_t hit_pos = 0U, hit_len = 0U;
    uint32_t hit_tid = 0U;
    if (!find_earliest_nonspecial_added(
          vocab, 1U, text, cur, text_len, &hit_pos, &hit_len, &hit_tid)) {
      return encode_span_norm_and_postadded(
        vocab, opt_enc, text + cur, text_len - cur,
        cur == 0U ? span_flags : (uint8_t)PTOK_SPAN_SEGMENT, out_tokens, out_cap, io_pos);
    }
    if (hit_pos > cur) {
      ptok_status_t st = encode_span_norm_and_postadded(
        vocab, opt_enc, text + cur, hit_pos - cur,
        cur == 0U ? span_flags : (uint8_t)PTOK_SPAN_SEGMENT, out_tokens, out_cap, io_pos);
      if (st != PTOK_OK) {
        return st;
      }
    }
    size_t wp = *io_pos;
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = hit_tid;
    }
    if (!checked_add_sz(wp, 1U, io_pos)) {
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    cur = hit_pos + hit_len;
  }
  return PTOK_OK;
}

static ptok_status_t encode_span_ordinary(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  return encode_span_ordinary_ex(vocab, opt_enc, text, text_len, PTOK_SPAN_INPUT, out_tokens, out_cap, io_pos);
}

ptok_status_t ptok_encode_single_piece(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
) {
  if (vocab == NULL || out_len == NULL || (piece_len > 0U && piece == NULL) ||
      (out_cap > 0U && out_tokens == NULL) || piece_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
  size_t wp = 0U;
  ptok_status_t st = encode_piece_into(vocab, NULL, piece, piece_len, out_tokens, out_cap, &wp);
  *out_len = wp;
  if (st != PTOK_OK) {
    return st;
  }
  if (wp > out_cap) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  return PTOK_OK;
}

ptok_status_t ptok_encode_ordinary_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
) {
  if (enc == NULL || enc->vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
#ifndef PTOK_CBMC
  encoder_sync_after_fork(enc);
  ptok_atomic_u32_fetch_add(&enc->in_flight_ops, 1U);
#endif
  size_t wp = 0U;
  ptok_status_t st = encode_span_ordinary(enc->vocab, enc, text, text_len, out_tokens, out_cap, &wp);
#ifndef PTOK_CBMC
  ptok_atomic_u32_fetch_sub(&enc->in_flight_ops, 1U);
#endif
  *out_len = wp;
  if (st != PTOK_OK) {
    return st;
  }
  if (wp > out_cap) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  return PTOK_OK;
}

ptok_status_t ptok_encode_ordinary(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
) {
  if (vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
  size_t wp = 0U;
  ptok_status_t st = encode_span_ordinary(vocab, NULL, text, text_len, out_tokens, out_cap, &wp);
  *out_len = wp;
  if (st != PTOK_OK) {
    return st;
  }
  if (wp > out_cap) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  return PTOK_OK;
}

static bool vocab_allows_word_space_split(const ptok_vocab_t *vocab) {
  return (vocab->profile == PTOK_PROFILE_CL100K || vocab->profile == PTOK_PROFILE_O200K) &&
    vocab->model_kind == PTOK_MODEL_BPE_BYTES && !vocab->byte_level_prefix_space &&
    vocab->norm_steps[0] == PTOK_NORM_OP_NONE && !vocab->has_nonspecial_added &&
    vocab->metaspace_prepend == PTOK_METASPACE_NONE;
}

/* Find an independent boundary for the active pre-tokenizer. */
static size_t find_safe_parallel_split(
  ptok_profile_t prof,
  const uint8_t *text,
  size_t text_len,
  size_t min_pos,
  size_t max_pos,
  bool allow_word_space
) {
  if (min_pos == 0U) min_pos = 1U;
  if (max_pos > text_len) max_pos = text_len;
  if (allow_word_space) {
    /* The left word stops before the space. The right scanner still sees its
       optional space prefix. Limit the fallback search to the neighborhood of the target. */
    size_t end = max_pos;
    if (end > min_pos && end - min_pos > 4096U) {
      end = min_pos + 4096U;
    }
    for (size_t p = min_pos; p < end; p++) {
#ifndef PTOK_CBMC
      const uint8_t *space = memchr(text + p, 32, end - p);
      if (space == NULL) {
        break;
      }
      p = (size_t)(space - text);
#endif
      if (ptok_is_safe_word_space_split(text, text_len, p)) {
        return p;
      }
    }
    return 0U;
  }
  if (prof == PTOK_PROFILE_METASPACE_SPLIT) {
    for (size_t p = min_pos; p < max_pos; p++) {
      if (text[p] == 0x20U) {
        return p;
      }
    }
    return 0U;
  }
  if (prof >= PTOK_PROFILE_BERT && prof <= PTOK_PROFILE_CLIP) {
    for (size_t p = min_pos; p < max_pos; p++) {
      if (text[p - 1U] == 0x0AU) {
        return p;
      }
    }
    return 0U;
  }
  if (prof == PTOK_PROFILE_R50K || prof == PTOK_PROFILE_CL100K ||
      prof == PTOK_PROFILE_LLAMA3 || prof == PTOK_PROFILE_O200K ||
      prof == PTOK_PROFILE_QWEN2) {
    size_t p = min_pos < 2U ? 2U : min_pos;
    while (p < max_pos) {
#ifndef PTOK_CBMC
      const void *nl = memchr(text + (p - 1U), 10, (max_pos - p) + 1U);
      if (nl == NULL) {
        break;
      }
      size_t cand = (size_t)((const uint8_t *)nl - text) + 1U;
      if (cand >= max_pos) {
        break;
      }
      if (ptok_is_safe_newline_split(text, text_len, cand)) {
        return cand;
      }
      if (cand >= 2U && text[cand - 2U] >= 33U && text[cand - 2U] <= 126U && text[cand] >= 0x80U) {
        uint32_t cp = 0U;
        uint8_t cat = 0U;
        if (ptok_utf8_cat_step(text, text_len, cand, &cp, &cat) > 0U &&
            ptok_ucat_is_letter(cat)) {
          return cand;
        }
      }
      p = cand + 1U;
#else
      if (ptok_is_safe_newline_split(text, text_len, p)) {
        return p;
      }
      if (p >= 2U && text[p - 2U] >= 33U && text[p - 2U] <= 126U &&
          text[p - 1U] == 10U && text[p] >= 0x80U) {
        uint32_t cp = 0U;
        uint8_t cat = 0U;
        if (ptok_utf8_cat_step(text, text_len, p, &cp, &cat) > 0U &&
            ptok_ucat_is_letter(cat)) {
          return p;
        }
      }
      p++;
#endif
    }
  }
  return 0U;
}

#ifndef PTOK_CBMC
size_t ptok_test_online_cpus = 0U;

#define PTOK_MAX_PAR_WORKERS 16U
#define PTOK_MAX_CACHED_PAR_CHUNK (1024U * 1024U)

typedef struct ptok_par_worker {
  const ptok_vocab_t *vocab;
  const uint8_t *chunk_ptr;
  size_t chunk_len;
  uint8_t span_flags;
  bool is_single_piece_linear;
  bool linear_ok;
  uint32_t *toks;
  size_t n_toks;
  ptok_status_t status;
} ptok_par_worker_t;

static void *parallel_encode_worker_main(void *arg) {
  ptok_par_worker_t *w = (ptok_par_worker_t *)arg;
  ptok_encoder_t *enc = NULL;
  ptok_status_t st = ptok_encoder_create(w->vocab, &enc);
  if (st != PTOK_OK) {
    w->status = st;
    return NULL;
  }
  size_t cap = w->chunk_len + 64U;
  if (w->vocab->profile == PTOK_PROFILE_METASPACE_SPLIT && !w->is_single_piece_linear) {
    if (w->chunk_len <= (((size_t)-1) - 64U) / 3U) {
      cap = w->chunk_len * 3U + 64U;
    }
  }
  uint32_t *buf = (uint32_t *)malloc(cap * sizeof(uint32_t));
  if (buf == NULL) {
    ptok_encoder_free(enc);
    w->status = PTOK_ERR_OOM;
    return NULL;
  }
  size_t wp = 0U;
  if (w->is_single_piece_linear) {
    bool lok = false;
    st = bpe_merge_linear_backtrack(enc, w->chunk_ptr, w->chunk_len, buf, cap, &wp, &lok);
    w->linear_ok = (st == PTOK_OK && lok && wp <= cap);
  } else {
    st = encode_span_ordinary_ex(
      w->vocab, enc, w->chunk_ptr, w->chunk_len, w->span_flags, buf, cap, &wp);
    if (st == PTOK_OK && wp > cap) {
      uint32_t *nb = (uint32_t *)realloc(buf, wp * sizeof(uint32_t));
      if (nb == NULL) {
        free(buf);
        ptok_encoder_free(enc);
        w->status = PTOK_ERR_OOM;
        return NULL;
      }
      buf = nb;
      cap = wp;
      wp = 0U;
      ptok_encoder_clear_cache(enc);
      st = encode_span_ordinary_ex(
        w->vocab, enc, w->chunk_ptr, w->chunk_len, w->span_flags, buf, cap, &wp);
    }
  }
  ptok_encoder_free(enc);
  if (st != PTOK_OK) {
    free(buf);
    w->status = st;
    return NULL;
  }
  w->toks = buf;
  w->n_toks = wp;
  w->status = PTOK_OK;
  return NULL;
}

typedef struct ptok_pool_slot {
  ptok_thread_pool_t *pool;
  size_t slot_idx;
  uint64_t seen_epoch;
  ptok_encoder_t *enc;
  uint32_t *toks;
  size_t toks_cap;
  uint8_t *cached_chunk;
  size_t cached_chunk_cap;
  size_t cached_chunk_len;
  uint8_t cached_span_flags;
  const uint8_t *chunk_ptr;
  size_t chunk_len;
  uint8_t span_flags;
  bool is_single_piece_linear;
  bool linear_ok;
  size_t n_toks;
  ptok_status_t status;
} ptok_pool_slot_t;

struct ptok_thread_pool {
  const ptok_vocab_t *vocab;
  int64_t owner_pid;
  size_t online_cpus;
  size_t n_spawned;
  ptok_thread_t tids[PTOK_MAX_PAR_WORKERS];
  ptok_pool_slot_t slots[PTOK_MAX_PAR_WORKERS];
  ptok_mutex_t mu;
  ptok_cond_t cv_work;
  size_t n_sleeping;
  size_t active_slots;
  ptok_atomic_u64 atomic_epoch;
  ptok_atomic_u32 atomic_pending;
  size_t cache_bytes; /* piece cache size of the worker encoders */
  ptok_atomic_u32 atomic_shutdown;
  ptok_atomic_u32 in_dispatch;
};

/* Abandon a QUIESCENT pool inherited across `fork()` in the child process without touching
   non-existent parent `pthread_t` handles or potentially fork-invalidated mutex/condvar state.
   Only called when `in_flight_ops == 0 && !pool->in_dispatch` (all workers were idle at fork). */
static void pool_abandon_forked_child(ptok_thread_pool_t *pool) {
  if (pool == NULL || ptok_atomic_u32_load_acq(&pool->in_dispatch) != 0U) {
    return;
  }
  for (size_t s = 0U; s <= pool->n_spawned; s++) {
    ptok_encoder_free(pool->slots[s].enc);
    free(pool->slots[s].toks);
    free(pool->slots[s].cached_chunk);
  }
  free(pool);
}

/* Reconcile `enc` in a child process after `fork()`.
   - Quiescent fork (`in_flight_ops == 0 && !pool->in_dispatch`): all `enc` buffers and worker slots
     were idle and consistent at `fork()`, so only the dead `pthread_t` pool wrapper is reclaimed.
   - Mid-flight concurrent fork (`in_flight_ops > 0 || pool->in_dispatch`): another parent thread
     was actively mutating `enc` or worker slots (potentially mid-`realloc`), so resizable/lazy
     pointers are detached without `free()` and fixed-size generation caches are reset in place. */
static void encoder_sync_after_fork(ptok_encoder_t *enc) {
  int64_t cur_pid = ptok_getpid();
  if (PTOK_LIKELY(enc->owner_pid == cur_pid)) {
    return;
  }
  uint32_t inflight = ptok_atomic_u32_load_acq(&enc->in_flight_ops);
  bool pool_busy = (enc->pool != NULL &&
                    ptok_atomic_u32_load_acq(&enc->pool->in_dispatch) != 0U);
  if (inflight == 0U && !pool_busy) {
    if (enc->pool != NULL) {
      pool_abandon_forked_child(enc->pool);
      enc->pool = NULL;
    }
    enc->owner_pid = cur_pid;
    return;
  }

  enc->pool = NULL;
  memset(enc->large_cache, 0, sizeof(enc->large_cache));
  enc->large_cache_alloc_bytes = 0U;
  enc->large_cache_hand = 0U;
  enc->lin_memo = NULL;
  if (enc->short_cache != NULL) {
    memset(enc->short_cache, 0, PTOK_SHORT_CACHE_CAP * sizeof(*enc->short_cache));
  }
  bert_chunk_cache_reset(enc);
  enc->scratch_cap_bytes = 0U;
  enc->alive = NULL;
  enc->prev_idx = NULL;
  enc->next_idx = NULL;
  enc->cur_tok = NULL;
  enc->heap = NULL;
  enc->meta_cap = 0U;
  enc->meta_buf = NULL;
  enc->norm_cap = 0U;
  enc->norm_buf = NULL;
  enc->viterbi_cap = 0U;
  enc->viterbi_score = NULL;
  enc->viterbi_prev = NULL;
  enc->viterbi_tok = NULL;
  piece_cache_clear(&enc->piece_cache);
  if (enc->pair_cache != NULL) {
    for (size_t s = 0U; s < PTOK_DYN_PAIR_CACHE_CAP; s++) {
      enc->pair_cache[s].gen = 0U;
    }
  }
  enc->cache_gen = 1U;
  enc->pair_cache_gen = 1U;
  ptok_atomic_u32_store_rel(&enc->in_flight_ops, 0U);
  enc->owner_pid = cur_pid;
}

static void pool_execute_slot(ptok_pool_slot_t *slot) {
  if (!slot->is_single_piece_linear && slot->cached_chunk_len != 0U &&
      slot->cached_chunk_len == slot->chunk_len &&
      slot->cached_span_flags == slot->span_flags &&
      memcmp(slot->cached_chunk, slot->chunk_ptr, slot->chunk_len) == 0) {
    slot->status = PTOK_OK;
    return;
  }
  /* A new job can overwrite the token buffer, including on failure. */
  slot->cached_chunk_len = 0U;
  const ptok_vocab_t *vocab = slot->pool->vocab;
  size_t need_cap = slot->chunk_len + 64U;
  if (vocab->profile == PTOK_PROFILE_METASPACE_SPLIT && !slot->is_single_piece_linear) {
    if (slot->chunk_len <= (((size_t)-1) - 64U) / 3U) {
      need_cap = slot->chunk_len * 3U + 64U;
    }
  }
  if (need_cap > slot->toks_cap) {
    if (need_cap > ((size_t)-1) / sizeof(uint32_t)) {
      slot->status = PTOK_ERR_OOM;
      slot->linear_ok = false;
      return;
    }
    uint32_t *nb = (uint32_t *)realloc(slot->toks, need_cap * sizeof(uint32_t));
    if (nb == NULL) {
      slot->status = PTOK_ERR_OOM;
      slot->linear_ok = false;
      return;
    }
    slot->toks = nb;
    slot->toks_cap = need_cap;
  }
  size_t wp = 0U;
  if (slot->is_single_piece_linear) {
    bool lok = false;
    ptok_status_t st = bpe_merge_linear_backtrack(
      slot->enc, slot->chunk_ptr, slot->chunk_len, slot->toks, slot->toks_cap, &wp, &lok);
    slot->status = st;
    slot->n_toks = wp;
    slot->linear_ok = (st == PTOK_OK && lok && wp <= slot->toks_cap);
    return;
  }
  ptok_status_t st = encode_span_ordinary_ex(
    vocab, slot->enc, slot->chunk_ptr, slot->chunk_len,
    slot->span_flags, slot->toks, slot->toks_cap, &wp);
  if (st == PTOK_OK && wp > slot->toks_cap) {
    if (wp > ((size_t)-1) / sizeof(uint32_t)) {
      slot->status = PTOK_ERR_OOM;
      return;
    }
    uint32_t *nb = (uint32_t *)realloc(slot->toks, wp * sizeof(uint32_t));
    if (nb == NULL) {
      slot->status = PTOK_ERR_OOM;
      return;
    }
    slot->toks = nb;
    slot->toks_cap = wp;
    wp = 0U;
    ptok_encoder_clear_cache(slot->enc);
    st = encode_span_ordinary_ex(
      vocab, slot->enc, slot->chunk_ptr, slot->chunk_len,
      slot->span_flags, slot->toks, slot->toks_cap, &wp);
  }
  slot->n_toks = wp;
  slot->status = st;
  if (st == PTOK_OK && wp <= slot->toks_cap &&
      slot->chunk_len <= PTOK_MAX_CACHED_PAR_CHUNK) {
    if (slot->chunk_len > slot->cached_chunk_cap) {
      uint8_t *key = (uint8_t *)realloc(slot->cached_chunk, slot->chunk_len);
      if (key == NULL) {
        return;
      }
      slot->cached_chunk = key;
      slot->cached_chunk_cap = slot->chunk_len;
    }
    memcpy(slot->cached_chunk, slot->chunk_ptr, slot->chunk_len);
    slot->cached_chunk_len = slot->chunk_len;
    slot->cached_span_flags = slot->span_flags;
  }
}

static void *pool_worker_loop(void *arg) {
  ptok_pool_slot_t *slot = (ptok_pool_slot_t *)arg;
  ptok_thread_pool_t *pool = slot->pool;
  uint64_t my_epoch = slot->seen_epoch;
  for (;;) {
    uint64_t ep = ptok_atomic_u64_load_acq(&pool->atomic_epoch);
    if (ep == my_epoch && ptok_atomic_u32_load_acq(&pool->atomic_shutdown) == 0U) {
      for (uint32_t spin = 0U; spin < 8192U; spin++) {
        ptok_cpu_relax();
        ep = ptok_atomic_u64_load_acq(&pool->atomic_epoch);
        if (ep != my_epoch || ptok_atomic_u32_load_acq(&pool->atomic_shutdown) != 0U) {
          break;
        }
      }
    }
    if (ep == my_epoch && ptok_atomic_u32_load_acq(&pool->atomic_shutdown) == 0U) {
      ptok_mutex_lock(&pool->mu);
      pool->n_sleeping++;
      while (ptok_atomic_u32_load_acq(&pool->atomic_shutdown) == 0U &&
             ptok_atomic_u64_load_acq(&pool->atomic_epoch) == my_epoch) {
        ptok_cond_wait(&pool->cv_work, &pool->mu);
      }
      pool->n_sleeping--;
      ep = ptok_atomic_u64_load_acq(&pool->atomic_epoch);
      ptok_mutex_unlock(&pool->mu);
    }
    if (ptok_atomic_u32_load_acq(&pool->atomic_shutdown) != 0U) {
      return NULL;
    }
    my_epoch = ep;
    slot->seen_epoch = ep;
    if (slot->slot_idx < pool->active_slots) {
      pool_execute_slot(slot);
    }
    ptok_atomic_u32_fetch_sub(&pool->atomic_pending, 1U);
  }
}

static ptok_status_t pool_encoder_create(const ptok_thread_pool_t *pool, ptok_encoder_t **out_enc) {
  ptok_status_t st = ptok_encoder_create(pool->vocab, out_enc);
  if (st == PTOK_OK && pool->cache_bytes != (*out_enc)->piece_cache_bytes) {
    st = ptok_encoder_set_cache_bytes(*out_enc, pool->cache_bytes);
    if (st != PTOK_OK) {
      ptok_encoder_free(*out_enc);
      *out_enc = NULL;
    }
  }
  return st;
}

static ptok_thread_pool_t *pool_create(const ptok_vocab_t *vocab, size_t cache_bytes) {
  ptok_thread_pool_t *pool = (ptok_thread_pool_t *)calloc(1U, sizeof(ptok_thread_pool_t));
  if (pool == NULL) {
    return NULL;
  }
  if (ptok_mutex_init(&pool->mu) != 0) {
    free(pool);
    return NULL;
  }
  if (ptok_cond_init(&pool->cv_work) != 0) {
    ptok_mutex_destroy(&pool->mu);
    free(pool);
    return NULL;
  }
  pool->vocab = vocab;
  pool->cache_bytes = cache_bytes;
  pool->owner_pid = ptok_getpid();
  pool->online_cpus = ptok_online_cpus();
  pool->slots[0].pool = pool;
  pool->slots[0].slot_idx = 0U;
  if (pool_encoder_create(pool, &pool->slots[0].enc) != PTOK_OK) {
    ptok_cond_destroy(&pool->cv_work);
    ptok_mutex_destroy(&pool->mu);
    free(pool);
    return NULL;
  }
  return pool;
}

static size_t pool_ensure_slots(ptok_encoder_t *enc, size_t want_slots) {
  if (want_slots > PTOK_MAX_PAR_WORKERS) {
    want_slots = PTOK_MAX_PAR_WORKERS;
  }
  if (enc->pool != NULL && enc->pool->owner_pid != ptok_getpid()) {
    pool_abandon_forked_child(enc->pool);
    enc->pool = NULL;
  }
  if (enc->pool == NULL) {
    enc->pool = pool_create(enc->vocab, enc->piece_cache_bytes);
    if (enc->pool == NULL) {
      return 1U;
    }
  }
  ptok_thread_pool_t *pool = enc->pool;
  size_t want_bg = want_slots > 1U ? (want_slots - 1U) : 0U;
  if (pool->n_spawned >= want_bg) {
    return pool->n_spawned + 1U;
  }
  ptok_mutex_lock(&pool->mu);
  uint64_t cur_ep = ptok_atomic_u64_load_rlx(&pool->atomic_epoch);
  while (pool->n_spawned < want_bg) {
    size_t s = pool->n_spawned + 1U;
    pool->slots[s].pool = pool;
    pool->slots[s].slot_idx = s;
    pool->slots[s].seen_epoch = cur_ep;
    if (pool_encoder_create(pool, &pool->slots[s].enc) != PTOK_OK) {
      break;
    }
    if (ptok_thread_create(&pool->tids[s], pool_worker_loop, &pool->slots[s]) != 0) {
      ptok_encoder_free(pool->slots[s].enc);
      pool->slots[s].enc = NULL;
      break;
    }
    pool->n_spawned = s;
  }
  size_t total = pool->n_spawned + 1U;
  ptok_mutex_unlock(&pool->mu);
  return total;
}

static void pool_dispatch_and_wait(ptok_thread_pool_t *pool, size_t n_active) {
  ptok_atomic_u32_store_rel(&pool->in_dispatch, 1U);
  pool->active_slots = n_active;
  ptok_atomic_u32_store_rel(&pool->atomic_pending, (uint32_t)pool->n_spawned);

  ptok_mutex_lock(&pool->mu);
  uint64_t next_ep = ptok_atomic_u64_load_rlx(&pool->atomic_epoch) + 1ULL;
  ptok_atomic_u64_store_rel(&pool->atomic_epoch, next_ep);
  bool need_wake = (pool->n_sleeping > 0U);
  if (need_wake) {
    ptok_cond_broadcast(&pool->cv_work);
  }
  ptok_mutex_unlock(&pool->mu);

  pool_execute_slot(&pool->slots[0]);

  /* Give runnable workers CPU time when there are more workers than available CPUs. */
  bool oversubscribed = pool->n_spawned >= pool->online_cpus;
  unsigned spins = 0U;
  while (ptok_atomic_u32_load_acq(&pool->atomic_pending) > 0U) {
    if (oversubscribed && ++spins == 64U) {
      ptok_thread_yield();
      spins = 0U;
    } else {
      ptok_cpu_relax();
    }
  }
  ptok_atomic_u32_store_rel(&pool->in_dispatch, 0U);
}

static void pool_clear_or_abandon_on_fork(ptok_encoder_t *enc) {
  ptok_thread_pool_t *pool = enc->pool;
  if (pool == NULL) {
    return;
  }
  if (pool->owner_pid != ptok_getpid()) {
    pool_abandon_forked_child(pool);
    enc->pool = NULL;
    return;
  }
  for (size_t s = 0U; s <= pool->n_spawned; s++) {
    /* Invalidate the result and retain the allocated key buffer for the next dispatch. */
    pool->slots[s].cached_chunk_len = 0U;
    if (pool->slots[s].enc != NULL) {
      ptok_encoder_clear_cache(pool->slots[s].enc);
    }
  }
}

size_t ptok_test_pool_workers(const ptok_encoder_t *enc) {
  return enc->pool == NULL ? 0U : enc->pool->n_spawned;
}

static void pool_destroy(ptok_thread_pool_t *pool) {
  if (pool == NULL) {
    return;
  }
  if (pool->owner_pid != ptok_getpid()) {
    pool_abandon_forked_child(pool);
    return;
  }
  ptok_mutex_lock(&pool->mu);
  ptok_atomic_u32_store_rel(&pool->atomic_shutdown, 1U);
  ptok_cond_broadcast(&pool->cv_work);
  size_t n_bg = pool->n_spawned;
  ptok_mutex_unlock(&pool->mu);

  for (size_t s = 1U; s <= n_bg; s++) {
    ptok_thread_join(pool->tids[s]);
  }
  for (size_t s = 0U; s <= n_bg; s++) {
    ptok_encoder_free(pool->slots[s].enc);
    free(pool->slots[s].toks);
    free(pool->slots[s].cached_chunk);
  }
  ptok_cond_destroy(&pool->cv_work);
  ptok_mutex_destroy(&pool->mu);
  free(pool);
}

static size_t input_period(const uint8_t *piece, size_t piece_len, size_t max_period) {
  if (piece_len < max_period + 8U) {
    return 0U;
  }
  size_t period = 2U;
  while (period <= max_period && memcmp(piece, piece + period, 8U) != 0) {
    period++;
  }
  return period <= max_period && memcmp(piece, piece + period, piece_len - period) == 0 ? period : 0U;
}

static ptok_status_t copy_periodic_tokens(
  const uint32_t *tile_tokens, size_t tile_count, size_t tiles,
  const uint32_t *tail_tokens, size_t tail_count,
  uint32_t *out_tokens, size_t out_cap, size_t *out_len
) {
  size_t repeated = tiles * tile_count;
  *out_len = repeated + tail_count;
  if (*out_len > out_cap) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  if (out_tokens != NULL) {
    memcpy(out_tokens, tile_tokens, tile_count * sizeof(uint32_t));
    for (size_t copied = tile_count; copied < repeated;) {
      size_t extra = repeated - copied < copied ? repeated - copied : copied;
      memcpy(out_tokens + copied, out_tokens, extra * sizeof(uint32_t));
      copied += extra;
    }
    memcpy(out_tokens + repeated, tail_tokens, tail_count * sizeof(uint32_t));
  }
  return PTOK_OK;
}

enum { PTOK_BPE_MAX_PERIOD = 256U };

/* The caller has verified the period across this entire piece. Both token seams still need checking. */
static bool try_periodic_bpe_bytes(
  ptok_encoder_t *enc, const uint8_t *piece, size_t piece_len, size_t period, uint32_t *out_tokens,
  size_t out_cap, size_t *out_len, ptok_status_t *out_status
) {
  enum { MAX_TILE = 512U, MIN_TILE = 64U };
  if (enc == NULL || period == 0U || period > PTOK_BPE_MAX_PERIOD) {
    return false;
  }
  const ptok_vocab_t *vocab = enc->vocab;
  uint32_t tile_tokens[MAX_TILE], tail_tokens[MAX_TILE];
  for (size_t tile_len = ((MIN_TILE + period - 1U) / period) * period;
       tile_len <= MAX_TILE; tile_len *= 2U) {
    size_t tile_count = 0U, tail_count = 0U;
    bool tile_ok = false, tail_ok = false;
    size_t tiles = piece_len / tile_len;
    size_t tail_start = tiles * tile_len;
    if (bpe_merge_linear_backtrack(enc, piece, tile_len, tile_tokens, MAX_TILE,
          &tile_count, &tile_ok) != PTOK_OK || !tile_ok || tile_count == 0U || tile_count > tile_len) {
      continue;
    }
    uint32_t last = tile_tokens[tile_count - 1U];
    if (!is_pair_boundary_valid_bpe_bytes(
          vocab, enc->lin_memo, enc->pair_cache_gen, last, tile_tokens[0])) {
      continue;
    }
    if (bpe_merge_linear_backtrack(enc, piece + tail_start, piece_len - tail_start, tail_tokens,
          MAX_TILE, &tail_count, &tail_ok) != PTOK_OK || !tail_ok || tail_count > piece_len - tail_start ||
        (tail_count != 0U && !is_pair_boundary_valid_bpe_bytes(
          vocab, enc->lin_memo, enc->pair_cache_gen, last, tail_tokens[0]))) {
      continue;
    }
    /* The linear encoder certifies each tile's internal pairs. The checked seams complete
       the certificate of PtokBpeSpec.theorem_pair_verified_bpe_encode_piece for the input. */
    *out_status = copy_periodic_tokens(
      tile_tokens, tile_count, tiles, tail_tokens, tail_count, out_tokens, out_cap, out_len);
    if (*out_status == PTOK_OK) {
      large_cache_store(enc, piece, piece_len, out_tokens, out_cap, 0U, *out_len, true);
    }
    return true;
  }
  return false;
}

static bool try_homogeneous_bpe_bytes(
  const ptok_vocab_t *vocab, ptok_encoder_t *enc, const uint8_t *text, size_t text_len,
  uint32_t *out_tokens, size_t out_cap, size_t *out_len, ptok_status_t *out_status
) {
  if (!is_homogeneous_piece(text, text_len)) {
    return false;
  }
  bool fast_ok = true;
  size_t wp = 0U;
  ptok_status_t st = bpe_merge_homogeneous_exact(vocab, text, text_len, out_tokens, out_cap, &wp, &fast_ok);
  if (!fast_ok) {
    return false;
  }
  *out_len = wp;
  if (st == PTOK_OK && wp <= out_cap) {
    large_cache_store(enc, text, text_len, out_tokens, out_cap, 0U, wp, true);
  }
  *out_status = st == PTOK_OK && wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : st;
  return true;
}

/* Seam-Verified Multi-Thread Single-Piece Linear BPE (justified by `PtokBpeSpec.theorem_pair_verified_bpe_encode_piece`):
   splits a single `>= 32 KiB` non-homogeneous `BPE_BYTES` piece across `P` workers, verifies every seam
   `(last_tok(c), first_tok(c+1))`, and re-encodes at most a tiny `<= 48`-token bridge at any unmerged seam! */
static bool parallel_try_single_piece_bpe_bytes(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *piece,
  size_t piece_len,
  size_t n_threads,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  ptok_status_t *out_status
) {
  if (vocab->model_kind != PTOK_MODEL_BPE_BYTES || piece_len < 32768U) {
    return false;
  }
  if (opt_enc != NULL && piece_len <= PTOK_LARGE_CACHE_MAX_KEY) {
    size_t wp = 0U;
    ptok_status_t lst = PTOK_OK;
    if (large_cache_lookup(opt_enc, piece, piece_len, out_tokens, out_cap, &wp, &lst, false)) {
      *out_len = wp;
      if (lst != PTOK_OK) {
        *out_status = lst;
      } else {
        *out_status = wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
      }
      return true;
    }
  }
  if (try_homogeneous_bpe_bytes(vocab, opt_enc, piece, piece_len, out_tokens, out_cap, out_len, out_status)) {
    return true;
  }
  if (opt_enc != NULL && try_periodic_bpe_bytes(
        opt_enc, piece, piece_len, input_period(piece, piece_len, PTOK_BPE_MAX_PERIOD),
        out_tokens, out_cap, out_len, out_status)) {
    return true;
  }

  size_t n_parts = piece_len / 8192U;
  if (n_parts > n_threads) n_parts = n_threads;
  if (n_parts > PTOK_MAX_PAR_WORKERS) n_parts = PTOK_MAX_PAR_WORKERS;
  if (n_parts < 2U) {
    return false;
  }

  /* Ensure immutable prefix masks exist before waking workers */
  (void)ptok_vocab_get_lin_masks(vocab);

  size_t c_bounds[PTOK_MAX_PAR_WORKERS + 1U];
  for (size_t c = 0U; c < n_parts; c++) {
    c_bounds[c] = (piece_len * c) / n_parts;
  }
  c_bounds[n_parts] = piece_len;

  const uint32_t *w_toks[PTOK_MAX_PAR_WORKERS];
  size_t w_len[PTOK_MAX_PAR_WORKERS];
  ptok_par_worker_t tmp_workers[PTOK_MAX_PAR_WORKERS];
  memset(tmp_workers, 0, sizeof(tmp_workers));
  bool used_tmp_workers = false;
  bool all_ok = true;

  if (opt_enc != NULL && pool_ensure_slots(opt_enc, n_parts) >= n_parts) {
    ptok_thread_pool_t *pool = opt_enc->pool;
    for (size_t c = 0U; c < n_parts; c++) {
      pool->slots[c].chunk_ptr = piece + c_bounds[c];
      pool->slots[c].chunk_len = c_bounds[c + 1U] - c_bounds[c];
      pool->slots[c].span_flags = c == 0U ? (uint8_t)PTOK_SPAN_INPUT : 0U;
      pool->slots[c].is_single_piece_linear = true;
      pool->slots[c].linear_ok = false;
      pool->slots[c].status = PTOK_OK;
    }
    pool_dispatch_and_wait(pool, n_parts);
    for (size_t c = 0U; c < n_parts; c++) {
      if (!pool->slots[c].linear_ok || pool->slots[c].n_toks < 64U) {
        all_ok = false;
      }
      w_toks[c] = pool->slots[c].toks;
      w_len[c] = pool->slots[c].n_toks;
    }
  } else {
    used_tmp_workers = true;
    ptok_thread_t tids[PTOK_MAX_PAR_WORKERS];
    bool spawned[PTOK_MAX_PAR_WORKERS];
    memset(spawned, 0, sizeof(spawned));
    for (size_t c = 0U; c < n_parts; c++) {
      tmp_workers[c].vocab = vocab;
      tmp_workers[c].chunk_ptr = piece + c_bounds[c];
      tmp_workers[c].chunk_len = c_bounds[c + 1U] - c_bounds[c];
      tmp_workers[c].span_flags = c == 0U ? (uint8_t)PTOK_SPAN_INPUT : 0U;
      tmp_workers[c].is_single_piece_linear = true;
      tmp_workers[c].status = PTOK_OK;
    }
    for (size_t c = 1U; c < n_parts; c++) {
      if (ptok_thread_create(&tids[c], parallel_encode_worker_main, &tmp_workers[c]) == 0) {
        spawned[c] = true;
      } else {
        parallel_encode_worker_main(&tmp_workers[c]);
      }
    }
    parallel_encode_worker_main(&tmp_workers[0]);
    for (size_t c = 1U; c < n_parts; c++) {
      if (spawned[c]) {
        ptok_thread_join(tids[c]);
      }
    }
    for (size_t c = 0U; c < n_parts; c++) {
      if (!tmp_workers[c].linear_ok || tmp_workers[c].n_toks < 64U) {
        all_ok = false;
      }
      w_toks[c] = tmp_workers[c].toks;
      w_len[c] = tmp_workers[c].n_toks;
    }
  }

  if (!all_ok) {
    if (used_tmp_workers) {
      for (size_t c = 0U; c < n_parts; c++) free(tmp_workers[c].toks);
    }
    return false;
  }

  ptok_encoder_t *seam_enc = opt_enc;
  ptok_encoder_t local_seam_enc;
  if (seam_enc == NULL) {
    memset(&local_seam_enc, 0, sizeof(local_seam_enc));
    local_seam_enc.vocab = vocab;
    local_seam_enc.cache_gen = 1U;
    local_seam_enc.pair_cache_gen = 1U;
    seam_enc = &local_seam_enc;
  }
  (void)ensure_lin_memo(seam_enc);

  size_t trim_left[PTOK_MAX_PAR_WORKERS];
  size_t trim_right[PTOK_MAX_PAR_WORKERS];
  size_t bridge_off[PTOK_MAX_PAR_WORKERS];
  size_t bridge_len[PTOK_MAX_PAR_WORKERS];
  uint32_t *bridge_pool = NULL;
  size_t bridge_used = 0U;
  memset(trim_left, 0, sizeof(trim_left));
  memset(trim_right, 0, sizeof(trim_right));
  memset(bridge_off, 0, sizeof(bridge_off));
  memset(bridge_len, 0, sizeof(bridge_len));

  bool seams_ok = true;
  for (size_t c = 0U; c + 1U < n_parts; c++) {
    uint32_t lt0 = w_toks[c][w_len[c] - 1U];
    uint32_t rt0 = w_toks[c + 1U][0U];
    if (is_pair_boundary_valid_bpe_bytes(
          vocab, seam_enc->lin_memo, seam_enc->pair_cache_gen, lt0, rt0)) {
      continue;
    }
    if (bridge_pool == NULL) {
      bridge_pool = (uint32_t *)malloc(2048U * sizeof(uint32_t));
      if (bridge_pool == NULL) {
        seams_ok = false;
        break;
      }
    }
    static const size_t k_peels[3] = {4U, 12U, 24U};
    bool healed = false;
    for (size_t attempt = 0U; attempt < 3U; attempt++) {
      size_t K = k_peels[attempt];
      size_t bytes_l = 0U;
      for (size_t j = 1U; j <= K; j++) {
        bytes_l += (size_t)vocab->id_table[w_toks[c][w_len[c] - j]].len;
      }
      size_t bytes_r = 0U;
      for (size_t j = 0U; j < K; j++) {
        bytes_r += (size_t)vocab->id_table[w_toks[c + 1U][j]].len;
      }
      size_t b_start = c_bounds[c + 1U] - bytes_l;
      size_t b_span = bytes_l + bytes_r;
      if (bridge_used + b_span > 2048U) {
        break;
      }
      size_t nb = 0U;
      bool bok = false;
      ptok_status_t bst = bpe_merge_linear_backtrack(
        seam_enc, piece + b_start, b_span,
        bridge_pool + bridge_used, 2048U - bridge_used, &nb, &bok);
      if (bst != PTOK_OK || !bok || nb == 0U || nb > 2048U - bridge_used) {
        continue;
      }
      uint32_t anchor_l = w_toks[c][w_len[c] - K - 1U];
      uint32_t anchor_r = w_toks[c + 1U][K];
      if (is_pair_boundary_valid_bpe_bytes(
            vocab, seam_enc->lin_memo, seam_enc->pair_cache_gen,
            anchor_l, bridge_pool[bridge_used]) &&
          is_pair_boundary_valid_bpe_bytes(
            vocab, seam_enc->lin_memo, seam_enc->pair_cache_gen,
            bridge_pool[bridge_used + nb - 1U], anchor_r)) {
        trim_right[c] = K;
        trim_left[c + 1U] = K;
        bridge_off[c] = bridge_used;
        bridge_len[c] = nb;
        bridge_used += nb;
        healed = true;
        break;
      }
    }
    if (!healed) {
      seams_ok = false;
      break;
    }
  }

  if (opt_enc == NULL) {
    free(local_seam_enc.lin_memo);
    free(local_seam_enc.alive);
    free(local_seam_enc.prev_idx);
    free(local_seam_enc.next_idx);
    free(local_seam_enc.cur_tok);
    free(local_seam_enc.heap);
  }

  if (!seams_ok) {
    free(bridge_pool);
    if (used_tmp_workers) {
      for (size_t c = 0U; c < n_parts; c++) free(tmp_workers[c].toks);
    }
    return false;
  }

  size_t total_toks = 0U;
  for (size_t c = 0U; c < n_parts; c++) {
    size_t kept = w_len[c] - trim_left[c] - trim_right[c];
    if (!checked_add_sz(total_toks, kept, &total_toks) ||
        !checked_add_sz(total_toks, bridge_len[c], &total_toks)) {
      free(bridge_pool);
      if (used_tmp_workers) {
        for (size_t k = 0U; k < n_parts; k++) free(tmp_workers[k].toks);
      }
      *out_status = PTOK_ERR_BUFFER_TOO_SMALL;
      return true;
    }
  }

  *out_len = total_toks;
  if (total_toks > out_cap) {
    free(bridge_pool);
    if (used_tmp_workers) {
      for (size_t c = 0U; c < n_parts; c++) free(tmp_workers[c].toks);
    }
    *out_status = PTOK_ERR_BUFFER_TOO_SMALL;
    return true;
  }

  if (out_tokens != NULL) {
    size_t wp = 0U;
    for (size_t c = 0U; c < n_parts; c++) {
      size_t kept = w_len[c] - trim_left[c] - trim_right[c];
      if (kept > 0U) {
        memcpy(out_tokens + wp, w_toks[c] + trim_left[c], kept * sizeof(uint32_t));
        wp += kept;
      }
      if (bridge_len[c] > 0U) {
        memcpy(out_tokens + wp, bridge_pool + bridge_off[c], bridge_len[c] * sizeof(uint32_t));
        wp += bridge_len[c];
      }
    }
    large_cache_store(opt_enc, piece, piece_len, out_tokens, out_cap, 0U, total_toks, true);
  }

  free(bridge_pool);

  if (used_tmp_workers) {
    for (size_t c = 0U; c < n_parts; c++) free(tmp_workers[c].toks);
  }
  *out_status = PTOK_OK;
  return true;
}

static bool vocab_blocks_parallel_split(const ptok_vocab_t *vocab) {
  if (vocab->has_nonspecial_added) {
    return true;
  }
  for (size_t s = 0U; s < PTOK_MAX_NORM_STEPS && vocab->norm_steps[s] != PTOK_NORM_OP_NONE; s++) {
    uint8_t op = vocab->norm_steps[s];
    if (op == PTOK_NORM_OP_STRIP_LEFT || op == PTOK_NORM_OP_STRIP_RIGHT ||
        op == PTOK_NORM_OP_PREPEND_META || op == PTOK_NORM_OP_WS_COLLAPSE) {
      return true;
    }
  }
  return false;
}

static bool try_periodic_spans(
  const ptok_vocab_t *vocab, ptok_encoder_t *enc,
  const uint8_t *text, size_t text_len, uint32_t *out_tokens,
  size_t out_cap, size_t *out_len, ptok_status_t *out_status
) {
  enum { MAX_PERIOD = 1024U };
  size_t period = input_period(text, text_len, MAX_PERIOD);
  if (period == 0U) {
    return false;
  }
  /* In CL100K and O200K a repeated lowercase ASCII word is one piece. The verified
     period lets us prove this by inspecting one copy, without scanning for splits. */
  if (period <= PTOK_BPE_MAX_PERIOD) {
    size_t i = 0U;
    while (i < period && text[i] >= 'a' && text[i] <= 'z') {
      i++;
    }
    if (i == period) {
      return try_periodic_bpe_bytes(enc, text, text_len, period, out_tokens, out_cap, out_len, out_status);
    }
  }
  if (find_safe_parallel_split(vocab->profile, text, text_len, period, period + 1U, false) != period) {
    return false;
  }
  uint32_t tile_tokens[MAX_PERIOD], tail_tokens[2U * MAX_PERIOD];
  size_t tile_count = 0U, tail_count = 0U;
  size_t tiles = text_len / period - 1U;
  /* Keep the last complete period with the tail. A tail may truncate the UTF-8 sequence
     used to recognize a boundary, so only cut where another full period follows. */
  size_t tail_start = tiles * period;
  ptok_status_t st = encode_span_ordinary_ex(
    vocab, enc, text, period, PTOK_SPAN_INPUT, tile_tokens, MAX_PERIOD, &tile_count);
  if (st != PTOK_OK || tile_count == 0U || tile_count > period) {
    return false;
  }
  st = encode_span_ordinary_ex(
    vocab, enc, text + tail_start, text_len - tail_start, 0U, tail_tokens, 2U * MAX_PERIOD, &tail_count);
  if (st != PTOK_OK || tail_count > text_len - tail_start) {
    return false;
  }
  *out_status = copy_periodic_tokens(
    tile_tokens, tile_count, tiles, tail_tokens, tail_count, out_tokens, out_cap, out_len);
  return true;
}

/* CL100K and O200K keep a single space after a comma separate from an ASCII digit run. */
static size_t find_number_space_split(const uint8_t *text, size_t start, size_t end) {
  const uint8_t *cur = text + start - 2U;
  const uint8_t *limit = text + end - 2U;
  while (cur < limit) {
    const uint8_t *comma = memchr(cur, ',', (size_t)(limit - cur));
    if (comma == NULL) {
      break;
    }
    if (comma[1] == ' ' && (uint8_t)(comma[2] - '0') < 10U) {
      return (size_t)(comma - text) + 2U;
    }
    cur = comma + 1U;
  }
  return 0U;
}

static size_t find_parallel_chunks(
  ptok_profile_t prof,
  const uint8_t *text,
  size_t text_len,
  size_t n_threads,
  bool word_spaces,
  bool allow_alternative,
  size_t *bounds
) {
  bounds[0] = 0U;
  size_t n_chunks = 0U;
  size_t cur_start = 0U;
  for (size_t c = 1U; c < n_threads; c++) {
    size_t target = (text_len * c) / n_threads;
    if (target <= cur_start + 4096U) {
      continue;
    }
    size_t sp = find_safe_parallel_split(prof, text, text_len, target, text_len - 4096U, word_spaces);
    if (allow_alternative && (sp == 0U || sp - target > 4096U)) {
      size_t end = target + 4096U;
      if (end > text_len - 4096U) {
        end = text_len - 4096U;
      }
      size_t nearby = find_number_space_split(text, target, end);
      if (nearby == 0U) {
        nearby = find_safe_parallel_split(prof, text, text_len, target, end, true);
      }
      if (nearby != 0U) {
        sp = nearby;
      }
    }
    if (sp == 0U) {
      break;
    }
    n_chunks++;
    bounds[n_chunks] = sp;
    cur_start = sp;
  }
  n_chunks++;
  bounds[n_chunks] = text_len;
  return n_chunks;
}

static ptok_status_t encode_ordinary_parallel_core(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  size_t n_threads,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
) {
  ptok_profile_t prof = vocab->profile;
  size_t cpus = ptok_test_online_cpus != 0U ? ptok_test_online_cpus : ptok_online_cpus();
  if (n_threads == 1U || text_len < 65536U ||
      prof == PTOK_PROFILE_METASPACE_NOSPLIT || prof == PTOK_PROFILE_RAW ||
      vocab_blocks_parallel_split(vocab)) {
    n_threads = 1U;
  } else if (n_threads == 0U) {
    n_threads = cpus;
  }
  if (n_threads > PTOK_MAX_PAR_WORKERS) {
    n_threads = PTOK_MAX_PAR_WORKERS;
  }
  if (n_threads <= 1U) {
    if (opt_enc != NULL) {
      return ptok_encode_ordinary_reuse(opt_enc, text, text_len, out_tokens, out_cap, out_len);
    }
    ptok_encoder_t *enc = NULL;
    if (ptok_encoder_create(vocab, &enc) != PTOK_OK) {
      return PTOK_ERR_OOM;
    }
    ptok_status_t st = ptok_encode_ordinary_reuse(enc, text, text_len, out_tokens, out_cap, out_len);
    ptok_encoder_free(enc);
    return st;
  }

  /* Chunks of lines: more workers than CPUs only time-slice the same cores, and each extra chunk starts with a
     cold cache. A single long piece keeps the requested count: its parts get cheaper as they get shorter. */
  size_t chunk_threads = cpus >= 1U && n_threads > cpus ? cpus : n_threads;

  if (text_len <= PTOK_LARGE_CACHE_MAX_KEY) {
    size_t wp = 0U;
    ptok_status_t st = PTOK_OK;
    if (large_cache_lookup(opt_enc, text, text_len, out_tokens, out_cap, &wp, &st, true)) {
      *out_len = wp;
      return st == PTOK_OK && wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : st;
    }
  }

  size_t bounds[PTOK_MAX_PAR_WORKERS + 1U];
  bool allow_alternative = vocab_allows_word_space_split(vocab);
  ptok_status_t periodic_status = PTOK_OK;
  /* A run of one ASCII letter is a single pretoken in both supported byte-BPE profiles. */
  if (allow_alternative && (uint8_t)((text[0] | 32U) - 'a') < 26U &&
      try_homogeneous_bpe_bytes(vocab, opt_enc, text, text_len, out_tokens, out_cap, out_len, &periodic_status)) {
    return periodic_status;
  }
  if (allow_alternative &&
      try_periodic_spans(vocab, opt_enc, text, text_len, out_tokens, out_cap, out_len, &periodic_status)) {
    return periodic_status;
  }
  size_t n_chunks = find_parallel_chunks(prof, text, text_len, chunk_threads, false, allow_alternative, bounds);
  if (n_chunks == 1U && allow_alternative) {
    n_chunks = find_parallel_chunks(prof, text, text_len, chunk_threads, true, false, bounds);
  }

  if (n_chunks <= 1U) {
    if (vocab->model_kind == PTOK_MODEL_BPE_BYTES &&
        !vocab->byte_level_prefix_space &&
        vocab->norm_steps[0] == PTOK_NORM_OP_NONE &&
        !vocab->has_nonspecial_added &&
        vocab->metaspace_prepend == PTOK_METASPACE_NONE &&
        prof != PTOK_PROFILE_METASPACE_SPLIT &&
        prof != PTOK_PROFILE_METASPACE_NOSPLIT &&
        text_len > 0U) {
      bool valid_u8 = false;
      if (ptok_pretok_next_piece(prof, text, text_len, 0U, &valid_u8) == text_len) {
        ptok_status_t sp_st = PTOK_OK;
        if (parallel_try_single_piece_bpe_bytes(
              vocab, opt_enc, text, text_len, n_threads, out_tokens, out_cap, out_len, &sp_st)) {
          return sp_st;
        }
      }
    }
    if (opt_enc != NULL) {
      return ptok_encode_ordinary_reuse(opt_enc, text, text_len, out_tokens, out_cap, out_len);
    }
    ptok_encoder_t *enc = NULL;
    if (ptok_encoder_create(vocab, &enc) != PTOK_OK) {
      return PTOK_ERR_OOM;
    }
    ptok_status_t st = ptok_encode_ordinary_reuse(enc, text, text_len, out_tokens, out_cap, out_len);
    ptok_encoder_free(enc);
    return st;
  }

  if (opt_enc != NULL && pool_ensure_slots(opt_enc, n_chunks) >= n_chunks) {
    ptok_thread_pool_t *pool = opt_enc->pool;
    for (size_t c = 0U; c < n_chunks; c++) {
      pool->slots[c].chunk_ptr = text + bounds[c];
      pool->slots[c].chunk_len = bounds[c + 1U] - bounds[c];
      pool->slots[c].span_flags = c == 0U ? (uint8_t)PTOK_SPAN_INPUT : 0U;
      pool->slots[c].is_single_piece_linear = false;
      pool->slots[c].status = PTOK_OK;
    }
    pool_dispatch_and_wait(pool, n_chunks);

    size_t total_toks = 0U;
    ptok_status_t first_err = PTOK_OK;
    for (size_t c = 0U; c < n_chunks; c++) {
      if (pool->slots[c].status != PTOK_OK && first_err == PTOK_OK) {
        first_err = pool->slots[c].status;
      }
      if (!checked_add_sz(total_toks, pool->slots[c].n_toks, &total_toks)) {
        first_err = PTOK_ERR_BUFFER_TOO_SMALL;
      }
    }
    if (first_err == PTOK_OK) {
      *out_len = total_toks;
      if (total_toks > out_cap) {
        first_err = PTOK_ERR_BUFFER_TOO_SMALL;
      } else if (out_tokens != NULL) {
        size_t wp = 0U;
        for (size_t c = 0U; c < n_chunks; c++) {
          size_t nt = pool->slots[c].n_toks;
          if (nt > 0U) {
            memcpy(out_tokens + wp, pool->slots[c].toks, nt * sizeof(uint32_t));
            wp += nt;
          }
        }
      }
    }
    return first_err;
  }

  ptok_par_worker_t workers[PTOK_MAX_PAR_WORKERS];
  ptok_thread_t tids[PTOK_MAX_PAR_WORKERS];
  bool spawned[PTOK_MAX_PAR_WORKERS];
  memset(workers, 0, sizeof(workers));
  memset(spawned, 0, sizeof(spawned));

  for (size_t c = 0U; c < n_chunks; c++) {
    workers[c].vocab = vocab;
    workers[c].chunk_ptr = text + bounds[c];
    workers[c].chunk_len = bounds[c + 1U] - bounds[c];
    workers[c].span_flags = c == 0U ? (uint8_t)PTOK_SPAN_INPUT : 0U;
    workers[c].is_single_piece_linear = false;
    workers[c].status = PTOK_OK;
  }

  for (size_t c = 1U; c < n_chunks; c++) {
    if (ptok_thread_create(&tids[c], parallel_encode_worker_main, &workers[c]) == 0) {
      spawned[c] = true;
    } else {
      parallel_encode_worker_main(&workers[c]);
    }
  }
  parallel_encode_worker_main(&workers[0]);

  for (size_t c = 1U; c < n_chunks; c++) {
    if (spawned[c]) {
      ptok_thread_join(tids[c]);
    }
  }

  size_t total_toks = 0U;
  ptok_status_t first_err = PTOK_OK;
  for (size_t c = 0U; c < n_chunks; c++) {
    if (workers[c].status != PTOK_OK && first_err == PTOK_OK) {
      first_err = workers[c].status;
    }
    if (!checked_add_sz(total_toks, workers[c].n_toks, &total_toks)) {
      first_err = PTOK_ERR_BUFFER_TOO_SMALL;
    }
  }

  if (first_err == PTOK_OK) {
    *out_len = total_toks;
    if (total_toks > out_cap) {
      first_err = PTOK_ERR_BUFFER_TOO_SMALL;
    } else if (out_tokens != NULL) {
      size_t wp = 0U;
      for (size_t c = 0U; c < n_chunks; c++) {
        if (workers[c].n_toks > 0U) {
          memcpy(out_tokens + wp, workers[c].toks, workers[c].n_toks * sizeof(uint32_t));
          wp += workers[c].n_toks;
        }
      }
    }
  }

  for (size_t c = 0U; c < n_chunks; c++) {
    free(workers[c].toks);
  }
  return first_err;
}
#endif

ptok_status_t ptok_encode_ordinary_parallel(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  size_t n_threads,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
) {
  if (vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
#ifdef PTOK_CBMC
  /* In CBMC mode, exercise the exact chunk boundary splitter sequentially on inputs >= 2 bytes */
  if (n_threads >= 2U && text_len >= 2U && !vocab->has_nonspecial_added &&
      vocab->norm_steps[0] == PTOK_NORM_OP_NONE) {
    size_t sp = find_safe_parallel_split(vocab->profile, text, text_len, 1U, text_len, false);
    if (sp == 0U && vocab_allows_word_space_split(vocab)) {
      sp = find_safe_parallel_split(vocab->profile, text, text_len, 1U, text_len, true);
    }
    if (sp > 0U && sp < text_len) {
      size_t wp = 0U;
      ptok_status_t st0 = encode_span_ordinary_ex(vocab, NULL, text, sp, PTOK_SPAN_INPUT, out_tokens, out_cap, &wp);
      if (st0 != PTOK_OK) {
        *out_len = wp;
        return st0;
      }
      ptok_status_t st1 = encode_span_ordinary_ex(
        vocab, NULL, text + sp, text_len - sp, 0U, out_tokens, out_cap, &wp);
      *out_len = wp;
      if (st1 != PTOK_OK) {
        return st1;
      }
      return wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
    }
  }
  return ptok_encode_ordinary(vocab, text, text_len, out_tokens, out_cap, out_len);
#else
  return encode_ordinary_parallel_core(
    vocab, NULL, text, text_len, n_threads, out_tokens, out_cap, out_len);
#endif
}

ptok_status_t ptok_encode_ordinary_parallel_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  size_t n_threads,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
) {
  if (enc == NULL || enc->vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
#ifdef PTOK_CBMC
  (void)n_threads;
  return ptok_encode_ordinary_reuse(enc, text, text_len, out_tokens, out_cap, out_len);
#else
  encoder_sync_after_fork(enc);
  ptok_atomic_u32_fetch_add(&enc->in_flight_ops, 1U);
  ptok_status_t st = encode_ordinary_parallel_core(
    enc->vocab, enc, text, text_len, n_threads, out_tokens, out_cap, out_len);
  ptok_atomic_u32_fetch_sub(&enc->in_flight_ops, 1U);
  return st;
#endif
}

typedef struct special_filter {
  bool match_all;
  bool match_none;
  uint64_t words[PTOK_SPECIAL_BITSET_WORDS];
} special_filter_t;

static inline bool special_filter_is_empty(const special_filter_t *f) {
  if (f->match_none) return true;
  if (f->match_all) return false;
  for (size_t w = 0U; w < PTOK_SPECIAL_BITSET_WORDS; w++) {
    if (f->words[w] != 0ULL) return false;
  }
  return true;
}

static inline bool special_index_enabled(const special_filter_t *f, uint32_t s) {
  if (f->match_none) return false;
  if (f->match_all) return true;
  if (s >= PTOK_MAX_SPECIAL_TOKENS) return false;
  return ((f->words[s >> 6U] >> (s & 63U)) & 1ULL) != 0ULL;
}

/* Find earliest (and on tie, longest) occurrence of any true special token (`pad[0] == 0`)
   enabled in `filter` (plus `pad[0] == 1` pre-normalizer added tokens when `include_pre_nonspecial` is true). */
static bool find_earliest_special(
  const ptok_vocab_t *vocab,
  const special_filter_t *filter,
  bool include_pre_nonspecial,
  const uint8_t *text,
  size_t start_pos,
  size_t text_len,
  size_t *out_pos,
  size_t *out_match_len,
  uint32_t *out_token_id
) {
  if ((!include_pre_nonspecial && special_filter_is_empty(filter)) ||
      vocab->n_specials == 0U || start_pos >= text_len) {
    return false;
  }
#ifdef PTOK_CBMC
  bool all_lt = false;
#else
  bool all_lt = (vocab->special_first_mask_lo == (1ULL << 60U) &&
                 vocab->special_first_mask_hi == 0ULL &&
                 !vocab->has_high_byte_special);
#endif
  const uint8_t *blob = vocab->blob;
  size_t p = start_pos;
  while (p < text_len) {
    if (all_lt) {
      const void *hit = memchr(text + p, 60, text_len - p);
      if (hit == NULL) {
        return false;
      }
      p = (size_t)((const uint8_t *)hit - text);
    } else if (!special_first_byte_hit(vocab, text[p])) {
      p++;
      continue;
    }

    uint8_t fb = text[p];
    size_t best_len = 0U;
    uint32_t best_tid = 0U;
    for (uint32_t s = 0U; s < vocab->n_specials; s++) {
      if (vocab->specials[s].first_byte != fb) {
        continue;
      }
      uint8_t ak = vocab->specials[s].pad[0];
      bool enabled = (ak == 0U && special_index_enabled(filter, s)) ||
                     (include_pre_nonspecial && ak == 1U);
      if (!enabled) {
        continue;
      }
      size_t slen = (size_t)vocab->specials[s].len;
      if (slen > best_len && text_len - p >= slen &&
          PtokWire_slice_memeq((uint8_t *)text, (uint8_t *)blob, (uint32_t)p, vocab->specials[s].off, (uint32_t)slen)) {
        best_len = slen;
        best_tid = vocab->specials[s].token_id;
      }
    }
    if (best_len > 0U) {
      *out_pos = p;
      *out_match_len = best_len;
      *out_token_id = best_tid;
      return true;
    }
    p++;
  }
  return false;
}

static ptok_status_t encode_with_special_filters(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  ptok_special_mode_t mode,
  const special_filter_t *allowed,
  const special_filter_t *disallowed,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
) {
  if (mode == PTOK_SPECIAL_IGNORE_ALL || vocab->n_specials == 0U) {
    size_t wp = 0U;
    ptok_status_t st = encode_span_ordinary_ex(
      vocab, opt_enc, text, text_len, PTOK_SPAN_INPUT, out_tokens, out_cap, &wp);
    *out_len = wp;
    if (st != PTOK_OK) {
      return st;
    }
    return wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
  }

  /* Always enforce `disallowed` specials upfront across the entire text before any
     allowed-special or non-special `AddedToken` leftmost-longest splitting (`pulsetok.h` contract). */
  {
    size_t bad_pos = 0U, bad_len = 0U;
    uint32_t bad_tid = 0U;
    if (find_earliest_special(
          vocab, disallowed, false, text, 0U, text_len, &bad_pos, &bad_len, &bad_tid)) {
      *out_len = 0U;
      if (out_err_offset != NULL) {
        *out_err_offset = bad_pos;
      }
      return PTOK_ERR_DISALLOWED_SPECIAL;
    }
  }

  bool unify_pre_added = vocab->has_nonspecial_added;
  size_t wp = 0U;
  size_t cur = 0U;
  while (cur < text_len) {
    size_t hit_pos = 0U, hit_len = 0U;
    uint32_t hit_tid = 0U;
    if (!find_earliest_special(
          vocab, allowed, unify_pre_added, text, cur, text_len, &hit_pos, &hit_len, &hit_tid)) {
      ptok_status_t st = unify_pre_added
        ? encode_span_norm_and_postadded(
            vocab, opt_enc, text + cur, text_len - cur, cur == 0U ? (uint8_t)PTOK_SPAN_INPUT : (uint8_t)PTOK_SPAN_SEGMENT, out_tokens, out_cap, &wp)
        : encode_span_ordinary_ex(
            vocab, opt_enc, text + cur, text_len - cur, cur == 0U ? (uint8_t)PTOK_SPAN_INPUT : (uint8_t)PTOK_SPAN_SEGMENT, out_tokens, out_cap, &wp);
      if (st != PTOK_OK) {
        *out_len = wp;
        return st;
      }
      break;
    }
    if (hit_pos > cur) {
      ptok_status_t st = unify_pre_added
        ? encode_span_norm_and_postadded(
            vocab, opt_enc, text + cur, hit_pos - cur, cur == 0U ? (uint8_t)PTOK_SPAN_INPUT : (uint8_t)PTOK_SPAN_SEGMENT, out_tokens, out_cap, &wp)
        : encode_span_ordinary_ex(
            vocab, opt_enc, text + cur, hit_pos - cur, cur == 0U ? (uint8_t)PTOK_SPAN_INPUT : (uint8_t)PTOK_SPAN_SEGMENT, out_tokens, out_cap, &wp);
      if (st != PTOK_OK) {
        *out_len = wp;
        return st;
      }
    }
    if (wp < out_cap && out_tokens != NULL) {
      out_tokens[wp] = hit_tid;
    }
    if (!checked_add_sz(wp, 1U, &wp)) {
      *out_len = wp;
      return PTOK_ERR_BUFFER_TOO_SMALL;
    }
    cur = hit_pos + hit_len;
  }

  *out_len = wp;
  return wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
}

static void populate_valid_special_mask_words(
  const ptok_vocab_t *vocab,
  uint64_t out_valid[PTOK_SPECIAL_BITSET_WORDS]
) {
  for (size_t w = 0U; w < PTOK_SPECIAL_BITSET_WORDS; w++) {
    out_valid[w] = 0ULL;
  }
  uint32_t limit = vocab->n_specials <= PTOK_MAX_SPECIAL_TOKENS
    ? vocab->n_specials
    : PTOK_MAX_SPECIAL_TOKENS;
  for (uint32_t s = 0U; s < limit; s++) {
    if (vocab->specials[s].pad[0] == 0U) {
      out_valid[s >> 6U] |= (1ULL << (s & 63U));
    }
  }
}

static ptok_status_t encode_with_specials_impl(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  const ptok_encode_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
) {
  if (out_err_offset != NULL) {
    *out_err_offset = 0U;
  }
  ptok_special_mode_t mode = opts == NULL ? PTOK_SPECIAL_DISALLOW_ALL : opts->special_mode;

  special_filter_t allowed;
  special_filter_t disallowed;
  memset(&allowed, 0, sizeof(allowed));
  memset(&disallowed, 0, sizeof(disallowed));
  allowed.match_none = true;
  disallowed.match_none = true;

  if (mode == PTOK_SPECIAL_IGNORE_ALL) {
    /* handled in encode_with_special_filters */
  } else if (mode == PTOK_SPECIAL_DISALLOW_ALL) {
    disallowed.match_all = true;
    disallowed.match_none = false;
  } else if (mode == PTOK_SPECIAL_ALLOW_ALL) {
    allowed.match_all = true;
    allowed.match_none = false;
  } else if (mode == PTOK_SPECIAL_ALLOW_MASK) {
    uint64_t valid_words[PTOK_SPECIAL_BITSET_WORDS];
    populate_valid_special_mask_words(vocab, valid_words);
    allowed.match_none = false;
    allowed.words[0] = opts->allowed_mask & valid_words[0];

    disallowed.match_none = false;
    if (opts->use_custom_disallowed_mask) {
      disallowed.words[0] = opts->disallowed_mask & valid_words[0];
    } else {
      disallowed.words[0] = (~allowed.words[0]) & valid_words[0];
      for (size_t w = 1U; w < PTOK_SPECIAL_BITSET_WORDS; w++) {
        disallowed.words[w] = valid_words[w];
      }
    }
  } else {
    return PTOK_ERR_INVALID_ARG;
  }

  return encode_with_special_filters(
    vocab, opt_enc, text, text_len, mode, &allowed, &disallowed,
    out_tokens, out_cap, out_len, out_err_offset);
}

static ptok_status_t encode_with_bitset_impl(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  const ptok_special_bitset_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
) {
  if (out_err_offset != NULL) {
    *out_err_offset = 0U;
  }
  ptok_special_mode_t mode = opts == NULL ? PTOK_SPECIAL_DISALLOW_ALL : opts->special_mode;

  special_filter_t allowed;
  special_filter_t disallowed;
  memset(&allowed, 0, sizeof(allowed));
  memset(&disallowed, 0, sizeof(disallowed));
  allowed.match_none = true;
  disallowed.match_none = true;

  if (mode == PTOK_SPECIAL_IGNORE_ALL) {
    /* handled in encode_with_special_filters */
  } else if (mode == PTOK_SPECIAL_DISALLOW_ALL) {
    disallowed.match_all = true;
    disallowed.match_none = false;
  } else if (mode == PTOK_SPECIAL_ALLOW_ALL) {
    allowed.match_all = true;
    allowed.match_none = false;
  } else if (mode == PTOK_SPECIAL_ALLOW_MASK) {
    uint64_t valid_words[PTOK_SPECIAL_BITSET_WORDS];
    populate_valid_special_mask_words(vocab, valid_words);
    allowed.match_none = false;
    disallowed.match_none = false;
    for (size_t w = 0U; w < PTOK_SPECIAL_BITSET_WORDS; w++) {
      allowed.words[w] = opts->allowed_words[w] & valid_words[w];
      if (opts->use_custom_disallowed) {
        disallowed.words[w] = opts->disallowed_words[w] & valid_words[w];
      } else {
        disallowed.words[w] = (~allowed.words[w]) & valid_words[w];
      }
    }
  } else {
    return PTOK_ERR_INVALID_ARG;
  }

  return encode_with_special_filters(
    vocab, opt_enc, text, text_len, mode, &allowed, &disallowed,
    out_tokens, out_cap, out_len, out_err_offset);
}

ptok_status_t ptok_encode_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  const ptok_encode_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
) {
  if (enc == NULL || enc->vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
#ifndef PTOK_CBMC
  encoder_sync_after_fork(enc);
  ptok_atomic_u32_fetch_add(&enc->in_flight_ops, 1U);
#endif
  ptok_status_t st = encode_with_specials_impl(
    enc->vocab, enc, text, text_len, opts, out_tokens, out_cap, out_len, out_err_offset);
#ifndef PTOK_CBMC
  ptok_atomic_u32_fetch_sub(&enc->in_flight_ops, 1U);
#endif
  return st;
}

ptok_status_t ptok_encode(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  const ptok_encode_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
) {
  if (vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
  return encode_with_specials_impl(
    vocab, NULL, text, text_len, opts, out_tokens, out_cap, out_len, out_err_offset);
}

ptok_status_t ptok_encode_bitset_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  const ptok_special_bitset_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
) {
  if (enc == NULL || enc->vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
#ifndef PTOK_CBMC
  encoder_sync_after_fork(enc);
  ptok_atomic_u32_fetch_add(&enc->in_flight_ops, 1U);
#endif
  ptok_status_t st = encode_with_bitset_impl(
    enc->vocab, enc, text, text_len, opts, out_tokens, out_cap, out_len, out_err_offset);
#ifndef PTOK_CBMC
  ptok_atomic_u32_fetch_sub(&enc->in_flight_ops, 1U);
#endif
  return st;
}

ptok_status_t ptok_encode_bitset(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  const ptok_special_bitset_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
) {
  if (vocab == NULL || out_len == NULL ||
      (text_len > 0U && text == NULL) || (out_cap > 0U && out_tokens == NULL) ||
      text_len > PTOK_MAX_INPUT_BYTES) {
    return PTOK_ERR_INVALID_ARG;
  }
  return encode_with_bitset_impl(
    vocab, NULL, text, text_len, opts, out_tokens, out_cap, out_len, out_err_offset);
}

#endif /* !C2PULSE */
