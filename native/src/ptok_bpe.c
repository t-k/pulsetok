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
#include <pthread.h>
#include <unistd.h>
#endif
#ifdef PTOK_CBMC
#undef memcpy
#undef memmove
#undef memset
#endif

#ifndef PTOK_SMALL_BPE_MAX
#define PTOK_SMALL_BPE_MAX 64U
#endif

static inline bool checked_add_sz(size_t a, size_t b, size_t *out) {
  return ptok_checked_add_bounded(a, b, (size_t)-1, out);
}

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
  enc->piece_cache = (ptok_piece_cache_slot_t *)malloc(
    PTOK_PIECE_CACHE_CAP * sizeof(ptok_piece_cache_slot_t));
  enc->pair_cache = (ptok_dyn_pair_cache_slot_t *)malloc(
    PTOK_DYN_PAIR_CACHE_CAP * sizeof(ptok_dyn_pair_cache_slot_t));
  if (enc->piece_cache == NULL || enc->pair_cache == NULL) {
    free(enc->piece_cache);
    free(enc->pair_cache);
    free(enc);
    *out_enc = NULL;
    return PTOK_ERR_OOM;
  }
  for (size_t s = 0U; s < PTOK_PIECE_CACHE_CAP; s++) {
    enc->piece_cache[s].gen = 0U;
  }
  for (size_t s = 0U; s < PTOK_DYN_PAIR_CACHE_CAP; s++) {
    enc->pair_cache[s].gen = 0U;
  }
  enc->vocab = vocab;
  enc->cache_gen = 1U;
  enc->pair_cache_gen = 1U;
  *out_enc = enc;
  return PTOK_OK;
}

void ptok_encoder_clear_cache(ptok_encoder_t *enc) {
  if (enc == NULL) {
    return;
  }
  if (enc->piece_cache != NULL) {
    if (enc->cache_gen == 0xFFFFFFFFU) {
      for (size_t s = 0U; s < PTOK_PIECE_CACHE_CAP; s++) {
        enc->piece_cache[s].gen = 0U;
      }
      enc->cache_gen = 1U;
    } else {
      enc->cache_gen += 1U;
    }
  }
  if (enc->pair_cache != NULL) {
    if (enc->pair_cache_gen == 0xFFFFFFFFU) {
      for (size_t s = 0U; s < PTOK_DYN_PAIR_CACHE_CAP; s++) {
        enc->pair_cache[s].gen = 0U;
      }
      enc->pair_cache_gen = 1U;
    } else {
      enc->pair_cache_gen += 1U;
    }
  }
}

void ptok_encoder_free(ptok_encoder_t *enc) {
  if (enc == NULL) {
    return;
  }
  free(enc->piece_cache);
  free(enc->pair_cache);
  free(enc->alive);
  free(enc->prev_idx);
  free(enc->next_idx);
  free(enc->cur_tok);
  free(enc->heap);
  free(enc->meta_buf);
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

/* Phase 2: Explicit `(left_id, right_id) -> (rank, merged_id)` BPE for HuggingFace `tokenizer.json`
   (`PTOK_MODEL_BPE_PAIRS`, supporting both `ByteLevel` byte-initial and `Metaspace`/char-initial models) */
static size_t bpe_pairs_init_symbols(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_syms
) {
  if (vocab->is_byte_level) {
    size_t out_n = 0U;
    bool prev_unk = false;
    for (size_t i = 0U; i < piece_len; i++) {
      uint32_t tid = vocab->byte_to_rank[piece[i]];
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
  while (pos < piece_len) {
    uint32_t cp = 0U;
    uint8_t cat = 0U;
    uint8_t st = ptok_utf8_cat_step(piece, piece_len, pos, &cp, &cat);
    if (st > 0U) {
      uint32_t cid = ptok_vocab_lookup_bytes(vocab, piece + pos, (size_t)st);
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
  } else if (mkind == PTOK_MODEL_BPE_PAIRS && vocab->is_byte_level && piece_len == 1U) {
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

  /* Direct-mapped L2-resident piece memoization cache (`<= 52` bytes -> `<= 16` tokens)
     shared across `BPE_BYTES`, `BPE_PAIRS`, and `UNIGRAM`! */
  ptok_piece_cache_slot_t *cache_slot = NULL;
  uint32_t h32 = 0U;
  uint32_t cgen = 0U;
  bool have_h32 = false;
  if (opt_enc != NULL && opt_enc->piece_cache != NULL && piece_len <= PTOK_PIECE_CACHE_MAX_KEY) {
    h32 = ptok_hash_bytes32(piece, piece_len);
    have_h32 = true;
    cgen = opt_enc->cache_gen;
    cache_slot = &opt_enc->piece_cache[h32 & PTOK_PIECE_CACHE_MASK];
    if (cache_slot->gen == cgen && cache_slot->hash32 == h32 &&
        (size_t)cache_slot->key_len == piece_len) {
      bool eq = true;
#ifdef PTOK_CBMC
      for (size_t i = 0U; i < piece_len; i++) {
        if (cache_slot->key[i] != piece[i]) {
          eq = false;
          break;
        }
      }
#else
      eq = (memcmp(cache_slot->key, piece, piece_len) == 0);
#endif
      if (eq) {
        size_t nt = (size_t)cache_slot->n_toks;
        size_t wp = *io_pos;
        size_t next_wp = 0U;
        if (!checked_add_sz(wp, nt, &next_wp)) {
          return PTOK_ERR_BUFFER_TOO_SMALL;
        }
        if (next_wp <= out_cap && out_tokens != NULL) {
          for (size_t i = 0U; i < nt; i++) {
            out_tokens[wp + i] = cache_slot->toks[i];
          }
        }
        *io_pos = next_wp;
        return PTOK_OK;
      }
    }
  }

#ifndef PTOK_CBMC_NO_UNIGRAM
  /* Dispatch Phase 3 Unigram Viterbi DP */
  if (mkind == PTOK_MODEL_UNIGRAM) {
    size_t start_wp = *io_pos;
    ptok_status_t ust = ptok_unigram_encode_piece(
      vocab, opt_enc, piece, piece_len, out_tokens, out_cap, io_pos);
    if (ust == PTOK_OK) {
      populate_piece_cache_from_out(
        cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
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
        return PTOK_OK;
      }
    }
    size_t start_wp = *io_pos;
    ptok_status_t pst = bpe_pairs_encode_piece_into(
      vocab, opt_enc, piece, piece_len, out_tokens, out_cap, io_pos);
    if (pst == PTOK_OK) {
      populate_piece_cache_from_out(
        cache_slot, cgen, h32, piece, piece_len, out_tokens, out_cap, start_wp, *io_pos);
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
      return PTOK_OK;
    }
  }

#ifdef PTOK_CBMC
  assert(piece_len <= PTOK_SMALL_BPE_MAX);
  return bpe_merge_small_stack_cached(
    vocab, piece, piece_len, out_tokens, out_cap, io_pos, cache_slot, cgen, h32);
#else
  if (piece_len <= PTOK_SMALL_BPE_MAX) {
    return bpe_merge_small_stack_cached(
      vocab, piece, piece_len, out_tokens, out_cap, io_pos, cache_slot, cgen, h32);
  }
  if (is_homogeneous_piece(piece, piece_len)) {
    bool fast_ok = true;
    ptok_status_t hst = bpe_merge_homogeneous_exact(
      vocab, piece, piece_len, out_tokens, out_cap, io_pos, &fast_ok);
    if (fast_ok) {
      return hst;
    }
  }

  if (opt_enc != NULL) {
    return bpe_merge_large_heap(opt_enc, piece, piece_len, out_tokens, out_cap, io_pos);
  }
  ptok_encoder_t tmp_enc;
  memset(&tmp_enc, 0, sizeof(tmp_enc));
  tmp_enc.vocab = vocab;
  ptok_status_t st = bpe_merge_large_heap(&tmp_enc, piece, piece_len, out_tokens, out_cap, io_pos);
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
    ptok_status_t st = encode_piece_into(vocab, opt_enc, text + pos, step, out_tokens, out_cap, io_pos);
    if (st != PTOK_OK) {
      return st;
    }
    pos += step;
  }
  return PTOK_OK;
}

static ptok_status_t encode_span_ordinary_ex(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  bool is_first_span,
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
      prepend_meta = is_first_span;
    } else {
      bool want_prepend = (vocab->metaspace_prepend == PTOK_METASPACE_ALWAYS) ||
                          (vocab->metaspace_prepend == PTOK_METASPACE_FIRST && is_first_span);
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

  if (vocab->byte_level_prefix_space && is_first_span && text[0] != 0x20U) {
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

static ptok_status_t encode_span_ordinary(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  return encode_span_ordinary_ex(vocab, opt_enc, text, text_len, true, out_tokens, out_cap, io_pos);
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
  size_t wp = 0U;
  ptok_status_t st = encode_span_ordinary(enc->vocab, enc, text, text_len, out_tokens, out_cap, &wp);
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

/* Phase 3: Safe independent chunk boundary finder using PAL-verified `ptok_is_safe_newline_split`
   (for `R50K`/`CL100K`/`O200K`/`QWEN2`) or ASCII space boundary (for `METASPACE_SPLIT`). */
static size_t find_safe_parallel_split(
  ptok_profile_t prof,
  const uint8_t *text,
  size_t text_len,
  size_t min_pos,
  size_t max_pos
) {
  if (min_pos == 0U) min_pos = 1U;
  if (max_pos > text_len) max_pos = text_len;
  if (prof == PTOK_PROFILE_METASPACE_SPLIT) {
    for (size_t p = min_pos; p < max_pos; p++) {
      if (text[p] == 0x20U) {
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
        return 0U;
      }
      size_t cand = (size_t)((const uint8_t *)nl - text) + 1U;
      if (cand >= max_pos) {
        return 0U;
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
typedef struct ptok_par_worker {
  const ptok_vocab_t *vocab;
  const uint8_t *chunk_ptr;
  size_t chunk_len;
  bool is_first_span;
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
  if (w->vocab->profile == PTOK_PROFILE_METASPACE_SPLIT) {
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
  st = encode_span_ordinary_ex(
    w->vocab, enc, w->chunk_ptr, w->chunk_len, w->is_first_span, buf, cap, &wp);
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
      w->vocab, enc, w->chunk_ptr, w->chunk_len, w->is_first_span, buf, cap, &wp);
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
  if (n_threads >= 2U && text_len >= 2U) {
    size_t sp = find_safe_parallel_split(vocab->profile, text, text_len, 1U, text_len);
    if (sp > 0U && sp < text_len) {
      size_t wp = 0U;
      ptok_status_t st0 = encode_span_ordinary_ex(vocab, NULL, text, sp, true, out_tokens, out_cap, &wp);
      if (st0 != PTOK_OK) {
        *out_len = wp;
        return st0;
      }
      ptok_status_t st1 = encode_span_ordinary_ex(
        vocab, NULL, text + sp, text_len - sp, false, out_tokens, out_cap, &wp);
      *out_len = wp;
      if (st1 != PTOK_OK) {
        return st1;
      }
      return wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
    }
  }
  return ptok_encode_ordinary(vocab, text, text_len, out_tokens, out_cap, out_len);
#else
  if (n_threads == 0U) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    n_threads = (ncpu > 1L) ? (size_t)ncpu : 4U;
  }
  if (n_threads > 16U) {
    n_threads = 16U;
  }
  ptok_profile_t prof = vocab->profile;
  if (n_threads <= 1U || text_len < 65536U ||
      prof == PTOK_PROFILE_METASPACE_NOSPLIT || prof == PTOK_PROFILE_RAW) {
    ptok_encoder_t *enc = NULL;
    if (ptok_encoder_create(vocab, &enc) != PTOK_OK) {
      return PTOK_ERR_OOM;
    }
    ptok_status_t st = ptok_encode_ordinary_reuse(enc, text, text_len, out_tokens, out_cap, out_len);
    ptok_encoder_free(enc);
    return st;
  }

  size_t bounds[17];
  bounds[0] = 0U;
  size_t n_chunks = 0U;
  size_t cur_start = 0U;
  for (size_t c = 1U; c < n_threads; c++) {
    size_t target = (text_len * c) / n_threads;
    if (target <= cur_start + 4096U) {
      continue;
    }
    size_t sp = find_safe_parallel_split(prof, text, text_len, target, text_len - 4096U);
    if (sp == 0U) {
      break;
    }
    n_chunks++;
    bounds[n_chunks] = sp;
    cur_start = sp;
  }
  n_chunks++;
  bounds[n_chunks] = text_len;

  if (n_chunks <= 1U) {
    ptok_encoder_t *enc = NULL;
    if (ptok_encoder_create(vocab, &enc) != PTOK_OK) {
      return PTOK_ERR_OOM;
    }
    ptok_status_t st = ptok_encode_ordinary_reuse(enc, text, text_len, out_tokens, out_cap, out_len);
    ptok_encoder_free(enc);
    return st;
  }

  ptok_par_worker_t workers[16];
  pthread_t tids[16];
  bool spawned[16];
  memset(workers, 0, sizeof(workers));
  memset(spawned, 0, sizeof(spawned));

  for (size_t c = 0U; c < n_chunks; c++) {
    workers[c].vocab = vocab;
    workers[c].chunk_ptr = text + bounds[c];
    workers[c].chunk_len = bounds[c + 1U] - bounds[c];
    workers[c].is_first_span = (c == 0U);
    workers[c].status = PTOK_OK;
  }

  for (size_t c = 1U; c < n_chunks; c++) {
    if (pthread_create(&tids[c], NULL, parallel_encode_worker_main, &workers[c]) == 0) {
      spawned[c] = true;
    } else {
      parallel_encode_worker_main(&workers[c]);
    }
  }
  /* Run chunk 0 on the calling thread */
  parallel_encode_worker_main(&workers[0]);

  for (size_t c = 1U; c < n_chunks; c++) {
    if (spawned[c]) {
      pthread_join(tids[c], NULL);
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
#endif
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

typedef struct special_filter {
  bool match_all;
  bool match_none;
  uint64_t lo64_mask;
  bool match_ge64;
} special_filter_t;

static inline bool special_index_enabled(const special_filter_t *f, uint32_t s) {
  if (f->match_none) return false;
  if (f->match_all) return true;
  if (s < 64U) {
    return ((f->lo64_mask >> s) & 1ULL) != 0ULL;
  }
  return f->match_ge64;
}

/* Find earliest (and on tie, longest) occurrence of any special token enabled in `filter` */
static bool find_earliest_special(
  const ptok_vocab_t *vocab,
  const special_filter_t *filter,
  const uint8_t *text,
  size_t start_pos,
  size_t text_len,
  size_t *out_pos,
  size_t *out_match_len,
  uint32_t *out_token_id
) {
  if (filter->match_none || (!filter->match_all && filter->lo64_mask == 0ULL && !filter->match_ge64) ||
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
      if (!special_index_enabled(filter, s) || vocab->specials[s].first_byte != fb) {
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

  if (mode == PTOK_SPECIAL_IGNORE_ALL || vocab->n_specials == 0U) {
    size_t wp = 0U;
    ptok_status_t st = encode_span_ordinary_ex(
      vocab, opt_enc, text, text_len, true, out_tokens, out_cap, &wp);
    *out_len = wp;
    if (st != PTOK_OK) {
      return st;
    }
    return wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
  }

  uint64_t valid_lo64 = vocab->n_specials >= 64U
    ? ~0ULL
    : ((1ULL << vocab->n_specials) - 1ULL);
  special_filter_t allowed = {false, true, 0ULL, false};
  special_filter_t disallowed = {false, true, 0ULL, false};

  if (mode == PTOK_SPECIAL_DISALLOW_ALL) {
    disallowed.match_all = true;
    disallowed.match_none = false;
  } else if (mode == PTOK_SPECIAL_ALLOW_ALL) {
    allowed.match_all = true;
    allowed.match_none = false;
  } else if (mode == PTOK_SPECIAL_ALLOW_MASK) {
    allowed.match_none = false;
    allowed.lo64_mask = opts->allowed_mask & valid_lo64;
    allowed.match_ge64 = false;

    disallowed.match_none = false;
    if (opts->use_custom_disallowed_mask) {
      disallowed.lo64_mask = opts->disallowed_mask & valid_lo64;
      disallowed.match_ge64 = false;
    } else {
      disallowed.lo64_mask = (~allowed.lo64_mask) & valid_lo64;
      disallowed.match_ge64 = (vocab->n_specials > 64U);
    }
  } else {
    return PTOK_ERR_INVALID_ARG;
  }

  {
    size_t bad_pos = 0U, bad_len = 0U;
    uint32_t bad_tid = 0U;
    if (find_earliest_special(vocab, &disallowed, text, 0U, text_len, &bad_pos, &bad_len, &bad_tid)) {
      *out_len = 0U;
      if (out_err_offset != NULL) {
        *out_err_offset = bad_pos;
      }
      return PTOK_ERR_DISALLOWED_SPECIAL;
    }
  }

  size_t wp = 0U;
  size_t cur = 0U;
  while (cur < text_len) {
    size_t hit_pos = 0U, hit_len = 0U;
    uint32_t hit_tid = 0U;
    if (!find_earliest_special(vocab, &allowed, text, cur, text_len, &hit_pos, &hit_len, &hit_tid)) {
      ptok_status_t st = encode_span_ordinary_ex(
        vocab, opt_enc, text + cur, text_len - cur, cur == 0U, out_tokens, out_cap, &wp);
      if (st != PTOK_OK) {
        *out_len = wp;
        return st;
      }
      break;
    }
    if (hit_pos > cur) {
      ptok_status_t st = encode_span_ordinary_ex(
        vocab, opt_enc, text + cur, hit_pos - cur, cur == 0U, out_tokens, out_cap, &wp);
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
  return encode_with_specials_impl(
    enc->vocab, enc, text, text_len, opts, out_tokens, out_cap, out_len, out_err_offset);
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

#endif /* !C2PULSE */
