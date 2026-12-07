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

ptok_status_t ptok_encoder_create(const ptok_vocab_t *vocab, ptok_encoder_t **out_enc) {
  if (vocab == NULL || out_enc == NULL) {
    return PTOK_ERR_INVALID_ARG;
  }
  ptok_encoder_t *enc = (ptok_encoder_t *)calloc(1U, sizeof(ptok_encoder_t));
  if (enc == NULL) {
    *out_enc = NULL;
    return PTOK_ERR_OOM;
  }
  enc->piece_cache = (ptok_piece_cache_slot_t *)calloc(
    PTOK_PIECE_CACHE_CAP, sizeof(ptok_piece_cache_slot_t));
  if (enc->piece_cache == NULL) {
    free(enc);
    *out_enc = NULL;
    return PTOK_ERR_OOM;
  }
  enc->vocab = vocab;
  enc->cache_gen = 1U;
  *out_enc = enc;
  return PTOK_OK;
}

void ptok_encoder_clear_cache(ptok_encoder_t *enc) {
  if (enc == NULL || enc->piece_cache == NULL) {
    return;
  }
  if (enc->cache_gen == 0xFFFFFFFFU) {
    for (size_t s = 0U; s < PTOK_PIECE_CACHE_CAP; s++) {
      enc->piece_cache[s].gen = 0U;
    }
    enc->cache_gen = 1U;
  } else {
    enc->cache_gen += 1U;
  }
}

void ptok_encoder_free(ptok_encoder_t *enc) {
  if (enc == NULL) {
    return;
  }
  free(enc->piece_cache);
  free(enc->alive);
  free(enc->prev_idx);
  free(enc->next_idx);
  free(enc->cur_tok);
  free(enc->heap);
  free(enc);
}

static inline uint64_t pack_heap_key(uint32_t rank, uint32_t left) {
  return ((uint64_t)rank << 32U) | (uint64_t)left;
}

static inline void heap_push(ptok_heap_node_t *heap, size_t *heap_len, ptok_heap_node_t item) {
  size_t idx = *heap_len;
  *heap_len = idx + 1U;
  uint64_t k = item.key;
  while (idx > 0U) {
    size_t parent = (idx - 1U) >> 1U;
    if (k >= heap[parent].key) {
      break;
    }
    heap[idx] = heap[parent];
    idx = parent;
  }
  heap[idx] = item;
}

static inline ptok_heap_node_t heap_pop(ptok_heap_node_t *heap, size_t *heap_len) {
  ptok_heap_node_t top = heap[0U];
  size_t n = *heap_len - 1U;
  *heap_len = n;
  if (n > 0U) {
    ptok_heap_node_t last = heap[n];
    uint64_t lk = last.key;
    size_t idx = 0U;
    for (;;) {
      size_t left_c = (idx << 1U) + 1U;
      if (left_c >= n) {
        break;
      }
      size_t right_c = left_c + 1U;
      size_t best_c = (right_c < n && heap[right_c].key < heap[left_c].key) ? right_c : left_c;
      if (heap[best_c].key >= lk) {
        break;
      }
      heap[idx] = heap[best_c];
      idx = best_c;
    }
    heap[idx] = last;
  }
  return top;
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
    /* Merged token ID IS `ranks[best]` because rank == token_id in tiktoken mergeable_ranks! */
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

/* Exact O(log N + max_token_bytes) leftmost-greedy BPE for homogeneous single-byte runs `b^N`
   (e.g. long whitespace indentation, divider lines, or adversarial repeated-char inputs).
   Zero heap allocations; `tail` is bounded by `<= floor(log2(N)) + 1 <= 32` entries. */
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

    /* Leftmost tie-breaking: prefix `(T, T)` < boundary `(T, tail[0])` < internal `tail[idx]` */
    if (r_tt == best) {
      if (q >= 3U) {
        uint32_t r3 = (cur_len <= piece_len / 3U)
          ? homo_lookup_rank(vocab, piece, piece_len, cur_len * 3U)
          : PTOK_RANK_NONE;
        uint32_t r4 = (q >= 4U && cur_len <= piece_len / 4U)
          ? homo_lookup_rank(vocab, piece, piece_len, cur_len * 4U)
          : PTOK_RANK_NONE;
        if (r3 < r_tt || (q >= 4U && r4 < r_tt)) {
          /* Non-monotonic vocabulary rank inversion (`rank(3L) < rank(2L)` or `rank(4L) < rank(2L)`):
             defer to the general TLA+-verified lazy-deletion min-heap BPE! */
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

/* Core O(N log N) lazy-deletion min-heap BPE operating on caller-supplied scratch arrays
   (proven `pushes <= 3 * N - 3` in `verification/tla/BpeMergeHeap.tla`) */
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
      heap_push(heap, &heap_len, node);
    }
  }

  while (heap_len > 0U) {
    ptok_heap_node_t top = heap_pop(heap, &heap_len);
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
      uint32_t lr = ptok_vocab_lookup_bytes(vocab, piece + p, (size_t)(after_j - p));
      if (lr != PTOK_RANK_NONE) {
        ptok_heap_node_t lnode = {pack_heap_key(lr, p), i, after_j};
        heap_push(heap, &heap_len, lnode);
      }
    }
    if (after_j < n) {
      uint32_t after2 = next_idx[after_j];
      uint32_t rr = ptok_vocab_lookup_bytes(vocab, piece + i, (size_t)(after2 - i));
      if (rr != PTOK_RANK_NONE) {
        ptok_heap_node_t rnode = {pack_heap_key(rr, i), after_j, after2};
        heap_push(heap, &heap_len, rnode);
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
  return bpe_merge_large_heap_into(
    enc->vocab, enc->alive, enc->prev_idx, enc->next_idx, enc->cur_tok, enc->heap,
    piece, piece_len, out_tokens, out_cap, io_pos);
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

  /* Exact O(1) 2-byte piece resolution via flat 256 KiB `pair2_to_rank` table */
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

  /* Direct-mapped L2-resident piece memoization cache (`3..=52` bytes -> `1..=16` tokens) */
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

  /* Whole-piece vocabulary shortcut (reusing `h32` when already computed) */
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
  assert(piece_len <= 4U);
  if (piece_len <= PTOK_SMALL_BPE_MAX) {
    return bpe_merge_small_stack_cached(
      vocab, piece, piece_len, out_tokens, out_cap, io_pos, cache_slot, cgen, h32);
  }
  uint8_t s_alive[4];
  uint32_t s_prev[4];
  uint32_t s_next[4];
  uint32_t s_tok[4];
  ptok_heap_node_t s_heap[12];
  return bpe_merge_large_heap_into(
    vocab, s_alive, s_prev, s_next, s_tok, s_heap, piece, piece_len, out_tokens, out_cap, io_pos);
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
  size_t pos = 0U;
  ptok_profile_t prof = vocab->profile;
  while (pos < text_len) {
    bool valid_utf8 = true;
    size_t step = ptok_pretok_next_piece(prof, text, text_len, pos, &valid_utf8);
    if (!valid_utf8) {
      /* Lossless single-byte fallback on invalid UTF-8 byte */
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
    ptok_status_t st = encode_piece_into(vocab, opt_enc, text + pos, step, out_tokens, out_cap, io_pos);
    if (st != PTOK_OK) {
      return st;
    }
    pos += step;
  }
  return PTOK_OK;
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

static inline bool special_first_byte_hit(const ptok_vocab_t *v, uint8_t b) {
  if (b < 64U) {
    return ((v->special_first_mask_lo >> b) & 1ULL) != 0ULL;
  }
  if (b < 128U) {
    return ((v->special_first_mask_hi >> (b - 64U)) & 1ULL) != 0ULL;
  }
  return v->has_high_byte_special;
}

/* Find earliest (and on tie, longest) occurrence of any special token enabled in `mask` */
static bool find_earliest_special(
  const ptok_vocab_t *vocab,
  uint64_t mask,
  const uint8_t *text,
  size_t start_pos,
  size_t text_len,
  size_t *out_pos,
  size_t *out_match_len,
  uint32_t *out_token_id
) {
  if (mask == 0ULL || vocab->n_specials == 0U || start_pos >= text_len) {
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
      if (((mask >> s) & 1ULL) == 0ULL || vocab->specials[s].first_byte != fb) {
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
  uint64_t all_mask = vocab->n_specials == 64U ? ~0ULL : ((1ULL << vocab->n_specials) - 1ULL);
  ptok_special_mode_t mode = opts == NULL ? PTOK_SPECIAL_DISALLOW_ALL : opts->special_mode;

  if (mode == PTOK_SPECIAL_IGNORE_ALL || vocab->n_specials == 0U) {
    size_t wp = 0U;
    ptok_status_t st = encode_span_ordinary(vocab, opt_enc, text, text_len, out_tokens, out_cap, &wp);
    *out_len = wp;
    if (st != PTOK_OK) {
      return st;
    }
    return wp > out_cap ? PTOK_ERR_BUFFER_TOO_SMALL : PTOK_OK;
  }

  uint64_t allowed = 0ULL;
  uint64_t disallowed = 0ULL;
  if (mode == PTOK_SPECIAL_DISALLOW_ALL) {
    disallowed = all_mask;
  } else if (mode == PTOK_SPECIAL_ALLOW_ALL) {
    allowed = all_mask;
  } else if (mode == PTOK_SPECIAL_ALLOW_MASK) {
    allowed = opts->allowed_mask & all_mask;
    disallowed = opts->use_custom_disallowed_mask
      ? (opts->disallowed_mask & all_mask)
      : ((~allowed) & all_mask);
  } else {
    return PTOK_ERR_INVALID_ARG;
  }

  if (disallowed != 0ULL) {
    size_t bad_pos = 0U, bad_len = 0U;
    uint32_t bad_tid = 0U;
    if (find_earliest_special(vocab, disallowed, text, 0U, text_len, &bad_pos, &bad_len, &bad_tid)) {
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
    if (!find_earliest_special(vocab, allowed, text, cur, text_len, &hit_pos, &hit_len, &hit_tid)) {
      ptok_status_t st = encode_span_ordinary(
        vocab, opt_enc, text + cur, text_len - cur, out_tokens, out_cap, &wp);
      if (st != PTOK_OK) {
        *out_len = wp;
        return st;
      }
      break;
    }
    if (hit_pos > cur) {
      ptok_status_t st = encode_span_ordinary(
        vocab, opt_enc, text + cur, hit_pos - cur, out_tokens, out_cap, &wp);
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
