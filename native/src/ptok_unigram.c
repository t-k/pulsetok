#include "ptok_internal.h"

uint8_t ptok_json_hex_nibble(uint8_t c)
  _ensures(return < 16U || return == 255U)
{
  if (c >= 48U && c <= 57U) {
    return (uint8_t)(c - 48U);
  }
  if (c >= 65U && c <= 70U) {
    return (uint8_t)(c - 55U);
  }
  if (c >= 97U && c <= 102U) {
    return (uint8_t)(c - 87U);
  }
  return 255U;
}

bool ptok_viterbi_score_better(int64_t cand_micro, int64_t cur_best_micro)
  _ensures(return <==> (cand_micro > cur_best_micro))
{
  return cand_micro > cur_best_micro;
}

#ifndef C2PULSE

#include <stdlib.h>
#include <string.h>
#ifdef PTOK_CBMC
#undef memcpy
#undef memmove
#undef memset
#endif

#define PTOK_UNIGRAM_UNK_STEP (0xFFFFFFFEU)
#define PTOK_UNIGRAM_NEG_INF  (-1.0e300)

#ifdef PTOK_CBMC
#define PTOK_SMALL_VITERBI_MAX 4U
#else
#define PTOK_SMALL_VITERBI_MAX 64U
#endif

static inline bool find_trie_child(
  const ptok_unigram_edge_t *edges,
  uint32_t first_edge,
  uint16_t n_edges,
  uint8_t target_byte,
  uint32_t *out_child
) {
  uint32_t lo = 0U;
  uint32_t hi = (uint32_t)n_edges;
  while (lo < hi) {
    uint32_t mid = lo + ((hi - lo) >> 1U);
    const ptok_unigram_edge_t *e = &edges[first_edge + mid];
    if (e->byte_val == target_byte) {
      *out_child = e->child_node;
      return true;
    }
    if (e->byte_val < target_byte) {
      lo = mid + 1U;
    } else {
      hi = mid;
    }
  }
  return false;
}

static bool ensure_viterbi_scratch(ptok_encoder_t *enc, size_t need_nodes) {
  if (need_nodes <= enc->viterbi_cap) {
    return true;
  }
  size_t new_cap = enc->viterbi_cap == 0U ? 256U : enc->viterbi_cap;
  while (new_cap < need_nodes) {
    if (new_cap > PTOK_MAX_INPUT_BYTES / 2U) {
      new_cap = need_nodes;
      break;
    }
    new_cap *= 2U;
  }
#ifdef PTOK_CBMC
  new_cap = need_nodes;
#endif
  if (new_cap > PTOK_MAX_INPUT_BYTES + 1U || new_cap > ((size_t)-1) / sizeof(double)) {
    return false;
  }
  double *sc = (double *)malloc(new_cap * sizeof(double));
  uint32_t *pr = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
  uint32_t *tk = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
  if (sc == NULL || pr == NULL || tk == NULL) {
    free(sc);
    free(pr);
    free(tk);
    return false;
  }
  free(enc->viterbi_score);
  free(enc->viterbi_prev);
  free(enc->viterbi_tok);
  enc->viterbi_score = sc;
  enc->viterbi_prev = pr;
  enc->viterbi_tok = tk;
  enc->viterbi_cap = new_cap;
  return true;
}

static ptok_status_t unigram_viterbi_into(
  const ptok_vocab_t *vocab,
  double *score,
  uint32_t *prev_pos,
  uint32_t *best_tok,
  uint32_t *rev_toks,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
) {
  score[0] = 0.0;
  prev_pos[0] = 0U;
  best_tok[0] = PTOK_RANK_NONE;
  for (size_t i = 1U; i <= piece_len; i++) {
    score[i] = PTOK_UNIGRAM_NEG_INF;
    prev_pos[i] = 0U;
    best_tok[i] = PTOK_UNIGRAM_UNK_STEP;
  }

  const ptok_unigram_node_t *nodes = vocab->unigram_nodes;
  const ptok_unigram_edge_t *edges = vocab->unigram_edges;

  size_t pos = 0U;
  while (pos < piece_len) {
    uint32_t cp = 0U;
    uint8_t cat = 0U;
    uint8_t st = vocab->is_byte_level
      ? 1U
      : ptok_utf8_cat_step(piece, piece_len, pos, &cp, &cat);
    if (st == 0U) {
      /* Ill-formed UTF-8 byte: advance 1 byte via `<0xXX>` byte fallback or `<unk>` */
      size_t end_pos = pos + 1U;
      double cand = score[pos] + vocab->unk_log_score;
      if (cand > score[end_pos]) {
        score[end_pos] = cand;
        prev_pos[end_pos] = (uint32_t)pos;
        best_tok[end_pos] = PTOK_UNIGRAM_UNK_STEP;
      }
      pos = end_pos;
      continue;
    }

    size_t single_cp_end = pos + (size_t)st;
    bool matched_single_cp = false;
    if (nodes != NULL && vocab->n_unigram_nodes > 0U) {
      uint32_t cur_node = 0U;
      for (size_t k = pos; k < piece_len; k++) {
        uint32_t next_node = 0U;
        if (!find_trie_child(
              edges, nodes[cur_node].first_edge, nodes[cur_node].n_edges, piece[k], &next_node)) {
          break;
        }
        cur_node = next_node;
        const ptok_unigram_node_t *nd = &nodes[cur_node];
        if (nd->has_tok != 0U) {
          size_t end_pos = k + 1U;
          if (end_pos == single_cp_end) {
            matched_single_cp = true;
          }
          double cand = score[pos] + nd->log_score;
          if (cand > score[end_pos]) {
            score[end_pos] = cand;
            prev_pos[end_pos] = (uint32_t)pos;
            best_tok[end_pos] = nd->tok_id;
          }
        }
      }
    }

    if (!matched_single_cp) {
      double cand = score[pos] + vocab->unk_log_score;
      if (cand > score[single_cp_end]) {
        score[single_cp_end] = cand;
        prev_pos[single_cp_end] = (uint32_t)pos;
        best_tok[single_cp_end] = PTOK_UNIGRAM_UNK_STEP;
      }
    }
    pos = single_cp_end;
  }

  /* Backtrack optimal segmentation from `piece_len` down to `0` (`rev_count <= piece_len` always).
     Matches HuggingFace `models.Unigram`: contiguous unknown steps are fused first (when `fuse_unk`),
     and `<0xXX>` byte fallback is emitted iff ALL bytes of that unknown span exist in `byte_to_rank`. */
  size_t rev_count = 0U;
  size_t cur = piece_len;
  while (cur > 0U) {
    uint32_t t = best_tok[cur];
    bool is_unk_t = (t == PTOK_UNIGRAM_UNK_STEP ||
                     (vocab->unk_id != PTOK_RANK_NONE && t == vocab->unk_id));
    if (is_unk_t) {
      size_t end_unk = cur;
      size_t start_unk = (size_t)prev_pos[cur];
      size_t n_unk_steps = 1U;
      if (vocab->fuse_unk) {
        while (start_unk > 0U &&
               (best_tok[start_unk] == PTOK_UNIGRAM_UNK_STEP ||
                (vocab->unk_id != PTOK_RANK_NONE && best_tok[start_unk] == vocab->unk_id))) {
          start_unk = (size_t)prev_pos[start_unk];
          n_unk_steps++;
        }
      }
      /* In HF `models.Unigram`, a fused unknown span checks `token_to_ids.get(&unk)` first
         (handling both a single trie-matched `unk_id` and multi-step fused strings like `"xx"`
         that exist in `vocab` with lower direct score!), before `<0xXX>` byte fallback. */
      uint32_t fused_id = (n_unk_steps == 1U && t != PTOK_UNIGRAM_UNK_STEP)
        ? t
        : (n_unk_steps > 1U
             ? ptok_vocab_lookup_bytes(vocab, piece + start_unk, end_unk - start_unk)
             : PTOK_RANK_NONE);
      if (fused_id != PTOK_RANK_NONE) {
        rev_toks[rev_count++] = fused_id;
        cur = start_unk;
        continue;
      }
      bool emit_bf = vocab->has_byte_fallback;
      if (emit_bf) {
        for (size_t bi = start_unk; bi < end_unk; bi++) {
          if (vocab->byte_to_rank[piece[bi]] == PTOK_RANK_NONE) {
            emit_bf = false;
            break;
          }
        }
      }
      if (emit_bf) {
        for (size_t bi = end_unk; bi > start_unk; bi--) {
          rev_toks[rev_count++] = vocab->byte_to_rank[piece[bi - 1U]];
        }
      } else if (vocab->unk_id != PTOK_RANK_NONE) {
        rev_toks[rev_count++] = vocab->unk_id;
      }
      cur = start_unk;
    } else {
      rev_toks[rev_count++] = t;
      cur = (size_t)prev_pos[cur];
    }
  }

  size_t wp = *io_pos;
  size_t next_wp = 0U;
  if (!ptok_checked_add_bounded(wp, rev_count, (size_t)-1, &next_wp)) {
    return PTOK_ERR_BUFFER_TOO_SMALL;
  }
  if (next_wp <= out_cap && out_tokens != NULL) {
    for (size_t i = 0U; i < rev_count; i++) {
      out_tokens[wp + i] = rev_toks[rev_count - 1U - i];
    }
  }
  *io_pos = next_wp;
  return PTOK_OK;
}

ptok_status_t ptok_unigram_encode_piece(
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
#ifdef PTOK_CBMC
  (void)opt_enc;
  assert(piece_len <= PTOK_SMALL_VITERBI_MAX);
  double s_score[PTOK_SMALL_VITERBI_MAX + 1U];
  uint32_t s_prev[PTOK_SMALL_VITERBI_MAX + 1U];
  uint32_t s_tok[PTOK_SMALL_VITERBI_MAX + 1U];
  uint32_t s_rev[PTOK_SMALL_VITERBI_MAX + 1U];
  return unigram_viterbi_into(
    vocab, s_score, s_prev, s_tok, s_rev, piece, piece_len, out_tokens, out_cap, io_pos);
#else
  if (piece_len <= PTOK_SMALL_VITERBI_MAX) {
    double s_score[PTOK_SMALL_VITERBI_MAX + 1U];
    uint32_t s_prev[PTOK_SMALL_VITERBI_MAX + 1U];
    uint32_t s_tok[PTOK_SMALL_VITERBI_MAX + 1U];
    uint32_t s_rev[PTOK_SMALL_VITERBI_MAX + 1U];
    return unigram_viterbi_into(
      vocab, s_score, s_prev, s_tok, s_rev, piece, piece_len, out_tokens, out_cap, io_pos);
  }

  if (piece_len >= ((size_t)-1) / sizeof(double)) {
    return PTOK_ERR_OOM;
  }
  size_t need = piece_len + 1U;
  uint32_t *rev_buf = (uint32_t *)malloc(need * sizeof(uint32_t));
  if (rev_buf == NULL) {
    return PTOK_ERR_OOM;
  }
  if (opt_enc != NULL) {
    if (!ensure_viterbi_scratch(opt_enc, need)) {
      free(rev_buf);
      return PTOK_ERR_OOM;
    }
    ptok_status_t st = unigram_viterbi_into(
      vocab, opt_enc->viterbi_score, opt_enc->viterbi_prev, opt_enc->viterbi_tok,
      rev_buf, piece, piece_len, out_tokens, out_cap, io_pos);
    free(rev_buf);
    return st;
  }

  double *sc = (double *)malloc(need * sizeof(double));
  uint32_t *pr = (uint32_t *)malloc(need * sizeof(uint32_t));
  uint32_t *tk = (uint32_t *)malloc(need * sizeof(uint32_t));
  if (sc == NULL || pr == NULL || tk == NULL) {
    free(sc);
    free(pr);
    free(tk);
    free(rev_buf);
    return PTOK_ERR_OOM;
  }
  ptok_status_t st = unigram_viterbi_into(
    vocab, sc, pr, tk, rev_buf, piece, piece_len, out_tokens, out_cap, io_pos);
  free(sc);
  free(pr);
  free(tk);
  free(rev_buf);
  return st;
#endif
}

#endif /* !C2PULSE */
