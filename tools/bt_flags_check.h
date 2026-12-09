/* Exact check of the walk flags carried by the node values of the backtracking BPE trie. Shared by
   test/test_main.c (a fixture) and `ptok_cli bt-check` (real vocabularies); include after ptok_internal.h.

   The expected flags are recomputed from the vocabulary, not from the trie: a node is the byte string of a
   prefix of a usable token, and
   - its filter has the bit of every 3-byte UTF-8 character `c` such that node + c is a prefix of a usable token;
   - its partial flag is set when node + b0, or node + b0 + b1, is a usable token, with b0 a 3-byte lead byte
     (0xE0..0xEF) and b1 a continuation byte.
   Every node value stored in `root_child`, the edge table, `utf8_3_node`, and the character edges must carry
   exactly the flags of the node it names. Returns the number of mismatches; the first is described in `msg`. */
#ifndef PTOK_BT_FLAGS_CHECK_H
#define PTOK_BT_FLAGS_CHECK_H

#include <stdio.h>
#include <stdlib.h>

static inline size_t bt_flags_check(const ptok_vocab_t *v, const ptok_bt_tables_t *bt, char *msg, size_t msg_cap) {
  size_t fails = 0U;
  if (msg_cap > 0U) {
    msg[0] = '\0';
  }
#define BT_FLAGS_FAIL(...)                                  \
  do {                                                      \
    if (fails++ == 0U && msg_cap > 0U) {                    \
      snprintf(msg, msg_cap, __VA_ARGS__);                  \
    }                                                       \
  } while (0)
  uint32_t *want = (uint32_t *)calloc(bt->n_nodes, sizeof(uint32_t));
  if (want == NULL) {
    BT_FLAGS_FAIL("out of memory");
    return fails;
  }
#if PTOK_BT_UTF8_TABLES
  for (uint32_t id = 0U; id < bt->n_ids; id++) {
    uint32_t off = v->id_table[id].off;
    uint32_t len = v->id_table[id].len;
    if (off == PTOK_RANK_NONE || len == 0U) {
      continue;
    }
    const uint8_t *s = v->blob + off;
    bool usable = (len == 1U) ? (v->byte_to_rank[s[0]] == id)
                              : (bt->split_left[id] != id || bt->split_right[id] != id);
    if (!usable) {
      continue;
    }
    uint32_t node = 0U; /* the node of s[0..k) */
    for (uint32_t k = 0U; k < len; k++) {
      if (k >= 1U) {
        uint32_t n = node & PTOK_BT_NODE_MASK;
        if (k + 3U <= len && (s[k] & 0xF0U) == 0xE0U && (s[k + 1U] & 0xC0U) == 0x80U && (s[k + 2U] & 0xC0U) == 0x80U) {
          uint32_t idx = (((uint32_t)s[k] & 0x0FU) << 12U) | (((uint32_t)s[k + 1U] & 0x3FU) << 6U) |
                         ((uint32_t)s[k + 2U] & 0x3FU);
          want[n] |= ptok_bt_char_filter_bit(idx);
        }
        bool lead = (s[k] & 0xF0U) == 0xE0U;
        if ((len == k + 1U && lead) || (len == k + 2U && lead && (s[k + 1U] & 0xC0U) == 0x80U)) {
          want[n] |= PTOK_BT_FLAG_PARTIAL;
        }
      }
      node = ptok_bt_child(bt, node, s[k]);
      if ((node & PTOK_BT_NODE_MASK) == 0U) {
        BT_FLAGS_FAIL("token %u: no trie path at byte %u", id, k);
        break;
      }
    }
  }
#else
  (void)v;
#endif
#define BT_FLAGS_EXPECT(where, i, val)                                                                      \
  do {                                                                                                      \
    uint32_t val_ = (val);                                                                                  \
    uint32_t n_ = val_ & PTOK_BT_NODE_MASK;                                                                 \
    if (n_ >= bt->n_nodes) {                                                                                \
      BT_FLAGS_FAIL("%s[%u]: node %u out of range", where, (unsigned)(i), n_);                              \
    } else if ((val_ & ~PTOK_BT_NODE_MASK) != want[n_]) {                                                   \
      BT_FLAGS_FAIL("%s[%u]: node %u flags 0x%08x, want 0x%08x", where, (unsigned)(i), n_,                  \
                    val_ & ~PTOK_BT_NODE_MASK, want[n_]);                                                   \
    }                                                                                                       \
  } while (0)
  for (uint32_t b = 0U; b < 256U; b++) {
    if (bt->root_child[b] != 0U) {
      BT_FLAGS_EXPECT("root_child", b, bt->root_child[b]);
    }
  }
  for (uint32_t k = 0U; k <= bt->edge_mask; k++) {
    if (bt->edges[k].key != 0U) {
      BT_FLAGS_EXPECT("edges", k, bt->edges[k].child);
    }
  }
#if PTOK_BT_UTF8_TABLES
  for (uint32_t idx = 0U; idx < 65536U; idx++) {
    if (bt->utf8_3_node[idx] != 0U) {
      BT_FLAGS_EXPECT("utf8_3_node", idx, bt->utf8_3_node[idx]);
    }
  }
  for (uint32_t k = 0U; k <= bt->char_mask; k++) {
    if (bt->char_edges[k].node_plus1 != 0U) {
      BT_FLAGS_EXPECT("char_edges", k, bt->char_edges[k].child);
    }
  }
#endif
#undef BT_FLAGS_EXPECT
#undef BT_FLAGS_FAIL
  free(want);
  return fails;
}

#endif
