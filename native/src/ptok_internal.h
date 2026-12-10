#ifndef PTOK_INTERNAL_H
#define PTOK_INTERNAL_H

#include "ptok_plat.h"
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

bool ptok_is_bert_cjk_cp(uint32_t cp)
  _ensures(return <==> (
    (cp >= 0x4E00U && cp <= 0x9FFFU) ||
    (cp >= 0x3400U && cp <= 0x4DBFU) ||
    (cp >= 0x20000U && cp <= 0x2A6DFU) ||
    (cp >= 0x2A700U && cp <= 0x2B73FU) ||
    (cp >= 0x2B740U && cp <= 0x2B81FU) ||
    (cp >= 0x2B920U && cp <= 0x2CEAFU) ||
    (cp >= 0xF900U && cp <= 0xFAFFU) ||
    (cp >= 0x2F800U && cp <= 0x2FA1FU)));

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

bool ptok_is_safe_newline_split(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len)
  _ensures(return ==> (pos >= 2U && pos < len));

bool ptok_is_safe_word_space_split(_array const uint8_t *text, size_t len, size_t pos)
  _requires(text._length == len)
  _ensures(return ==> (pos > 0U && pos + 1U < len));

bool ptok_metaspace_expanded_len(
  _array const uint8_t *text,
  size_t len,
  bool prepend_meta,
  size_t limit,
  _out size_t *out_len
)
  _requires(text._length == len)
  _ensures(return ==> (*out_len >= len && *out_len <= limit));

uint8_t ptok_json_hex_nibble(uint8_t c)
  _ensures(return < 16U || return == 255U);

bool ptok_viterbi_score_better(int64_t cand_micro, int64_t cur_best_micro)
  _ensures(return <==> (cand_micro > cur_best_micro));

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

/* Explicit 64-bit `(left_id << 32) | right_id` BPE pair merge hash slot (16 bytes)
   for HuggingFace `tokenizer.json` BPE (`PTOK_MODEL_BPE_PAIRS`, where `rank != merged_id`) */
#define PTOK_PAIR_KEY_EMPTY (0xFFFFFFFFFFFFFFFFULL)
typedef struct ptok_pair_merge_slot {
  uint64_t pair_key;  /* `((uint64_t)left_id << 32) | right_id`, or `PTOK_PAIR_KEY_EMPTY` */
  uint32_t rank;      /* Merge priority (`0 .. n_merges - 1`) */
  uint32_t merged_id; /* Resulting vocabulary token ID */
} ptok_pair_merge_slot_t;

/* Compact flat array trie node & edge for Phase 3 SentencePiece / HuggingFace Unigram Viterbi DP */
typedef struct ptok_unigram_node {
  uint32_t first_edge;
  uint16_t n_edges;
  uint16_t has_tok;
  uint32_t tok_id;
  uint32_t pad;
  int64_t score_micro; /* Fixed-point round(log_score * 1e9) + exact double for tie-exactness */
  double log_score;
} ptok_unigram_node_t;

typedef struct ptok_unigram_edge {
  uint32_t child_node;
  uint8_t byte_val;
  uint8_t pad[3];
} ptok_unigram_edge_t;

/* 32-byte v2 extended descriptor placed at offset 64 (inside CRC32C-protected payload) */
#define PTOK_V2_EXT_HDR_BYTES 32U
#define PTOK_V2_EXT_FLAG_FUSE_UNK          (1U << 0U)
#define PTOK_V2_EXT_FLAG_IGNORE_MERGES     (1U << 1U)
#define PTOK_V2_EXT_FLAG_BYTE_LEVEL        (1U << 2U)
#define PTOK_V2_EXT_FLAG_BL_PREFIX_SPACE   (1U << 3U)
#define PTOK_V2_EXT_FLAG_DEC_BYTE_FALLBACK (1U << 4U)
#define PTOK_V2_EXT_FLAG_DEC_METASPACE     (1U << 5U)
#define PTOK_V2_EXT_FLAG_DEC_STRIP_META    (1U << 6U)

typedef struct ptok_v2_ext_hdr {
  uint32_t pair_merge_exp;
  uint32_t n_pair_merges;
  uint32_t unk_id;
  uint32_t v2_ext_flags;
  uint32_t n_unigram_nodes;
  uint32_t n_unigram_edges;
  uint64_t unk_log_score_bits;
} ptok_v2_ext_hdr_t;

/* 96-byte v3 extended descriptor placed at offset 96 (`64 + 32`) when `ver == 3` */
#define PTOK_V3_EXT_HDR_BYTES 96U
#define PTOK_MAX_NORM_STEPS   8U
#define PTOK_MAX_AFFIX_BYTES  15U
#define PTOK_MAX_POST_IDS     4U

enum {
  PTOK_NORM_OP_NONE               = 0U,
  PTOK_NORM_OP_NFC                = 1U,
  PTOK_NORM_OP_NFD                = 2U,
  PTOK_NORM_OP_NFKC               = 3U,
  PTOK_NORM_OP_NFKD               = 4U,
  PTOK_NORM_OP_LOWERCASE          = 5U,
  PTOK_NORM_OP_STRIP_ACCENTS      = 6U,
  PTOK_NORM_OP_BERT_CLEAN         = 7U,
  PTOK_NORM_OP_BERT_CHINESE       = 8U,
  PTOK_NORM_OP_STRIP_LEFT         = 9U,
  PTOK_NORM_OP_STRIP_RIGHT        = 10U,
  PTOK_NORM_OP_REPLACE_SPACE_META = 11U,
  PTOK_NORM_OP_PREPEND_META       = 12U,
  PTOK_NORM_OP_WS_COLLAPSE        = 13U,
  PTOK_NORM_OP_MAX                = 13U
};

#define PTOK_V3_DEC_WORDPIECE      (1U << 0U)
#define PTOK_V3_DEC_WP_CLEANUP     (1U << 1U)
#define PTOK_V3_DEC_BPE_SUFFIX     (1U << 2U)
#define PTOK_V3_DEC_STRIP          (1U << 3U)
#define PTOK_V3_DEC_META_BEFORE_BF (1U << 4U)
#define PTOK_V3_DEC_JOIN_SPACE     (1U << 5U) /* `decoder: null`: token strings joined by one space */
#define PTOK_V3_DEC_FLAGS_MAX      63U

typedef struct ptok_v3_ext_hdr {
  uint32_t wp_max_chars;
  uint32_t v3_dec_flags;
  uint8_t norm_steps[PTOK_MAX_NORM_STEPS];
  uint8_t cont_prefix_len;
  uint8_t end_suffix_len;
  uint8_t dec_strip_byte;
  uint8_t dec_strip_start;
  uint8_t dec_strip_stop;
  uint8_t has_nonspecial_added;
  uint8_t post_flags;
  uint8_t post_n_prefix;
  uint8_t post_n_suffix;
  uint8_t reserved_pad[7];
  uint8_t cont_prefix[16];
  uint8_t end_suffix[16];
  uint32_t post_prefix_ids[PTOK_MAX_POST_IDS];
  uint32_t post_suffix_ids[PTOK_MAX_POST_IDS];
} ptok_v3_ext_hdr_t;

struct ptok_vocab {
  ptok_profile_t profile;
  ptok_model_kind_t model_kind;
  ptok_metaspace_prepend_t metaspace_prepend;
  bool has_byte_fallback;
  bool decode_byte_fallback;
  bool decode_metaspace;
  bool decode_strip_metaspace;
  bool ignore_merges;
  bool is_byte_level;
  bool byte_level_prefix_space;
  uint32_t n_mergeable;
  uint32_t n_specials;
  uint32_t max_token_id;
  uint32_t max_token_bytes;
  uint32_t hash_cap;
  uint32_t hash_mask;
  uint8_t hash_exp;
  uint8_t pair_merge_exp;
  bool owns_buffers;
  bool is_mmapped;
  size_t mmap_len;
  void *mmap_addr;
  const uint8_t *image_base;
  size_t image_size;

  const uint32_t *byte_to_rank;           /* [256] (`PTOK_RANK_NONE` allowed for non-byte Unigram tokens) */
  const uint32_t *pair2_to_rank;          /* [65536] or NULL */
  const ptok_hash_slot_t *hash_slots;     /* [hash_cap] */
  const ptok_id_entry_t *id_table;        /* [max_token_id + 1] */
  const ptok_special_entry_t *specials;   /* [n_specials] */
  const ptok_id_entry_t *spec_raw_keys;   /* [n_specials] or NULL (v3 pre-normalized lookup keys) */
  const uint8_t *blob;                    /* Mergeable + special token bytes */
  uint32_t blob_len;
  uint64_t special_first_mask_lo;         /* Quick 128-bit ASCII/byte bloom filter for specials */
  uint64_t special_first_mask_hi;
  bool has_high_byte_special;

  /* Phase 2: Explicit `(left_id, right_id) -> (rank, merged_id)` pair merge table (`BPE_PAIRS`) */
  uint32_t pair_merge_cap;
  uint32_t pair_merge_mask;
  uint32_t n_pair_merges;
  ptok_pair_merge_slot_t *owned_pair_merges;
  const ptok_pair_merge_slot_t *pair_merges;

  /* Phase 3: Unigram Viterbi DP trie & `<unk>` configuration (`PTOK_MODEL_UNIGRAM`) */
  uint32_t unk_id;
  bool fuse_unk;
  double unk_log_score;
  int64_t unk_score_micro;
  uint32_t n_unigram_nodes;
  uint32_t n_unigram_edges;
  ptok_unigram_node_t *owned_unigram_nodes;
  ptok_unigram_edge_t *owned_unigram_edges;
  const ptok_unigram_node_t *unigram_nodes;
  const ptok_unigram_edge_t *unigram_edges;

  /* Phase 4 (`PTOK` v3): Normalizer bytecode, WordPiece, BPE affixes & extended decoders */
  uint32_t wp_max_chars;
  uint32_t v3_dec_flags;
  uint8_t norm_steps[PTOK_MAX_NORM_STEPS];
  uint8_t cont_prefix_len;
  uint8_t end_suffix_len;
  uint8_t dec_strip_byte;
  uint8_t dec_strip_start;
  uint8_t dec_strip_stop;
  bool has_nonspecial_added;
  bool post_unsupported;
  uint8_t post_n_prefix;
  uint8_t post_n_suffix;
  uint8_t cont_prefix[16];
  uint8_t end_suffix[16];
  uint32_t post_prefix_ids[PTOK_MAX_POST_IDS];
  uint32_t post_suffix_ids[PTOK_MAX_POST_IDS];

  /* Owned backing allocations when loaded from `.tiktoken` / `tokenizer.json` */
  uint8_t *owned_slab;

  /* Lazy immutable 3-byte / 4-byte prefix length bitmasks for linear backtracking BPE */
#ifdef PTOK_CBMC
  void *lazy_lin_masks;
#else
  ptok_atomic_ptr lazy_lin_masks;
#endif
  /* Lazy immutable tables for the backtracking BPE encoder (`ptok_bt_tables_t`), built on the first piece with
     a byte >= 0x80 */
#ifdef PTOK_CBMC
  void *lazy_bt_tables;
#else
  ptok_atomic_ptr lazy_bt_tables;
#endif
};

/* Tables for the exact backtracking BPE encoder of `PTOK_MODEL_BPE_BYTES` vocabularies (see `ptok_bpe.c`).
   Token IDs are ranks. A token is usable when its own bytes encode to itself; only usable tokens are in the trie,
   the canonical pair table, and the prefix chains. */
#ifndef PTOK_BT_MAX_NODES
#define PTOK_BT_MAX_NODES (1U << 23)
#endif
/* Pair-validity memo: 2^16 slots (512 KiB per encoder). Once the pair-table filter made a validity check cheap, a
   2 MiB memo cost more in cache misses than it saved; 2^16 halved the misses of a simulated 2 MiB cache on
   Japanese text and was as fast on a large cache. */
#ifndef PTOK_BT_MEMO_BITS
#define PTOK_BT_MEMO_BITS 16U
#endif
/* The 3-byte UTF-8 table (65536 entries) and the character edges only speed up UTF-8 text; CBMC turns them off,
   since its fixtures have no UTF-8 lead bytes and building the table is out of its reach. The first edge table
   has `PTOK_BT_EDGE_INIT_CAP` slots. */
#ifndef PTOK_BT_UTF8_TABLES
#ifdef PTOK_CBMC
#define PTOK_BT_UTF8_TABLES 0
#else
#define PTOK_BT_UTF8_TABLES 1
#endif
#endif
/* Pieces up to `PTOK_BT_STACK_BYTES` bytes keep the encoder's stack on the C stack. */
#ifndef PTOK_BT_STACK_BYTES
#ifdef PTOK_CBMC
#define PTOK_BT_STACK_BYTES 4
#else
#define PTOK_BT_STACK_BYTES 256
#endif
#endif
#ifndef PTOK_BT_EDGE_INIT_CAP
#ifdef PTOK_CBMC
#define PTOK_BT_EDGE_INIT_CAP 16U
#else
#define PTOK_BT_EDGE_INIT_CAP 1024U
#endif
#endif
/* Node values stored in the trie (`root_child`, edge children, `utf8_3_node`, character-edge children) carry the
   node in their low `PTOK_BT_NODE_BITS` bits and, with the UTF-8 tables, walk flags of that node above:
   - bits 23..30, a filter of the 3-byte UTF-8 characters with a full path below the node (one bit per character,
     chosen by `ptok_bt_char_filter_bit`); a clear bit means no character edge for that character;
   - bit 31 (`PTOK_BT_FLAG_PARTIAL`), set when a token ends one or two bytes below the node, inside a 3-byte
     character (a lead byte, then a continuation byte).
   A walk at a node whose next input is a 3-byte character with no character edge can only find such a token
   below it, so with the bit clear the walk ends without touching the edge tables. */
#define PTOK_BT_NODE_BITS 23U
#define PTOK_BT_NODE_MASK ((1U << PTOK_BT_NODE_BITS) - 1U)
#define PTOK_BT_FLAG_PARTIAL 0x80000000U
#if PTOK_BT_MAX_NODES > (1U << 23)
#error "PTOK_BT_MAX_NODES must fit in PTOK_BT_NODE_BITS"
#endif
static inline uint32_t ptok_bt_char_filter_bit(uint32_t idx) {
  return 1U << (PTOK_BT_NODE_BITS + ((idx * 0x9E3779B1U) >> 29U));
}
typedef struct ptok_bt_pair_slot {
  uint32_t left;
  uint32_t right;
  uint32_t merged; /* `PTOK_RANK_NONE` marks an empty slot */
} ptok_bt_pair_slot_t;
typedef struct ptok_bt_edge {
  uint32_t key; /* parent node * 256 + byte + 1; 0 marks an empty slot */
  uint32_t child;
} ptok_bt_edge_t;
typedef struct ptok_bt_char_edge {
  uint32_t node_plus1; /* 0 marks an empty slot */
  uint32_t idx;        /* 16 payload bits of a 3-byte UTF-8 sequence */
  uint32_t child;      /* node after the 3 bytes */
  uint32_t best;       /* deepest usable token within the 3 bytes, or `PTOK_RANK_NONE` */
} ptok_bt_char_edge_t;
typedef struct ptok_bt_tables {
  uint32_t n_ids;              /* max_token_id + 1 */
  uint32_t n_nodes;            /* trie nodes, node 0 is the root */
  uint32_t canon_mask;
  uint32_t edge_mask;
  uint32_t *split_left;        /* [n_ids] left side of the last merge forming the token; the token itself if none */
  uint32_t *split_right;       /* [n_ids] right side, likewise */
  uint32_t *next_prefix;       /* [n_ids] longest proper prefix that is a usable token, or `PTOK_RANK_NONE` */
  uint32_t *node_tok;          /* [n_nodes] usable token ending at the node, or `PTOK_RANK_NONE` */
  ptok_bt_pair_slot_t *canon;  /* (left, right) of each canonical split -> merged token */
  uint64_t *canon_filter;      /* blocked Bloom filter of the canonical splits: three bits in one word per pair */
  uint32_t canon_filter_mask;  /* words - 1 */
  ptok_bt_edge_t *edges;       /* trie edges in open addressing */
  uint32_t *utf8_3_node;       /* [65536] node after a 3-byte UTF-8 sequence, indexed by its 16 payload bits; 0 if none */
  uint32_t *utf8_3_best;       /* [65536] longest usable token within those 3 bytes */
  ptok_bt_char_edge_t *char_edges; /* (node, 3-byte UTF-8 sequence) -> node after it, for every such full path */
  uint32_t char_mask;
  uint32_t root_child[256];
} ptok_bt_tables_t;

/* Static 512 KiB 3-byte & 4-byte prefix length bitmasks (`bit (L - 1)` for `3 <= L <= 32`, `bit 0` for `L > 32`) */
typedef struct ptok_lin_prefix_masks {
  uint32_t tri3[65536];
  uint32_t quad4[65536];
} ptok_lin_prefix_masks_t;

static inline uint32_t ptok_lin_tri3_hash(uint8_t b0, uint8_t b1, uint8_t b2) {
  uint32_t v = ((uint32_t)b0 << 16U) | ((uint32_t)b1 << 8U) | (uint32_t)b2;
  return ((v * 2654435761U) >> 16U) & 65535U;
}

static inline uint32_t ptok_lin_quad4_hash(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
  uint32_t v = ((uint32_t)b0 << 24U) | ((uint32_t)b1 << 16U) | ((uint32_t)b2 << 8U) | (uint32_t)b3;
  return ((v * 2246822519U) >> 16U) & 65535U;
}

typedef struct ptok_heap_node {
  uint64_t key; /* `(uint64_t)rank << 32 | left` — proved == lex_lt in verify_simd_equiv.smt2 */
  uint32_t right;
  uint32_t right_end;
} ptok_heap_node_t;

#ifdef PTOK_CBMC
#define PTOK_PIECE_CACHE_MAX_KEY 4U
#define PTOK_PIECE_CACHE_MAX_TOKS 4U
#else
#define PTOK_PIECE_CACHE_MAX_KEY 128U
#define PTOK_PIECE_CACHE_MAX_TOKS 64U
#endif

/* The piece cache: pieces of at most `PTOK_PIECE_RING_MAX_KEY` bytes that encode to at most
   `PTOK_PIECE_RING_MAX_TOKS` tokens, kept as variable-length records in a ring arena. (Longer pieces
   use the large-piece cache, and so do pieces of more than `PTOK_PIECE_CACHE_MAX_KEY` bytes when the
   ring is off.)

   A record is the tokens (4 bytes each) followed by the key bytes padded to 4. Records are appended at
   the write cursor `(lap, off)`: the arena is written lap after lap, and a record never crosses the end
   of the arena (the cursor moves to the next lap instead). A record written at `(L, o)` is intact while
   the cursor is in lap `L`, or in lap `L + 1` at an offset of at most `o`; any write that reached its
   bytes moved the cursor past that. Clearing moves the cursor two laps ahead, which invalidates every
   record at once. Laps are 32-bit: before the lap counter would wrap, the index is emptied and counting
   starts again, so every entry in the index was written in the current count.

   The index is a table of 4-way buckets of entries pointing at records. An all-zero entry is never valid
   because the cursor starts in lap 2. */
#define PTOK_PIECE_CACHE_WAYS 4U
#ifdef PTOK_CBMC
#define PTOK_PIECE_RING_MAX_KEY PTOK_PIECE_CACHE_MAX_KEY
#define PTOK_PIECE_RING_MAX_TOKS PTOK_PIECE_CACHE_MAX_TOKS
#else
#define PTOK_PIECE_RING_MAX_KEY 512U
#define PTOK_PIECE_RING_MAX_TOKS 512U
#endif
#define PTOK_PIECE_RECORD_MAX \
  (4U * PTOK_PIECE_RING_MAX_TOKS + ((PTOK_PIECE_RING_MAX_KEY + 3U) & ~3U))
#ifdef PTOK_CBMC
#ifndef PTOK_PIECE_CACHE_DEFAULT_BYTES
#define PTOK_PIECE_CACHE_DEFAULT_BYTES 128U
#endif
#define PTOK_PIECE_CACHE_MIN_BYTES 128U
#else
#define PTOK_PIECE_CACHE_DEFAULT_BYTES ((size_t)4U << 20U)
#define PTOK_PIECE_CACHE_MIN_BYTES ((size_t)4096U)
#endif
#define PTOK_PIECE_CACHE_MAX_BYTES ((size_t)1U << 30U)
#ifndef PTOK_PIECE_CACHE_INDEX_SHARE /* the index gets `1 / share` of the bytes */
#define PTOK_PIECE_CACHE_INDEX_SHARE 3U
#endif
#ifndef PTOK_PIECE_CACHE_LAP_LIMIT /* tests lower it to reach the wrap */
#define PTOK_PIECE_CACHE_LAP_LIMIT 0xFFFFFFF0U
#endif
#define PTOK_PIECE_CACHE_FIRST_LAP 2U

typedef struct ptok_piece_entry {
  uint32_t lap; /* where the record starts */
  uint32_t off;
  uint32_t hash32;
  uint16_t key_len;
  uint16_t n_toks;
} ptok_piece_entry_t;

typedef struct ptok_piece_cache {
  ptok_piece_entry_t *entries; /* `n_buckets * PTOK_PIECE_CACHE_WAYS`; NULL when the cache is off */
  uint8_t *arena;
  uint32_t lap; /* the write cursor; `off <= arena_cap`, a multiple of 4 */
  uint32_t off;
  uint32_t n_buckets;
  uint32_t arena_cap; /* a multiple of 4, at least `PTOK_PIECE_RECORD_MAX` */
} ptok_piece_cache_t;

/* A fixed-size slot holding one piece and its tokens: the BERT wide-chunk cache, and the staging area
   the encoder fills before it copies a result into the piece cache. */
typedef struct ptok_piece_cache_slot {
  uint32_t gen;
  uint32_t hash32;
  uint16_t key_len;
  uint16_t n_toks;
  uint8_t key[PTOK_PIECE_CACHE_MAX_KEY];
  uint32_t toks[PTOK_PIECE_CACHE_MAX_TOKS];
} ptok_piece_cache_slot_t;

/* Where a span of ordinary text starts, for the rules that add a prefix at a start (Hugging Face
   `tokenizers` 0.23.3 semantics):
   - NORM_START: the span starts a segment that the normalizer sees on its own, that is the input
     or text after a special token or a non-normalized added token (`Prepend` normalizer);
   - SPLIT_START: the span starts a pre-tokenizer split, which also happens after a normalized
     added token (ByteLevel `add_prefix_space`, Metaspace `prepend_scheme: always`);
   - AT_ORIGIN: the span starts at offset 0 of the input (Metaspace `prepend_scheme: first`).
   A span that continues a split, such as a later chunk of parallel encoding, has no flag. */
#define PTOK_SPAN_NORM_START 1U
#define PTOK_SPAN_SPLIT_START 2U
#define PTOK_SPAN_AT_ORIGIN 4U
#define PTOK_SPAN_SEGMENT (PTOK_SPAN_NORM_START | PTOK_SPAN_SPLIT_START)
#define PTOK_SPAN_INPUT (PTOK_SPAN_NORM_START | PTOK_SPAN_SPLIT_START | PTOK_SPAN_AT_ORIGIN)

#ifndef PTOK_CBMC
/* Raw-text chunk cache for the BERT profile: a chunk of input bytes between pre-tokenizer
   boundaries maps to the tokens the normalizer, pre-tokenizer, and model produce for it.
   The small tier holds 32,768 two-slot sets of one-cache-line slots (4 MiB per encoder, touched
   only as it fills); the wide tier holds chunks with a longer key or more tokens. */
#ifndef PTOK_BERT_CHUNK_CACHE_CAP /* a power of two, at least 2; tests also build with a tiny value */
#define PTOK_BERT_CHUNK_CACHE_CAP 65536U
#endif
#define PTOK_BERT_CHUNK_MAX_KEY 16U
#define PTOK_BERT_CHUNK_MAX_TOKS 10U
typedef struct ptok_bert_chunk_slot {
  uint64_t key[PTOK_BERT_CHUNK_MAX_KEY / 8U]; /* chunk bytes, zero padded */
  uint32_t gen;
  uint8_t key_len;
  uint8_t n_toks; /* PTOK_BERT_CHUNK_IN_WIDE: the tokens are in the wide tier */
  uint8_t pad[2];
  uint32_t toks[PTOK_BERT_CHUNK_MAX_TOKS];
} ptok_bert_chunk_slot_t;
#define PTOK_BERT_CHUNK_IN_WIDE 255U
/* Token of a 3-byte ideograph, indexed by its code point, valid when `gen` is the encoder's `cache_gen`. */
typedef struct ptok_bert_ideo_slot {
  uint32_t gen;
  uint32_t tok;
} ptok_bert_ideo_slot_t;
#define PTOK_BERT_IDEO_SLOTS 65536U

#ifndef PTOK_BERT_WIDE_CACHE_CAP /* a power of two */
#define PTOK_BERT_WIDE_CACHE_CAP 4096U
#endif

/* WordPiece lookup tables. "init" covers whole vocabulary entries and "cont" covers continuation
   entries measured after the continuing-subword prefix. `single` is the token of a one-byte
   entry; `max2` is the longest entry of two or more bytes by its first two bytes, where 255
   means "no bound". Kept out of the encoder struct, which some paths place on the stack. */
typedef struct ptok_bert_wp_tables {
  uint32_t single_init[256];
  uint32_t single_cont[256];
  uint8_t max2_init[65536];
  uint8_t max2_cont[65536];
} ptok_bert_wp_tables_t;

/* WordPiece by BMP code point, at the start of a word (`init`) and after the continuation prefix (`cont`): the
   entry that is exactly the character, plus one (0 if none), with `PTOK_BERT_WP_LONGER` set when a longer entry
   starts with the character. Without that bit the greedy match at the character is decided by the entry. */
#define PTOK_BERT_WP_LONGER 0x80000000U
typedef struct ptok_bert_wp_cp {
  uint32_t init[65536];
  uint32_t cont[65536];
} ptok_bert_wp_cp_t;

/* Per-code-point result of the BERT normalizer for U+0000..U+FFFF, filled in on first use.
   `kind` is one of `PTOK_BERT_CP_*`; `bytes`/`len` hold the normalized UTF-8 of a WORD or PUNCT
   code point (at most 4 bytes). Kept out of the encoder struct, which some paths place on the stack. */
enum {
  PTOK_BERT_CP_UNKNOWN = 0,
  PTOK_BERT_CP_WORD = 1,    /* part of a word; no whitespace, punctuation, or combining mark */
  PTOK_BERT_CP_SPACE = 2,   /* one whitespace code point: ends the word */
  PTOK_BERT_CP_PUNCT = 3,   /* one punctuation code point: its own pre-token */
  PTOK_BERT_CP_DROP = 4,    /* removed by the normalizer without splitting the word */
  PTOK_BERT_CP_COMPLEX = 5  /* anything else: the chunk takes the general path */
};
typedef struct ptok_bert_cp_memo {
  uint8_t kind[65536];
  uint8_t len[65536];
  uint8_t bytes[65536][4];
} ptok_bert_cp_memo_t;

#define PTOK_SHORT_CACHE_CAP 4096U
typedef struct ptok_short_piece_slot {
  uint64_t key;
  uint32_t gen;
  uint32_t count;
  uint32_t tokens[4];
} ptok_short_piece_slot_t;
#endif

#ifdef PTOK_CBMC
#define PTOK_DYN_PAIR_CACHE_CAP 4U
#else
#define PTOK_DYN_PAIR_CACHE_CAP 2048U
#endif
#define PTOK_DYN_PAIR_CACHE_MASK (PTOK_DYN_PAIR_CACHE_CAP - 1U)

/* Phase 3: L1-resident 32 KiB `(left_id, right_id) -> merged_rank` memoization slot
   accelerating `bpe_merge_large_heap_into` on heterogeneous >64B pieces without byte re-hashing */
typedef struct ptok_dyn_pair_cache_slot {
  uint64_t pair_key;
  uint32_t rank;
  uint32_t gen;
} ptok_dyn_pair_cache_slot_t;

#ifdef PTOK_CBMC
#define PTOK_LIN_SELF_CAP 4U
#define PTOK_LIN_PAIR_CAP 4U
#define PTOK_LIN_TOK8_CAP 4U
#else
#define PTOK_LIN_SELF_CAP 1024U
#define PTOK_LIN_PAIR_CAP 2048U
#define PTOK_LIN_TOK8_CAP 1024U
#endif
#define PTOK_LIN_SELF_MASK (PTOK_LIN_SELF_CAP - 1U)
#define PTOK_LIN_PAIR_MASK (PTOK_LIN_PAIR_CAP - 1U)
#define PTOK_LIN_TOK8_MASK (PTOK_LIN_TOK8_CAP - 1U)

typedef struct ptok_lin_self_slot {
  uint32_t tok_id;
  uint32_t gen;
  uint8_t valid;
  uint8_t pad[3];
} ptok_lin_self_slot_t;

typedef struct ptok_lin_pair_slot {
  uint64_t pair_key;
  uint32_t gen;
  uint8_t valid;
  uint8_t pad[3];
} ptok_lin_pair_slot_t;

typedef struct ptok_lin_tok8_slot {
  uint64_t b0;
  uint64_t b1;
  uint32_t left_tok;
  uint32_t tok_id;
  uint32_t gen;
  uint16_t tok_len;
  uint16_t pad;
} ptok_lin_tok8_slot_t;

typedef struct ptok_lin_bpe_memo {
  ptok_lin_self_slot_t self_memo[PTOK_LIN_SELF_CAP];
  ptok_lin_pair_slot_t pair_memo[PTOK_LIN_PAIR_CAP];
  ptok_lin_tok8_slot_t tok8_memo[PTOK_LIN_TOK8_CAP];
} ptok_lin_bpe_memo_t;

#ifdef PTOK_CBMC
#define PTOK_LARGE_CACHE_SLOTS 4U
#else
#define PTOK_LARGE_CACHE_SLOTS 8U
#endif
#define PTOK_LARGE_CACHE_MAX_KEY 262144U
#define PTOK_LARGE_CACHE_MAX_TOTAL_BYTES 2097152U

typedef struct ptok_large_piece_slot {
  uint32_t gen;
  uint32_t key_len;
  uint32_t n_toks;
  uint32_t cap_bytes;
  uint32_t cap_toks;
  uint32_t whole_input;
  uint64_t hash64;
  uint8_t *key;
  uint32_t *toks;
} ptok_large_piece_slot_t;

typedef struct ptok_thread_pool ptok_thread_pool_t;

struct ptok_encoder {
  const ptok_vocab_t *vocab;
  size_t scratch_cap_bytes;
  uint8_t *alive;
  uint32_t *prev_idx;
  uint32_t *next_idx;
  uint32_t *cur_tok;
  ptok_heap_node_t *heap;
  uint32_t cache_gen;
  ptok_piece_cache_t piece_cache;
  size_t piece_cache_bytes; /* the size asked for; 0 = off */
  uint32_t pair_cache_gen;
  ptok_dyn_pair_cache_slot_t *pair_cache;
  ptok_lin_bpe_memo_t *lin_memo;
  uint64_t *bt_memo; /* pair-validity memo of the backtracking encoder, `1 << PTOK_BT_MEMO_BITS` slots */
  size_t large_cache_alloc_bytes;
  uint32_t large_cache_hand;
  ptok_large_piece_slot_t large_cache[PTOK_LARGE_CACHE_SLOTS];
  ptok_thread_pool_t *pool;
#ifndef PTOK_CBMC
  ptok_short_piece_slot_t *short_cache;
  ptok_bert_chunk_slot_t *bert_chunk_cache;
  ptok_piece_cache_slot_t *bert_wide_cache;
  uint32_t bert_sep_tok[256]; /* token of each ASCII punctuation byte; unused elsewhere */
  uint8_t bert_chunk_mode; /* 0 = off, 1 = split at ASCII boundaries, 2 = also at CJK ideographs */
  bool bert_lowercase;
  ptok_bert_wp_tables_t *bert_wp; /* built on the first cache miss */
  ptok_bert_wp_cp_t *bert_wp_cp; /* built on the first word with a non-ASCII byte */
  ptok_bert_cp_memo_t *bert_cp; /* built on the first non-ASCII chunk miss */
  ptok_bert_ideo_slot_t *bert_ideo; /* `PTOK_BERT_IDEO_SLOTS` entries, allocated on the first ideograph */
  int64_t owner_pid;
  ptok_atomic_u32 in_flight_ops;
#endif
  /* Phase 3 & 4: Reusable Viterbi DP, Metaspace & Unicode Normalizer scratch buffers */
  size_t meta_cap;
  uint8_t *meta_buf;
  size_t norm_cap;
  uint8_t *norm_buf;
  size_t viterbi_cap;
  double *viterbi_score;
  uint32_t *viterbi_prev;
  uint32_t *viterbi_tok;
};

/* Fast inline UTF-8 + Unicode category step (ASCII 1-byte fast path + Pulse RFC 3629 fallback) */
uint8_t ptok_ucat_lookup_scalar(uint32_t cp);
uint8_t ptok_utf8_cat_step(const uint8_t *buf, size_t len, size_t pos, uint32_t *out_cp, uint8_t *out_cat);
#if !defined(PTOK_CBMC) || defined(PTOK_CBMC_ASCII_PRETOK)
size_t ptok_pretok_next_cl100k_bytes(const uint8_t *text, size_t len, size_t pos);
size_t ptok_pretok_next_o200k_bytes(const uint8_t *text, size_t len, size_t pos);
#endif
#ifndef PTOK_CBMC
/* Tests only: when nonzero, the CPU count that caps the workers of the parallel encoder. */
extern size_t ptok_test_online_cpus;
/* Tests only: the number of worker threads the encoder's pool has spawned (0 without a pool). */
size_t ptok_test_pool_workers(const ptok_encoder_t *enc);
#endif

/* Vocabulary & pair-merge lookup helpers */
uint32_t ptok_hash_bytes32(const uint8_t *bytes, size_t len);
uint32_t ptok_vocab_lookup_bytes(const ptok_vocab_t *vocab, const uint8_t *bytes, size_t len);
uint32_t ptok_vocab_lookup_bytes_prehashed(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t h32
);
uint32_t ptok_vocab_lookup_surface_prehashed(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t h32
);
bool ptok_vocab_lookup_pair_merge(
  const ptok_vocab_t *vocab,
  uint32_t left_id,
  uint32_t right_id,
  uint32_t *out_rank,
  uint32_t *out_merged_id
);
uint32_t ptok_crc32c_compute(const uint8_t *data, size_t len);
void populate_special_masks(ptok_vocab_t *v);
const ptok_lin_prefix_masks_t *ptok_vocab_get_lin_masks(const ptok_vocab_t *vocab);
const ptok_bt_tables_t *ptok_vocab_get_bt_tables(const ptok_vocab_t *vocab);
void ptok_bt_tables_free(ptok_bt_tables_t *bt);
bool ptok_bt_valid_pair(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right);
uint32_t ptok_bt_longest_prefix(const ptok_bt_tables_t *bt, const uint8_t *bytes, size_t len);
/* The token whose canonical split is (left, right), or `PTOK_RANK_NONE`. */
/* False when the pair-table filter rules (left, right) out; true for every canonical split. */
bool ptok_bt_canon_filter_may_contain(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right);
uint32_t ptok_bt_canonical_merge(const ptok_bt_tables_t *bt, uint32_t left, uint32_t right);
/* The trie child of a node value along one byte (a node value with flags, 0 if none). */
uint32_t ptok_bt_child(const ptok_bt_tables_t *bt, uint32_t node, uint8_t byte);
ptok_status_t ptok_bt_encode_piece(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos,
  bool *out_used
);
ptok_status_t ptok_bpe_merge_reference(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
);

/* Raw builder item types shared between `.tiktoken` and HuggingFace `tokenizer.json` loaders */
typedef struct ptok_build_tok {
  uint32_t surface_off;
  uint32_t surface_len;
  uint32_t decoded_off;
  uint32_t decoded_len;
  uint32_t token_id;
  bool is_byte_fallback_tok;
  uint8_t fallback_byte;
} ptok_build_tok_t;

typedef struct ptok_build_spec {
  uint32_t off;
  uint32_t len;
  uint32_t decoded_off; /* Optional separate decoded bytes slice (`decoded_len > 0U`) for ByteLevel AddedToken */
  uint32_t decoded_len;
  uint32_t raw_off;     /* Optional pre-normalized lookup key slice (`raw_len > 0U`) for normalized AddedToken */
  uint32_t raw_len;
  uint32_t token_id;
  uint8_t added_kind; /* 0 = special, 1 = non-special raw (pre-norm), 2 = non-special normalized (post-norm) */
} ptok_build_spec_t;

typedef struct ptok_build_merge {
  uint32_t left_id;
  uint32_t right_id;
  uint32_t rank;
  uint32_t merged_id;
} ptok_build_merge_t;

typedef struct ptok_vocab_build_desc {
  ptok_profile_t profile;
  ptok_model_kind_t model_kind;
  ptok_metaspace_prepend_t metaspace_prepend;
  bool has_byte_fallback;
  bool decode_byte_fallback;
  bool decode_metaspace;
  bool decode_strip_metaspace;
  bool ignore_merges;
  bool is_byte_level;
  bool byte_level_prefix_space;
  bool fuse_unk;
  uint32_t unk_id;
  double unk_log_score;
  const uint8_t *blob;
  size_t blob_len;
  const ptok_build_tok_t *mergeables;
  size_t n_mergeables;
  const ptok_build_spec_t *specials;
  size_t n_specials;
  const ptok_build_merge_t *merges;
  size_t n_merges;
  const ptok_unigram_node_t *unigram_nodes;
  uint32_t n_unigram_nodes;
  const ptok_unigram_edge_t *unigram_edges;
  uint32_t n_unigram_edges;
  /* Phase 4 (`PTOK` v3) extensions */
  uint32_t wp_max_chars;
  uint32_t v3_dec_flags;
  uint8_t norm_steps[PTOK_MAX_NORM_STEPS];
  uint8_t cont_prefix_len;
  uint8_t end_suffix_len;
  uint8_t dec_strip_byte;
  uint8_t dec_strip_start;
  uint8_t dec_strip_stop;
  bool has_nonspecial_added;
  bool post_unsupported;
  uint8_t post_n_prefix;
  uint8_t post_n_suffix;
  uint8_t cont_prefix[16];
  uint8_t end_suffix[16];
  uint32_t post_prefix_ids[PTOK_MAX_POST_IDS];
  uint32_t post_suffix_ids[PTOK_MAX_POST_IDS];
} ptok_vocab_build_desc_t;

ptok_status_t ptok_vocab_build_from_desc(
  const ptok_vocab_build_desc_t *desc,
  ptok_vocab_t **out_vocab
);

/* Phase 3: Unigram Viterbi DP encoder entry point */
ptok_status_t ptok_unigram_encode_piece(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
);

/* Phase 4: Unicode normalization, BERT/Whitespace classification & WordPiece entry points */
bool ptok_is_rust_ws_cp(uint32_t cp);
bool ptok_is_bert_punct_cp(uint32_t cp);
uint8_t ptok_unorm_ccc(uint32_t cp); /* canonical combining class used by NFD */
bool ptok_is_ws_word_cp(uint32_t cp);

ptok_status_t ptok_normalize_span(
  const ptok_vocab_t *vocab,
  ptok_encoder_t *opt_enc,
  const uint8_t *text,
  size_t text_len,
  bool is_first_span,
  const uint8_t **out_ptr,
  size_t *out_len,
  uint8_t **out_owned_buf
);

ptok_status_t ptok_normalize_keeps_first_cp(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  bool *out_keeps
);

ptok_status_t ptok_wordpiece_encode_piece(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *io_pos
);

#endif /* !C2PULSE */

#endif
