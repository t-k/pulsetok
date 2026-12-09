#ifndef PULSETOK_H
#define PULSETOK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum input length accepted per call (256 MiB) to prevent integer overflow & DoS */
#define PTOK_MAX_INPUT_BYTES (268435456U)
/* Maximum byte length of a single vocabulary token */
#define PTOK_MAX_TOKEN_BYTES (4096U)
/* Maximum special tokens per vocabulary handle (covers `o200k_harmony` 1,091 specials, Llama-3 256+, Qwen 150+) */
#define PTOK_MAX_SPECIAL_TOKENS (2048U)
/* Sentinel rank representing an unmergeable/absent token */
#define PTOK_RANK_NONE (0xFFFFFFFFU)

typedef enum ptok_status {
  PTOK_OK = 0,
  PTOK_ERR_INVALID_ARG = 1,
  PTOK_ERR_OOM = 2,
  PTOK_ERR_CORRUPT_VOCAB = 3,
  PTOK_ERR_DISALLOWED_SPECIAL = 4,
  PTOK_ERR_INVALID_TOKEN_ID = 5,
  PTOK_ERR_BUFFER_TOO_SMALL = 6,
  PTOK_ERR_IO = 7
} ptok_status_t;

typedef enum ptok_profile {
  PTOK_PROFILE_R50K = 1,
  PTOK_PROFILE_CL100K = 2,
  PTOK_PROFILE_O200K = 3,
  PTOK_PROFILE_QWEN2 = 4,
  PTOK_PROFILE_METASPACE_SPLIT = 5,
  PTOK_PROFILE_METASPACE_NOSPLIT = 6,
  PTOK_PROFILE_RAW = 7,
  PTOK_PROFILE_LLAMA3 = 8,
  PTOK_PROFILE_BERT = 9,
  PTOK_PROFILE_WHITESPACE_SPLIT = 10,
  PTOK_PROFILE_WHITESPACE = 11,
  PTOK_PROFILE_CLIP = 12
} ptok_profile_t;

typedef enum ptok_model_kind {
  PTOK_MODEL_BPE_BYTES = 0, /* tiktoken-style Byte-Level BPE (`merge_rank == token_id`) */
  PTOK_MODEL_BPE_PAIRS = 1, /* HuggingFace `tokenizer.json` BPE with explicit `(left_id, right_id)` merges */
  PTOK_MODEL_UNIGRAM = 2,   /* SentencePiece / HuggingFace `tokenizer.json` Unigram Viterbi DP */
  PTOK_MODEL_WORDPIECE = 3  /* BERT / MiniLM / BGE / Electra `tokenizer.json` greedy WordPiece */
} ptok_model_kind_t;

typedef enum ptok_metaspace_prepend {
  PTOK_METASPACE_NONE = 0,
  PTOK_METASPACE_ALWAYS = 1,
  PTOK_METASPACE_FIRST = 2,
  PTOK_METASPACE_UNCONDITIONAL = 3
} ptok_metaspace_prepend_t;

typedef enum ptok_special_mode {
  PTOK_SPECIAL_DISALLOW_ALL = 0,
  PTOK_SPECIAL_ALLOW_ALL = 1,
  PTOK_SPECIAL_ALLOW_MASK = 2,
  PTOK_SPECIAL_IGNORE_ALL = 3
} ptok_special_mode_t;

/* Unicode 8-class partition matching tiktoken 0.14.0 CoreBPE across all 1,112,064 scalar values */
enum {
  PTOK_UCAT_OTHER = 0,
  PTOK_UCAT_LU_LT = 1,
  PTOK_UCAT_LL = 2,
  PTOK_UCAT_LM_LO = 3,
  PTOK_UCAT_M = 4,
  PTOK_UCAT_N = 5,
  PTOK_UCAT_WS_OTHER = 6,
  PTOK_UCAT_ASCII_WS = 7
};

typedef struct ptok_special_def {
  const char *token_str;
  uint32_t token_id;
} ptok_special_def_t;

typedef struct ptok_encode_opts {
  ptok_special_mode_t special_mode;
  uint64_t allowed_mask;     /* Bit i enables specials[i] (i < 64) when special_mode == ALLOW_MASK */
  uint64_t disallowed_mask;  /* Bit i rejects specials[i] (i < 64) when use_custom_disallowed_mask */
  bool use_custom_disallowed_mask;
} ptok_encode_opts_t;

/* Extended 2,048-bit special-token bitset options supporting arbitrary per-token allow/disallow sets
   across all `PTOK_MAX_SPECIAL_TOKENS` (2,048) entries (`bit (i % 64)` of `*_words[i / 64]`). */
#define PTOK_SPECIAL_BITSET_WORDS (PTOK_MAX_SPECIAL_TOKENS / 64U)
typedef struct ptok_special_bitset_opts {
  ptok_special_mode_t special_mode;
  uint64_t allowed_words[PTOK_SPECIAL_BITSET_WORDS];
  uint64_t disallowed_words[PTOK_SPECIAL_BITSET_WORDS];
  bool use_custom_disallowed;
} ptok_special_bitset_opts_t;

typedef struct ptok_vocab ptok_vocab_t;
typedef struct ptok_encoder ptok_encoder_t;

#ifndef C2PULSE

/* Built-in OpenAI / tiktoken encoding presets ("r50k_base", "p50k_base", "p50k_edit",
   "cl100k_base", "o200k_base") */
ptok_status_t ptok_preset_lookup(
  const char *encoding_name,
  ptok_profile_t *out_profile,
  const ptok_special_def_t **out_specials,
  size_t *out_n_specials
);

/* Load vocabulary from `.tiktoken` text format (`<base64> <rank>\n`) */
ptok_status_t ptok_vocab_load_tiktoken_mem(
  const uint8_t *data,
  size_t len,
  ptok_profile_t profile,
  const ptok_special_def_t *specials,
  size_t n_specials,
  ptok_vocab_t **out_vocab
);

ptok_status_t ptok_vocab_load_tiktoken_file(
  const char *path,
  ptok_profile_t profile,
  const ptok_special_def_t *specials,
  size_t n_specials,
  ptok_vocab_t **out_vocab
);

/* Phase 2 & 3: Load HuggingFace `tokenizer.json` directly in pure C11 (supports `ByteLevel` BPE
   for GPT-2 / Llama 3 / Qwen 2.5–3 / DeepSeek, `Metaspace` + `<0xXX>` `byte_fallback` BPE for
   Llama 2 / Mistral / Gemma, and `Unigram` Viterbi DP models). */
ptok_status_t ptok_vocab_load_hf_json_mem(
  const uint8_t *json_bytes,
  size_t json_len,
  ptok_vocab_t **out_vocab
);

ptok_status_t ptok_vocab_load_hf_json_file(
  const char *path,
  ptok_vocab_t **out_vocab
);

/* Zero-copy precompiled `PTOK` v1/v2 binary image serialization & mmap loading */
ptok_status_t ptok_vocab_save_image_mem(
  const ptok_vocab_t *vocab,
  uint8_t **out_buf,
  size_t *out_len
);

ptok_status_t ptok_vocab_save_image_file(
  const ptok_vocab_t *vocab,
  const char *path
);

ptok_status_t ptok_vocab_from_image_borrowed(
  const uint8_t *image,
  size_t image_len,
  bool verify_crc,
  ptok_vocab_t **out_vocab
);

ptok_status_t ptok_vocab_mmap_image_file(
  const char *path,
  bool verify_crc,
  ptok_vocab_t **out_vocab
);

void ptok_vocab_free(ptok_vocab_t *vocab);

uint32_t ptok_vocab_max_token_id(const ptok_vocab_t *vocab);
size_t ptok_vocab_mergeable_count(const ptok_vocab_t *vocab);
size_t ptok_vocab_assigned_count(const ptok_vocab_t *vocab);
size_t ptok_vocab_special_count(const ptok_vocab_t *vocab);
ptok_status_t ptok_vocab_special_info(
  const ptok_vocab_t *vocab,
  size_t index,
  const uint8_t **out_bytes,
  size_t *out_len,
  uint32_t *out_token_id,
  bool *out_is_special
);
ptok_status_t ptok_vocab_special_raw_key(
  const ptok_vocab_t *vocab,
  size_t index,
  const uint8_t **out_bytes,
  size_t *out_len
);
ptok_profile_t ptok_vocab_profile(const ptok_vocab_t *vocab);
ptok_model_kind_t ptok_vocab_model_kind(const ptok_vocab_t *vocab);
bool ptok_vocab_is_byte_level(const ptok_vocab_t *vocab);
ptok_status_t ptok_vocab_post_processor(
  const ptok_vocab_t *vocab,
  bool *out_unsupported,
  const uint32_t **out_prefix_ids,
  size_t *out_n_prefix,
  const uint32_t **out_suffix_ids,
  size_t *out_n_suffix
);

/* Reusable zero-allocation scratch & direct-mapped piece-cache encoder context.
 *
 * Thread-safety, ownership & post-`fork()` contract:
 * 1. `ptok_vocab_t` is immutable after load/mmap and safe for concurrent read-only calls across
 *    arbitrary threads (`ptok_encode*`, `ptok_decode_*`, `ptok_vocab_*`) until `ptok_vocab_free`
 *    (which requires all `ptok_encoder_t` handles referencing `vocab` and all concurrent calls
 *    using `vocab` to have completed first).
 * 2. `ptok_encoder_t` owns mutable per-encoder piece caches, scratch buffers, and an optional
 *    persistent `pthread` worker pool (`ptok_encode_ordinary_parallel_reuse`). A single
 *    `ptok_encoder_t` handle must NOT be used concurrently by multiple caller threads without
 *    external synchronization (create one `ptok_encoder_t` per caller thread, or call the
 *    stateless `ptok_encode_ordinary` / `ptok_encode_ordinary_parallel` APIs on `const ptok_vocab_t *`).
 * 3. Post-`fork()` behavior: Per POSIX.1-2008, calling `fork()` from a multi-threaded process only
 *    portably permits async-signal-safe functions before `exec*()`. On platforms whose libc heap
 *    allocator supports post-fork allocation (macOS `libSystem`, Linux `glibc`), an IDLE
 *    (quiescent) `ptok_encoder_t` inherited across `fork()` automatically abandons dead parent
 *    `pthread_t` handles and reclaims its quiescent worker-pool allocations on the first child
 *    `ptok_encoder_*` / `ptok_encode_*_reuse` / `ptok_encoder_free` call without calling
 *    `pthread_join`. Calling `fork()` concurrently while another thread is actively executing on
 *    the same `ptok_encoder_t` is UNSUPPORTED; as a best-effort defensive safeguard against
 *    freeing half-`realloc`'d pointers, the child detaches (intentionally does not `free()`)
 *    any in-flight resizable buffers owned by vanished parent threads.
 */
ptok_status_t ptok_encoder_create(const ptok_vocab_t *vocab, ptok_encoder_t **out_enc);
void ptok_encoder_clear_cache(ptok_encoder_t *enc);

/* Resizes the encoder's piece cache, which remembers the tokens of pieces up to 128 bytes, and empties
 * it. The default is 4 MiB. Sizes below 4 KiB are raised to 4 KiB; 0 turns the cache off. The cache
 * holds the pieces themselves, so its memory grows with use up to the size set. The workers of
 * `ptok_encode_ordinary_parallel_reuse` take the same size. Returns `PTOK_ERR_INVALID_ARG` above 1 GiB
 * and `PTOK_ERR_OOM` when the allocation fails, in which case the old cache stays. Like every call on
 * an encoder, it must not run concurrently with another call on the same encoder. */
ptok_status_t ptok_encoder_set_cache_bytes(ptok_encoder_t *enc, size_t cache_bytes);

/* The size of the encoder's piece cache in bytes, as allocated; 0 when it is off. */
size_t ptok_encoder_cache_bytes(const ptok_encoder_t *enc);
void ptok_encoder_free(ptok_encoder_t *enc);

/* Encode ordinary text/bytes (ignores special tokens; lossless for all byte slices) */
ptok_status_t ptok_encode_ordinary(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
);

ptok_status_t ptok_encode_ordinary_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
);

/* Multi-threaded ordinary encoding using independent pre-tokenizer boundaries.
   Plain CL100K/O200K byte-BPE can use nearby ASCII word-space or comma-space-digit boundaries when the next safe newline is distant.
   The thread count is an upper bound, at most 16. Text is split into at most as many chunks of lines as there are online CPUs;
   a text that is a single long piece is split into the requested number of parts.
   A zero thread count selects the online CPU count.
   Produces bit-for-bit identical token IDs to single-thread `ptok_encode_ordinary`. */
ptok_status_t ptok_encode_ordinary_parallel(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  size_t n_threads,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
);

/* Reusable multi-threaded ordinary encoding using a persistent worker pool & caches owned by `enc`
   (produces bit-for-bit identical token IDs to single-thread `ptok_encode_ordinary`). */
ptok_status_t ptok_encode_ordinary_parallel_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  size_t n_threads,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
);

/* Full encode with special token enforcement/splitting.
   Standard OpenAI `<|...|>` special tokens are prefix-free and match `tiktoken.Encoding.encode`
   identically. If custom special tokens share prefixes, `pulsetok` deterministically checks all
   disallowed specials first and then splits on the earliest start offset (breaking ties by
   longest enabled special token), independent of registration order. */
ptok_status_t ptok_encode(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  const ptok_encode_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
);

ptok_status_t ptok_encode_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  const ptok_encode_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
);

ptok_status_t ptok_encode_bitset(
  const ptok_vocab_t *vocab,
  const uint8_t *text,
  size_t text_len,
  const ptok_special_bitset_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
);

ptok_status_t ptok_encode_bitset_reuse(
  ptok_encoder_t *enc,
  const uint8_t *text,
  size_t text_len,
  const ptok_special_bitset_opts_t *opts,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len,
  size_t *out_err_offset
);

/* Single-piece BPE without pre-tokenization */
ptok_status_t ptok_encode_single_piece(
  const ptok_vocab_t *vocab,
  const uint8_t *piece,
  size_t piece_len,
  uint32_t *out_tokens,
  size_t out_cap,
  size_t *out_len
);

ptok_status_t ptok_encode_single_token(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t *out_token
);

ptok_status_t ptok_encode_mergeable_token(
  const ptok_vocab_t *vocab,
  const uint8_t *bytes,
  size_t len,
  uint32_t *out_token
);

/* Exact byte decoding (rejects unassigned gap IDs and out-of-range IDs) */
ptok_status_t ptok_decode_single_token(
  const ptok_vocab_t *vocab,
  uint32_t token_id,
  const uint8_t **out_bytes,
  size_t *out_len
);

ptok_status_t ptok_decode_bytes(
  const ptok_vocab_t *vocab,
  const uint32_t *tokens,
  size_t n_tokens,
  uint8_t *out_bytes,
  size_t out_cap,
  size_t *out_len
);

/* Decode tokens applying configured `ByteFallback` (RFC 3629 UTF-8 run validation with per-byte
   `U+FFFD` replacement on invalid runs) and `Metaspace` (`▁` -> `' '` and logical token-0 `'▁'`
   removal when configured); identical to `ptok_decode_bytes` when neither decoder is configured. */
ptok_status_t ptok_decode_text(
  const ptok_vocab_t *vocab,
  const uint32_t *tokens,
  size_t n_tokens,
  uint8_t *out_bytes,
  size_t out_cap,
  size_t *out_len
);

/* Deterministic pre-tokenizer single-piece step exposed for testing & inspection */
size_t ptok_pretok_next_piece(
  ptok_profile_t profile,
  const uint8_t *text,
  size_t len,
  size_t pos,
  bool *out_valid_utf8
);

#endif /* !C2PULSE */

#ifdef __cplusplus
}
#endif

#endif
