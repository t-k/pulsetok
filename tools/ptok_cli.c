#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "pulsetok.h"
/* bt-check reads the encoder's internal tables, so it is compiled only where the internal headers are on the
   include path (the Makefile and CMake builds define PTOK_CLI_BT_CHECK). The CLI built against the
   amalgamation, which has the public header only, leaves it out. */
#ifdef PTOK_CLI_BT_CHECK
#include "ptok_internal.h"
#include "bt_flags_check.h"
#endif

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static uint64_t monotonic_ns(void) {
  LARGE_INTEGER cnt, freq;
  QueryPerformanceCounter(&cnt);
  QueryPerformanceFrequency(&freq);
  uint64_t q = (uint64_t)cnt.QuadPart / (uint64_t)freq.QuadPart;
  uint64_t r = (uint64_t)cnt.QuadPart % (uint64_t)freq.QuadPart;
  return q * 1000000000ULL + (r * 1000000000ULL) / (uint64_t)freq.QuadPart;
}
#else
#include <time.h>

static uint64_t monotonic_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

static int hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static bool decode_hex(const char *hex, size_t hex_len, uint8_t **out_buf, size_t *out_len) {
  if ((hex_len % 2U) != 0U) return false;
  size_t blen = hex_len / 2U;
  uint8_t *buf = blen == 0U ? NULL : (uint8_t *)malloc(blen);
  if (blen > 0U && buf == NULL) return false;
  for (size_t i = 0U; i < blen; i++) {
    int hi = hex_val(hex[i * 2U]);
    int lo = hex_val(hex[i * 2U + 1U]);
    if (hi < 0 || lo < 0) {
      free(buf);
      return false;
    }
    buf[i] = (uint8_t)((hi << 4) | lo);
  }
  *out_buf = buf;
  *out_len = blen;
  return true;
}

static int cmd_compile(const char *preset, const char *tiktoken_path, const char *out_ptok_path) {
  ptok_profile_t prof = PTOK_PROFILE_CL100K;
  const ptok_special_def_t *specs = NULL;
  size_t n_specs = 0U;
  if (ptok_preset_lookup(preset, &prof, &specs, &n_specs) != PTOK_OK) {
    fprintf(stderr, "Unknown preset: %s\n", preset);
    return 1;
  }
  ptok_vocab_t *v = NULL;
  ptok_status_t st = ptok_vocab_load_tiktoken_file(tiktoken_path, prof, specs, n_specs, &v);
  if (st != PTOK_OK) {
    fprintf(stderr, "Failed to load %s (status=%d)\n", tiktoken_path, (int)st);
    return 1;
  }
  st = ptok_vocab_save_image_file(v, out_ptok_path);
  ptok_vocab_free(v);
  if (st != PTOK_OK) {
    fprintf(stderr, "Failed to write %s (status=%d)\n", out_ptok_path, (int)st);
    return 1;
  }
  return 0;
}

static int cmd_compile_hf(const char *hf_json_path, const char *out_ptok_path) {
  ptok_vocab_t *v = NULL;
  ptok_status_t st = ptok_vocab_load_hf_json_file(hf_json_path, &v);
  if (st != PTOK_OK) {
    fprintf(stderr, "Failed to load HF JSON %s (status=%d)\n", hf_json_path, (int)st);
    return 1;
  }
  st = ptok_vocab_save_image_file(v, out_ptok_path);
  ptok_vocab_free(v);
  if (st != PTOK_OK) {
    fprintf(stderr, "Failed to write %s (status=%d)\n", out_ptok_path, (int)st);
    return 1;
  }
  return 0;
}

/* Batch differential driver: reads `<mode>\t<hex_bytes>\n` from stdin and writes:
   - `OK\t<id0,id1,...>\n` (after also checking byte-exact decode roundtrip!)
   - `PRETOK\t<len0,len1,...>\n`
   - `ERR\t<status>\t<err_off>\n` */
static int cmd_diff_batch(const char *ptok_path) {
  ptok_vocab_t *v = NULL;
  if (ptok_vocab_mmap_image_file(ptok_path, true, &v) != PTOK_OK) {
    fprintf(stderr, "Failed to mmap %s\n", ptok_path);
    return 1;
  }
  ptok_encoder_t *enc = NULL;
  if (ptok_encoder_create(v, &enc) != PTOK_OK) {
    ptok_vocab_free(v);
    return 1;
  }

  size_t line_cap = 1048576U;
  size_t tok_cap = 524288U;
  size_t dec_cap = 2097152U;
  char *line = (char *)malloc(line_cap);
  uint32_t *tok_buf = (uint32_t *)malloc(tok_cap * sizeof(uint32_t));
  uint8_t *dec_buf = (uint8_t *)malloc(dec_cap);
  if (line == NULL || tok_buf == NULL || dec_buf == NULL) {
    return 1;
  }

  while (fgets(line, (int)line_cap, stdin) != NULL) {
    size_t llen = strlen(line);
    while (llen > 0U && (line[llen - 1U] == '\n' || line[llen - 1U] == '\r')) {
      line[--llen] = '\0';
    }
    if (llen == 0U) continue;
    char *tab = strchr(line, '\t');
    if (tab == NULL) continue;
    *tab = '\0';
    const char *mode = line;
    const char *hex = tab + 1;

    uint8_t *in_bytes = NULL;
    size_t in_len = 0U;
    if (!decode_hex(hex, strlen(hex), &in_bytes, &in_len)) {
      fprintf(stderr, "Invalid hex input\n");
      return 1;
    }

    if (strcmp(mode, "pretok") == 0) {
      printf("PRETOK\t");
      size_t pos = 0U;
      bool first = true;
      while (pos < in_len) {
        bool valid = true;
        size_t step = ptok_pretok_next_piece(ptok_vocab_profile(v), in_bytes, in_len, pos, &valid);
        if (!first) putchar(',');
        first = false;
        printf("%zu", step);
        pos += step;
      }
      putchar('\n');
      free(in_bytes);
      continue;
    }

    size_t n_toks = 0U;
    size_t err_off = 0U;
    ptok_status_t st = PTOK_OK;
    if (strcmp(mode, "ordinary") == 0) {
      st = ptok_encode_ordinary_reuse(enc, in_bytes, in_len, tok_buf, tok_cap, &n_toks);
    } else if (strcmp(mode, "parallel") == 0) {
      st = ptok_encode_ordinary_parallel(v, in_bytes, in_len, 4U, tok_buf, tok_cap, &n_toks);
    } else if (strcmp(mode, "single_piece") == 0) {
      st = ptok_encode_single_piece(v, in_bytes, in_len, tok_buf, tok_cap, &n_toks);
    } else if (strcmp(mode, "disallow_all") == 0) {
      ptok_encode_opts_t opts = {PTOK_SPECIAL_DISALLOW_ALL, 0ULL, 0ULL, false};
      st = ptok_encode_reuse(enc, in_bytes, in_len, &opts, tok_buf, tok_cap, &n_toks, &err_off);
    } else if (strcmp(mode, "allow_all") == 0) {
      ptok_encode_opts_t opts = {PTOK_SPECIAL_ALLOW_ALL, 0ULL, 0ULL, false};
      st = ptok_encode_reuse(enc, in_bytes, in_len, &opts, tok_buf, tok_cap, &n_toks, &err_off);
    } else if (strncmp(mode, "allow_mask:", 11U) == 0) {
      uint64_t mask = (uint64_t)strtoull(mode + 11U, NULL, 10);
      ptok_encode_opts_t opts = {PTOK_SPECIAL_ALLOW_MASK, mask, 0ULL, false};
      st = ptok_encode_reuse(enc, in_bytes, in_len, &opts, tok_buf, tok_cap, &n_toks, &err_off);
    } else {
      fprintf(stderr, "Unknown mode: %s\n", mode);
      return 1;
    }

    if (st != PTOK_OK) {
      printf("ERR\t%d\t%zu\n", (int)st, err_off);
    } else {
      size_t dec_len = 0U;
      ptok_profile_t prof = ptok_vocab_profile(v);
      bool check_exact_rt = (ptok_vocab_model_kind(v) == PTOK_MODEL_BPE_BYTES);
      ptok_status_t dst = (prof == PTOK_PROFILE_METASPACE_SPLIT || prof == PTOK_PROFILE_METASPACE_NOSPLIT)
        ? ptok_decode_text(v, tok_buf, n_toks, dec_buf, dec_cap, &dec_len)
        : ptok_decode_bytes(v, tok_buf, n_toks, dec_buf, dec_cap, &dec_len);
      if (dst != PTOK_OK ||
          (check_exact_rt && (dec_len != in_len || (in_len > 0U && memcmp(dec_buf, in_bytes, in_len) != 0)))) {
        fprintf(stderr, "ROUNDTRIP FAILURE on len=%zu\n", in_len);
        return 2;
      }
      printf("OK\t");
      for (size_t i = 0U; i < n_toks; i++) {
        if (i > 0U) putchar(',');
        printf("%" PRIu32, tok_buf[i]);
      }
      putchar('\n');
    }
    free(in_bytes);
  }

  free(dec_buf);
  free(tok_buf);
  free(line);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
  return 0;
}

static int cmd_bench(const char *ptok_path, const char *corpus_path, int iters) {
  uint64_t t_load0 = monotonic_ns();
  ptok_vocab_t *v = NULL;
  if (ptok_vocab_mmap_image_file(ptok_path, false, &v) != PTOK_OK) {
    fprintf(stderr, "Failed to mmap %s\n", ptok_path);
    return 1;
  }
  uint64_t mmap_ns = monotonic_ns() - t_load0;

  uint64_t t_crc0 = monotonic_ns();
  ptok_vocab_t *v_crc = NULL;
  if (ptok_vocab_mmap_image_file(ptok_path, true, &v_crc) != PTOK_OK) {
    fprintf(stderr, "Failed CRC mmap %s\n", ptok_path);
    return 1;
  }
  uint64_t mmap_crc_ns = monotonic_ns() - t_crc0;
  ptok_vocab_free(v_crc);

  FILE *fp = fopen(corpus_path, "rb");
  if (fp == NULL) return 1;
  fseek(fp, 0L, SEEK_END);
  size_t clen = (size_t)ftell(fp);
  fseek(fp, 0L, SEEK_SET);
  uint8_t *corpus = (uint8_t *)malloc(clen + 1U);
  if (corpus == NULL) return 1;
  if (clen > 0U && fread(corpus, 1U, clen, fp) != clen) return 1;
  fclose(fp);

  uint32_t *toks = (uint32_t *)malloc((clen + 16U) * sizeof(uint32_t));
  uint8_t *dec = (uint8_t *)malloc(clen + 16U);
  ptok_encoder_t *enc = NULL;
  if (toks == NULL || dec == NULL || ptok_encoder_create(v, &enc) != PTOK_OK) return 1;

  /* Warmup */
  size_t n_toks = 0U;
  for (int w = 0; w < 3; w++) {
    if (ptok_encode_ordinary_reuse(enc, corpus, clen, toks, clen + 16U, &n_toks) != PTOK_OK) return 1;
  }

  uint64_t t0 = monotonic_ns();
  for (int i = 0; i < iters; i++) {
    if (ptok_encode_ordinary_reuse(enc, corpus, clen, toks, clen + 16U, &n_toks) != PTOK_OK) return 1;
  }
  uint64_t enc_ord_ns = monotonic_ns() - t0;

  ptok_encode_opts_t safe_opts = {PTOK_SPECIAL_DISALLOW_ALL, 0ULL, 0ULL, false};
  size_t err_off = 0U;
  uint64_t t1 = monotonic_ns();
  for (int i = 0; i < iters; i++) {
    if (ptok_encode_reuse(enc, corpus, clen, &safe_opts, toks, clen + 16U, &n_toks, &err_off) != PTOK_OK) return 1;
  }
  uint64_t enc_safe_ns = monotonic_ns() - t1;

  size_t dec_len = 0U;
  uint64_t t2 = monotonic_ns();
  for (int i = 0; i < iters; i++) {
    if (ptok_decode_bytes(v, toks, n_toks, dec, clen + 16U, &dec_len) != PTOK_OK) return 1;
  }
  uint64_t dec_ns = monotonic_ns() - t2;

  size_t par_toks = 0U;
  uint64_t t3 = monotonic_ns();
  for (int i = 0; i < iters; i++) {
    if (ptok_encode_ordinary_parallel(v, corpus, clen, 0U, toks, clen + 16U, &par_toks) != PTOK_OK) return 1;
  }
  uint64_t enc_par_ns = monotonic_ns() - t3;

  double total_mb = ((double)clen * (double)iters) / (1024.0 * 1024.0);
  printf("{\"bytes\":%zu,\"tokens\":%zu,\"iters\":%d,"
         "\"mmap_us\":%.2f,\"mmap_crc_us\":%.2f,"
         "\"encode_ordinary_mbs\":%.2f,\"encode_parallel_mbs\":%.2f,\"encode_safe_mbs\":%.2f,\"decode_mbs\":%.2f,"
         "\"encode_ordinary_ms\":%.3f,\"encode_parallel_ms\":%.3f,\"encode_safe_ms\":%.3f,\"decode_ms\":%.3f}\n",
         clen, n_toks, iters,
         (double)mmap_ns / 1000.0,
         (double)mmap_crc_ns / 1000.0,
         total_mb / ((double)enc_ord_ns / 1e9),
         total_mb / ((double)enc_par_ns / 1e9),
         total_mb / ((double)enc_safe_ns / 1e9),
         total_mb / ((double)dec_ns / 1e9),
         (double)enc_ord_ns / (1e6 * (double)iters),
         (double)enc_par_ns / (1e6 * (double)iters),
         (double)enc_safe_ns / (1e6 * (double)iters),
         (double)dec_ns / (1e6 * (double)iters));

  free(dec);
  free(toks);
  free(corpus);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
  return 0;
}

#ifdef PTOK_CLI_BT_CHECK
/* bt-check: checks the backtracking encoder's tables for a byte-level BPE vocabulary against independent
   characterizations, and the encoder itself against the reference merge on arbitrary byte windows of a
   corpus. Exits 0 when every check passes. */

static uint64_t btc_rng = 0x9E3779B97F4A7C15ULL;
static uint32_t btc_next(void) {
  btc_rng ^= btc_rng << 13U;
  btc_rng ^= btc_rng >> 7U;
  btc_rng ^= btc_rng << 17U;
  return (uint32_t)(btc_rng >> 16U);
}

static bool btc_token(const ptok_vocab_t *v, uint32_t id, const uint8_t **out_bytes, size_t *out_len) {
  if (id > v->max_token_id) return false;
  uint32_t off = v->id_table[id].off;
  uint32_t len = v->id_table[id].len;
  if (off == PTOK_RANK_NONE || len == 0U) return false;
  *out_bytes = v->blob + off;
  *out_len = (size_t)len;
  return true;
}

/* Reference merge of `bytes` into `out` (cap entries); returns the token count, or SIZE_MAX on error. */
static size_t btc_reference(const ptok_vocab_t *v, const uint8_t *bytes, size_t len, uint32_t *out, size_t cap) {
  size_t pos = 0U;
  if (ptok_bpe_merge_reference(v, bytes, len, out, cap, &pos) != PTOK_OK || pos > cap) return SIZE_MAX;
  return pos;
}

/* Greedy BPE of `bytes` using only merges whose rank is below `limit`; tokens in `tok`, returns the count. */
static size_t btc_limited_bpe(const ptok_vocab_t *v, const uint8_t *bytes, size_t len, uint32_t limit,
                              uint32_t *tok, size_t *start) {
  size_t n = len;
  for (size_t i = 0U; i < len; i++) {
    tok[i] = v->byte_to_rank[bytes[i]];
    start[i] = i;
  }
  start[len] = len;
  for (;;) {
    size_t best = SIZE_MAX;
    uint32_t best_rank = limit;
    for (size_t i = 0U; i + 1U < n; i++) {
      uint32_t r = ptok_vocab_lookup_bytes(v, bytes + start[i], start[i + 2U] - start[i]);
      if (r < best_rank) {
        best_rank = r;
        best = i;
      }
    }
    if (best == SIZE_MAX) return n;
    tok[best] = best_rank;
    for (size_t k = best + 1U; k < n; k++) {
      tok[k] = (k + 1U < n) ? tok[k + 1U] : 0U;
      start[k] = start[k + 1U];
    }
    n--;
  }
}

static int cmd_bt_check(const char *ptok_path, const char *corpus_path, unsigned seed) {
  ptok_vocab_t *v = NULL;
  if (ptok_vocab_mmap_image_file(ptok_path, true, &v) != PTOK_OK) {
    fprintf(stderr, "Failed to mmap %s\n", ptok_path);
    return 1;
  }
  btc_rng ^= (uint64_t)seed * 0xD1B54A32D192ED03ULL;
  const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(v);
  if (bt == NULL) {
    fprintf(stderr, "bt-check: no backtracking tables for %s\n", ptok_path);
    ptok_vocab_free(v);
    return 1;
  }
  FILE *f = fopen(corpus_path, "rb");
  if (f == NULL) {
    ptok_vocab_free(v);
    return 1;
  }
  size_t corpus_cap = 1U << 22U;
  uint8_t *corpus = (uint8_t *)malloc(corpus_cap);
  size_t corpus_len = (corpus == NULL) ? 0U : fread(corpus, 1U, corpus_cap, f);
  fclose(f);
  uint32_t n_ids = v->max_token_id + 1U;
  size_t mtb = (size_t)v->max_token_bytes;
  size_t win_max = 600U;
  size_t buf_cap = 2U * mtb + win_max + 8U;
  uint8_t *usable = (uint8_t *)calloc((size_t)n_ids, 1U);
  uint32_t *tok = (uint32_t *)malloc(buf_cap * sizeof(uint32_t));
  uint32_t *tok2 = (uint32_t *)malloc(buf_cap * sizeof(uint32_t));
  size_t *start = (size_t *)malloc((buf_cap + 1U) * sizeof(size_t));
  uint8_t *cat = (uint8_t *)malloc(buf_cap);
  ptok_encoder_t *enc = NULL;
  if (corpus == NULL || usable == NULL || tok == NULL || tok2 == NULL || start == NULL || cat == NULL ||
      ptok_encoder_create(v, &enc) != PTOK_OK) {
    fprintf(stderr, "bt-check: out of memory\n");
    return 1;
  }
  unsigned long failures = 0UL;
#define BTC_FAIL(...)                       \
  do {                                      \
    if (failures < 20UL) {                  \
      fprintf(stderr, "bt-check: " __VA_ARGS__); \
      fputc('\n', stderr);                  \
    }                                       \
    failures++;                             \
  } while (0)

  /* 1. Usable tokens (the reference merge of a token's bytes is that token) and canonical splits (greedy BPE
     with the merges ranked below the token stops at exactly two tokens: the state before its last merge). */
  unsigned long n_usable = 0UL;
  for (uint32_t id = 0U; id < n_ids; id++) {
    const uint8_t *b = NULL;
    size_t len = 0U;
    if (!btc_token(v, id, &b, &len)) continue;
    size_t n = btc_reference(v, b, len, tok, buf_cap);
    usable[id] = (n == 1U && tok[0] == id) ? 1U : 0U;
    n_usable += usable[id];
    if (len < 2U) continue;
    bool has_split = bt->split_left[id] != id || bt->split_right[id] != id;
    if (usable[id] != (has_split ? 1U : 0U)) {
      BTC_FAIL("token %u: usable %u but split recorded %d", id, usable[id], has_split);
      continue;
    }
    if (!usable[id]) continue;
    if (ptok_bt_canonical_merge(bt, bt->split_left[id], bt->split_right[id]) != id) {
      BTC_FAIL("token %u: its split (%u, %u) does not look up to it", id, bt->split_left[id], bt->split_right[id]);
    }
    size_t m = btc_limited_bpe(v, b, len, id, tok, start);
    if (m != 2U || tok[0] != bt->split_left[id] || tok[1] != bt->split_right[id]) {
      BTC_FAIL("token %u: split (%u, %u), rank-limited BPE gives %zu tokens (%u, %u)", id, bt->split_left[id],
               bt->split_right[id], m, tok[0], m > 1U ? tok[1] : 0U);
    }
  }

  /* 1b. Every trie node but the root has one parent edge, in `root_child` or the edge table. */
  {
    uint32_t edges = 0U;
    for (uint32_t b = 0U; b < 256U; b++) edges += (bt->root_child[b] != 0U) ? 1U : 0U;
    for (uint32_t k = 0U; k <= bt->edge_mask; k++) edges += (bt->edges[k].key != 0U) ? 1U : 0U;
    if (edges + 1U != bt->n_nodes) BTC_FAIL("%u edges for %u nodes", edges, bt->n_nodes);
  }

  /* 1c. The walk flags in the node values match the vocabulary. */
  {
    char msg[200];
    size_t bad = bt_flags_check(v, bt, msg, sizeof(msg));
    if (bad != 0U) BTC_FAIL("%zu node values with wrong walk flags; first: %s", bad, msg);
  }

  /* 2. Next shorter usable prefix of each usable token. */
  for (uint32_t id = 0U; id < n_ids; id++) {
    const uint8_t *b = NULL;
    size_t len = 0U;
    if (!usable[id] || !btc_token(v, id, &b, &len)) continue;
    uint32_t want = PTOK_RANK_NONE;
    for (size_t k = len - 1U; k >= 1U; k--) {
      uint32_t r = ptok_vocab_lookup_bytes(v, b, k);
      if (r != PTOK_RANK_NONE && usable[r]) {
        want = r;
        break;
      }
    }
    if (bt->next_prefix[id] != want) BTC_FAIL("token %u: next_prefix %u, want %u", id, bt->next_prefix[id], want);
  }

  /* 3. Longest usable prefix at corpus positions (every position of the first 256 KiB). */
  size_t lp_end = corpus_len < 262144U ? corpus_len : 262144U;
  for (size_t i = 0U; i < lp_end; i++) {
    size_t rem = corpus_len - i;
    size_t kmax = rem < mtb ? rem : mtb;
    uint32_t want = PTOK_RANK_NONE;
    for (size_t k = kmax; k >= 1U; k--) {
      uint32_t r = ptok_vocab_lookup_bytes(v, corpus + i, k);
      if (r != PTOK_RANK_NONE && usable[r]) {
        want = r;
        break;
      }
    }
    uint32_t got = ptok_bt_longest_prefix(bt, corpus + i, rem);
    if (got != want) BTC_FAIL("longest prefix at offset %zu: %u, want %u", i, got, want);
  }

  /* 4. Pair validity: valid exactly when the reference merge of the two tokens' bytes gives that pair. Pairs:
     adjacent tokens of corpus windows, each left token against the prefix chain of its right neighbour (the
     pairs backtracking tries), random usable pairs, and the canonical split of a random token with its right
     half stepped down the prefix chain (the split itself is never valid: it merges into the token). */
  unsigned long n_pairs = 0UL, n_valid = 0UL, n_absent = 0UL, n_filter_fp = 0UL;
  for (int round = 0; round < 4; round++) {
    size_t iters = (round == 2) ? 200000U : (round == 3) ? 100000U : 20000U;
    for (size_t it = 0U; it < iters; it++) {
      uint32_t l = 0U, r = 0U;
      if (round == 3) {
        uint32_t t = btc_next() % n_ids;
        if (bt->split_left[t] == t) continue;
        l = bt->split_left[t];
        r = bt->split_right[t];
        size_t hops = (size_t)btc_next() % 3U;
        for (size_t h = 0U; h < hops && bt->next_prefix[r] != PTOK_RANK_NONE; h++) r = bt->next_prefix[r];
      } else if (round < 2) {
        if (corpus_len < 2U) break;
        size_t s = (size_t)btc_next() % corpus_len;
        size_t w = 2U + (size_t)btc_next() % 60U;
        if (w > corpus_len - s) w = corpus_len - s;
        size_t n = btc_reference(v, corpus + s, w, tok, buf_cap);
        if (n == SIZE_MAX || n < 2U) continue;
        size_t j = (size_t)btc_next() % (n - 1U);
        l = tok[j];
        r = tok[j + 1U];
        if (round == 1) {
          size_t hops = (size_t)btc_next() % 4U;
          for (size_t h = 0U; h < hops && bt->next_prefix[r] != PTOK_RANK_NONE; h++) r = bt->next_prefix[r];
        }
      } else {
        l = btc_next() % n_ids;
        r = btc_next() % n_ids;
      }
      if (!usable[l] || !usable[r]) continue;
      const uint8_t *lb = NULL, *rb = NULL;
      size_t ll = 0U, rl = 0U;
      if (!btc_token(v, l, &lb, &ll) || !btc_token(v, r, &rb, &rl)) continue;
      memcpy(cat, lb, ll);
      memcpy(cat + ll, rb, rl);
      size_t n = btc_reference(v, cat, ll + rl, tok2, buf_cap);
      bool want = (n == 2U && tok2[0] == l && tok2[1] == r);
      bool got = ptok_bt_valid_pair(bt, l, r);
      n_pairs++;
      n_valid += want ? 1UL : 0UL;
      if (got != want) BTC_FAIL("pair (%u, %u): valid %d, want %d", l, r, got, want);
      if (ptok_bt_canonical_merge(bt, l, r) == PTOK_RANK_NONE) {
        n_absent++;
        n_filter_fp += ptok_bt_canon_filter_may_contain(bt, l, r) ? 1UL : 0UL;
      }
    }
  }

  /* 4b. The pair-table filter keeps its point: it passes few of the pairs that are not canonical splits (about 2%
     at 10 bits a pair; a filter too small for the vocabulary passes most). */
  if (n_absent >= 1000UL && n_filter_fp * 10UL > n_absent) {
    BTC_FAIL("pair filter passes %lu of %lu pairs that are not canonical splits", n_filter_fp, n_absent);
  }

  /* 5. The encoder on random byte windows (cut anywhere, so pieces the pre-tokenizer never makes), with and
     without an encoder, against the reference merge. */
  unsigned long n_windows = 0UL, n_bt_used = 0UL;
  for (size_t it = 0U; it < 20000U && corpus_len > 0U; it++) {
    size_t s = (size_t)btc_next() % corpus_len;
    size_t w = 1U + (size_t)btc_next() % win_max;
    if (w > corpus_len - s) w = corpus_len - s;
    size_t n = btc_reference(v, corpus + s, w, tok, buf_cap);
    size_t pos = 0U;
    bool used = false;
    ptok_status_t st =
      ptok_bt_encode_piece(v, (it & 1U) ? enc : NULL, corpus + s, w, tok2, buf_cap, &pos, &used);
    n_windows++;
    if (st != PTOK_OK) {
      BTC_FAIL("window %zu+%zu: status %d", s, w, (int)st);
      continue;
    }
    if (!used) continue;
    n_bt_used++;
    if (pos != n || memcmp(tok, tok2, n * sizeof(uint32_t)) != 0) {
      BTC_FAIL("window %zu+%zu: backtracking gives %zu tokens, reference %zu", s, w, pos, n);
    }
  }
#undef BTC_FAIL
  printf("bt-check %s: %u ids, %lu usable, %lu pairs (%lu valid, filter passes %lu of %lu absent), %zu "
         "longest-prefix positions, %lu windows (%lu by backtracking): %lu failures\n",
         ptok_path, n_ids, n_usable, n_pairs, n_valid, n_filter_fp, n_absent, lp_end, n_windows, n_bt_used, failures);
  free(cat);
  free(start);
  free(tok2);
  free(tok);
  free(usable);
  free(corpus);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
  return (failures == 0UL && n_bt_used > 0UL && n_valid > 0UL && n_valid < n_pairs) ? 0 : 1;
}
#endif /* PTOK_CLI_BT_CHECK */

int main(int argc, char **argv) {
  if (argc == 5 && strcmp(argv[1], "compile") == 0) {
    return cmd_compile(argv[2], argv[3], argv[4]);
  }
  if (argc == 4 && strcmp(argv[1], "compile-hf") == 0) {
    return cmd_compile_hf(argv[2], argv[3]);
  }
  if (argc == 3 && strcmp(argv[1], "diff-batch") == 0) {
    return cmd_diff_batch(argv[2]);
  }
  if (argc == 5 && strcmp(argv[1], "bench") == 0) {
    return cmd_bench(argv[2], argv[3], atoi(argv[4]));
  }
#ifdef PTOK_CLI_BT_CHECK
  if (argc == 5 && strcmp(argv[1], "bt-check") == 0) {
    return cmd_bt_check(argv[2], argv[3], (unsigned)strtoul(argv[4], NULL, 10));
  }
#endif
  fprintf(stderr,
          "Usage:\n"
          "  %s compile <preset> <in.tiktoken> <out.ptok>\n"
          "  %s compile-hf <in.tokenizer.json> <out.ptok>\n"
          "  %s diff-batch <vocab.ptok>\n"
          "  %s bench <vocab.ptok> <corpus_file> <iters>\n",
          argv[0], argv[0], argv[0], argv[0]);
#ifdef PTOK_CLI_BT_CHECK
  fprintf(stderr, "  %s bt-check <vocab.ptok> <corpus_file> <seed>\n", argv[0]);
#endif
  return 1;
}
