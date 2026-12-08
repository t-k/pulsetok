#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "pulsetok.h"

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
  fprintf(stderr,
          "Usage:\n"
          "  %s compile <preset> <in.tiktoken> <out.ptok>\n"
          "  %s compile-hf <in.tokenizer.json> <out.ptok>\n"
          "  %s diff-batch <vocab.ptok>\n"
          "  %s bench <vocab.ptok> <corpus_file> <iters>\n",
          argv[0], argv[0], argv[0], argv[0]);
  return 1;
}
