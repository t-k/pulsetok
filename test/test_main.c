#include "ptok_internal.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint8_t b64_enc_sextet(uint8_t v) {
  if (v < 26U) return (uint8_t)('A' + v);
  if (v < 52U) return (uint8_t)('a' + (v - 26U));
  if (v < 62U) return (uint8_t)('0' + (v - 52U));
  return v == 62U ? '+' : '/';
}

static size_t encode_b64_line(const uint8_t *raw, size_t len, uint32_t rank, char *out) {
  size_t wp = 0U;
  size_t i = 0U;
  while (len - i >= 3U) {
    uint32_t v = ((uint32_t)raw[i] << 16U) | ((uint32_t)raw[i + 1U] << 8U) | (uint32_t)raw[i + 2U];
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v >> 18U) & 63U));
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v >> 12U) & 63U));
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v >> 6U) & 63U));
    out[wp++] = (char)b64_enc_sextet((uint8_t)(v & 63U));
    i += 3U;
  }
  size_t rem = len - i;
  if (rem == 1U) {
    uint32_t v = (uint32_t)raw[i];
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v >> 2U) & 63U));
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v << 4U) & 63U));
    out[wp++] = '=';
    out[wp++] = '=';
  } else if (rem == 2U) {
    uint32_t v = ((uint32_t)raw[i] << 8U) | (uint32_t)raw[i + 1U];
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v >> 10U) & 63U));
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v >> 4U) & 63U));
    out[wp++] = (char)b64_enc_sextet((uint8_t)((v << 2U) & 63U));
    out[wp++] = '=';
  }
  wp += (size_t)snprintf(out + wp, 32U, " %u\n", rank);
  return wp;
}

static size_t build_256_base_lines(char *buf, size_t extra_2b_count) {
  size_t pos = 0U;
  for (uint32_t b = 0U; b < 256U; b++) {
    uint8_t raw = (uint8_t)b;
    pos += encode_b64_line(&raw, 1U, b, buf + pos);
  }
  for (size_t k = 0U; k < extra_2b_count; k++) {
    uint8_t pair[2] = {(uint8_t)(k >> 8U), (uint8_t)(k & 0xFFU)};
    pos += encode_b64_line(pair, 2U, 300U + (uint32_t)k, buf + pos);
  }
  return pos;
}

static ptok_vocab_t *build_synthetic_vocab(ptok_profile_t prof) {
  char buf[32768];
  size_t pos = 0U;
  for (uint32_t b = 0U; b < 256U; b++) {
    uint8_t raw = (uint8_t)b;
    pos += encode_b64_line(&raw, 1U, b, buf + pos);
  }
  const struct {
    const char *s;
    uint32_t rank;
  } merges[] = {
    {"he", 256U},
    {"ll", 257U},
    {"lo", 258U},
    {"hell", 259U},
    {"hello", 260U},
    {" w", 261U},
    {"wo", 262U},
    {"aa", 263U},
    /* 264 intentionally left unassigned (gap!) */
    {"aaaa", 265U},
    {"'s", 266U},
    {"abcdefghij", 267U},
  };
  for (size_t i = 0U; i < sizeof(merges) / sizeof(merges[0]); i++) {
    pos += encode_b64_line((const uint8_t *)merges[i].s, strlen(merges[i].s), merges[i].rank, buf + pos);
  }

  const ptok_special_def_t specs[] = {
    {"<|endoftext|>", 268U},
    {"<|fim_prefix|>", 269U},
    /* 270 intentionally unassigned gap! */
    {"<|endofprompt|>", 271U},
  };

  ptok_vocab_t *v = NULL;
  ptok_status_t st = ptok_vocab_load_tiktoken_mem(
    (const uint8_t *)buf, pos, prof, specs, sizeof(specs) / sizeof(specs[0]), &v);
  assert(st == PTOK_OK && v != NULL);
  return v;
}

static void test_ucat_and_utf8_boundaries(void) {
  /* ASCII lower & category predicate exact boundaries */
  assert(ptok_ascii_lower_byte(64U) == 64U);
  assert(ptok_ascii_lower_byte(65U) == 97U);
  assert(ptok_ascii_lower_byte(66U) == 98U);
  assert(ptok_ascii_lower_byte(89U) == 121U);
  assert(ptok_ascii_lower_byte(90U) == 122U);
  assert(ptok_ascii_lower_byte(91U) == 91U);

  for (uint8_t c = 0U; c <= 8U; c++) {
    assert(ptok_ucat_is_letter(c) == (c >= 1U && c <= 3U));
    assert(ptok_ucat_is_word_o200k(c) == (c >= 1U && c <= 4U));
    assert(ptok_ucat_is_ws(c) == (c == 6U || c == 7U));
    assert(ptok_ucat_is_non_ws_l_n(c) == (c == 0U || c == 4U));
  }

  /* Scalar lookup boundaries around 127/128 and 0x10FFFF/0x110000 */
  assert(ptok_ucat_lookup_scalar(0U) == PTOK_UCAT_OTHER);
  assert(ptok_ucat_lookup_scalar(32U) == PTOK_UCAT_ASCII_WS);
  assert(ptok_ucat_lookup_scalar(65U) == PTOK_UCAT_LU_LT);
  assert(ptok_ucat_lookup_scalar(97U) == PTOK_UCAT_LL);
  assert(ptok_ucat_lookup_scalar(48U) == PTOK_UCAT_N);
  assert(ptok_ucat_lookup_scalar(127U) == PTOK_UCAT_OTHER);
  assert(ptok_ucat_lookup_scalar(128U) == PTOK_UCAT_OTHER);
  assert(ptok_ucat_lookup_scalar(0x85U) == PTOK_UCAT_WS_OTHER);
  assert(ptok_ucat_lookup_scalar(0x301U) == PTOK_UCAT_M);
  assert(ptok_ucat_lookup_scalar(0x6F22U) == PTOK_UCAT_LM_LO);
  assert(ptok_ucat_lookup_scalar(0x10FFFEU) == PTOK_UCAT_OTHER);
  assert(ptok_ucat_lookup_scalar(0x10FFFFU) == PTOK_UCAT_OTHER);
  assert(ptok_ucat_lookup_scalar(0x110000U) == PTOK_UCAT_OTHER);

  /* UTF-8 step boundaries: 0x7F, 0x80 (invalid), 2B, 3B, 4B (U+10FFFF & >U+10FFFF), rem == 1..5 */
  uint32_t cp = 99U;
  uint8_t cat = 99U;
  const uint8_t b7f[1] = {0x7FU};
  assert(ptok_utf8_cat_step(b7f, 1U, 0U, &cp, &cat) == 1U && cp == 0x7FU);
  const uint8_t b80[1] = {0x80U};
  assert(ptok_utf8_cat_step(b80, 1U, 0U, &cp, &cat) == 0U && cp == 0U);
  const uint8_t b_u80[2] = {0xC2U, 0x80U};
  assert(ptok_utf8_cat_step(b_u80, 2U, 0U, &cp, &cat) == 2U && cp == 0x80U);
  assert(ptok_utf8_cat_step(b_u80, 1U, 0U, &cp, &cat) == 0U);
  const uint8_t b_max[5] = {0xF4U, 0x8FU, 0xBFU, 0xBFU, 'a'};
  assert(ptok_utf8_cat_step(b_max, 4U, 0U, &cp, &cat) == 4U && cp == 0x10FFFFU);
  assert(ptok_utf8_cat_step(b_max, 5U, 0U, &cp, &cat) == 4U && cp == 0x10FFFFU);
  assert(ptok_utf8_cat_step(b_max, 3U, 0U, &cp, &cat) == 0U);
}

static void test_vocab_files_presets_and_corruption(void) {
  /* 1. Presets */
  ptok_profile_t prof = 0;
  const ptok_special_def_t *specs = NULL;
  size_t n_specs = 0U;
  assert(ptok_preset_lookup(NULL, &prof, &specs, &n_specs) == PTOK_ERR_INVALID_ARG);
  assert(ptok_preset_lookup("cl100k_base", NULL, &specs, &n_specs) == PTOK_ERR_INVALID_ARG);
  assert(ptok_preset_lookup("unknown", &prof, &specs, &n_specs) == PTOK_ERR_INVALID_ARG);
  assert(ptok_preset_lookup("r50k_base", &prof, &specs, &n_specs) == PTOK_OK && prof == PTOK_PROFILE_R50K && n_specs == 1U);
  assert(ptok_preset_lookup("gpt2", &prof, &specs, &n_specs) == PTOK_OK && prof == PTOK_PROFILE_R50K);
  assert(ptok_preset_lookup("p50k_base", &prof, &specs, &n_specs) == PTOK_OK && prof == PTOK_PROFILE_R50K);
  assert(ptok_preset_lookup("p50k_edit", &prof, &specs, &n_specs) == PTOK_OK && n_specs == 4U);
  assert(ptok_preset_lookup("cl100k_base", &prof, &specs, &n_specs) == PTOK_OK && prof == PTOK_PROFILE_CL100K && n_specs == 5U);
  assert(ptok_preset_lookup("o200k_base", &prof, &specs, &n_specs) == PTOK_OK && prof == PTOK_PROFILE_O200K && n_specs == 2U);

  /* 2. Large >=512-item vocab exercises `pair2_to_rank` table + file load/save/mmap */
  char *big_buf = (char *)malloc(65536U);
  assert(big_buf != NULL);
  size_t big_len = build_256_base_lines(big_buf, 300U); /* 556 mergeable items -> pair2 enabled! */

  char tmp_tik[] = "/tmp/ptok_test_XXXXXX";
  int fd1 = mkstemp(tmp_tik);
  assert(fd1 >= 0);
  assert(write(fd1, big_buf, big_len) == (ssize_t)big_len);
  close(fd1);

  ptok_vocab_t *vf = NULL;
  assert(ptok_vocab_load_tiktoken_file(tmp_tik, PTOK_PROFILE_O200K, NULL, 0U, &vf) == PTOK_OK);
  assert(ptok_vocab_mergeable_count(vf) == 556U);

  char tmp_img[] = "/tmp/ptok_img_XXXXXX";
  int fd2 = mkstemp(tmp_img);
  assert(fd2 >= 0);
  close(fd2);
  assert(ptok_vocab_save_image_file(vf, tmp_img) == PTOK_OK);

  ptok_vocab_t *vm = NULL;
  assert(ptok_vocab_mmap_image_file(tmp_img, true, &vm) == PTOK_OK);
  /* Verify pair2 2-byte lookup hits ID 300 + ((1<<8)|2) = 558? Wait: extra_2b_count=300 covers 0x00,0x00 .. 0x01,0x2B */
  uint32_t t2 = 0U;
  const uint8_t p01[2] = {0x00U, 0x05U};
  assert(ptok_encode_single_token(vm, p01, 2U, &t2) == PTOK_OK && t2 == 305U);
  ptok_vocab_free(vm);
  ptok_vocab_free(vf);
  unlink(tmp_tik);
  unlink(tmp_img);

  /* 3. Corrupt `.tiktoken` rejection matrix */
  size_t base_len = build_256_base_lines(big_buf, 0U);
  ptok_vocab_t *bad = NULL;
  /* Leading-zero rank "01" */
  size_t n1 = base_len + (size_t)snprintf(big_buf + base_len, 64U, "YWI= 01\n");
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, n1, PTOK_PROFILE_CL100K, NULL, 0U, &bad) == PTOK_ERR_CORRUPT_VOCAB);
  /* Overflow rank 4294967295 */
  n1 = base_len + (size_t)snprintf(big_buf + base_len, 64U, "YWI= 4294967295\n");
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, n1, PTOK_PROFILE_CL100K, NULL, 0U, &bad) == PTOK_ERR_CORRUPT_VOCAB);
  /* Duplicate rank 0 */
  n1 = base_len + (size_t)snprintf(big_buf + base_len, 64U, "YWI= 0\n");
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, n1, PTOK_PROFILE_CL100K, NULL, 0U, &bad) == PTOK_ERR_CORRUPT_VOCAB);
  /* Duplicate token bytes ('A' == QQ==) */
  n1 = base_len + (size_t)snprintf(big_buf + base_len, 64U, "QQ== 300\n");
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, n1, PTOK_PROFILE_CL100K, NULL, 0U, &bad) == PTOK_ERR_CORRUPT_VOCAB);
  /* Invalid Base64 rem==1 & non-canonical padding bits */
  n1 = base_len + (size_t)snprintf(big_buf + base_len, 64U, "Q 300\n");
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, n1, PTOK_PROFILE_CL100K, NULL, 0U, &bad) == PTOK_ERR_CORRUPT_VOCAB);
  n1 = base_len + (size_t)snprintf(big_buf + base_len, 64U, "QR== 300\n");
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, n1, PTOK_PROFILE_CL100K, NULL, 0U, &bad) == PTOK_ERR_CORRUPT_VOCAB);

  /* Duplicate specials & colliding special ID */
  const ptok_special_def_t dup_specs[2] = {{"<|x|>", 300U}, {"<|x|>", 301U}};
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, base_len, PTOK_PROFILE_CL100K, dup_specs, 2U, &bad) ==
         PTOK_ERR_CORRUPT_VOCAB);
  const ptok_special_def_t col_specs[1] = {{"<|x|>", 10U}};
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, base_len, PTOK_PROFILE_CL100K, col_specs, 1U, &bad) ==
         PTOK_ERR_CORRUPT_VOCAB);

  /* 64 special tokens + diverse first bytes (<64, 64..127, >=128, 1-char, overlapping longest match) */
  ptok_special_def_t specs64[64];
  char spec_names[64][16];
  for (uint32_t s = 0U; s < 61U; s++) {
    snprintf(spec_names[s], sizeof(spec_names[s]), "<|s_%02u|>", s);
    specs64[s].token_str = spec_names[s];
    specs64[s].token_id = 400U + s;
  }
  specs64[61].token_str = "*";          /* 1-byte special (<64) */
  specs64[61].token_id = 461U;
  specs64[62].token_str = "@tag";       /* 64..127 first byte */
  specs64[62].token_id = 462U;
  specs64[63].token_str = "\xC3\xA9!";  /* >=128 UTF-8 first byte */
  specs64[63].token_id = 463U;

  ptok_vocab_t *v64 = NULL;
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, base_len, PTOK_PROFILE_CL100K, specs64, 64U, &v64) == PTOK_OK);
  const char *mix = "a*@tag\xC3\xA9!<|s_00|>z";
  uint32_t mtoks[16];
  size_t mlen = 0U;
  ptok_encode_opts_t allow64 = {PTOK_SPECIAL_ALLOW_ALL, 0ULL, 0ULL, false};
  assert(ptok_encode(v64, (const uint8_t *)mix, strlen(mix), &allow64, mtoks, 16U, &mlen, NULL) == PTOK_OK);
  assert(mlen == 6U && mtoks[0] == 'a' && mtoks[1] == 461U && mtoks[2] == 462U &&
         mtoks[3] == 463U && mtoks[4] == 400U && mtoks[5] == 'z');
  ptok_vocab_free(v64);
  free(big_buf);
}

static void test_vocab_and_gap_invariants(void) {
  ptok_vocab_t *v = build_synthetic_vocab(PTOK_PROFILE_CL100K);
  assert(ptok_vocab_mergeable_count(v) == 267U);
  assert(ptok_vocab_special_count(v) == 3U);
  assert(ptok_vocab_max_token_id(v) == 271U);
  assert(ptok_vocab_profile(v) == PTOK_PROFILE_CL100K);

  const uint8_t *bytes = NULL;
  size_t blen = 0U;
  assert(ptok_decode_single_token(v, 260U, &bytes, &blen) == PTOK_OK);
  assert(blen == 5U && memcmp(bytes, "hello", 5U) == 0);
  /* Long >=9B token tests memcmp branch in slice_eq_fast & >8B hash loop */
  uint32_t single_id = 0U;
  assert(ptok_encode_single_token(v, (const uint8_t *)"abcdefghij", 10U, &single_id) == PTOK_OK && single_id == 267U);
  assert(ptok_encode_single_token(v, (const uint8_t *)"abcdefghik", 10U, &single_id) == PTOK_ERR_INVALID_TOKEN_ID);
  assert(ptok_encode_single_token(v, (const uint8_t *)"hello", 5U, &single_id) == PTOK_OK && single_id == 260U);
  assert(ptok_encode_single_token(v, (const uint8_t *)"<|endoftext|>", 13U, &single_id) == PTOK_OK && single_id == 268U);
  assert(ptok_encode_single_token(v, (const uint8_t *)"", 0U, &single_id) == PTOK_ERR_INVALID_TOKEN_ID);

  /* Unassigned gap IDs (264, 270) and out-of-range ID (272) MUST be rejected */
  const uint32_t bad_ids[] = {264U, 270U, 272U, PTOK_RANK_NONE};
  for (size_t i = 0U; i < sizeof(bad_ids) / sizeof(bad_ids[0]); i++) {
    assert(ptok_decode_single_token(v, bad_ids[i], &bytes, &blen) == PTOK_ERR_INVALID_TOKEN_ID);
    uint8_t dbuf[16];
    size_t dlen = 0U;
    assert(ptok_decode_bytes(v, &bad_ids[i], 1U, dbuf, sizeof(dbuf), &dlen) == PTOK_ERR_INVALID_TOKEN_ID);
  }

  /* Exact out_cap boundary in decode_bytes */
  uint32_t t_hello = 260U;
  uint8_t dec5[5];
  size_t dlen = 0U;
  assert(ptok_decode_bytes(v, &t_hello, 1U, dec5, 5U, &dlen) == PTOK_OK && dlen == 5U);
  assert(ptok_decode_bytes(v, &t_hello, 1U, dec5, 4U, &dlen) == PTOK_ERR_BUFFER_TOO_SMALL && dlen == 5U);

  uint8_t *img = NULL;
  size_t img_len = 0U;
  assert(ptok_vocab_save_image_mem(v, &img, &img_len) == PTOK_OK);
  ptok_vocab_t *v2 = NULL;
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_OK);
  ptok_vocab_free(v2);

  /* Header & CRC tamper checks */
  img[40U] = 1U; /* non-zero reserved byte */
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_ERR_CORRUPT_VOCAB);
  img[40U] = 0U;
  img[img_len - 1U] ^= 0x01U;
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_ERR_CORRUPT_VOCAB);
  free(img);
  ptok_vocab_free(v);
}

static void test_pretok_profiles_and_simd_boundaries(void) {
  bool valid = false;
  /* Contractions at exact lengths 1, 2, 3 and case sensitivity */
  assert(ptok_match_contraction((const uint8_t *)"'", 1U, 0U, true) == 0U);
  const char *ct2[] = {"'s", "'d", "'m", "'t", "'S", "'D", "'M", "'T"};
  for (size_t i = 0U; i < 8U; i++) {
    assert(ptok_match_contraction((const uint8_t *)ct2[i], 2U, 0U, true) == 2U);
    assert(ptok_match_contraction((const uint8_t *)ct2[i], 2U, 0U, false) == (i < 4U ? 2U : 0U));
  }
  const char *ct3[] = {"'ll", "'ve", "'re", "'LL", "'VE", "'RE"};
  for (size_t i = 0U; i < 6U; i++) {
    assert(ptok_match_contraction((const uint8_t *)ct3[i], 3U, 0U, true) == 3U);
    assert(ptok_match_contraction((const uint8_t *)ct3[i], 2U, 0U, true) == 0U);
    assert(ptok_match_contraction((const uint8_t *)ct3[i], 3U, 0U, false) == (i < 3U ? 3U : 0U));
  }
  assert(ptok_match_contraction((const uint8_t *)"'la", 3U, 0U, true) == 0U);
  assert(ptok_match_contraction((const uint8_t *)"'va", 3U, 0U, true) == 0U);
  assert(ptok_match_contraction((const uint8_t *)"'ra", 3U, 0U, true) == 0U);

  /* Profile differences */
  assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, (const uint8_t *)"'start", 6U, 0U, &valid) == 2U && valid);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)"'start", 6U, 0U, &valid) == 6U && valid);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_R50K, (const uint8_t *)"12345", 5U, 0U, &valid) == 5U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, (const uint8_t *)"12345", 5U, 0U, &valid) == 3U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)"12345", 5U, 0U, &valid) == 3U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_R50K, (const uint8_t *)" 1234", 5U, 0U, &valid) == 5U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_R50K, (const uint8_t *)" !?", 3U, 0U, &valid) == 3U);

  assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, (const uint8_t *)"HelloWorld", 10U, 0U, &valid) == 10U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)"HelloWorld", 10U, 0U, &valid) == 5U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)"HTMLParser", 10U, 0U, &valid) == 10U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)"HTML's", 6U, 0U, &valid) == 6U);
  const char *ahb = "A\xe6\xbc\xa2" "B";
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)ahb, 5U, 0U, &valid) == 4U);

  assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, (const uint8_t *)"!\r\nx", 4U, 0U, &valid) == 3U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)"!//\r\nx", 6U, 0U, &valid) == 5U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, (const uint8_t *)"  \n  ", 5U, 0U, &valid) == 5U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)"  \n  ", 5U, 0U, &valid) == 3U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, (const uint8_t *)"   x", 4U, 0U, &valid) == 2U);

  char long_alpha[40];
  memset(long_alpha, 'a', sizeof(long_alpha));
  for (size_t n = 1U; n <= 35U; n++) {
    assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, (const uint8_t *)long_alpha, n, 0U, &valid) == n);
    assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, (const uint8_t *)long_alpha, n, 0U, &valid) == n);
  }
}

static void test_bpe_small_vs_heap_and_specials(void) {
  ptok_vocab_t *v = build_synthetic_vocab(PTOK_PROFILE_CL100K);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);

  /* Empty inputs with NULL buffer must succeed with 0 tokens */
  size_t n_toks = 99U;
  assert(ptok_encode_ordinary(v, NULL, 0U, NULL, 0U, &n_toks) == PTOK_OK && n_toks == 0U);
  assert(ptok_encode_ordinary_reuse(enc, NULL, 0U, NULL, 0U, &n_toks) == PTOK_OK && n_toks == 0U);
  assert(ptok_encode(v, NULL, 0U, NULL, NULL, 0U, &n_toks, NULL) == PTOK_OK && n_toks == 0U);
  assert(ptok_encode_reuse(enc, NULL, 0U, NULL, NULL, 0U, &n_toks, NULL) == PTOK_OK && n_toks == 0U);

  /* Invalid argument boundaries */
  uint32_t toks[140];
  assert(ptok_encode_ordinary(v, NULL, 1U, toks, 4U, &n_toks) == PTOK_ERR_INVALID_ARG);
  assert(ptok_encode_ordinary(v, (const uint8_t *)"a", 1U, NULL, 1U, &n_toks) == PTOK_ERR_INVALID_ARG);
  assert(ptok_encode_ordinary(v, (const uint8_t *)"a", PTOK_MAX_INPUT_BYTES + 1U, toks, 4U, &n_toks) == PTOK_ERR_INVALID_ARG);
  assert(ptok_encode_reuse(enc, NULL, 1U, NULL, toks, 4U, &n_toks, NULL) == PTOK_ERR_INVALID_ARG);
  assert(ptok_encode_reuse(enc, (const uint8_t *)"a", 1U, NULL, NULL, 1U, &n_toks, NULL) == PTOK_ERR_INVALID_ARG);
  assert(ptok_encode_reuse(enc, (const uint8_t *)"a", PTOK_MAX_INPUT_BYTES + 1U, NULL, toks, 4U, &n_toks, NULL) == PTOK_ERR_INVALID_ARG);

  /* Exact boundary between small stack BPE (64) and heap BPE (65, 135) */
  uint8_t a135[135];
  memset(a135, 'a', sizeof(a135));
  for (size_t sz = 63U; sz <= 66U; sz++) {
    assert(ptok_encode_ordinary_reuse(enc, a135, sz, toks, 140U, &n_toks) == PTOK_OK);
    uint8_t rdec[70];
    size_t rlen = 0U;
    assert(ptok_decode_bytes(v, toks, n_toks, rdec, sizeof(rdec), &rlen) == PTOK_OK && rlen == sz);
    assert(memcmp(rdec, a135, sz) == 0);
  }
  assert(ptok_encode_ordinary_reuse(enc, a135, sizeof(a135), toks, 140U, &n_toks) == PTOK_OK);
  assert(n_toks == 35U);
  /* Exact out_cap boundary (35 succeeds, 34 fails with BUFFER_TOO_SMALL) */
  assert(ptok_encode_ordinary_reuse(enc, a135, sizeof(a135), toks, 35U, &n_toks) == PTOK_OK && n_toks == 35U);
  assert(ptok_encode_ordinary_reuse(enc, a135, sizeof(a135), toks, 34U, &n_toks) == PTOK_ERR_BUFFER_TOO_SMALL && n_toks == 35U);

  /* Special token modes & exact out_cap boundary */
  const char *with_spec = "hello<|endoftext|><|fim_prefix|>a";
  size_t err_off = 0U;
  assert(ptok_encode_reuse(enc, (const uint8_t *)with_spec, strlen(with_spec), NULL, toks, 32U, &n_toks, &err_off) ==
         PTOK_ERR_DISALLOWED_SPECIAL);
  assert(err_off == 5U && n_toks == 0U);

  ptok_encode_opts_t allow_all = {PTOK_SPECIAL_ALLOW_ALL, 0ULL, 0ULL, false};
  assert(ptok_encode_reuse(enc, (const uint8_t *)with_spec, strlen(with_spec), &allow_all, toks, 4U, &n_toks, &err_off) ==
         PTOK_OK && n_toks == 4U);
  assert(ptok_encode_reuse(enc, (const uint8_t *)with_spec, strlen(with_spec), &allow_all, toks, 3U, &n_toks, &err_off) ==
         PTOK_ERR_BUFFER_TOO_SMALL && n_toks == 4U);

  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

int main(void) {
  test_ucat_and_utf8_boundaries();
  test_vocab_files_presets_and_corruption();
  test_vocab_and_gap_invariants();
  test_pretok_profiles_and_simd_boundaries();
  test_bpe_small_vs_heap_and_specials();
  printf("All pulsetok C11 unit & integration tests passed.\n");
  return 0;
}
