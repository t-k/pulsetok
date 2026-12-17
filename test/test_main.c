#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ptok_internal.h"
#include "ptok_simd.h"
#include "../tools/bt_flags_check.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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

#ifdef _WIN32
  char tmp_tik[512];
  char tmp_img[512];
  DWORD tdir_len = GetTempPathA((DWORD)sizeof(tmp_tik) - 64U, tmp_tik);
  assert(tdir_len > 0U && tdir_len < sizeof(tmp_tik) - 64U);
  memcpy(tmp_img, tmp_tik, tdir_len + 1U);
  snprintf(tmp_tik + tdir_len, sizeof(tmp_tik) - tdir_len, "ptok_test_%lld.tiktoken", (long long)ptok_getpid());
  snprintf(tmp_img + tdir_len, sizeof(tmp_img) - tdir_len, "ptok_img_%lld.ptok", (long long)ptok_getpid());
  {
    FILE *fp1 = fopen(tmp_tik, "wb");
    assert(fp1 != NULL);
    assert(fwrite(big_buf, 1U, big_len, fp1) == big_len);
    assert(fclose(fp1) == 0);
  }
#else
  char tmp_tik[] = "/tmp/ptok_test_XXXXXX";
  int fd1 = mkstemp(tmp_tik);
  assert(fd1 >= 0);
  assert(write(fd1, big_buf, big_len) == (ssize_t)big_len);
  close(fd1);
#endif

  ptok_vocab_t *vf = NULL;
  assert(ptok_vocab_load_tiktoken_file(tmp_tik, PTOK_PROFILE_O200K, NULL, 0U, &vf) == PTOK_OK);
  assert(ptok_vocab_mergeable_count(vf) == 556U);

#ifndef _WIN32
  char tmp_img[] = "/tmp/ptok_img_XXXXXX";
  int fd2 = mkstemp(tmp_img);
  assert(fd2 >= 0);
  close(fd2);
#endif
  assert(ptok_vocab_save_image_file(vf, tmp_img) == PTOK_OK);

  ptok_vocab_t *vm = NULL;
  assert(ptok_vocab_mmap_image_file(tmp_img, true, &vm) == PTOK_OK);
  uint32_t t2 = 0U;
  const uint8_t p01[2] = {0x00U, 0x05U};
  assert(ptok_encode_single_token(vm, p01, 2U, &t2) == PTOK_OK && t2 == 305U);
  /* 3-byte lookup on vocab with `pair2_to_rank != NULL` exercises non-2B hash fallback */
  assert(ptok_encode_single_token(vm, (const uint8_t *)"abc", 3U, &t2) == PTOK_ERR_INVALID_TOKEN_ID);
  uint32_t dense_toks[3];
  size_t dense_count = 0U;
  assert(ptok_encode_ordinary(vm, p01, sizeof(p01), dense_toks, 3U, &dense_count) == PTOK_OK);
  assert(dense_count == 1U && dense_toks[0] == 305U);
  assert(ptok_encode_ordinary(vm, (const uint8_t *)"abc", 3U, dense_toks, 3U, &dense_count) == PTOK_OK);
  assert(dense_count == 3U && dense_toks[0] == 'a' && dense_toks[1] == 'b' && dense_toks[2] == 'c');
  ptok_vocab_free(vm);

  /* Minimal 256-token image (`max_token_id == 255`, `n_mergeable == 256`) round-trips cleanly */
  size_t min256_len = build_256_base_lines(big_buf, 0U);
  ptok_vocab_t *vmin256 = NULL;
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, min256_len, PTOK_PROFILE_R50K, NULL, 0U, &vmin256) == PTOK_OK);
  uint8_t *min_img = NULL;
  size_t min_img_len = 0U;
  assert(ptok_vocab_save_image_mem(vmin256, &min_img, &min_img_len) == PTOK_OK);
  ptok_vocab_t *vmin_loaded = NULL;
  assert(ptok_vocab_from_image_borrowed(min_img, min_img_len, true, &vmin_loaded) == PTOK_OK);
  ptok_vocab_free(vmin_loaded);
  free(min_img);
  ptok_vocab_free(vmin256);

  /* Tamper `pair2_to_rank`, header bounds, and `hash_slots` WITH recomputed CRC32C:
     `verify_crc = true` MUST reject every single structural inconsistency! */
  uint8_t *raw_img = NULL;
  size_t raw_img_len = 0U;
  assert(ptok_vocab_save_image_mem(vf, &raw_img, &raw_img_len) == PTOK_OK);
  uint32_t *pair2_mut = (uint32_t *)(void *)(raw_img + 64U + 1024U);
  size_t off_hash = 64U + 1024U + 65536U * 4U;
  ptok_hash_slot_t *slots_mut = (ptok_hash_slot_t *)(void *)(raw_img + off_hash);

  /* Helper macro to recompute image CRC32C over [0..36) + [64..total) */
  #define RECOMPUTE_IMG_CRC(buf_p, total_n) do { \
    uint32_t c_ = 0xFFFFFFFFU; \
    for (size_t i_ = 0U; i_ < 36U; i_++) c_ = ptok_crc32c_byte_sw(c_, (buf_p)[i_]); \
    for (size_t i_ = 64U; i_ < (total_n); i_++) c_ = ptok_crc32c_byte_sw(c_, (buf_p)[i_]); \
    ptok_write_le32((buf_p), (total_n), 36U, ~c_); \
  } while (0)

  /* (a) Tamper `pair2_to_rank[5]` (`0x00, 0x05`) to wrong valid ID `300` + valid CRC -> rejected */
  uint32_t saved_p5 = pair2_mut[5U];
  assert(saved_p5 == 305U);
  pair2_mut[5U] = 300U;
  RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
  ptok_vocab_t *vtam = NULL;
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_ERR_CORRUPT_VOCAB);

  /* (b) Tamper `pair2_to_rank[5]` to unassigned gap ID `260` + valid CRC -> rejected */
  pair2_mut[5U] = 260U;
  RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_ERR_CORRUPT_VOCAB);

  /* (c) Tamper `pair2_to_rank[5]` to `PTOK_RANK_NONE` and `pair2_to_rank[65535]` to `max_token_id + 1` */
  pair2_mut[5U] = PTOK_RANK_NONE;
  RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  pair2_mut[5U] = saved_p5;

  uint32_t orig_max_id = ptok_read_le32(raw_img, raw_img_len, 16U);
  uint32_t saved_plast = pair2_mut[65535U];
  pair2_mut[65535U] = orig_max_id + 1U;
  pair2_mut[5U] = PTOK_RANK_NONE; /* keep `actual_pair2 == expected_pair2` so `r > max_token_id` at p=65535 triggers */
  RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  pair2_mut[65535U] = saved_plast;
  pair2_mut[5U] = saved_p5;

  /* (d) Exact header field boundary checks (`verify_crc = false`) */
  uint32_t orig_nm = ptok_read_le32(raw_img, raw_img_len, 8U);
  uint32_t orig_ns = ptok_read_le32(raw_img, raw_img_len, 12U);
  uint32_t orig_mtb = ptok_read_le32(raw_img, raw_img_len, 20U);
  uint32_t orig_hp2 = ptok_read_le32(raw_img, raw_img_len, 28U);

  const uint32_t bad_nm_vals[] = {255U, (2048U >> 1U) + 1U, 0x80000100U};
  for (size_t bi = 0U; bi < 3U; bi++) {
    ptok_write_le32(raw_img, raw_img_len, 8U, bad_nm_vals[bi]);
    assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, false, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  }
  ptok_write_le32(raw_img, raw_img_len, 8U, orig_nm);

  ptok_write_le32(raw_img, raw_img_len, 12U, PTOK_MAX_SPECIAL_TOKENS + 1U);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, false, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  ptok_write_le32(raw_img, raw_img_len, 12U, orig_ns);

  const uint32_t bad_max_id_vals[] = {254U, 2097153U};
  for (size_t bi = 0U; bi < 2U; bi++) {
    ptok_write_le32(raw_img, raw_img_len, 16U, bad_max_id_vals[bi]);
    assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, false, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  }
  ptok_write_le32(raw_img, raw_img_len, 16U, orig_max_id);

  const uint32_t bad_mtb_vals[] = {0U, PTOK_MAX_TOKEN_BYTES + 1U};
  for (size_t bi = 0U; bi < 2U; bi++) {
    ptok_write_le32(raw_img, raw_img_len, 20U, bad_mtb_vals[bi]);
    assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, false, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  }
  ptok_write_le32(raw_img, raw_img_len, 20U, orig_mtb);

  ptok_write_le32(raw_img, raw_img_len, 28U, 2U);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, false, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  ptok_write_le32(raw_img, raw_img_len, 28U, orig_hp2);
  RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_OK);
  ptok_vocab_free(vtam);

  /* (e) `hash_slots` `r == max_token_id + 1` AND broken probe-chain reachability at last slot `k == 2047` */
  uint32_t occ_k = 0U;
  while (occ_k < 2048U && slots_mut[occ_k].rank == PTOK_RANK_NONE) occ_k++;
  assert(occ_k < 2048U);
  uint32_t saved_occ_rank = slots_mut[occ_k].rank;
  slots_mut[occ_k].rank = orig_max_id + 1U;
  RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  slots_mut[occ_k].rank = saved_occ_rank;

  /* Move an occupied slot whose canonical bucket has an intervening empty slot before `k == 2047` into `slots_mut[2047]` */
  if (slots_mut[2047U].rank == PTOK_RANK_NONE) {
    uint32_t victim_k = 2048U;
    for (uint32_t k = 0U; k < 2046U; k++) {
      if (slots_mut[k].rank != PTOK_RANK_NONE && (slots_mut[k].hash32 & 2047U) == k &&
          slots_mut[k + 1U].rank == PTOK_RANK_NONE) {
        victim_k = k;
        break;
      }
    }
    assert(victim_k < 2046U);
    slots_mut[2047U] = slots_mut[victim_k];
    slots_mut[victim_k].rank = PTOK_RANK_NONE;
    slots_mut[victim_k].hash32 = 0U;
    slots_mut[victim_k].off = 0U;
    slots_mut[victim_k].len = 0U;
    RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
    assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
    slots_mut[victim_k] = slots_mut[2047U];
    slots_mut[2047U].rank = PTOK_RANK_NONE;
    slots_mut[2047U].hash32 = 0U;
    slots_mut[2047U].off = 0U;
    slots_mut[2047U].len = 0U;
  }
  RECOMPUTE_IMG_CRC(raw_img, raw_img_len);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_OK);
  ptok_vocab_free(vtam);

  /* (f) Bounded probe loop: exact hit at `step == hash_cap - 1` (2047) AND clean termination on full miss */
  uint32_t target_k = 0U;
  while (target_k < 2048U && (slots_mut[target_k].rank == PTOK_RANK_NONE || slots_mut[target_k].len != 2U)) {
    target_k++;
  }
  assert(target_k < 2048U);
  ptok_hash_slot_t target_slot = slots_mut[target_k];
  /* Disable `pair2_to_rank` on unverified image so 2-byte lookup goes through `hash_table_lookup_raw` */
  uint32_t start_bucket = target_slot.hash32 & 2047U;
  uint32_t last_step_bucket = (start_bucket + 2047U) & 2047U;
  for (uint32_t k = 0U; k < 2048U; k++) {
    slots_mut[k].rank = 0U;
    slots_mut[k].hash32 = target_slot.hash32 ^ 0x55555555U;
    slots_mut[k].off = 0U;
    slots_mut[k].len = 1U;
  }
  slots_mut[last_step_bucket] = target_slot;
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, true, &vtam) == PTOK_ERR_CORRUPT_VOCAB);
  assert(ptok_vocab_from_image_borrowed(raw_img, raw_img_len, false, &vtam) == PTOK_OK);
  vtam->pair2_to_rank = NULL; /* force `hash_table_lookup_raw` to walk all 2048 steps */
  uint32_t hit_tok = 0U;
  assert(ptok_encode_single_token(vtam, vtam->blob + target_slot.off, 2U, &hit_tok) == PTOK_OK &&
         hit_tok == target_slot.rank);
  uint32_t miss_tok = 0U;
  /* Must terminate cleanly in `<= hash_cap` steps and return INVALID_TOKEN_ID! */
  assert(ptok_encode_single_token(vtam, (const uint8_t *)"xyz", 3U, &miss_tok) == PTOK_ERR_INVALID_TOKEN_ID);
  ptok_vocab_free(vtam);
  #undef RECOMPUTE_IMG_CRC

  free(raw_img);
  ptok_vocab_free(vf);
  remove(tmp_tik);
  remove(tmp_img);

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

  /* Deterministic overlapping-prefix custom special token contract check */
  const ptok_special_def_t ov_a_first[2] = {{"<|a", 500U}, {"<|ab", 501U}};
  const ptok_special_def_t ov_ab_first[2] = {{"<|ab", 501U}, {"<|a", 500U}};
  ptok_vocab_t *v_ov1 = NULL;
  ptok_vocab_t *v_ov2 = NULL;
  base_len = build_256_base_lines(big_buf, 0U);
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, base_len, PTOK_PROFILE_CL100K, ov_a_first, 2U, &v_ov1) == PTOK_OK);
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)big_buf, base_len, PTOK_PROFILE_CL100K, ov_ab_first, 2U, &v_ov2) == PTOK_OK);
  assert(ptok_encode(v_ov1, (const uint8_t *)"<|ab", 4U, &allow64, mtoks, 16U, &mlen, NULL) == PTOK_OK);
  assert(mlen == 1U && mtoks[0] == 501U);
  assert(ptok_encode(v_ov2, (const uint8_t *)"<|ab", 4U, &allow64, mtoks, 16U, &mlen, NULL) == PTOK_OK);
  assert(mlen == 1U && mtoks[0] == 501U);
  ptok_vocab_free(v_ov1);
  ptok_vocab_free(v_ov2);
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

  /* Round 2 tamper checks on `v` (`has_pair2 == 0`, `hash_cap == 1024`, unassigned gap ID 264,
     5B ID 260 "hello", 10B ID 267 "abcdefghij"): recompute CRC32C and verify rejection! */
  #define RECOMPUTE_SYNTH_CRC(buf_p, total_n) do { \
    uint32_t c_ = 0xFFFFFFFFU; \
    for (size_t i_ = 0U; i_ < 36U; i_++) c_ = ptok_crc32c_byte_sw(c_, (buf_p)[i_]); \
    for (size_t i_ = 64U; i_ < (total_n); i_++) c_ = ptok_crc32c_byte_sw(c_, (buf_p)[i_]); \
    ptok_write_le32((buf_p), (total_n), 36U, ~c_); \
  } while (0)

  ptok_hash_slot_t *syn_slots = (ptok_hash_slot_t *)(void *)(img + 64U + 1024U);
  ptok_id_entry_t *syn_ids = (ptok_id_entry_t *)(void *)(img + 64U + 1024U + 1024U * sizeof(ptok_hash_slot_t));
  uint32_t slot_260 = 1024U;
  uint32_t slot_267 = 1024U;
  for (uint32_t k = 0U; k < 1024U; k++) {
    if (syn_slots[k].rank == 260U) slot_260 = k;
    if (syn_slots[k].rank == 267U) slot_267 = k;
  }
  assert(slot_260 < 1024U && slot_267 < 1024U);
  ptok_hash_slot_t orig_s267 = syn_slots[slot_267];
  ptok_id_entry_t orig_id267 = syn_ids[267U];

  /* (1) Occupied hash slot referencing unassigned gap ID 264 (`{off=PTOK_RANK_NONE, len=0}`) -> rejected without UB */
  syn_slots[slot_267].rank = 264U;
  syn_slots[slot_267].hash32 = 0U;
  syn_slots[slot_267].off = PTOK_RANK_NONE;
  syn_slots[slot_267].len = 0U;
  RECOMPUTE_SYNTH_CRC(img, img_len);
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_ERR_CORRUPT_VOCAB);

  /* (2) Duplicate >=3B hash slot (`rank=260`) masking missing assigned `id_table[267]` -> rejected */
  syn_slots[slot_267] = syn_slots[slot_260];
  RECOMPUTE_SYNTH_CRC(img, img_len);
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_ERR_CORRUPT_VOCAB);

  /* (3) Duplicate >=3B hash slot (`rank=260`) even if `id_table[267]` is cleared to unassigned -> rejected */
  syn_ids[267U].off = PTOK_RANK_NONE;
  syn_ids[267U].len = 0U;
  RECOMPUTE_SYNTH_CRC(img, img_len);
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_ERR_CORRUPT_VOCAB);

  /* (4) Orphaned assigned `id_table[264]` (`{off=0, len=1}`) belonging to neither `hash_slots` nor `specials` -> rejected */
  syn_slots[slot_267] = orig_s267;
  syn_ids[267U] = orig_id267;
  syn_ids[264U].off = 0U;
  syn_ids[264U].len = 1U;
  RECOMPUTE_SYNTH_CRC(img, img_len);
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_ERR_CORRUPT_VOCAB);
  syn_ids[264U].off = PTOK_RANK_NONE;
  syn_ids[264U].len = 0U;
  RECOMPUTE_SYNTH_CRC(img, img_len);
  assert(ptok_vocab_from_image_borrowed(img, img_len, true, &v2) == PTOK_OK);
  ptok_vocab_free(v2);
  #undef RECOMPUTE_SYNTH_CRC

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

  /* Unicode U+017F ('ſ', UTF-8 `0xC5 0xBF`) case-insensitive contraction `(?i:s)` */
  const uint8_t long_s_ct[] = {'\'', 0xC5U, 0xBFU, 'a'};
  assert(ptok_match_contraction(long_s_ct, 4U, 0U, true) == 3U);
  assert(ptok_match_contraction(long_s_ct, 4U, 0U, false) == 0U);
  assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, long_s_ct, 4U, 0U, &valid) == 3U);
  const uint8_t o200k_long_s[] = {'a', '\'', 0xC5U, 0xBFU};
  assert(ptok_pretok_next_piece(PTOK_PROFILE_O200K, o200k_long_s, 4U, 0U, &valid) == 4U);

  /* Profile differences */
  for (unsigned value = 0U; value <= UINT8_MAX; ++value) {
    const uint8_t byte = (uint8_t)value;
    assert(ptok_pretok_next_piece(PTOK_PROFILE_CL100K, &byte, 1U, 0U, &valid) == 1U);
    assert(valid == (value < 128U));
  }
#ifndef PTOK_CBMC
  /* Exercise both unchecked entry points with a nonzero offset and every two-byte prefix. */
  for (unsigned lead = 0U; lead <= UINT8_MAX; lead++) {
    for (unsigned next = 0U; next <= UINT8_MAX; next++) {
      uint8_t bytes[] = {'#', (uint8_t)lead, (uint8_t)next, 'a', '\r', '\n', 'Z'};
      assert(ptok_pretok_next_cl100k_bytes(bytes, sizeof(bytes), 1U) ==
             ptok_pretok_next_piece(PTOK_PROFILE_CL100K, bytes, sizeof(bytes), 1U, NULL));
      assert(ptok_pretok_next_o200k_bytes(bytes, sizeof(bytes), 1U) ==
             ptok_pretok_next_piece(PTOK_PROFILE_O200K, bytes, sizeof(bytes), 1U, NULL));
    }
  }
#endif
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

/* Whether the encoder's piece cache has a live record for `key`, by scanning every entry and applying the
   validity rule independently of the encoder's own lookup. */
static bool piece_cache_holds(const ptok_encoder_t *enc, const uint8_t *key, size_t len) {
  const ptok_piece_cache_t *pc = &enc->piece_cache;
  if (pc->entries == NULL) {
    return false;
  }
  for (size_t i = 0U; i < (size_t)pc->n_buckets * PTOK_PIECE_CACHE_WAYS; i++) {
    const ptok_piece_entry_t *e = &pc->entries[i];
    bool live = e->lap == pc->lap || (e->lap + 1U == pc->lap && pc->off <= e->off);
    if ((size_t)e->key_len != len || !live) {
      continue;
    }
    const uint8_t *rec = pc->arena + (size_t)e->off;
    if (memcmp(rec + 4U * (size_t)e->n_toks, key, len) == 0) {
      return true;
    }
  }
  return false;
}

/* The live entry of the piece cache that holds `key`, or NULL (an independent copy of the liveness rule). */
static ptok_piece_entry_t *piece_cache_entry(ptok_encoder_t *enc, const uint8_t *key, size_t len) {
  ptok_piece_cache_t *pc = &enc->piece_cache;
  for (size_t i = 0U; pc->entries != NULL && i < (size_t)pc->n_buckets * PTOK_PIECE_CACHE_WAYS; i++) {
    ptok_piece_entry_t *e = &pc->entries[i];
    bool live = e->lap == pc->lap || (e->lap + 1U == pc->lap && pc->off <= e->off);
    if (live && (size_t)e->key_len == len &&
        memcmp(pc->arena + (size_t)e->off + 4U * (size_t)e->n_toks, key, len) == 0) {
      return e;
    }
  }
  return NULL;
}

/* Overwrites the tokens of a cached record with markers that no vocabulary has. */
static void piece_cache_poison(ptok_encoder_t *enc, const ptok_piece_entry_t *e) {
  uint8_t *rec = enc->piece_cache.arena + (size_t)e->off;
  for (size_t i = 0U; i < (size_t)e->n_toks; i++) {
    uint32_t marker = 0xFFFF0000U + (uint32_t)i;
    memcpy(rec + 4U * i, &marker, 4U);
  }
}

/* Encodes `piece` and returns whether the result is the markers of `piece_cache_poison`; otherwise it must
   be the uncached result. */
static bool piece_cache_serves_markers(ptok_vocab_t *v, ptok_encoder_t *enc, const uint8_t *piece, size_t len) {
  static uint32_t got[1024];
  static uint32_t ref[1024];
  size_t n = 0U;
  size_t ref_n = 0U;
  assert(ptok_encode_ordinary_reuse(enc, piece, len, got, 1024U, &n) == PTOK_OK);
  assert(ptok_encode_ordinary(v, piece, len, ref, 1024U, &ref_n) == PTOK_OK);
  bool markers = n > 0U;
  for (size_t i = 0U; i < n; i++) {
    markers = markers && got[i] == 0xFFFF0000U + (uint32_t)i;
  }
  if (!markers) {
    assert(n == ref_n && memcmp(got, ref, n * sizeof(uint32_t)) == 0);
  }
  return markers;
}

/* The lookup is really used, and only for the right key and a live record: a cached record whose tokens are
   replaced by markers gives the markers back; a changed key, or a record the cursor has passed, does not.
   Also the length limits of the two ways of storing, the replacement order in a full bucket, and the sizes
   at the limits. */
static void test_piece_cache_lookup_and_limits(void) {
  ptok_vocab_t *v = build_synthetic_vocab(PTOK_PROFILE_CL100K);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  assert(enc->piece_cache.n_buckets ==
         PTOK_PIECE_CACHE_DEFAULT_BYTES / PTOK_PIECE_CACHE_INDEX_SHARE / (PTOK_PIECE_CACHE_WAYS * sizeof(ptok_piece_entry_t)));
  static uint8_t piece[600];
  memset(piece, 'q', sizeof(piece)); /* no merges: one token per byte */

  /* Lengths around the staging limit (128) and the ring limit (512): up to 512 bytes are served from the
     ring, 513 is not stored there. */
  static const size_t lens[] = {8U, 127U, 128U, 129U, 300U, 511U, 512U, 513U}; /* 3..7: the short-piece cache */
  for (size_t i = 0U; i < sizeof(lens) / sizeof(lens[0]); i++) {
    size_t len = lens[i];
    ptok_encoder_clear_cache(enc);
    assert(!piece_cache_serves_markers(v, enc, piece, len));
    ptok_piece_entry_t *e = piece_cache_entry(enc, piece, len);
    assert((e != NULL) == (len <= PTOK_PIECE_RING_MAX_KEY)); /* 127, 128: more tokens than the staging slot */
    if (e == NULL) {
      continue;
    }
    assert((size_t)e->n_toks == len);
    piece_cache_poison(enc, e);
    assert(piece_cache_serves_markers(v, enc, piece, len));
  }

  /* A record whose key differs in one byte (another key with the same hash and length) is not used. */
  ptok_encoder_clear_cache(enc);
  assert(!piece_cache_serves_markers(v, enc, piece, 40U));
  ptok_piece_entry_t *e = piece_cache_entry(enc, piece, 40U);
  assert(e != NULL);
  piece_cache_poison(enc, e);
  enc->piece_cache.arena[(size_t)e->off + 4U * 40U + 39U] = 'x';
  assert(!piece_cache_serves_markers(v, enc, piece, 40U));

  /* A record of the previous lap is live while the cursor has not passed its start, and dead after. */
  for (size_t passed = 0U; passed < 2U; passed++) {
    ptok_encoder_clear_cache(enc);
    assert(!piece_cache_serves_markers(v, enc, piece, 40U));
    e = piece_cache_entry(enc, piece, 40U);
    assert(e != NULL);
    piece_cache_poison(enc, e);
    enc->piece_cache.lap = e->lap + 1U;
    enc->piece_cache.off = e->off + (passed == 0U ? 0U : 4U);
    assert(piece_cache_serves_markers(v, enc, piece, 40U) == (passed == 0U));
  }

  /* In a full bucket (a cache of one bucket), a store replaces the oldest record and keeps the others. */
  ptok_encoder_clear_cache(enc);
  enc->piece_cache.n_buckets = 1U;
  for (size_t k = 0U; k < 6U; k++) {
    assert(!piece_cache_serves_markers(v, enc, piece, 10U + k));
    for (size_t j = 0U; j <= k; j++) {
      bool want = j + PTOK_PIECE_CACHE_WAYS > k;
      assert(piece_cache_holds(enc, piece, 10U + j) == want);
    }
    if (k + 1U == PTOK_PIECE_CACHE_WAYS) { /* every way of the bucket is looked up */
      for (size_t j = 0U; j <= k; j++) {
        piece_cache_poison(enc, piece_cache_entry(enc, piece, 10U + j));
      }
      for (size_t j = 0U; j <= k; j++) {
        assert(piece_cache_serves_markers(v, enc, piece, 10U + j));
      }
    }
  }

  /* Counting without output stores the pieces that the encoder stages directly (short ones; longer ones are
     staged from the output, so counting does not store them). */
  static uint8_t a_run[40];
  memset(a_run, 'a', sizeof(a_run)); /* "aaaa" is one token: 10 tokens */
  ptok_encoder_clear_cache(enc);
  size_t count = 0U;
  assert(ptok_encode_ordinary_reuse(enc, a_run, 40U, NULL, 0U, &count) == PTOK_ERR_BUFFER_TOO_SMALL);
  assert(count == 10U && piece_cache_holds(enc, a_run, 40U));

  /* With the ring off, the large-piece cache takes pieces of more than 128 bytes, and serves them. */
  assert(ptok_encoder_set_cache_bytes(enc, 0U) == PTOK_OK);
  for (size_t len = 128U; len <= 129U; len++) {
    ptok_encoder_clear_cache(enc);
    assert(!piece_cache_serves_markers(v, enc, piece, len));
    ptok_large_piece_slot_t *found = NULL;
    for (size_t sl = 0U; sl < PTOK_LARGE_CACHE_SLOTS; sl++) {
      ptok_large_piece_slot_t *ls = &enc->large_cache[sl];
      if (ls->gen == enc->cache_gen && (size_t)ls->key_len == len && memcmp(ls->key, piece, len) == 0) {
        found = ls;
      }
    }
    assert((found != NULL) == (len > PTOK_PIECE_CACHE_MAX_KEY));
    if (found != NULL) {
      for (size_t i = 0U; i < (size_t)found->n_toks; i++) {
        found->toks[i] = 0xFFFF0000U + (uint32_t)i;
      }
      assert(piece_cache_serves_markers(v, enc, piece, len));
    }
  }
  assert(ptok_encoder_set_cache_bytes(enc, PTOK_PIECE_CACHE_DEFAULT_BYTES) == PTOK_OK);

  /* When the generation counter wraps, a clear resets the generations of the large-piece cache. */
  for (size_t sl = 0U; sl < PTOK_LARGE_CACHE_SLOTS; sl++) {
    enc->large_cache[sl].gen = 7U;
  }
  enc->cache_gen = 0xFFFFFFFFU;
  ptok_encoder_clear_cache(enc);
  assert(enc->cache_gen == 1U);
  for (size_t sl = 0U; sl < PTOK_LARGE_CACHE_SLOTS; sl++) {
    assert(enc->large_cache[sl].gen == 0U);
  }

  /* The 1- and 2-byte paths write nothing past the capacity of the output. */
  static const uint8_t one[] = "q";
  static const uint8_t two[] = "qx";
  for (size_t k = 0U; k < 2U; k++) {
    uint32_t out2[3] = {0xABCDU, 0xABCDU, 0xABCDU};
    size_t n = 0U;
    ptok_status_t st = ptok_encode_ordinary_reuse(enc, k == 0U ? one : two, k + 1U, out2, k, &n);
    assert(st == PTOK_ERR_BUFFER_TOO_SMALL && n == k + 1U);
    assert(out2[k] == 0xABCDU && out2[k + 1U] == 0xABCDU);
  }

  /* Sizes at the limits: just below the minimum is raised to it, the maximum is accepted. */
  assert(ptok_encoder_set_cache_bytes(enc, PTOK_PIECE_CACHE_MIN_BYTES - 1U) == PTOK_OK);
  assert(ptok_encoder_cache_bytes(enc) == PTOK_PIECE_CACHE_MIN_BYTES);
  assert(ptok_encoder_set_cache_bytes(enc, PTOK_PIECE_CACHE_MAX_BYTES) == PTOK_OK);
  assert(ptok_encoder_cache_bytes(enc) == PTOK_PIECE_CACHE_MAX_BYTES);
  assert(ptok_encoder_set_cache_bytes(enc, 0U) == PTOK_OK);
  assert(ptok_encoder_cache_bytes(enc) == 0U && enc->piece_cache.entries == NULL);

  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

/* The piece cache's size can be set (rounded up to the minimum, 0 = off, above the maximum refused with
   the old cache kept), and with any size, including one that overwrites records all the time, the
   tokens are those of the uncached encoder. */
static void test_piece_cache_sizes_and_churn(void) {
  ptok_vocab_t *v = build_synthetic_vocab(PTOK_PROFILE_CL100K);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  assert(ptok_encoder_cache_bytes(enc) == PTOK_PIECE_CACHE_DEFAULT_BYTES);
  assert(ptok_encoder_cache_bytes(NULL) == 0U);
  assert(ptok_encoder_set_cache_bytes(NULL, 4096U) == PTOK_ERR_INVALID_ARG);
  assert(ptok_encoder_set_cache_bytes(enc, PTOK_PIECE_CACHE_MAX_BYTES + 1U) == PTOK_ERR_INVALID_ARG);
  assert(ptok_encoder_cache_bytes(enc) == PTOK_PIECE_CACHE_DEFAULT_BYTES && enc->piece_cache.entries != NULL);
  assert(ptok_encoder_set_cache_bytes(enc, 1U) == PTOK_OK);
  assert(ptok_encoder_cache_bytes(enc) == PTOK_PIECE_CACHE_MIN_BYTES);
  assert(enc->piece_cache.arena_cap >= PTOK_PIECE_RECORD_MAX && enc->piece_cache.arena_cap % 4U == 0U);

  /* Pieces of 3..602 letters from a small alphabet, many distinct and some repeated, so that a 4 KiB
     cache wraps its arena many times and replaces entries in full buckets. Pieces of up to 128 bytes are
     staged by the encoder, those of 129..512 bytes are copied from the output, and longer ones go to the
     large-piece cache. */
  static const size_t sizes[] = {0U, 1U, 4096U, 6000U, 65536U, PTOK_PIECE_CACHE_DEFAULT_BYTES};
  uint32_t seed = 12345U;
  static uint8_t text[16384];
  size_t text_len = 0U;
  while (text_len + 604U < sizeof(text)) {
    seed = seed * 1103515245U + 12345U;
    size_t n = 3U + (size_t)((seed >> 8U) % 600U);
    for (size_t i = 0U; i < n; i++) {
      seed = seed * 1103515245U + 12345U;
      text[text_len++] = (uint8_t)("abcde"[(seed >> 16U) % 5U]);
    }
    text[text_len++] = ' ';
  }
  static uint32_t want[16384];
  static uint32_t got[16384];
  size_t want_n = 0U;
  assert(ptok_encode_ordinary(v, text, text_len, want, 16384U, &want_n) == PTOK_OK);
  for (size_t si = 0U; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
    assert(ptok_encoder_set_cache_bytes(enc, sizes[si]) == PTOK_OK);
    assert((ptok_encoder_cache_bytes(enc) == 0U) == (sizes[si] == 0U));
    assert((enc->piece_cache.entries == NULL) == (sizes[si] == 0U));
    for (size_t round = 0U; round < 3U; round++) {
      /* Whole text, then each piece alone (hits after the first round), then a clear. */
      size_t got_n = 0U;
      assert(ptok_encode_ordinary_reuse(enc, text, text_len, got, 16384U, &got_n) == PTOK_OK);
      assert(got_n == want_n && memcmp(got, want, want_n * sizeof(uint32_t)) == 0);
      size_t start = 0U;
      for (size_t i = 0U; i <= text_len; i++) {
        if (i == text_len || text[i] == ' ') {
          uint32_t one[640];
          uint32_t ref[640];
          size_t one_n = 0U;
          size_t ref_n = 0U;
          assert(ptok_encode_ordinary(v, text + start, i - start, ref, 640U, &ref_n) == PTOK_OK);
          assert(ptok_encode_ordinary_reuse(enc, text + start, i - start, one, 640U, &one_n) == PTOK_OK);
          /* Counting only (no output) also gives the same count, from the cache or not. */
          size_t count_n = 0U;
          assert(ptok_encode_ordinary_reuse(enc, text + start, i - start, NULL, 0U, &count_n) ==
                   (ref_n == 0U ? PTOK_OK : PTOK_ERR_BUFFER_TOO_SMALL) && count_n == ref_n);
          assert(one_n == ref_n && memcmp(one, ref, ref_n * sizeof(uint32_t)) == 0);
          start = i + 1U;
        }
      }
      if (round == 1U) {
        ptok_encoder_clear_cache(enc);
      }
    }
    if (sizes[si] >= 65536U) {
      /* A large cache keeps the last piece; a cleared one does not. */
      const uint8_t *last = text + text_len - 1U; /* the text ends with a space */
      size_t last_len = 0U;
      while (last_len < text_len && last[-1] != ' ') {
        last--;
        last_len++;
      }
      size_t n = 0U;
      assert(ptok_encode_ordinary_reuse(enc, last, last_len, got, 16384U, &n) == PTOK_OK);
      assert(last_len >= 3U && (last_len > PTOK_PIECE_RING_MAX_KEY || piece_cache_holds(enc, last, last_len)));
      ptok_encoder_clear_cache(enc);
      assert(!piece_cache_holds(enc, last, last_len));
    }
  }

  /* Near the lap limit: a clear, and a store that starts a new lap, both empty the index and restart the
     lap count; records written before are not accepted afterwards. */
  assert(ptok_encoder_set_cache_bytes(enc, 4096U) == PTOK_OK);
  static const uint8_t piece9[] = "abcdeabcd";
  for (size_t mode = 0U; mode < 2U; mode++) {
    ptok_piece_cache_t *pc = &enc->piece_cache;
    pc->lap = mode == 0U ? PTOK_PIECE_CACHE_LAP_LIMIT - 1U : PTOK_PIECE_CACHE_LAP_LIMIT;
    pc->off = 0U;
    size_t n = 0U;
    assert(ptok_encode_ordinary_reuse(enc, piece9, 9U, got, 64U, &n) == PTOK_OK);
    assert(piece_cache_holds(enc, piece9, 9U));
    if (mode == 0U) {
      ptok_encoder_clear_cache(enc); /* `lap + 2` would pass the limit */
    } else {
      pc->off = pc->arena_cap; /* full: the next store starts lap `limit + 1` */
      uint8_t other[9];
      memcpy(other, piece9, 9U);
      other[0] = 'e';
      assert(ptok_encode_ordinary_reuse(enc, other, 9U, got, 64U, &n) == PTOK_OK);
      assert(piece_cache_holds(enc, other, 9U));
    }
    assert(pc->lap == PTOK_PIECE_CACHE_FIRST_LAP);
    assert(!piece_cache_holds(enc, piece9, 9U));
    size_t live = 0U;
    for (size_t i = 0U; i < (size_t)pc->n_buckets * PTOK_PIECE_CACHE_WAYS; i++) {
      live += pc->entries[i].lap != 0U;
    }
    assert(live == (mode == 0U ? 0U : 1U));
    uint32_t ref[64];
    size_t ref_n = 0U;
    assert(ptok_encode_ordinary(v, piece9, 9U, ref, 64U, &ref_n) == PTOK_OK);
    assert(ptok_encode_ordinary_reuse(enc, piece9, 9U, got, 64U, &n) == PTOK_OK);
    assert(n == ref_n && memcmp(got, ref, n * sizeof(uint32_t)) == 0);
  }

  /* The workers of the parallel encoder take the size, and their output matches. */
  assert(ptok_encoder_set_cache_bytes(enc, 4096U) == PTOK_OK);
  size_t par_n = 0U;
  assert(ptok_encode_ordinary_parallel_reuse(enc, text, text_len, 4U, got, 16384U, &par_n) == PTOK_OK);
  assert(par_n == want_n && memcmp(got, want, want_n * sizeof(uint32_t)) == 0);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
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

  /* Exact boundary between small stack BPE (64), homogeneous exact BPE (65, 135),
     and heterogeneous lazy-heap BPE (65..135) */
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

  /* Heterogeneous >64B piece exercises lazy-heap BPE (`bpe_merge_large_heap`) + scratch reuse */
  uint8_t het130[130];
  for (size_t i = 0U; i < sizeof(het130); i++) {
    het130[i] = (i % 5U == 4U) ? 'b' : 'a';
  }
  uint32_t het_uncached[140];
  size_t het_un_len = 0U;
  assert(ptok_encode_ordinary(v, het130, sizeof(het130), het_uncached, 140U, &het_un_len) == PTOK_OK);
  assert(ptok_encode_ordinary_reuse(enc, het130, sizeof(het130), toks, 140U, &n_toks) == PTOK_OK);
  assert(n_toks == het_un_len && memcmp(toks, het_uncached, n_toks * sizeof(uint32_t)) == 0);

  /* Multi-token piece memoization cache (`cold miss -> warm hit -> clear_cache -> wraparound`) */
  const char *multi_rep = "hellohello worldworld hellohello worldworld";
  uint32_t exp_mrep[32];
  size_t exp_mlen = 0U;
  assert(ptok_encode_ordinary(v, (const uint8_t *)multi_rep, strlen(multi_rep), exp_mrep, 32U, &exp_mlen) == PTOK_OK);
  ptok_encoder_clear_cache(NULL);
  ptok_encoder_clear_cache(enc);
  assert(ptok_encode_ordinary_reuse(enc, (const uint8_t *)multi_rep, strlen(multi_rep), toks, 32U, &n_toks) == PTOK_OK);
  assert(n_toks == exp_mlen && memcmp(toks, exp_mrep, n_toks * sizeof(uint32_t)) == 0);
  /* Warm hit + exact out_cap check on cached path */
  assert(ptok_encode_ordinary_reuse(enc, (const uint8_t *)multi_rep, strlen(multi_rep), toks, exp_mlen - 1U, &n_toks) ==
         PTOK_ERR_BUFFER_TOO_SMALL && n_toks == exp_mlen);

  /* Overlapping prefixes of different lengths must produce distinct cached results. */
  const char *short_pieces[] = {"aa", "aaa", "aaaa", "aaaaa", "aaaaaa", "aaaaaaa", "aaaaaaaa", "aaaaaaab", "aaaaaab"};
  for (size_t pass = 0U; pass < 3U; pass++) {
    if (pass == 2U) {
      ptok_encoder_clear_cache(enc);
    }
    for (size_t i = 0U; i < sizeof(short_pieces) / sizeof(short_pieces[0]); i++) {
      const uint8_t *piece = (const uint8_t *)short_pieces[i];
      size_t piece_len = strlen(short_pieces[i]);
      size_t expected_len = 0U;
      uint32_t expected[8];
      assert(ptok_encode_ordinary(v, piece, piece_len, expected, 8U, &expected_len) == PTOK_OK);
      assert(ptok_encode_ordinary_reuse(enc, piece, piece_len, toks, 8U, &n_toks) == PTOK_OK);
      assert(n_toks == expected_len && memcmp(toks, expected, n_toks * sizeof(uint32_t)) == 0);
      assert(ptok_encode_ordinary_reuse(enc, piece, piece_len, toks, expected_len - 1U, &n_toks) ==
             PTOK_ERR_BUFFER_TOO_SMALL && n_toks == expected_len);
    }
  }

#ifndef PTOK_CBMC
  /* Bytes after a short piece must not enter the key, even for unaligned inputs. */
  for (size_t len = 3U; len <= 7U; len++) {
    for (size_t offset = 0U; offset < 8U; offset++) {
      for (size_t available = len; available <= 10U; available++) {
        uint8_t *allocation = malloc(offset + available);
        assert(allocation != NULL);
        uint8_t *piece = allocation + offset;
        memset(piece, 'a', len);
        memset(piece + len, '!', available - len);
        uint32_t expected[10];
        size_t expected_len = 0U;
        assert(ptok_encode_ordinary(v, piece, available, expected, 10U, &expected_len) == PTOK_OK);
        for (size_t pass = 0U; pass < 3U; pass++) {
          if (pass != 1U) ptok_encoder_clear_cache(enc);
          assert(ptok_encode_ordinary_reuse(enc, piece, available, toks, 10U, &n_toks) == PTOK_OK);
          assert(n_toks == expected_len && memcmp(toks, expected, n_toks * sizeof(uint32_t)) == 0);
          if (enc->short_cache != NULL) {
            uint64_t key = 0U;
            memcpy(&key, piece, len);
            ((uint8_t *)&key)[7] = (uint8_t)len;
            uint64_t index = (key * 0x9E3779B97F4A7C15ULL) >> 52U;
            assert(enc->short_cache[index].gen == enc->cache_gen && enc->short_cache[index].key == key);
          }
        }
        free(allocation);
      }
    }
  }
#endif

  /* Populate a slot at `cache_gen == 1U`, then force `0xFFFFFFFFU -> 1U` wraparound and confirm
     the old `gen == 1U` slot was wiped rather than colliding! */
  ptok_encoder_t *wenc = NULL;
  assert(ptok_encoder_create(v, &wenc) == PTOK_OK);
  assert(wenc->cache_gen == 1U);
  assert(ptok_encode_ordinary_reuse(wenc, (const uint8_t *)"hellohello", 10U, toks, 32U, &n_toks) == PTOK_OK);
  assert(piece_cache_holds(wenc, (const uint8_t *)"hellohello", 10U));
  assert(ptok_encode_ordinary_reuse(wenc, (const uint8_t *)"aaa", 3U, toks, 32U, &n_toks) == PTOK_OK);
#ifndef PTOK_CBMC
  if (wenc->short_cache != NULL) {
    bool cached = false;
    for (size_t i = 0U; i < PTOK_SHORT_CACHE_CAP; i++) {
      cached |= wenc->short_cache[i].gen == 1U;
    }
    assert(cached);
    ptok_short_piece_slot_t *short_cache = wenc->short_cache;
    wenc->short_cache = NULL;
    assert(ptok_encode_ordinary_reuse(wenc, (const uint8_t *)"aaa", 3U, toks, 32U, &n_toks) == PTOK_OK);
    wenc->short_cache = short_cache;
  }
#endif
  wenc->cache_gen = 0xFFFFFFFFU;
  ptok_encoder_clear_cache(wenc);
  assert(wenc->cache_gen == 1U && !piece_cache_holds(wenc, (const uint8_t *)"hellohello", 10U));
#ifndef PTOK_CBMC
  if (wenc->short_cache != NULL) {
    for (size_t i = 0U; i < PTOK_SHORT_CACHE_CAP; i++) {
      assert(wenc->short_cache[i].gen == 0U);
    }
  }
#endif
  ptok_encoder_free(wenc);

  /* Non-monotonic custom vocabulary counterexample (`aa=257`, `aaa=256`, `rank(aaa) < rank(aa)`):
     65 `'a'`s MUST match leftmost greedy BPE `[256] * 21 + [257]` (`22` tokens), NOT `[257]*31 + [256]`! */
  char *inv_buf = (char *)malloc(16384U);
  assert(inv_buf != NULL);
  size_t inv_len = build_256_base_lines(inv_buf, 0U);
  inv_len += encode_b64_line((const uint8_t *)"aaa", 3U, 256U, inv_buf + inv_len);
  inv_len += encode_b64_line((const uint8_t *)"aa", 2U, 257U, inv_buf + inv_len);
  ptok_vocab_t *v_inv = NULL;
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)inv_buf, inv_len, PTOK_PROFILE_CL100K, NULL, 0U, &v_inv) == PTOK_OK);
  free(inv_buf);

  uint8_t a66[66];
  memset(a66, 'a', sizeof(a66));
  uint32_t t64[66], t65[66], t66[66];
  size_t n64 = 0U, n65 = 0U, n66 = 0U;
  assert(ptok_encode_ordinary(v_inv, a66, 3U, t64, 66U, &n64) == PTOK_OK);
  assert(n64 == 1U && t64[0] == 256U);
  assert(ptok_encode_ordinary(v_inv, a66, 64U, t64, 66U, &n64) == PTOK_OK);
  assert(n64 == 22U && t64[0] == 256U && t64[20] == 256U && t64[21] == 'a');
  assert(ptok_encode_ordinary(v_inv, a66, 65U, t65, 66U, &n65) == PTOK_OK);
  assert(n65 == 22U);
  for (size_t i = 0U; i < 21U; i++) {
    assert(t65[i] == 256U);
  }
  assert(t65[21] == 257U);
  assert(ptok_encode_ordinary(v_inv, a66, 66U, t66, 66U, &n66) == PTOK_OK && n66 == 22U && t66[21] == 256U);
  ptok_vocab_free(v_inv);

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

static void *small_stack_worker(void *arg) {
  const ptok_vocab_t *v = (const ptok_vocab_t *)arg;
  uint32_t toks[140];
  size_t n = 0U;
  assert(ptok_encode_ordinary(v, (const uint8_t *)"x", 1U, toks, 4U, &n) == PTOK_OK && n == 1U);
  uint8_t het[100];
  for (size_t i = 0U; i < sizeof(het); i++) het[i] = (i & 1U) ? 'a' : 'b';
  assert(ptok_encode_ordinary(v, het, sizeof(het), toks, 140U, &n) == PTOK_OK && n > 0U);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  assert(ptok_encode_ordinary_reuse(enc, het, sizeof(het), toks, 140U, &n) == PTOK_OK && n > 0U);
  assert(ptok_encode_ordinary_parallel_reuse(enc, het, sizeof(het), 2U, toks, 140U, &n) == PTOK_OK && n > 0U);
  assert(ptok_encode_ordinary_parallel(v, het, sizeof(het), 2U, toks, 140U, &n) == PTOK_OK && n > 0U);
  ptok_encoder_free(enc);
  return NULL;
}

static void test_small_thread_stack_safety(void) {
  ptok_vocab_t *v = build_synthetic_vocab(PTOK_PROFILE_CL100K);
#ifdef _WIN32
  ptok_thread_t th;
  assert(ptok_thread_create(&th, small_stack_worker, v) == 0);
  ptok_thread_join(th);
#else
  pthread_attr_t attr;
  assert(pthread_attr_init(&attr) == 0);
  size_t stack_sz = PTHREAD_STACK_MIN > 65536U ? (size_t)PTHREAD_STACK_MIN : 65536U;
  assert(pthread_attr_setstacksize(&attr, stack_sz) == 0);
  pthread_t th;
  assert(pthread_create(&th, &attr, small_stack_worker, v) == 0);
  assert(pthread_join(th, NULL) == 0);
  pthread_attr_destroy(&attr);
#endif
  ptok_vocab_free(v);
}

static void test_hf_json_v2_unigram_and_parallel(void) {
  /* 1. Metaspace + `<0xXX>` byte_fallback BPE (`rank != merged_id`) + streaming `ptok_decode_text` */
  const char *meta_bpe_json =
    "{"
    "  \"version\": \"1.0\","
    "  \"added_tokens\": [{\"id\": 0, \"content\": \"<unk>\", \"special\": true}],"
    "  \"pre_tokenizer\": {\"type\": \"Metaspace\", \"replacement\": \"\\u2581\", \"prepend_scheme\": \"always\", \"split\": true},"
    "  \"decoder\": {\"type\": \"Sequence\", \"decoders\": [{\"type\": \"ByteFallback\"}, {\"type\": \"Metaspace\", \"replacement\": \"\\u2581\", \"prepend_scheme\": \"always\", \"split\": true}]},"
    "  \"model\": {"
    "    \"type\": \"BPE\","
    "    \"unk_token\": \"<unk>\","
    "    \"byte_fallback\": true,"
    "    \"ignore_merges\": false,"
    "    \"vocab\": {"
    "      \"<unk>\": 0,"
    "      \"<0x61>\": 1, \"<0x62>\": 2, \"<0xF0>\": 3, \"<0x9F>\": 4, \"<0x98>\": 5, \"<0x80>\": 6,"
    "      \"\\u2581\": 7, \"a\": 8, \"b\": 9, \"\\u2581a\": 20, \"\\u2581ab\": 15,"
    "      \"<0xE2>\": 21, \"<0x96>\": 22, \"<0x81>\": 23"
    "    },"
    "    \"merges\": [\"\\u2581 a\", [\"\\u2581a\", \"b\"]]"
    "  }"
    "}";
  ptok_vocab_t *v_mb = NULL;
  assert(ptok_vocab_load_hf_json_mem(
           (const uint8_t *)meta_bpe_json, strlen(meta_bpe_json), &v_mb) == PTOK_OK);
  assert(ptok_vocab_model_kind(v_mb) == PTOK_MODEL_BPE_PAIRS);
  assert(ptok_vocab_profile(v_mb) == PTOK_PROFILE_METASPACE_SPLIT);

  uint32_t toks[32];
  size_t nt = 0U;
  assert(ptok_encode_ordinary(v_mb, (const uint8_t *)"ab", 2U, toks, 32U, &nt) == PTOK_OK);
  assert(nt == 1U && toks[0] == 15U);

  const char *emoji_in = "ab \xF0\x9F\x98\x80";
  assert(ptok_encode_ordinary(v_mb, (const uint8_t *)emoji_in, strlen(emoji_in), toks, 32U, &nt) == PTOK_OK);
  assert(nt == 6U && toks[0] == 15U && toks[1] == 7U &&
         toks[2] == 3U && toks[3] == 4U && toks[4] == 5U && toks[5] == 6U);

  /* Exact `ptok_decode_text` length query (`NULL, 0`), `exact - 1`, and `exact` (smaller than raw `▁` bytes!) */
  size_t exact_tlen = 0U;
  assert(ptok_decode_text(v_mb, toks, nt, NULL, 0U, &exact_tlen) == PTOK_ERR_BUFFER_TOO_SMALL);
  assert(exact_tlen == strlen(emoji_in));
  uint8_t tdec[16];
  assert(ptok_decode_text(v_mb, toks, nt, tdec, exact_tlen - 1U, &exact_tlen) == PTOK_ERR_BUFFER_TOO_SMALL);
  assert(ptok_decode_text(v_mb, toks, nt, tdec, exact_tlen, &exact_tlen) == PTOK_OK);
  assert(exact_tlen == strlen(emoji_in) && memcmp(tdec, emoji_in, exact_tlen) == 0);

  /* Streaming `▁` split across 3 `<0xE2>, <0x96>, <0x81>` byte-fallback tokens:
     first `▁` at start is stripped (`prepend_scheme=always`), second `▁` becomes `' '`! */
  const uint32_t split_meta_toks[7] = {21U, 22U, 23U, 8U, 21U, 22U, 23U};
  assert(ptok_decode_text(v_mb, split_meta_toks, 7U, tdec, sizeof(tdec), &exact_tlen) == PTOK_OK);
  assert(exact_tlen == 2U && tdec[0] == 'a' && tdec[1] == ' ');

  /* PTOK v2 image round-trip & pair_merges tamper rejection */
  uint8_t *v2_img = NULL;
  size_t v2_len = 0U;
  assert(ptok_vocab_save_image_mem(v_mb, &v2_img, &v2_len) == PTOK_OK);
  assert(v2_img[4] == 2U);
  ptok_vocab_t *v_mb2 = NULL;
  assert(ptok_vocab_from_image_borrowed(v2_img, v2_len, true, &v_mb2) == PTOK_OK);
  ptok_vocab_free(v_mb2);

  /* Corrupt `v2_ext_flags` (> 7) and recompute CRC32C -> must reject with CORRUPT_VOCAB */
  ptok_v2_ext_hdr_t *ext_hdr = (ptok_v2_ext_hdr_t *)(void *)(v2_img + 64U);
  ext_hdr->v2_ext_flags = 0xFFU;
  {
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0U; i < 36U; i++) c = ptok_crc32c_byte_sw(c, v2_img[i]);
    for (size_t i = 64U; i < v2_len; i++) c = ptok_crc32c_byte_sw(c, v2_img[i]);
    ptok_write_le32(v2_img, v2_len, 36U, ~c);
  }
  assert(ptok_vocab_from_image_borrowed(v2_img, v2_len, true, &v_mb2) == PTOK_ERR_CORRUPT_VOCAB);
  free(v2_img);
  ptok_vocab_free(v_mb);

  /* 2. >64 special tokens (`300` special tokens, Llama-3 scale) + Unigram Viterbi (>64B & <=64B) */
  size_t jcap = 65536U;
  char *uni_json = (char *)malloc(jcap);
  assert(uni_json != NULL);
  size_t jp = (size_t)snprintf(uni_json, jcap, "{\"version\":\"1.0\",\"added_tokens\":[");
  for (uint32_t s = 0U; s < 300U; s++) {
    jp += (size_t)snprintf(
      uni_json + jp, jcap - jp,
      "%s{\"id\":%u,\"content\":\"<|sp_%03u|>\",\"special\":true}",
      s == 0U ? "" : ",", 6U + s, s);
  }
  jp += (size_t)snprintf(
    uni_json + jp, jcap - jp,
    "],\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\",\"split\":true},"
    "\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\",\"split\":true},"
    "\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":false,\"vocab\":["
    "[\"<unk>\",0.0],[\"\\u2581\",-1.0],[\"a\",-2.0],[\"b\",-2.0],[\"ab\",-1.5],[\"\\u2581ab\",-1.2]]}}");

  ptok_vocab_t *v_uni = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)uni_json, jp, &v_uni) == PTOK_OK);
  free(uni_json);
  assert(ptok_vocab_model_kind(v_uni) == PTOK_MODEL_UNIGRAM);
  assert(ptok_vocab_special_count(v_uni) == 300U);

  /* Test special token #250 (`<|sp_250|>`, ID 256, well past 64-bit mask index!) */
  const char *sp250_txt = "ab<|sp_250|>ab";
  size_t err_off = 0U;
  assert(ptok_encode(v_uni, (const uint8_t *)sp250_txt, strlen(sp250_txt), NULL, toks, 32U, &nt, &err_off) ==
         PTOK_ERR_DISALLOWED_SPECIAL);
  assert(err_off == 2U);
  ptok_encode_opts_t allow_all = {PTOK_SPECIAL_ALLOW_ALL, 0ULL, 0ULL, false};
  assert(ptok_encode(v_uni, (const uint8_t *)sp250_txt, strlen(sp250_txt), &allow_all, toks, 32U, &nt, &err_off) ==
         PTOK_OK);
  assert(nt == 3U && toks[0] == 5U && toks[1] == 256U && toks[2] == 5U);

  /* Unigram `fuse_unk=true` on unknown run + >64B piece heap Viterbi scratch reuse */
  assert(ptok_encode_ordinary(v_uni, (const uint8_t *)"axyzb", 5U, toks, 32U, &nt) == PTOK_OK);
  /* "▁axyzb" -> "▁" (1), "a" (2), "xyz" fused `<unk>` (0), "b" (3) */
  assert(nt == 4U && toks[0] == 1U && toks[1] == 2U && toks[2] == 0U && toks[3] == 3U);

  char long_ab[310];
  for (size_t i = 0U; i < 300U; i++) long_ab[i] = (i & 1U) ? 'b' : 'a';
  ptok_encoder_t *uenc = NULL;
  assert(ptok_encoder_create(v_uni, &uenc) == PTOK_OK);
  uint32_t utoks[310];
  assert(ptok_encode_ordinary_reuse(uenc, (const uint8_t *)long_ab, 300U, utoks, 310U, &nt) == PTOK_OK);
  /* "▁ab" (1 token) + 149 * "ab" (149 tokens) = 150 tokens! */
  assert(nt == 150U && utoks[0] == 5U && utoks[1] == 4U && utoks[149] == 4U);
  /* Exact `out_cap` boundary (`150` succeeds, `149` returns `BUFFER_TOO_SMALL`) */
  assert(ptok_encode_ordinary_reuse(uenc, (const uint8_t *)long_ab, 300U, utoks, 150U, &nt) == PTOK_OK && nt == 150U);
  assert(ptok_encode_ordinary_reuse(uenc, (const uint8_t *)long_ab, 300U, utoks, 149U, &nt) ==
         PTOK_ERR_BUFFER_TOO_SMALL && nt == 150U);
  ptok_encoder_free(uenc);

  /* Unigram equal-score tie-breaking (`prepend_scheme="never"` -> `cur` steps down to `1 -> 0`):
     At `end_pos = 3`, `start_pos = 1` (`"a" + "bc"` = `[1, 5]`, score `-3.5`) is evaluated BEFORE
     `start_pos = 2` (`"ab" + "c"` = `[4, 3]`, score `-3.5`); strict `cand > score[end_pos]` keeps
     earliest `start_pos = 1` (`[1, 5]`, matching HuggingFace `models.Unigram`)! */
  const char *tie_uni_json =
    "{\"version\":\"1.0\","
    "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"never\",\"split\":true},"
    "\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":false,\"vocab\":["
    "[\"<unk>\",0.0],[\"a\",-2.0],[\"b\",-2.0],[\"c\",-2.0],[\"ab\",-1.5],[\"bc\",-1.5]]}}";
  ptok_vocab_t *v_tie = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)tie_uni_json, strlen(tie_uni_json), &v_tie) == PTOK_OK);
  assert(ptok_encode_ordinary(v_tie, (const uint8_t *)"abc", 3U, toks, 2U, &nt) == PTOK_OK);
  assert(nt == 2U && toks[0] == 1U && toks[1] == 5U);
  assert(ptok_encode_ordinary(v_tie, (const uint8_t *)"abc", 3U, toks, 1U, &nt) == PTOK_ERR_BUFFER_TOO_SMALL && nt == 2U);
  ptok_vocab_free(v_tie);

  /* Corrupt Unigram trie edge (`child_node = 0` cycle!) -> rejected by v2 DAG audit */
  uint8_t *u_img = NULL;
  size_t u_len = 0U;
  assert(ptok_vocab_save_image_mem(v_uni, &u_img, &u_len) == PTOK_OK);
  size_t edge0_off = (size_t)((const uint8_t *)v_uni->unigram_edges - v_uni->image_base);
  ptok_unigram_edge_t *edge0 = (ptok_unigram_edge_t *)(void *)(u_img + edge0_off);
  assert(edge0->child_node == 1U);
  edge0->child_node = 0U;
  {
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0U; i < 36U; i++) c = ptok_crc32c_byte_sw(c, u_img[i]);
    for (size_t i = 64U; i < u_len; i++) c = ptok_crc32c_byte_sw(c, u_img[i]);
    ptok_write_le32(u_img, u_len, 36U, ~c);
  }
  ptok_vocab_t *v_bad_uni = NULL;
  assert(ptok_vocab_from_image_borrowed(u_img, u_len, true, &v_bad_uni) == PTOK_ERR_CORRUPT_VOCAB);
  free(u_img);

  /* 3. Malformed JSON rejection (excessive depth > 64, unpaired surrogate, trailing garbage) */
  char deep_json[200];
  size_t dp = (size_t)snprintf(deep_json, sizeof(deep_json), "{\"x\":");
  for (int d = 0; d < 70; d++) deep_json[dp++] = '[';
  for (int d = 0; d < 70; d++) deep_json[dp++] = ']';
  deep_json[dp++] = '}';
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)deep_json, dp, &v_bad_uni) == PTOK_ERR_CORRUPT_VOCAB);
  const char *bad_surr = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"\\uD800\":0},\"merges\":[]}}";
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)bad_surr, strlen(bad_surr), &v_bad_uni) == PTOK_ERR_CORRUPT_VOCAB);

  /* 4. Multi-threaded `ptok_encode_ordinary_parallel` bit-exactness across 1, 2, 4, 8, 16 threads
     on `CL100K`, `R50K` (including `\n\nB`, `\n\n漢`, ` \nB` whitespace-lookahead boundaries!),
     and `METASPACE_SPLIT` (`' '` boundaries)! */
  size_t big_len = 180000U;
  uint8_t *big_txt = (uint8_t *)malloc(big_len);
  assert(big_txt != NULL);
  const char *sample_line = "Hello world 12345! Function test_parallel_bpe(x) { return x + 1; }\nNextLine alpha beta gamma\n";
  size_t sl = strlen(sample_line);
  for (size_t i = 0U; i < big_len; i++) {
    big_txt[i] = (uint8_t)sample_line[i % sl];
  }

  ptok_vocab_t *v_cl = build_synthetic_vocab(PTOK_PROFILE_CL100K);
  uint32_t *ref_toks = (uint32_t *)malloc((big_len + 64U) * sizeof(uint32_t));
  uint32_t *par_toks = (uint32_t *)malloc((big_len + 64U) * sizeof(uint32_t));
  assert(ref_toks != NULL && par_toks != NULL);
  size_t ref_n = 0U, par_n = 0U;
  assert(ptok_encode_ordinary(v_cl, big_txt, big_len, ref_toks, big_len + 64U, &ref_n) == PTOK_OK);
  const size_t thread_counts[5] = {1U, 2U, 4U, 8U, 16U};
  for (size_t ti = 0U; ti < 5U; ti++) {
    assert(ptok_encode_ordinary_parallel(
             v_cl, big_txt, big_len, thread_counts[ti], par_toks, big_len + 64U, &par_n) == PTOK_OK);
    assert(par_n == ref_n);
    assert(memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);
  }
  {
    /* Reuse the same encoder across different addresses, in-place edits, and worker counts. */
    enum { SAME_BYTES, EDIT_BYTES, SHORTER };
    enum { FULL, COUNT_ONLY, TOO_SMALL };
    enum { WARM, CLEARED, FEWER_WORKERS };
    const unsigned cases[][3] = {
      {SAME_BYTES, FULL, WARM}, {EDIT_BYTES, FULL, WARM},
      {SAME_BYTES, TOO_SMALL, WARM}, {SAME_BYTES, COUNT_ONLY, CLEARED},
      {SHORTER, FULL, FEWER_WORKERS}, {EDIT_BYTES, TOO_SMALL, CLEARED},
      {SHORTER, FULL, CLEARED}, {EDIT_BYTES, COUNT_ONLY, FEWER_WORKERS},
      {SHORTER, COUNT_ONLY, WARM}, {SAME_BYTES, TOO_SMALL, FEWER_WORKERS},
      {SHORTER, TOO_SMALL, WARM}
    };
    ptok_encoder_t *pooled = NULL;
    uint8_t *copy = (uint8_t *)malloc(big_len);
    assert(copy != NULL && ptok_encoder_create(v_cl, &pooled) == PTOK_OK);
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
      memcpy(copy, big_txt, big_len);
      const uint8_t *first_text = cases[ci][0] == EDIT_BYTES ? copy : big_txt;
      size_t cap = big_len + 64U;
      assert(ptok_encode_ordinary_parallel_reuse(
               pooled, first_text, big_len, 4U, par_toks, cap, &par_n) == PTOK_OK);
      if (cases[ci][0] == EDIT_BYTES) {
        copy[big_len - sl - 2U] ^= 1U;
      }
      size_t input_len = cases[ci][0] == SHORTER ? big_len - sl : big_len;
      assert(ptok_encode_ordinary(v_cl, copy, input_len, ref_toks, cap, &ref_n) == PTOK_OK);
      if (cases[ci][2] == CLEARED) {
        ptok_encoder_clear_cache(pooled);
      }
      size_t workers = cases[ci][2] == FEWER_WORKERS ? 2U : 4U;
      unsigned output = cases[ci][1];
      cap = output == COUNT_ONLY ? 0U : (output == TOO_SMALL ? 1U : cap);
      ptok_status_t expected = output == FULL ? PTOK_OK : PTOK_ERR_BUFFER_TOO_SMALL;
      assert(ptok_encode_ordinary_parallel_reuse(
               pooled, copy, input_len, workers, output == COUNT_ONLY ? NULL : par_toks, cap, &par_n) == expected);
      assert(par_n == ref_n);
      if (output == FULL) {
        assert(memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);
      }
    }
    ptok_encoder_free(pooled);
    free(copy);
  }
  /* Also verify Metaspace parallel chunking bit-exactness on `v_uni`! */
  assert(ptok_encode_ordinary(v_uni, big_txt, big_len, ref_toks, big_len + 64U, &ref_n) == PTOK_OK);
  assert(ptok_encode_ordinary_parallel(v_uni, big_txt, big_len, 8U, par_toks, big_len + 64U, &par_n) == PTOK_OK);
  assert(par_n == ref_n && memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);

  uint8_t boundary[3] = {'a', ' ', 'Z'};
  assert(!ptok_is_safe_word_space_split(boundary, sizeof(boundary), 0U));
  assert(!ptok_is_safe_word_space_split(boundary, sizeof(boundary), 2U));
  assert(!ptok_is_safe_word_space_split(boundary, sizeof(boundary), 3U));
  assert(!ptok_is_safe_word_space_split(boundary, 0U, 0U));
  for (unsigned byte = 0U; byte <= UINT8_MAX; byte++) {
    bool alpha = (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z');
    boundary[0] = (uint8_t)byte;
    assert(ptok_is_safe_word_space_split(boundary, sizeof(boundary), 1U) == alpha);
    boundary[0] = 'a';
    boundary[2] = (uint8_t)byte;
    assert(ptok_is_safe_word_space_split(boundary, sizeof(boundary), 1U) == alpha);
    boundary[2] = 'Z';
    boundary[1] = (uint8_t)byte;
    assert(ptok_is_safe_word_space_split(boundary, sizeof(boundary), 1U) == (byte == ' '));
    boundary[1] = ' ';
  }

  /* A long line can be split before the space in a pair of adjacent ASCII words. */
  const char *phrase = "hello world ";
  size_t phrase_len = strlen(phrase);
  for (size_t i = 0U; i < big_len; i++) {
    big_txt[i] = (uint8_t)phrase[i % phrase_len];
  }
  const ptok_profile_t word_profiles[] = {PTOK_PROFILE_CL100K, PTOK_PROFILE_O200K};
  for (size_t i = 0U; i < sizeof(word_profiles) / sizeof(word_profiles[0]); i++) {
    ptok_vocab_t *v_words = build_synthetic_vocab(word_profiles[i]);
    ptok_encoder_t *enc_words = NULL;
    assert(ptok_encoder_create(v_words, &enc_words) == PTOK_OK);
    assert(ptok_encode_ordinary(v_words, big_txt, big_len, ref_toks, big_len + 64U, &ref_n) == PTOK_OK);
    assert(ptok_encode_ordinary_parallel_reuse(
             enc_words, big_txt, big_len, 2U, par_toks, big_len + 64U, &par_n) == PTOK_OK);
    assert(ptok_online_cpus() <= 1U || enc_words->pool != NULL);
    assert(par_n == ref_n && memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);
    const char numbers[] = "alpha, 123456,  7890,\t42, 63, 9,";
    for (size_t j = 0U; j < big_len; j++) {
      big_txt[j] = (uint8_t)numbers[j % (sizeof(numbers) - 1U)];
    }
    ptok_encoder_t *enc_numbers = NULL;
    assert(ptok_encoder_create(v_words, &enc_numbers) == PTOK_OK);
    assert(ptok_encode_ordinary(v_words, big_txt, big_len, ref_toks, big_len + 64U, &ref_n) == PTOK_OK);
    assert(ptok_encode_ordinary_parallel_reuse(
             enc_numbers, big_txt, big_len, 4U, par_toks, big_len + 64U, &par_n) == PTOK_OK);
    assert(enc_numbers->pool != NULL);
    assert(par_n == ref_n && memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);
    ptok_encoder_free(enc_numbers);
    const char *units[] = {"Alpha beta 123!\n", "\xE6\xBC\xA2 alpha 123!\n"};
    for (size_t unit = 0U; unit < sizeof(units) / sizeof(units[0]); unit++) {
      size_t unit_len = strlen(units[unit]);
      /* A full period and one final byte includes a truncated UTF-8 lead for the second unit. */
      size_t input_len = (big_len / unit_len - 1U) * unit_len + 1U;
      for (size_t j = 0U; j < input_len; j++) {
        big_txt[j] = (uint8_t)units[unit][j % unit_len];
      }
      ptok_encoder_t *enc_periodic = NULL;
      assert(ptok_encoder_create(v_words, &enc_periodic) == PTOK_OK);
      assert(ptok_encode_ordinary(v_words, big_txt, input_len, ref_toks, big_len + 64U, &ref_n) == PTOK_OK);
      assert(ptok_encode_ordinary_parallel_reuse(
               enc_periodic, big_txt, input_len, 4U, par_toks, big_len + 64U, &par_n) == PTOK_OK);
      assert(enc_periodic->pool == NULL);
      assert(par_n == ref_n && memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);

      big_txt[unit_len * 20U + 5U] ^= 1U;
      assert(ptok_encode_ordinary(v_words, big_txt, input_len, ref_toks, big_len + 64U, &ref_n) == PTOK_OK);
      assert(ptok_encode_ordinary_parallel_reuse(
               enc_periodic, big_txt, input_len, 4U, par_toks, big_len + 64U, &par_n) == PTOK_OK);
      assert(enc_periodic->pool != NULL);
      assert(par_n == ref_n && memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);
      ptok_encoder_free(enc_periodic);
    }
    const uint8_t runs[] = {'A', 'a', 'a'};
    for (size_t ri = 0U; ri < sizeof(runs); ri++) {
      memset(big_txt, runs[ri], big_len);
      if (ri == 2U) {
        big_txt[big_len / 2U + 5U] = (uint8_t)'b';
      }
      ptok_encoder_clear_cache(enc_words);
      assert(ptok_encode_ordinary(v_words, big_txt, big_len, ref_toks, big_len + 64U, &ref_n) == PTOK_OK);
      assert(ptok_encode_ordinary_parallel_reuse(
               enc_words, big_txt, big_len, 4U, par_toks, ref_n - 1U, &par_n) == PTOK_ERR_BUFFER_TOO_SMALL);
      assert(par_n == ref_n);
      assert(ptok_encode_ordinary_parallel_reuse(
               enc_words, big_txt, big_len, 4U, par_toks, ref_n, &par_n) == PTOK_OK);
      assert(par_n == ref_n && memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);
    }
    for (size_t j = 0U; j < big_len; j++) {
      big_txt[j] = (uint8_t)phrase[j % phrase_len];
    }
    ptok_encoder_free(enc_words);
    ptok_vocab_free(v_words);
  }

  /* R50K regression: `"\n\nB"` and `"\n\n漢"` right at 2-thread target split (`32768`) where `\n\n` has a
     merged token (`"\n\n" -> 270`) in the vocabulary! Single-thread R50K `\s+(?!\S)` splits `\n` and `\nB`
     (does NOT merge `\n\n`!), and parallel 2T/4T/8T MUST NOT split after `\n\n`! */
  {
    char *r50_buf = (char *)malloc(16384U);
    assert(r50_buf != NULL);
    size_t r50_len = build_256_base_lines(r50_buf, 0U);
    r50_len += encode_b64_line((const uint8_t *)"\n\n", 2U, 270U, r50_buf + r50_len);
    r50_len += encode_b64_line((const uint8_t *)" \n", 2U, 271U, r50_buf + r50_len);
    ptok_vocab_t *v_r50 = NULL;
    assert(ptok_vocab_load_tiktoken_mem(
             (const uint8_t *)r50_buf, r50_len, PTOK_PROFILE_R50K, NULL, 0U, &v_r50) == PTOK_OK);
    free(r50_buf);

    const size_t r50_n = 65536U;
    uint8_t *r50_in = (uint8_t *)malloc(r50_n);
    assert(r50_in != NULL);
    for (int variant = 0; variant < 3; variant++) {
      memset(r50_in, 'a', 32766U);
      /* Add a valid `a\na` boundary later at 40000 so 2-thread split still creates 2 chunks! */
      r50_in[32766U] = (variant == 2) ? (uint8_t)' ' : (uint8_t)'\n';
      r50_in[32767U] = (uint8_t)'\n';
      memset(r50_in + 32768U, 'B', r50_n - 32768U);
      if (variant == 1) {
        /* Non-ASCII `\p{L}` (`漢` = `E6 BC A2`) immediately after `\n\n` */
        r50_in[32768U] = 0xE6U;
        r50_in[32769U] = 0xBCU;
        r50_in[32770U] = 0xA2U;
      }
      r50_in[40000U] = (uint8_t)'\n';
      assert(ptok_encode_ordinary(v_r50, r50_in, r50_n, ref_toks, r50_n + 16U, &ref_n) == PTOK_OK);
      assert(ptok_encode_ordinary_parallel(v_r50, r50_in, r50_n, 2U, par_toks, r50_n + 16U, &par_n) == PTOK_OK);
      assert(par_n == ref_n && memcmp(par_toks, ref_toks, ref_n * sizeof(uint32_t)) == 0);
    }
    free(r50_in);
    ptok_vocab_free(v_r50);
  }

  /* 5. Round 1 HF parity & fail-close loader regressions:
     (a) `ByteLevel(use_regex=false, add_prefix_space=false)` (`"a b" -> [aĠb]`) &
         `ByteLevel(use_regex=false, add_prefix_space=true)` (`"a" -> [Ġa]`, `" a" -> [Ġa]`)
         including `.ptok` v2 save/reload persistence! */
  {
    const char *bl_raw_json =
      "{"
      "  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": false},"
      "  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": false},"
      "  \"model\": {"
      "    \"type\": \"BPE\","
      "    \"vocab\": {\"a\": 0, \"\\u0120\": 1, \"b\": 2, \"a\\u0120\": 3, \"a\\u0120b\": 4},"
      "    \"merges\": [[\"a\", \"\\u0120\"], [\"a\\u0120\", \"b\"]]"
      "  }"
      "}";
    /* Note: ByteLevel BPE requires all 256 base bytes if audited via `verify_crc=true`; check `is_byte_level`
       with full 256 base bytes below so `.ptok` v2 save + `verify_crc=true` reload also succeeds! */
    (void)bl_raw_json;
    static const uint16_t k_b2u_test[256] = {
      256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,
      272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,
      288, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
       48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
       64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
       80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
       96, 97, 98, 99,100,101,102,103,104,105,106,107,108,109,110,111,
      112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,289,
      290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,
      306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,
      322,161,162,163,164,165,166,167,168,169,170,171,172,323,174,175,
      176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,
      192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,
      208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,
      224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,
      240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255
    };
    char *bl_json = (char *)malloc(16384U);
    assert(bl_json != NULL);
    for (int aps = 0; aps <= 1; aps++) {
      size_t bp = (size_t)snprintf(
        bl_json, 16384U,
        "{\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":%s,\"use_regex\":false},"
        "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"use_regex\":true},"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{",
        aps ? "true" : "false");
      for (uint32_t b = 0U; b < 256U; b++) {
        bp += (size_t)snprintf(bl_json + bp, 16384U - bp, "%s\"\\u%04X\":%u", b ? "," : "", k_b2u_test[b], b);
      }
      bp += (size_t)snprintf(
        bl_json + bp, 16384U - bp,
        ",\"\\u0120a\":300,\"a\\u0120\":301,\"a\\u0120b\":302},"
        "\"merges\":[[\"\\u0120\",\"a\"],[\"a\",\"\\u0120\"],[\"a\\u0120\",\"b\"]]}}");
      ptok_vocab_t *v_bl = NULL;
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)bl_json, bp, &v_bl) == PTOK_OK);
      uint8_t *bl_img = NULL;
      size_t bl_img_len = 0U;
      assert(ptok_vocab_save_image_mem(v_bl, &bl_img, &bl_img_len) == PTOK_OK);
      ptok_vocab_t *v_bl_re = NULL;
      assert(ptok_vocab_from_image_borrowed(bl_img, bl_img_len, true, &v_bl_re) == PTOK_OK);
      if (aps == 0) {
        /* `"a b"` stays a single RAW piece and merges `a + Ġ -> aĠ`, `aĠ + b -> aĠb` (`[302]`)! */
        assert(ptok_encode_ordinary(v_bl, (const uint8_t *)"a b", 3U, toks, 8U, &nt) == PTOK_OK);
        assert(nt == 1U && toks[0] == 302U);
        assert(ptok_encode_ordinary(v_bl_re, (const uint8_t *)"a b", 3U, toks, 8U, &nt) == PTOK_OK);
        assert(nt == 1U && toks[0] == 302U);
      } else {
        /* `"a"` gets `' '` prepended -> `[300]`, and `" a"` does NOT double-prepend -> `[300]`! */
        assert(ptok_encode_ordinary(v_bl, (const uint8_t *)"a", 1U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 300U);
        assert(ptok_encode_ordinary(v_bl_re, (const uint8_t *)"a", 1U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 300U);
        assert(ptok_encode_ordinary(v_bl_re, (const uint8_t *)" a", 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 300U);
      }
      ptok_vocab_free(v_bl_re);
      free(bl_img);
      ptok_vocab_free(v_bl);
    }

    /* ByteLevel Unigram (`"é"` = `0xC3 0xA9` -> `[0xC3, 0xA9]`, NOT `<unk>`!) */
    {
      size_t bp = (size_t)snprintf(
        bl_json, 16384U,
        "{\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},\"decoder\":{\"type\":\"ByteLevel\"},"
        "\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":false,\"vocab\":[[\"<unk>\",0.0]");
      for (uint32_t b = 0U; b < 256U; b++) {
        bp += (size_t)snprintf(bl_json + bp, 16384U - bp, ",[\"\\u%04X\",-1.0]", k_b2u_test[b]);
      }
      bp += (size_t)snprintf(bl_json + bp, 16384U - bp, "]}}");
      ptok_vocab_t *v_blu = NULL;
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)bl_json, bp, &v_blu) == PTOK_OK);
      const uint8_t e_acute[2] = {0xC3U, 0xA9U};
      assert(ptok_encode_ordinary(v_blu, e_acute, 2U, toks, 8U, &nt) == PTOK_OK);
      assert(nt == 2U && toks[0] == 1U + 0xC3U && toks[1] == 1U + 0xA9U);
      ptok_vocab_free(v_blu);
    }
    free(bl_json);
  }

  /* (b) Partial `<0xXX>` `byte_fallback`, `unk_token=null`, `decoder=ByteFallback` with `model.byte_fallback=false`,
         Unigram lowest-score `unk_id`, `Sequence([Prepend("▁"), Replace(" ", "▁")])`, and `decoders.Metaspace` `"▁▁"` */
  {
    /* Partial byte_fallback BPE: `<0xC3>` exists, `<0xA9>` absent -> `"é"` emits `[0]` (`<unk>`), NOT `[1, 0]`! */
    const char *part_bpe =
      "{\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":true,"
      "\"vocab\":{\"<unk>\":0,\"<0xC3>\":1,\"a\":2},\"merges\":[]}}";
    ptok_vocab_t *vp = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)part_bpe, strlen(part_bpe), &vp) == PTOK_OK);
    const uint8_t e_acute[2] = {0xC3U, 0xA9U};
    assert(ptok_encode_ordinary(vp, e_acute, 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 0U);
    ptok_vocab_free(vp);

    /* Partial byte_fallback Unigram: `<0xC3>` & `<0x78>` (`'x'`) exist, `<0xA9>` absent -> `"aéxa"` fuses `"éx"`
       and emits `[2, 0, 2]` (`[a, <unk>, a]`), matching HF Unigram! */
    const char *part_uni =
      "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":true,"
      "\"vocab\":[[\"<unk>\",0.0],[\"<0xC3>\",-5.0],[\"a\",-1.0],[\"<0x78>\",-5.0]]}}";
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)part_uni, strlen(part_uni), &vp) == PTOK_OK);
    const uint8_t aexa[5] = {'a', 0xC3U, 0xA9U, 'x', 'a'};
    assert(ptok_encode_ordinary(vp, aexa, 5U, toks, 8U, &nt) == PTOK_OK);
    assert(nt == 3U && toks[0] == 2U && toks[1] == 0U && toks[2] == 2U);
    ptok_vocab_free(vp);

    /* `unk_token = null` BPE: unknown char `'b'` is dropped (`[]`), NEVER emits `0xFFFFFFFFU`! */
    const char *nounk_bpe =
      "{\"model\":{\"type\":\"BPE\",\"unk_token\":null,\"vocab\":{\"a\":0},\"merges\":[]}}";
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)nounk_bpe, strlen(nounk_bpe), &vp) == PTOK_OK);
    assert(ptok_encode_ordinary(vp, (const uint8_t *)"b", 1U, toks, 8U, &nt) == PTOK_OK && nt == 0U);
    assert(ptok_encode_ordinary(vp, (const uint8_t *)"aba", 3U, toks, 8U, &nt) == PTOK_OK &&
           nt == 2U && toks[0] == 0U && toks[1] == 0U);
    ptok_vocab_free(vp);

    /* `model.byte_fallback = false` WITH `decoder = ByteFallback`: `encode("é") -> [0]` (`<unk>`),
       while `decode_bytes([1, 2]) -> "é"`! */
    const char *dec_only_bf =
      "{\"decoder\":{\"type\":\"ByteFallback\"},"
      "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":false,"
      "\"vocab\":{\"<unk>\":0,\"<0xC3>\":1,\"<0xA9>\":2,\"a\":3},\"merges\":[]}}";
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)dec_only_bf, strlen(dec_only_bf), &vp) == PTOK_OK);
    assert(ptok_encode_ordinary(vp, e_acute, 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 0U);
    const uint32_t bf_pair[2] = {1U, 2U};
    uint8_t dbytes[4];
    size_t dlen = 0U;
    assert(ptok_decode_bytes(vp, bf_pair, 2U, dbytes, sizeof(dbytes), &dlen) == PTOK_OK);
    assert(dlen == 2U && dbytes[0] == 0xC3U && dbytes[1] == 0xA9U);
    ptok_vocab_free(vp);

    /* Unigram `unk_id` has lowest score `-100.0`: `unk_score = -110.0`, so `"ab"` (`-50.0`) beats `<unk>+"b"` (`-90.0`)! */
    const char *low_unk_uni =
      "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":false,"
      "\"vocab\":[[\"<unk>\",-100.0],[\"b\",20.0],[\"ab\",-50.0]]}}";
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)low_unk_uni, strlen(low_unk_uni), &vp) == PTOK_OK);
    assert(ptok_encode_ordinary(vp, (const uint8_t *)"ab", 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 2U);
    ptok_vocab_free(vp);

    /* `Sequence([Prepend("▁"), Replace(" ", "▁")])` + `decoders.Metaspace`:
       `" a"` -> `[▁▁, a]` (`[3, 1]`), and `decode_text([▁▁])` -> `""`, `decode_text([▁, ▁])` -> `" "`! */
    const char *norm_meta =
      "{"
      "  \"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
      "    {\"type\":\"Prepend\",\"prepend\":\"\\u2581\"},"
      "    {\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\\u2581\"}"
      "  ]},"
      "  \"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\",\"split\":false},"
      "  \"model\":{\"type\":\"BPE\",\"vocab\":{\"\\u2581\":0,\"a\":1,\"\\u2581a\":2,\"\\u2581\\u2581\":3},"
      "  \"merges\":[[\"\\u2581\",\"\\u2581\"],[\"\\u2581\",\"a\"]]}"
      "}";
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)norm_meta, strlen(norm_meta), &vp) == PTOK_OK);
    assert(ptok_encode_ordinary(vp, (const uint8_t *)" a", 2U, toks, 8U, &nt) == PTOK_OK);
    assert(nt == 2U && toks[0] == 3U && toks[1] == 1U);
    const uint32_t t_mm[1] = {3U};
    const uint32_t t_m_m[2] = {0U, 0U};
    uint8_t mdec[8];
    size_t mlen = 99U;
    assert(ptok_decode_text(vp, t_mm, 1U, mdec, sizeof(mdec), &mlen) == PTOK_OK && mlen == 0U);
    assert(ptok_decode_text(vp, t_m_m, 2U, mdec, sizeof(mdec), &mlen) == PTOK_OK && mlen == 1U && mdec[0] == ' ');

    /* Tamper `pair_merges` `merged_id` (pointing `▁ + ▁` to `"a"` = ID 1 instead of `"▁▁"` = ID 3)
       and recompute CRC32C -> must be rejected by cross-table surface concatenation audit! */
    uint8_t *nm_img = NULL;
    size_t nm_len = 0U;
    assert(ptok_vocab_save_image_mem(vp, &nm_img, &nm_len) == PTOK_OK);
    size_t pm_off = (size_t)((const uint8_t *)vp->pair_merges - vp->image_base);
    ptok_pair_merge_slot_t *pms = (ptok_pair_merge_slot_t *)(void *)(nm_img + pm_off);
    bool mutated_pm = false;
    for (uint32_t k = 0U; k < vp->pair_merge_cap; k++) {
      if (pms[k].pair_key != PTOK_PAIR_KEY_EMPTY && pms[k].merged_id == 3U) {
        pms[k].merged_id = 1U;
        mutated_pm = true;
        break;
      }
    }
    assert(mutated_pm);
    {
      uint32_t c = 0xFFFFFFFFU;
      for (size_t i = 0U; i < 36U; i++) c = ptok_crc32c_byte_sw(c, nm_img[i]);
      for (size_t i = 64U; i < nm_len; i++) c = ptok_crc32c_byte_sw(c, nm_img[i]);
      ptok_write_le32(nm_img, nm_len, 36U, ~c);
    }
    ptok_vocab_t *v_bad = NULL;
    assert(ptok_vocab_from_image_borrowed(nm_img, nm_len, true, &v_bad) == PTOK_ERR_CORRUPT_VOCAB);
    free(nm_img);
    ptok_vocab_free(vp);

    /* Tamper `unigram_nodes` `tok_id` (pointing a 1-byte trie node to 2-byte `"ab"` ID 4)
       and recompute CRC32C -> must be rejected by Unigram trie surface-path audit! */
    uint8_t *ut_img = NULL;
    size_t ut_len = 0U;
    assert(ptok_vocab_save_image_mem(v_uni, &ut_img, &ut_len) == PTOK_OK);
    size_t un_off = (size_t)((const uint8_t *)v_uni->unigram_nodes - v_uni->image_base);
    ptok_unigram_node_t *uns = (ptok_unigram_node_t *)(void *)(ut_img + un_off);
    bool mutated_un = false;
    for (uint32_t u = 1U; u < v_uni->n_unigram_nodes; u++) {
      if (uns[u].has_tok != 0U && uns[u].tok_id == 2U) {
        uns[u].tok_id = 4U; /* `"ab"` instead of `"a"`! */
        mutated_un = true;
        break;
      }
    }
    assert(mutated_un);
    {
      uint32_t c = 0xFFFFFFFFU;
      for (size_t i = 0U; i < 36U; i++) c = ptok_crc32c_byte_sw(c, ut_img[i]);
      for (size_t i = 64U; i < ut_len; i++) c = ptok_crc32c_byte_sw(c, ut_img[i]);
      ptok_write_le32(ut_img, ut_len, 36U, ~c);
    }
    assert(ptok_vocab_from_image_borrowed(ut_img, ut_len, true, &v_bad) == PTOK_ERR_CORRUPT_VOCAB);
    free(ut_img);

    /* Tamper `unigram_nodes` by clearing `has_tok = 0` on mergeable `"a"` (ID 2) so vocab ID 2 is
       missing from the trie, recompute CRC32C -> rejected by reverse vocab->trie bijection audit! */
    uint8_t *ut2_img = NULL;
    size_t ut2_len = 0U;
    assert(ptok_vocab_save_image_mem(v_uni, &ut2_img, &ut2_len) == PTOK_OK);
    ptok_unigram_node_t *uns2 = (ptok_unigram_node_t *)(void *)(ut2_img + un_off);
    bool cleared_un = false;
    for (uint32_t u = 1U; u < v_uni->n_unigram_nodes; u++) {
      if (uns2[u].has_tok != 0U && uns2[u].tok_id == 2U) {
        uns2[u].has_tok = 0U;
        cleared_un = true;
        break;
      }
    }
    assert(cleared_un);
    {
      uint32_t c = 0xFFFFFFFFU;
      for (size_t i = 0U; i < 36U; i++) c = ptok_crc32c_byte_sw(c, ut2_img[i]);
      for (size_t i = 64U; i < ut2_len; i++) c = ptok_crc32c_byte_sw(c, ut2_img[i]);
      ptok_write_le32(ut2_img, ut2_len, 36U, ~c);
    }
    assert(ptok_vocab_from_image_borrowed(ut2_img, ut2_len, true, &v_bad) == PTOK_ERR_CORRUPT_VOCAB);
    free(ut2_img);

    /* Round 2 HF parity regressions:
       1. Sparse ByteLevel BPE `{"a": 0}` with `unk_token=null` (`"ab" -> [0]`, `"b" -> []`) + PTOK v2 round-trip */
    {
      const char *sparse_bl =
        "{\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},\"decoder\":{\"type\":\"ByteLevel\"},"
        "\"model\":{\"type\":\"BPE\",\"unk_token\":null,\"vocab\":{\"a\":0},\"merges\":[]}}";
      ptok_vocab_t *v_sp = NULL;
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)sparse_bl, strlen(sparse_bl), &v_sp) == PTOK_OK);
      uint8_t *sp_img = NULL;
      size_t sp_len = 0U;
      assert(ptok_vocab_save_image_mem(v_sp, &sp_img, &sp_len) == PTOK_OK);
      ptok_vocab_t *v_sp2 = NULL;
      assert(ptok_vocab_from_image_borrowed(sp_img, sp_len, true, &v_sp2) == PTOK_OK);
      assert(ptok_encode_ordinary(v_sp, (const uint8_t *)"ab", 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 0U);
      assert(ptok_encode_ordinary(v_sp2, (const uint8_t *)"ab", 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 0U);
      assert(ptok_encode_ordinary(v_sp2, (const uint8_t *)"b", 1U, toks, 8U, &nt) == PTOK_OK && nt == 0U);
      ptok_vocab_free(v_sp2);
      free(sp_img);
      ptok_vocab_free(v_sp);
    }

    /* 2. `decoders.Metaspace` internal `▁` removal on `tokens[0]` (`["▁▁a▁b", "a▁b"] -> "aba b"`) + PTOK v2 round-trip */
    {
      const char *ms_in0 =
        "{\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\",\"split\":false},"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"\\u2581\\u2581a\\u2581b\":0,\"a\\u2581b\":1},\"merges\":[]}}";
      ptok_vocab_t *v_mi = NULL;
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)ms_in0, strlen(ms_in0), &v_mi) == PTOK_OK);
      uint8_t *mi_img = NULL;
      size_t mi_len = 0U;
      assert(ptok_vocab_save_image_mem(v_mi, &mi_img, &mi_len) == PTOK_OK);
      ptok_vocab_t *v_mi2 = NULL;
      assert(ptok_vocab_from_image_borrowed(mi_img, mi_len, true, &v_mi2) == PTOK_OK);
      const uint32_t pair01[2] = {0U, 1U};
      uint8_t odec[16];
      size_t olen = 0U;
      assert(ptok_decode_text(v_mi, pair01, 2U, odec, sizeof(odec), &olen) == PTOK_OK);
      assert(olen == 5U && memcmp(odec, "aba b", 5U) == 0);
      assert(ptok_decode_text(v_mi2, pair01, 2U, odec, sizeof(odec), &olen) == PTOK_OK);
      assert(olen == 5U && memcmp(odec, "aba b", 5U) == 0);
      ptok_vocab_free(v_mi2);
      free(mi_img);
      ptok_vocab_free(v_mi);
    }

    /* 3. `model.byte_fallback=true` with `decoder=null`: `<0x41>` encodes `'A'`, but decodes to `"<0x41>"` (NOT `"A"`)! */
    {
      const char *mbf_nodec =
        "{\"decoder\":null,\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":true,"
        "\"vocab\":{\"<unk>\":0,\"<0x41>\":1,\"b\":2},\"merges\":[]}}";
      ptok_vocab_t *v_nd = NULL;
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)mbf_nodec, strlen(mbf_nodec), &v_nd) == PTOK_OK);
      uint8_t *nd_img = NULL;
      size_t nd_len = 0U;
      assert(ptok_vocab_save_image_mem(v_nd, &nd_img, &nd_len) == PTOK_OK);
      ptok_vocab_t *v_nd2 = NULL;
      assert(ptok_vocab_from_image_borrowed(nd_img, nd_len, true, &v_nd2) == PTOK_OK);
      assert(ptok_encode_ordinary(v_nd2, (const uint8_t *)"A", 1U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 1U);
      const uint32_t t1[1] = {1U};
      uint8_t odec[16];
      size_t olen = 0U;
      assert(ptok_decode_text(v_nd2, t1, 1U, odec, sizeof(odec), &olen) == PTOK_OK);
      assert(olen == 6U && memcmp(odec, "<0x41>", 6U) == 0);
      ptok_vocab_free(v_nd2);
      free(nd_img);
      ptok_vocab_free(v_nd);
    }

    /* 4. Unigram trie-matched `unk_id` fusion (`[["x",-10.0],["a",0.0]]` on `"xy" -> [0]`)
          and `byte_fallback=true` (`"xa" -> [0, 3]`, `"xx" -> [1, 1]`, `"xy" -> [1, 2]`) */
    {
      const char *uf1 =
        "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":false,"
        "\"vocab\":[[\"x\",-10.0],[\"a\",0.0]]}}";
      ptok_vocab_t *v_uf = NULL;
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)uf1, strlen(uf1), &v_uf) == PTOK_OK);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"xy", 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 0U);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"yx", 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 0U);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"xx", 2U, toks, 8U, &nt) == PTOK_OK && nt == 1U && toks[0] == 0U);
      ptok_vocab_free(v_uf);

      const char *uf2 =
        "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":true,"
        "\"vocab\":[[\"x\",-1.0],[\"<0x78>\",-5.0],[\"<0x79>\",-5.0],[\"a\",-1.0]]}}";
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)uf2, strlen(uf2), &v_uf) == PTOK_OK);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"xa", 2U, toks, 8U, &nt) == PTOK_OK &&
             nt == 2U && toks[0] == 0U && toks[1] == 3U);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"xx", 2U, toks, 8U, &nt) == PTOK_OK &&
             nt == 2U && toks[0] == 1U && toks[1] == 1U);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"xy", 2U, toks, 8U, &nt) == PTOK_OK &&
             nt == 2U && toks[0] == 1U && toks[1] == 2U);
      ptok_vocab_free(v_uf);

      /* Unigram fused `"xx"` re-lookup in `vocab` (`[["x",-1.0],["xx",-5.0],["<0x78>",-6.0]]`, `unk_id=0` -> `"xx" -> [1]`) */
      const char *uf3 =
        "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":true,"
        "\"vocab\":[[\"x\",-1.0],[\"xx\",-5.0],[\"<0x78>\",-6.0]]}}";
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)uf3, strlen(uf3), &v_uf) == PTOK_OK);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"xx", 2U, toks, 8U, &nt) == PTOK_OK &&
             nt == 1U && toks[0] == 1U);
      ptok_vocab_free(v_uf);

      /* Sparse ByteLevel + `fuse_unk=true` (`{"a":0,"<unk>":1}` on `"bb" -> [1]`) */
      const char *sbl_fuse =
        "{\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},\"decoder\":{\"type\":\"ByteLevel\"},"
        "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"fuse_unk\":true,\"vocab\":{\"a\":0,\"<unk>\":1},\"merges\":[]}}";
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)sbl_fuse, strlen(sbl_fuse), &v_uf) == PTOK_OK);
      assert(ptok_encode_ordinary(v_uf, (const uint8_t *)"bb", 2U, toks, 8U, &nt) == PTOK_OK &&
             nt == 1U && toks[0] == 1U);
      ptok_vocab_free(v_uf);

      /* Invalid UTF-8 `<0xFF>, <0xE2>, <0x96>, <0x81>` run in `ByteFallback + Metaspace`:
         each byte becomes `U+FFFD` (`0xEF 0xBF 0xBD`, 12 bytes total), NOT `' '`! */
      const char *inv_bf =
        "{\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"ByteFallback\"},{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\"}]},"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"<0xFF>\":0,\"<0xE2>\":1,\"<0x96>\":2,\"<0x81>\":3},\"merges\":[]}}";
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)inv_bf, strlen(inv_bf), &v_uf) == PTOK_OK);
      const uint32_t bad_run[4] = {0U, 1U, 2U, 3U};
      uint8_t ufffd_out[16];
      size_t ufffd_len = 0U;
      assert(ptok_decode_text(v_uf, bad_run, 4U, ufffd_out, sizeof(ufffd_out), &ufffd_len) == PTOK_OK);
      assert(ufffd_len == 12U);
      for (size_t q = 0U; q < 4U; q++) {
        assert(ufffd_out[q * 3U] == 0xEFU && ufffd_out[q * 3U + 1U] == 0xBFU && ufffd_out[q * 3U + 2U] == 0xBDU);
      }
      ptok_vocab_free(v_uf);
    }

    /* Fail-close loader rejection on unsupported normalizer, Metaspace replacement!="▁",
       partial/custom Split regex (`\p{N}` alone), duplicate Prepend, inverted `[Metaspace, ByteFallback]`
       or `[Fuse, Metaspace]` decoder sequences, non-special `added_tokens`, Split+ByteLevel(aps=true|urx=true),
       ByteLevel+byte_fallback=true, non-RFC-8259 numbers, and non-null dropout/subword prefix */
    const char *bad_cases[] = {
      "{\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"_\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"X\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"normalizer\":{\"type\":\"Precompiled\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"normalizer\":{\"type\":\"Prepend\",\"prepend\":\"X\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\s+\"}},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{N}\"},\"behavior\":\"Isolated\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\"},{\"type\":\"ByteFallback\"}]},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Fuse\"},{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\"}]},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Fuse\"},{\"type\":\"Fuse\"}]},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"decoder\":{\"type\":\"ByteFallback\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"<0x61>\":0,\"<0xff>\":1},\"merges\":[]}}",
      "{\"added_tokens\":[{\"id\":0,\"content\":\"a\",\"special\":false,\"single_word\":true}],\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1},\"merges\":[]}}",
      "{\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"'s|'t|'re|'ve|'m|'ll|'d| ?\\\\p{L}+| ?\\\\p{N}+| ?[^\\\\s\\\\p{L}\\\\p{N}]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\"},{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"use_regex\":false}]},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"'s|'t|'re|'ve|'m|'ll|'d| ?\\\\p{L}+| ?\\\\p{N}+| ?[^\\\\s\\\\p{L}\\\\p{N}]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\"},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true}]},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},\"model\":{\"type\":\"BPE\",\"byte_fallback\":true,\"vocab\":{\"<0x41>\":0},\"merges\":[]}}",
      "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[[\"<unk>\",+1.0],[\"a\",-1.0]]}}",
      "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[[\"<unk>\",.5],[\"a\",-1.0]]}}",
      "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[[\"<unk>\",1.],[\"a\",-1.0]]}}",
      "{\"model\":{\"type\":\"BPE\",\"dropout\":0.1,\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"model\":{\"type\":\"BPE\",\"continuing_subword_prefix\":\"##0123456789abcdef\",\"vocab\":{\"a\":0},\"merges\":[]}}",
      "{\"model\":{\"type\":\"WordPiece\",\"vocab\":{\"a\":0}}}"
    };
    for (size_t bi = 0U; bi < sizeof(bad_cases) / sizeof(bad_cases[0]); bi++) {
      assert(ptok_vocab_load_hf_json_mem(
               (const uint8_t *)bad_cases[bi], strlen(bad_cases[bi]), &v_bad) == PTOK_ERR_CORRUPT_VOCAB);
    }
  }

  free(par_toks);
  free(ref_toks);
  free(big_txt);
  ptok_vocab_free(v_cl);
  ptok_vocab_free(v_uni);
}

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define PTOK_UNDER_TSAN 1
#endif
#endif
#if defined(__SANITIZE_THREAD__) && !defined(PTOK_UNDER_TSAN)
#define PTOK_UNDER_TSAN 1
#endif

#if !defined(PTOK_UNDER_TSAN) && !defined(_WIN32)
typedef struct {
  ptok_encoder_t *enc;
  const uint8_t *buf_a;
  size_t len_a;
  const uint8_t *buf_b;
  size_t len_b;
  ptok_atomic_u32 started;
  ptok_atomic_u32 stop;
} concurrent_fork_bg_t;

static void *concurrent_fork_bg_main(void *arg) {
  concurrent_fork_bg_t *ctx = (concurrent_fork_bg_t *)arg;
  size_t cap = (ctx->len_b + 64U);
  uint32_t *out = (uint32_t *)malloc(cap * sizeof(uint32_t));
  assert(out != NULL);
  uint64_t iter = 0ULL;
  while (ptok_atomic_u32_load_acq(&ctx->stop) == 0U) {
    const uint8_t *src = ((iter & 1ULL) == 0ULL) ? ctx->buf_a : ctx->buf_b;
    size_t slen = ((iter & 1ULL) == 0ULL) ? ctx->len_a : ctx->len_b;
    size_t n = 0U;
    ptok_encoder_clear_cache(ctx->enc);
    assert(ptok_encode_ordinary_parallel_reuse(ctx->enc, src, slen, 4U, out, cap, &n) == PTOK_OK);
    ptok_atomic_u32_store_rel(&ctx->started, 1U);
    iter++;
  }
  free(out);
  return NULL;
}
#endif

/* Vocabulary over the bytes d=0x80, b=0x81, c=0x82, a=0xE3 and x='x' for the backtracking encoder.
   - "dab" (267) is formed from d + ab, but "dabc" encodes as d + abc, so "dab" must be given up.
   - "ddd" (263) has no "dd" token, so it never encodes to itself and must never be chosen.
   - "abcabc" (265) is formed from abc + abc after bc, bc merge first. */
static ptok_vocab_t *build_bt_fixture_vocab(void) {
  static const struct {
    uint8_t bytes[6];
    uint32_t len;
    uint32_t rank;
  } toks[] = {
    {{0x81U, 0x82U}, 2U, 256U},                             /* bc */
    {{0xE3U, 0x81U}, 2U, 257U},                             /* ab */
    {{0xE3U, 0x81U, 0x82U}, 3U, 258U},                      /* abc = a + bc */
    {{0xE3U, 0xE3U}, 2U, 259U},                             /* aa */
    {{0xE3U, 0xE3U, 0xE3U}, 3U, 260U},                      /* aaa = aa + a */
    {{0x82U, 0xE3U}, 2U, 261U},                             /* ca */
    {{0x81U, 0x82U, 0xE3U}, 3U, 262U},                      /* bca = bc + a */
    {{0x80U, 0x80U, 0x80U}, 3U, 263U},                      /* ddd: never encodes to itself */
    {{0x82U, 0x82U}, 2U, 264U},                             /* cc */
    {{0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U, 0x82U}, 6U, 265U}, /* abcabc = abc + abc */
    {{0x80U, 0xE3U}, 2U, 266U},                             /* da */
    {{0x80U, 0xE3U, 0x81U}, 3U, 267U},                      /* dab = d + ab */
    {{0x82U, 0x82U, 0x82U, 0x82U}, 4U, 268U},               /* cccc = cc + cc */
    {{(uint8_t)'x', 0xE3U}, 2U, 269U},                      /* xa */
    {{0xFFU, 0xE3U}, 2U, 270U},                             /* byte 0xFF, then a: the walk flags of the last root child */
  };
  char *buf = (char *)malloc(32768U);
  assert(buf != NULL);
  size_t blen = build_256_base_lines(buf, 0U);
  for (size_t i = 0U; i < sizeof(toks) / sizeof(toks[0]); i++) {
    blen += encode_b64_line(toks[i].bytes, toks[i].len, toks[i].rank, buf + blen);
  }
  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)buf, blen, PTOK_PROFILE_CL100K, NULL, 0U, &v) == PTOK_OK);
  free(buf);
  return v;
}

/* Reference encoding of one piece with plain greedy BPE. */
static size_t bt_reference(const ptok_vocab_t *v, const uint8_t *p, size_t n, uint32_t *out, size_t cap) {
  size_t pos = 0U;
  assert(ptok_bpe_merge_reference(v, p, n, out, cap, &pos) == PTOK_OK);
  return pos;
}

#if PTOK_BT_MAX_NODES >= 300U
static bool bt_token_encodes_to_itself(const ptok_vocab_t *v, uint32_t id) {
  if (v->id_table[id].off == PTOK_RANK_NONE) {
    return false;
  }
  uint32_t out[256];
  size_t n = bt_reference(v, v->blob + v->id_table[id].off, v->id_table[id].len, out, 256U);
  return n == 1U && out[0] == id;
}
#endif

static void test_bt_tables_and_encoder_match_reference(void) {
  ptok_vocab_t *v = build_bt_fixture_vocab();
  assert(ptok_atomic_ptr_load_acq(&v->lazy_bt_tables) == NULL);
  const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(v);
#if PTOK_BT_MAX_NODES < 300U
  /* A node limit below this vocabulary's trie: no tables, and every encoding below takes the old path. */
  assert(bt == NULL);
#else
  assert(bt != NULL);
  assert(ptok_vocab_get_bt_tables(v) == bt);

  /* Canonical splits: the last merge of each token's own bytes. Single bytes and "ddd" split into themselves. */
  static const uint32_t want_split[][3] = {
    {256U, 0x81U, 0x82U}, {257U, 0xE3U, 0x81U}, {258U, 0xE3U, 256U}, {259U, 0xE3U, 0xE3U},
    {260U, 259U, 0xE3U}, {261U, 0x82U, 0xE3U}, {262U, 256U, 0xE3U}, {263U, 263U, 263U},
    {264U, 0x82U, 0x82U}, {265U, 258U, 258U}, {266U, 0x80U, 0xE3U}, {267U, 0x80U, 257U},
    {268U, 264U, 264U}, {269U, (uint32_t)'x', 0xE3U}, {0x41U, 0x41U, 0x41U},
  };
  for (size_t i = 0U; i < sizeof(want_split) / sizeof(want_split[0]); i++) {
    assert(bt->split_left[want_split[i][0]] == want_split[i][1]);
    assert(bt->split_right[want_split[i][0]] == want_split[i][2]);
  }
  /* Every pair of usable tokens looks up to the token it is the canonical split of, and to nothing otherwise. */
  for (uint32_t l = 0U; l <= v->max_token_id; l++) {
    for (uint32_t r = 0U; r <= v->max_token_id; r++) {
      uint32_t want = PTOK_RANK_NONE;
      for (uint32_t id = 0U; id <= v->max_token_id; id++) {
        if (bt->split_left[id] == l && bt->split_right[id] == r && (l != id || r != id)) {
          want = id;
        }
      }
      assert(ptok_bt_canonical_merge(bt, l, r) == want);
    }
  }
  /* Next shorter prefix: the longest proper prefix that encodes to itself; never "ddd". */
  static const uint32_t want_next[][2] = {
    {258U, 257U}, {260U, 259U}, {262U, 256U}, {256U, 0x81U}, {265U, 258U}, {267U, 266U},
    {268U, 264U}, {0x81U, PTOK_RANK_NONE}, {263U, PTOK_RANK_NONE},
  };
  for (size_t i = 0U; i < sizeof(want_next) / sizeof(want_next[0]); i++) {
    assert(bt->next_prefix[want_next[i][0]] == want_next[i][1]);
  }
  /* Longest prefix token from the trie, including the 3-byte direct table and "ddd" excluded. */
  static const struct {
    uint8_t s[7];
    size_t n;
    uint32_t want;
  } longest[] = {
    {{0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U, 0x82U, 0xE3U}, 7U, 265U},
    {{0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U}, 5U, 258U},
    {{0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U, 0x80U}, 6U, 258U}, /* no character edge for E3 81 80: byte steps */
    {{0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U, 0x82U}, 6U, 265U}, /* character edge from the node after "abc" */
    {{0xE3U, 0x81U, 0x82U}, 3U, 258U},
    {{0xE3U, 0x81U}, 2U, 257U},
    {{0xE3U, 0x80U, 0x80U}, 3U, 0xE3U},
    {{0x80U, 0x80U, 0x80U, 0x80U}, 4U, 0x80U},
    {{0x80U, 0xE3U, 0x81U, 0x82U}, 4U, 267U},
    {{0xE3U, 0xE3U, 0xE3U, 0xE3U}, 4U, 260U},
    {{(uint8_t)'x', 0xE3U}, 2U, 269U},
    {{0x82U}, 1U, 0x82U},
    /* Bytes past the end that would complete a character are not read. */
    {{0xE3U, 0x81U, 0x82U}, 2U, 257U},
    {{0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U, 0x82U}, 5U, 258U},
  };
  for (size_t i = 0U; i < sizeof(longest) / sizeof(longest[0]); i++) {
    assert(ptok_bt_longest_prefix(bt, longest[i].s, longest[i].n) == longest[i].want);
  }
  /* The walk flags in the node values match the vocabulary. In this fixture: "abc" has the character "abc" below
     it, and "a", "c", "bc", "d", and "x" each end a token one byte later with the lead byte "a". */
  char flag_msg[160];
  assert(bt_flags_check(v, bt, flag_msg, sizeof(flag_msg)) == 0U);
#if PTOK_BT_UTF8_TABLES
  {
    static const uint8_t abc[3] = {0xE3U, 0x81U, 0x82U};
    uint32_t n_abc = 0U;
    for (int k = 0; k < 3; k++) {
      n_abc = ptok_bt_child(bt, n_abc, abc[k]);
    }
    assert((n_abc & ~PTOK_BT_NODE_MASK) == ptok_bt_char_filter_bit(0x3042U)); /* U+3042 is E3 81 82 */
    assert((ptok_bt_child(bt, 0U, 0xE3U) & PTOK_BT_FLAG_PARTIAL) != 0U);
    assert((ptok_bt_child(bt, 0U, 0x82U) & PTOK_BT_FLAG_PARTIAL) != 0U);
    assert((ptok_bt_child(bt, 0U, 0x81U) & ~PTOK_BT_NODE_MASK) == 0U); /* "b": only "bc" below it */
  }
#endif

  /* Pair validity equals "the two tokens' bytes encode back to exactly these two tokens", for every pair. */
  for (uint32_t l = 0U; l <= v->max_token_id; l++) {
    if (!bt_token_encodes_to_itself(v, l)) {
      continue;
    }
    for (uint32_t r = 0U; r <= v->max_token_id; r++) {
      if (!bt_token_encodes_to_itself(v, r)) {
        continue;
      }
      uint8_t cat[16];
      uint32_t ll = v->id_table[l].len, rl = v->id_table[r].len;
      memcpy(cat, v->blob + v->id_table[l].off, ll);
      memcpy(cat + ll, v->blob + v->id_table[r].off, rl);
      uint32_t out[16];
      size_t n = bt_reference(v, cat, ll + rl, out, 16U);
      bool want = (n == 2U && out[0] == l && out[1] == r);
      assert(ptok_bt_valid_pair(bt, l, r) == want);
    }
  }
#endif

  /* Every string of up to 6 bytes over {d, b, c, a, x}: same tokens as the reference, with and without an
     encoder, twice (the second pass reads the validity memo), and with every output buffer size. */
  static const uint8_t alpha[5] = {0x80U, 0x81U, 0x82U, 0xE3U, (uint8_t)'x'};
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  for (int pass = 0; pass < 2; pass++) {
    for (size_t len = 1U; len <= 6U; len++) {
      size_t total = 1U;
      for (size_t k = 0U; k < len; k++) {
        total *= 5U;
      }
      for (size_t code = 0U; code < total; code++) {
        uint8_t s[6];
        size_t c = code;
        for (size_t k = 0U; k < len; k++) {
          s[k] = alpha[c % 5U];
          c /= 5U;
        }
        uint32_t want[8];
        size_t wn = bt_reference(v, s, len, want, 8U);
        for (int with_enc = 0; with_enc < 2; with_enc++) {
          uint32_t got[8];
          size_t gn = 0U;
          bool used = false;
          assert(ptok_bt_encode_piece(v, with_enc ? enc : NULL, s, len, got, 8U, &gn, &used) == PTOK_OK);
          assert(used == (bt != NULL));
          if (used) {
            assert(gn == wn && memcmp(got, want, wn * sizeof(uint32_t)) == 0);
          }
          /* Short buffers: the count is still exact and nothing past the buffer is written. */
          if (used && wn > 0U) {
            uint32_t small[8];
            for (size_t k = 0U; k < 8U; k++) {
              small[k] = 0xFFFFFFFFU;
            }
            size_t sn = 0U;
            bool used2 = false;
            assert(ptok_bt_encode_piece(v, with_enc ? enc : NULL, s, len, small, wn - 1U, &sn, &used2) == PTOK_OK);
            assert(used2 && sn == wn);
            for (size_t k = wn - 1U; k < 8U; k++) {
              assert(small[k] == 0xFFFFFFFFU);
            }
            size_t cn = 0U;
            assert(ptok_bt_encode_piece(v, with_enc ? enc : NULL, s, len, NULL, 0U, &cn, &used2) == PTOK_OK);
            assert(cn == wn);
          }
        }
        /* The public entry point gives the same tokens whichever path it takes. */
        uint32_t pub[8];
        size_t pn = 0U;
        assert(ptok_encode_ordinary_reuse(enc, s, len, pub, 8U, &pn) == PTOK_OK);
        uint32_t whole[8];
        size_t whn = 0U;
        assert(ptok_encode_ordinary(v, s, len, whole, 8U, &whn) == PTOK_OK);
        assert(pn == whn && memcmp(pub, whole, pn * sizeof(uint32_t)) == 0);
      }
    }
  }
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

/* The tables are built on the first piece with a byte >= 0x80, not before, and only once. */
/* Every trie node but the root has exactly one parent edge: in `root_child`, or in the edge table (which must
   keep every edge when it grows). */
static void bt_assert_edge_count(const ptok_bt_tables_t *bt) {
  uint32_t root_edges = 0U, table_edges = 0U;
  for (uint32_t b = 0U; b < 256U; b++) {
    root_edges += (bt->root_child[b] != 0U) ? 1U : 0U;
  }
  for (uint32_t k = 0U; k <= bt->edge_mask; k++) {
    table_edges += (bt->edges[k].key != 0U) ? 1U : 0U;
  }
  assert(root_edges + table_edges + 1U == bt->n_nodes);
}

/* Regressions found by mutation testing: edges kept through table growth, output that exactly fills the buffer,
   and the pair-validity memo on pair (0, 0), whose key is 0 like an empty slot's. */
static void test_bt_edges_exact_fit_and_memo_zero_key(void) {
  ptok_vocab_t *v = build_bt_fixture_vocab();
  const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(v);
  if (bt == NULL) { /* tables refused by the node limit in test_main_no_bt */
    ptok_vocab_free(v);
    return;
  }
  bt_assert_edge_count(bt);

  const uint8_t ddd[3] = {0x80U, 0x80U, 0x80U}; /* three byte tokens: "ddd" never encodes to itself */
  uint32_t out[4] = {0xEEU, 0xEEU, 0xEEU, 0xEEU};
  size_t pos = 0U;
  bool used = false;
  assert(ptok_bt_encode_piece(v, NULL, ddd, 3U, out, 3U, &pos, &used) == PTOK_OK);
  assert(used && pos == 3U);
  assert(out[0] == 0x80U && out[1] == 0x80U && out[2] == 0x80U && out[3] == 0xEEU);

  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  const uint8_t zeros[3] = {0x00U, 0x00U, 0x80U};
  for (int pass = 0; pass < 2; pass++) { /* the second pass reads the pairs back from the memo */
    pos = 0U;
    used = false;
    assert(ptok_bt_encode_piece(v, enc, zeros, 3U, out, 4U, &pos, &used) == PTOK_OK);
    assert(used && pos == 3U && out[0] == 0U && out[1] == 0U && out[2] == 0x80U);
  }
  /* Clearing the caches drops the memo, and the next piece builds a new one. */
  assert(enc->bt_memo != NULL);
  ptok_encoder_clear_cache(enc);
  assert(enc->bt_memo == NULL);
  pos = 0U;
  assert(ptok_bt_encode_piece(v, enc, zeros, 3U, out, 4U, &pos, &used) == PTOK_OK);
  assert(used && pos == 3U && enc->bt_memo != NULL);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

static void test_bt_tables_are_built_lazily(void) {
  ptok_vocab_t *v = build_bt_fixture_vocab();
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  uint32_t out[64];
  size_t n = 0U;
  static const uint8_t ascii[] = "xxxx xxxx xxxxxxxx";
  assert(ptok_encode_ordinary_reuse(enc, ascii, sizeof(ascii) - 1U, out, 64U, &n) == PTOK_OK);
  assert(ptok_atomic_ptr_load_acq(&v->lazy_bt_tables) == NULL);
  /* "\u3042" three times: one 9-byte letter piece that is not itself a token. */
  static const uint8_t high[] = {0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U, 0x82U, 0xE3U, 0x81U, 0x82U};
  n = 0U;
  assert(ptok_encode_ordinary_reuse(enc, high, sizeof(high), out, 64U, &n) == PTOK_OK);
#if PTOK_BT_MAX_NODES >= 300U
  assert(ptok_atomic_ptr_load_acq(&v->lazy_bt_tables) != NULL);
#endif
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

/* Metaspace `prepend_scheme: first` after a normalizer (Hugging Face `tokenizers` 0.23.3): the prefix goes only
   where the normalized text still starts at offset 0 of the input, so a leading character the normalizer deletes
   turns it off. Vocabulary: a = 0, U+2581 = 1, U+2581 a = 2; characters outside it are dropped. */
static void test_metaspace_first_after_deleting_normalizer(void) {
  static const char *const norms[6] = {
    "{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":true}",
    "{\"type\":\"Strip\",\"strip_left\":false,\"strip_right\":true}",
    "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"NFD\"},{\"type\":\"StripAccents\"}]}",
    "{\"type\":\"BertNormalizer\",\"clean_text\":true,\"handle_chinese_chars\":false,\"strip_accents\":false,"
    "\"lowercase\":false}",
    "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":false},"
    "{\"type\":\"Lowercase\"}]}",
    /* All eight normalizer steps, the deleting one last. */
    "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Lowercase\"},{\"type\":\"Lowercase\"},"
    "{\"type\":\"Lowercase\"},{\"type\":\"Lowercase\"},{\"type\":\"Lowercase\"},{\"type\":\"Lowercase\"},"
    "{\"type\":\"Lowercase\"},{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":false}]}",
  };
  static const char *const inputs[7] = {"a", " a", "  a", "\ta", "\xCC\x81" "a", "\x01" "a", "a a"};
  /* Expected IDs per normalizer and input; -1 ends a row. */
  static const int want[6][7][3] = {
    {{2, -1}, {0, -1}, {0, -1}, {0, -1}, {2, -1}, {2, -1}, {2, 2, -1}},
    {{2, -1}, {2, -1}, {1, 2, -1}, {2, -1}, {2, -1}, {2, -1}, {2, 2, -1}},
    {{2, -1}, {2, -1}, {1, 2, -1}, {2, -1}, {0, -1}, {2, -1}, {2, 2, -1}},
    {{2, -1}, {2, -1}, {1, 2, -1}, {2, -1}, {2, -1}, {0, -1}, {2, 2, -1}},
    {{2, -1}, {0, -1}, {0, -1}, {0, -1}, {2, -1}, {2, -1}, {2, 2, -1}},
    {{2, -1}, {0, -1}, {0, -1}, {0, -1}, {2, -1}, {2, -1}, {2, 2, -1}},
  };
  for (size_t ni = 0U; ni < 6U; ni++) {
    char json[1024];
    int jn = snprintf(json, sizeof(json),
      "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],\"normalizer\":%s,"
      "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"first\","
      "\"split\":true},\"post_processor\":null,"
      "\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"first\",\"split\":true},"
      "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,"
      "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,"
      "\"vocab\":{\"a\":0,\"\\u2581\":1,\"\\u2581a\":2},\"merges\":[\"\\u2581 a\"]}}",
      norms[ni]);
    assert(jn > 0 && (size_t)jn < sizeof(json));
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, (size_t)jn, &v) == PTOK_OK);
    for (size_t ii = 0U; ii < 7U; ii++) {
      uint32_t out[8];
      size_t n = 0U;
      assert(ptok_encode_ordinary(v, (const uint8_t *)inputs[ii], strlen(inputs[ii]), out, 8U, &n) == PTOK_OK);
      size_t k = 0U;
      while (want[ni][ii][k] >= 0) {
        assert(k < n && out[k] == (uint32_t)want[ni][ii][k]);
        k++;
      }
      assert(n == k);
    }
    /* A truncated 4-byte lead in a buffer of exactly its size: the first-character check reads only what is
       there (ASan builds catch a read past it), and the bytes are kept as two raw bytes. */
    uint8_t *cut = (uint8_t *)malloc(2U);
    assert(cut != NULL);
    cut[0] = 0xF0U;
    cut[1] = 0x9FU;
    uint32_t cut_out[8];
    size_t cut_n = 0U;
    assert(ptok_encode_ordinary(v, cut, 2U, cut_out, 8U, &cut_n) == PTOK_OK);
    free(cut);
    ptok_vocab_free(v);
  }
}

/* WordPiece over ByteLevel: the model sees one character per input byte, so "\u00e9" (C3 A9, seen as two
   characters) splits into the tokens for C3 and ##A9, and `max_input_chars_per_word` counts bytes. */
static void test_wordpiece_over_byte_level(void) {
  static const uint8_t e_acute[2] = {0xC3U, 0xA9U};
  for (uint32_t max_chars = 1U; max_chars <= 3U; max_chars++) {
    char json[1024];
    int jn = snprintf(json, sizeof(json),
      "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,"
      "\"added_tokens\":[{\"id\":0,\"content\":\"[UNK]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
      "\"normalized\":false,\"special\":true}],\"normalizer\":null,"
      "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":true},"
      "\"post_processor\":null,"
      "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":true},"
      "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\","
      "\"max_input_chars_per_word\":%u,\"vocab\":{\"[UNK]\":0,\"\\u00c3\":1,\"##\\u00a9\":2}}}",
      max_chars);
    assert(jn > 0 && (size_t)jn < sizeof(json));
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, (size_t)jn, &v) == PTOK_OK);
    uint32_t out[4];
    size_t n = 0U;
    assert(ptok_encode_ordinary(v, e_acute, 2U, out, 4U, &n) == PTOK_OK);
    if (max_chars < 2U) {
      assert(n == 1U && out[0] == 0U);
    } else {
      assert(n == 2U && out[0] == 1U && out[1] == 2U);
    }
    ptok_vocab_free(v);
  }
}

/* Vocabulary over a, b with "abba" ranked below "abb", the token whose merge forms it (`abba` = `abb` + `a`). The
   backtracking pair check compares a token's rank with the ranks of its parts, so it needs every usable token to
   rank above both parts of its canonical split. `inverted` selects the order of the review report (abba 257, abb
   259); otherwise the same tokens rank in the order of their merges. */
static ptok_vocab_t *build_bt_rank_order_vocab(bool inverted) {
  static const char *const toks[4] = {"bb", "abba", "ab", "abb"};
  static const uint32_t inverted_rank[4] = {256U, 257U, 258U, 259U};
  static const uint32_t merge_order_rank[4] = {256U, 259U, 257U, 258U};
  char *buf = (char *)malloc(32768U);
  assert(buf != NULL);
  size_t blen = build_256_base_lines(buf, 0U);
  for (size_t i = 0U; i < 4U; i++) {
    uint32_t rank = inverted ? inverted_rank[i] : merge_order_rank[i];
    blen += encode_b64_line((const uint8_t *)toks[i], strlen(toks[i]), rank, buf + blen);
  }
  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_tiktoken_mem((const uint8_t *)buf, blen, PTOK_PROFILE_CL100K, NULL, 0U, &v) == PTOK_OK);
  free(buf);
  return v;
}

/* A rank order the pair check cannot decide refuses the backtracking tables, so that every piece takes the merge
   path; "abbab\u00e9" (a non-ASCII letter piece) then encodes like tiktoken: abb + ab + C3 + A9. */
static void test_bt_tables_refuse_rank_inversion(void) {
  static const uint8_t text[] = {'a', 'b', 'b', 'a', 'b', 0xC3U, 0xA9U};
  for (int inverted = 0; inverted < 2; inverted++) {
    ptok_vocab_t *v = build_bt_rank_order_vocab(inverted != 0);
    const ptok_bt_tables_t *bt = ptok_vocab_get_bt_tables(v);
#if PTOK_BT_MAX_NODES >= 300U
    assert((bt == NULL) == (inverted != 0));
#else
    assert(bt == NULL);
#endif
    uint32_t out[8];
    size_t n = 0U;
    assert(ptok_encode_ordinary(v, text, sizeof(text), out, 8U, &n) == PTOK_OK);
    uint32_t abb = inverted ? 259U : 258U, ab = inverted ? 258U : 257U;
    assert(n == 4U && out[0] == abb && out[1] == ab && out[2] == 0xC3U && out[3] == 0xA9U);
    uint32_t ref[8];
    assert(bt_reference(v, text, sizeof(text), ref, 8U) == 4U);
    assert(memcmp(ref, out, sizeof(uint32_t) * 4U) == 0);
    ptok_vocab_free(v);
  }
}

#if !defined(_WIN32)
#include <stdatomic.h>

typedef struct {
  ptok_vocab_t *v;
  atomic_int *go;
  const ptok_bt_tables_t *got;
} bt_race_arg_t;

static void *bt_race_worker(void *p) {
  bt_race_arg_t *a = (bt_race_arg_t *)p;
  while (atomic_load_explicit(a->go, memory_order_acquire) == 0) {
    sched_yield();
  }
  a->got = ptok_vocab_get_bt_tables(a->v);
  return NULL;
}

/* Threads reaching the first build together all receive the one published table (the rest are freed). */
static void test_bt_tables_concurrent_first_build(void) {
  for (int round = 0; round < 20; round++) {
    ptok_vocab_t *v = build_bt_fixture_vocab();
    atomic_int go = 0;
    pthread_t th[8];
    bt_race_arg_t args[8];
    for (int i = 0; i < 8; i++) {
      args[i].v = v;
      args[i].go = &go;
      args[i].got = NULL;
      assert(pthread_create(&th[i], NULL, bt_race_worker, &args[i]) == 0);
    }
    atomic_store_explicit(&go, 1, memory_order_release);
    for (int i = 0; i < 8; i++) {
      assert(pthread_join(th[i], NULL) == 0);
    }
    const ptok_bt_tables_t *pub = ptok_vocab_get_bt_tables(v);
    for (int i = 0; i < 8; i++) {
      assert(args[i].got == pub);
    }
    ptok_vocab_free(v);
  }
}
#endif

static void test_linear_backtrack_seam_parallel_and_decode_canary(void) {
  /* Build a `CL100K` Byte-Level BPE vocab containing:
     - Rank inversion: `"bc"` (rank 260) < `"ab"` (rank 261), `"bca"` (rank 262) < `"abc"` (rank 263)
       so greedy longest match at `"abca..."` MUST backtrack across `"abc"` vs `'a' + "bca"`!
     - Orphan 4-byte token `"qxzw"` (rank 270) with NO 2-byte or 3-byte sub-merges!
     - >32-byte token: 36-byte `"zzzz...z"` (rank 275, via 2->4->8->16->32->36 merges) to exercise
       `>32B` linear bailout + 4-ary heap fallback! */
  char *buf = (char *)malloc(32768U);
  assert(buf != NULL);
  size_t blen = build_256_base_lines(buf, 0U);
  blen += encode_b64_line((const uint8_t *)"bc", 2U, 260U, buf + blen);
  blen += encode_b64_line((const uint8_t *)"ab", 2U, 261U, buf + blen);
  blen += encode_b64_line((const uint8_t *)"bca", 3U, 262U, buf + blen);
  blen += encode_b64_line((const uint8_t *)"abc", 3U, 263U, buf + blen);
  blen += encode_b64_line((const uint8_t *)"abca", 4U, 264U, buf + blen);
  blen += encode_b64_line((const uint8_t *)"qxzw", 4U, 270U, buf + blen);
  static const uint8_t z36[37] = "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz";
  blen += encode_b64_line(z36, 2U, 271U, buf + blen);
  blen += encode_b64_line(z36, 4U, 272U, buf + blen);
  blen += encode_b64_line(z36, 8U, 273U, buf + blen);
  blen += encode_b64_line(z36, 16U, 274U, buf + blen);
  blen += encode_b64_line(z36, 32U, 275U, buf + blen);
  blen += encode_b64_line(z36, 36U, 276U, buf + blen);
  /* This merge is forbidden across letter and non-letter pre-token boundaries. */
  blen += encode_b64_line((const uint8_t *)"a7", 2U, 277U, buf + blen);
  blen += encode_b64_line((const uint8_t *)"a`", 2U, 278U, buf + blen);
  blen += encode_b64_line((const uint8_t *)"a{", 2U, 279U, buf + blen);

  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_tiktoken_mem(
           (const uint8_t *)buf, blen, PTOK_PROFILE_CL100K, NULL, 0U, &v) == PTOK_OK);
  free(buf);

  /* 1. Independent O(N^2) bottom-up greedy BPE reference check on 512-byte slice (cross-checking
        `bpe_merge_linear_backtrack` itself against an independent non-backtracking implementation!),
        plus 72,000-byte single-piece seam-verified parallel check across 1..16 threads! */
  const char *pat = "abcabcabcaqxzwbcabcabca";
  size_t pat_len = strlen(pat);
  size_t het_len = 72000U;
  uint8_t *het = (uint8_t *)malloc(het_len);
  uint32_t *t_ref = (uint32_t *)malloc((het_len + 16U) * sizeof(uint32_t));
  uint32_t *t_par = (uint32_t *)malloc((het_len + 16U) * sizeof(uint32_t));
  uint8_t *dec = (uint8_t *)malloc(het_len + 32U);
  assert(het != NULL && t_ref != NULL && t_par != NULL && dec != NULL);
  for (size_t i = 0U; i < het_len; i++) {
    het[i] = (uint8_t)pat[i % pat_len];
  }
  /* Keep the seam and fork fixtures on the worker path rather than the periodic path. */
  het[1024U] = (uint8_t)'r';

  {
    /* Standalone O(N^2) naive greedy reference on 512-byte slice `het[0..512)` (`> 64B`, so `ptok_encode_ordinary`
       uses `bpe_merge_linear_backtrack`!) */
    enum { K_NAIVE_N = 512 };
    uint32_t naive_toks[K_NAIVE_N];
    uint16_t naive_starts[K_NAIVE_N + 1];
    size_t naive_cnt = K_NAIVE_N;
    for (size_t i = 0U; i < K_NAIVE_N; i++) {
      naive_toks[i] = v->byte_to_rank[het[i]];
      naive_starts[i] = (uint16_t)i;
    }
    naive_starts[K_NAIVE_N] = K_NAIVE_N;
    while (naive_cnt >= 2U) {
      uint32_t best_r = PTOK_RANK_NONE;
      size_t best_i = 0U;
      for (size_t i = 0U; i + 1U < naive_cnt; i++) {
        size_t s = naive_starts[i], e = naive_starts[i + 2U];
        uint32_t r = ptok_vocab_lookup_bytes(v, het + s, e - s);
        if (r < best_r) {
          best_r = r;
          best_i = i;
        }
      }
      if (best_r == PTOK_RANK_NONE) break;
      naive_toks[best_i] = best_r;
      for (size_t k = best_i + 1U; k + 1U < naive_cnt; k++) {
        naive_toks[k] = naive_toks[k + 1U];
        naive_starts[k] = naive_starts[k + 1U];
      }
      naive_starts[naive_cnt - 1U] = naive_starts[naive_cnt];
      naive_cnt--;
    }
    size_t n512 = 0U;
    assert(ptok_encode_ordinary(v, het, K_NAIVE_N, t_par, K_NAIVE_N + 8U, &n512) == PTOK_OK);
    assert(n512 == naive_cnt && memcmp(t_par, naive_toks, naive_cnt * sizeof(uint32_t)) == 0);
  }

  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);

  size_t n_ref = 0U, n_par = 0U;
  assert(ptok_encode_ordinary(v, het, het_len, t_ref, het_len + 16U, &n_ref) == PTOK_OK);

  /* Verify orphan `"qxzw"` inside `het` was NEVER emitted as token 270 (since `het` > 4 bytes,
     `"qxzw"` is not whole-piece and is non-constructible by bottom-up BPE merges)! */
  for (size_t i = 0U; i < n_ref; i++) {
    assert(t_ref[i] != 270U);
  }

  const size_t tcounts[5] = {1U, 2U, 4U, 8U, 16U};
  for (size_t ti = 0U; ti < 5U; ti++) {
    ptok_encoder_clear_cache(enc);
    assert(ptok_encode_ordinary_parallel_reuse(
             enc, het, het_len, tcounts[ti], t_par, het_len + 16U, &n_par) == PTOK_OK);
    assert(n_par == n_ref && memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) == 0);
    /* Second call exercises warm `large_cache` hit! */
    assert(ptok_encode_ordinary_parallel_reuse(
             enc, het, het_len, tcounts[ti], t_par, het_len + 16U, &n_par) == PTOK_OK);
    assert(n_par == n_ref && memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) == 0);
    /* Stateless parallel API too */
    assert(ptok_encode_ordinary_parallel(
             v, het, het_len, tcounts[ti], t_par, het_len + 16U, &n_par) == PTOK_OK);
    assert(n_par == n_ref && memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) == 0);
  }

  /* 2. >32-byte token (`36` `'z'`s + `"abca..."` = 80 bytes) bailout to 4-ary heap produces token 276! */
  uint8_t z80[80];
  memcpy(z80, z36, 36U);
  for (size_t i = 36U; i < 80U; i++) {
    z80[i] = (uint8_t)pat[(i - 36U) % pat_len];
  }
  size_t nz = 0U;
  assert(ptok_encode_ordinary_reuse(enc, z80, 80U, t_par, 128U, &nz) == PTOK_OK);
  assert(nz >= 2U && t_par[0] == 276U);

  /* 3. `ptok_decode_bytes` canary test: bytes at `dec[het_len .. het_len + 31]` MUST remain `0xA5`! */
  memset(dec, 0xA5, het_len + 32U);
  size_t dec_len = 0U;
  assert(ptok_decode_bytes(v, t_ref, n_ref, dec, het_len + 32U, &dec_len) == PTOK_OK);
  assert(dec_len == het_len && memcmp(dec, het, het_len) == 0);
  for (size_t c = het_len; c < het_len + 32U; c++) {
    assert(dec[c] == 0xA5U);
  }

  /* 4. Large-piece cache 2 MiB eviction cap across 12 distinct 200 KiB pieces */
  uint8_t *big_p = (uint8_t *)malloc(200000U);
  uint32_t *big_o = (uint32_t *)malloc(200016U * sizeof(uint32_t));
  assert(big_p != NULL && big_o != NULL);
  for (uint32_t round = 0U; round < 12U; round++) {
    for (size_t i = 0U; i < 200000U; i++) {
      big_p[i] = (uint8_t)('a' + ((i + round) % 3U));
    }
    size_t bo_n = 0U;
    assert(ptok_encode_ordinary_reuse(enc, big_p, 200000U, big_o, 200016U, &bo_n) == PTOK_OK);
    assert(enc->large_cache_alloc_bytes <= PTOK_LARGE_CACHE_MAX_TOTAL_BYTES);
    size_t exact_sum = 0U;
    for (size_t s = 0U; s < PTOK_LARGE_CACHE_SLOTS; s++) {
      exact_sum += (size_t)enc->large_cache[s].cap_bytes +
                   (size_t)enc->large_cache[s].cap_toks * sizeof(uint32_t);
    }
    assert(enc->large_cache_alloc_bytes == exact_sum);
  }

#ifndef _WIN32
  /* 5. `fork()` safety after initializing persistent worker pool in parent:
        child must safely abandon inherited dead pool handles, re-spawn its own pool on
        `ptok_encode_ordinary_parallel_reuse`, produce bit-exact IDs, and `ptok_encoder_free` without hang! */
  {
    assert(ptok_encode_ordinary_parallel_reuse(
             enc, het, het_len, 4U, t_par, het_len + 16U, &n_par) == PTOK_OK);
    assert(enc->pool != NULL);
    fflush(NULL);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      alarm(5U);
      size_t child_n = 0U;
      ptok_encoder_clear_cache(enc);
#ifdef PTOK_UNDER_TSAN
      /* LLVM TSan forbids `pthread_create` in a post-multi-threaded-fork child (`die_after_fork=1`);
         still verify `clear_cache` + `reuse` + `ptok_encoder_free` safely abandon dead parent threads! */
      if (ptok_encode_ordinary_reuse(
            enc, het, het_len, t_par, het_len + 16U, &child_n) != PTOK_OK ||
          child_n != n_ref ||
          memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) != 0) {
        _exit(2);
      }
#else
      if (ptok_encode_ordinary_parallel_reuse(
            enc, het, het_len, 4U, t_par, het_len + 16U, &child_n) != PTOK_OK ||
          child_n != n_ref ||
          memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) != 0) {
        _exit(2);
      }
#endif
      ptok_encoder_free(enc);
      _exit(0);
    }
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
  }

  /* 5a-det. Deterministic mid-flight `in_flight_ops > 0` post-`fork()` detach test:
         pins `in_flight_ops = 1` across `fork()` (guaranteeing 100% deterministic coverage of the
         defensive detach branch even on 1-core CI runners), verifies child resets all resizable
         fields (`pool == NULL`, `large_cache_alloc_bytes == 0`, `scratch_cap_bytes == 0`) and
         re-encodes bit-exactly, while parent restores `in_flight_ops = 0` and frees everything cleanly! */
  {
    ptok_encoder_t *det_enc = NULL;
    assert(ptok_encoder_create(v, &det_enc) == PTOK_OK);
    assert(ptok_encode_ordinary_parallel_reuse(det_enc, het, het_len, 4U, t_par, het_len + 16U, &n_par) == PTOK_OK);
    ptok_encoder_clear_cache(det_enc);
    assert(ptok_encode_ordinary_reuse(det_enc, het, het_len, t_par, het_len + 16U, &n_par) == PTOK_OK);
    assert(det_enc->pool != NULL && det_enc->large_cache_alloc_bytes > 0U && det_enc->scratch_cap_bytes > 0U);
    ptok_atomic_u32_store_rel(&det_enc->in_flight_ops, 1U);
    fflush(NULL);
    pid_t dpid = fork();
    assert(dpid >= 0);
    if (dpid == 0) {
      alarm(5U);
      ptok_encoder_clear_cache(det_enc);
      if (det_enc->pool != NULL ||
          det_enc->large_cache_alloc_bytes != 0U ||
          det_enc->scratch_cap_bytes != 0U ||
          ptok_atomic_u32_load_acq(&det_enc->in_flight_ops) != 0U) {
        _exit(4);
      }
      size_t dn = 0U;
      if (ptok_encode_ordinary_reuse(det_enc, het, het_len, t_par, het_len + 16U, &dn) != PTOK_OK ||
          dn != n_ref ||
          memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) != 0) {
        _exit(5);
      }
      ptok_encoder_free(det_enc);
      _exit(0);
    }
    ptok_atomic_u32_store_rel(&det_enc->in_flight_ops, 0U);
    int dstatus = 0;
    assert(waitpid(dpid, &dstatus, 0) == dpid);
    assert(WIFEXITED(dstatus) && WEXITSTATUS(dstatus) == 0);
    ptok_encoder_free(det_enc);
  }

#ifndef PTOK_UNDER_TSAN
  /* 5b. Concurrent mid-flight `fork()` stress while another parent thread is actively executing
         `ptok_encode_ordinary_parallel_reuse` (resizing worker `slot->toks` across 72 KiB <-> 144 KiB): */
  {
    ptok_encoder_t *fork_enc = NULL;
    assert(ptok_encoder_create(v, &fork_enc) == PTOK_OK);
    size_t big_het_len = het_len * 2U;
    uint8_t *big_het = (uint8_t *)malloc(big_het_len);
    assert(big_het != NULL);
    memcpy(big_het, het, het_len);
    memcpy(big_het + het_len, het, het_len);

    concurrent_fork_bg_t bg;
    memset(&bg, 0, sizeof(bg));
    bg.enc = fork_enc;
    bg.buf_a = het;
    bg.len_a = het_len;
    bg.buf_b = big_het;
    bg.len_b = big_het_len;
    ptok_atomic_u32_init(&bg.started, 0U);
    ptok_atomic_u32_init(&bg.stop, 0U);

    pthread_t bg_tid;
    assert(pthread_create(&bg_tid, NULL, concurrent_fork_bg_main, &bg) == 0);
    while (ptok_atomic_u32_load_acq(&bg.started) == 0U) {
      sched_yield();
    }
    for (int fk = 0; fk < 4; fk++) {
      while (ptok_atomic_u32_load_acq(&fork_enc->in_flight_ops) == 0U) {
        sched_yield();
      }
      pid_t cpid = fork();
      assert(cpid >= 0);
      if (cpid == 0) {
        alarm(5U);
        size_t cn = 0U;
        ptok_encoder_clear_cache(fork_enc);
        if (ptok_encode_ordinary_parallel_reuse(
              fork_enc, het, het_len, 4U, t_par, het_len + 16U, &cn) != PTOK_OK ||
            cn != n_ref ||
            memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) != 0) {
          _exit(3);
        }
        ptok_encoder_free(fork_enc);
        _exit(0);
      }
      int cstatus = 0;
      assert(waitpid(cpid, &cstatus, 0) == cpid);
      assert(WIFEXITED(cstatus) && WEXITSTATUS(cstatus) == 0);
    }
    ptok_atomic_u32_store_rel(&bg.stop, 1U);
    assert(pthread_join(bg_tid, NULL) == 0);
    ptok_encoder_free(fork_enc);
    free(big_het);
  }
#endif
#endif /* !_WIN32 */

  /* 6. `PTOK` v2 `BPE_BYTES` with `byte_level_prefix_space = true` on a 72,000-byte single piece:
        parallel APIs MUST NOT bypass leading `' '` prefix preprocessing! */
  {
    uint8_t aps_blob[256U + 6U];
    ptok_build_tok_t aps_toks[257U];
    for (uint32_t b = 0U; b < 256U; b++) {
      aps_blob[b] = (uint8_t)b;
      aps_toks[b].surface_off = b;
      aps_toks[b].surface_len = 1U;
      aps_toks[b].decoded_off = b;
      aps_toks[b].decoded_len = 1U;
      aps_toks[b].token_id = b;
      aps_toks[b].is_byte_fallback_tok = false;
      aps_toks[b].fallback_byte = 0U;
    }
    memcpy(aps_blob + 256U, " alpha", 6U);
    aps_toks[256U].surface_off = 256U;
    aps_toks[256U].surface_len = 6U;
    aps_toks[256U].decoded_off = 256U;
    aps_toks[256U].decoded_len = 6U;
    aps_toks[256U].token_id = 256U;
    aps_toks[256U].is_byte_fallback_tok = false;
    aps_toks[256U].fallback_byte = 0U;

    ptok_vocab_build_desc_t aps_desc;
    memset(&aps_desc, 0, sizeof(aps_desc));
    aps_desc.profile = PTOK_PROFILE_CL100K;
    aps_desc.model_kind = PTOK_MODEL_BPE_BYTES;
    aps_desc.is_byte_level = true;
    aps_desc.byte_level_prefix_space = true;
    aps_desc.blob = aps_blob;
    aps_desc.blob_len = sizeof(aps_blob);
    aps_desc.mergeables = aps_toks;
    aps_desc.n_mergeables = 257U;

    ptok_vocab_t *v_aps = NULL;
    assert(ptok_vocab_build_from_desc(&aps_desc, &v_aps) == PTOK_OK);
    uint8_t *aps_img = NULL;
    size_t aps_img_len = 0U;
    assert(ptok_vocab_save_image_mem(v_aps, &aps_img, &aps_img_len) == PTOK_OK);
    assert(aps_img[4] == 2U);
    ptok_vocab_t *v_aps_v2 = NULL;
    assert(ptok_vocab_from_image_borrowed(aps_img, aps_img_len, true, &v_aps_v2) == PTOK_OK);
    assert(v_aps_v2->model_kind == PTOK_MODEL_BPE_BYTES && v_aps_v2->byte_level_prefix_space);
    ptok_encoder_t *e_aps = NULL;
    assert(ptok_encoder_create(v_aps_v2, &e_aps) == PTOK_OK);
    size_t n_aps_1t = 0U, n_aps_8t = 0U, n_aps_8tr = 0U;
    uint32_t *t_aps_ref = (uint32_t *)malloc((het_len + 16U) * sizeof(uint32_t));
    assert(t_aps_ref != NULL);
    assert(ptok_encode_ordinary(v_aps_v2, het, het_len, t_aps_ref, het_len + 16U, &n_aps_1t) == PTOK_OK);
    assert(t_aps_ref[0] == v_aps_v2->byte_to_rank[0x20U]); /* leading `' '` prepended! */
    assert(ptok_encode_ordinary_parallel(v_aps_v2, het, het_len, 4U, t_par, het_len + 16U, &n_aps_8t) == PTOK_OK);
    assert(n_aps_8t == n_aps_1t && memcmp(t_par, t_aps_ref, n_aps_1t * sizeof(uint32_t)) == 0);
    assert(ptok_encode_ordinary_parallel_reuse(e_aps, het, het_len, 4U, t_par, het_len + 16U, &n_aps_8tr) == PTOK_OK);
    assert(n_aps_8tr == n_aps_1t && memcmp(t_par, t_aps_ref, n_aps_1t * sizeof(uint32_t)) == 0);
    free(t_aps_ref);
    ptok_encoder_free(e_aps);
    ptok_vocab_free(v_aps_v2);
    free(aps_img);
    ptok_vocab_free(v_aps);
  }
  {
    ptok_encoder_t *periodic_enc = NULL;
    assert(ptok_encoder_create(v, &periodic_enc) == PTOK_OK);
    const char tile[] = "qxza";
    for (size_t i = 0U; i < het_len; i++) {
      het[i] = (uint8_t)tile[i % (sizeof(tile) - 1U)];
    }
    for (size_t shorten = 0U; shorten < 2U; shorten++) {
      size_t input_len = het_len - shorten;
      assert(ptok_encode_ordinary(v, het, input_len, t_ref, het_len + 16U, &n_ref) == PTOK_OK);
      ptok_encoder_clear_cache(periodic_enc);
      t_par[0] = UINT32_MAX;
      assert(ptok_encode_ordinary_parallel_reuse(
               periodic_enc, het, input_len, 8U, t_par, n_ref - 1U, &n_par) == PTOK_ERR_BUFFER_TOO_SMALL);
      assert(n_par == n_ref && t_par[0] == UINT32_MAX);
      assert(ptok_encode_ordinary_parallel_reuse(
               periodic_enc, het, input_len, 8U, t_par, n_ref, &n_par) == PTOK_OK);
      assert(periodic_enc->pool == NULL);
      assert(n_par == n_ref && memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) == 0);

      t_par[0] = UINT32_MAX;
      assert(ptok_encode_ordinary_parallel_reuse(
               periodic_enc, het, input_len, 8U, t_par, n_ref - 1U, &n_par) == PTOK_ERR_BUFFER_TOO_SMALL);
      assert(n_par == n_ref && t_par[0] == UINT32_MAX);
      assert(ptok_encode_ordinary_parallel_reuse(
               periodic_enc, het, input_len, 8U, t_par, het_len + 16U, &n_par) == PTOK_OK);
      assert(n_par == n_ref && memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) == 0);
    }
    het[het_len / 2U + 37U] = (uint8_t)'r';
    assert(ptok_encode_ordinary(v, het, het_len, t_ref, het_len + 16U, &n_ref) == PTOK_OK);
    assert(ptok_encode_ordinary_parallel_reuse(
             periodic_enc, het, het_len, 8U, t_par, het_len + 16U, &n_par) == PTOK_OK);
    assert(n_par == n_ref && memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) == 0);
    /* Exercise both dispatch paths, including the bytes adjacent to the lowercase range. */
    const uint8_t endings[] = {'a', 'z', '7', '`', '{'};
    for (size_t period = 255U; period <= 257U; period++) {
      for (size_t k = 0U; k < sizeof(endings); k++) {
        for (size_t i = 0U; i < het_len; i++) {
          size_t j = i % period;
          het[i] = j == 0U ? 'q' : (j == period - 1U ? endings[k] : 'a');
        }
        ptok_encoder_clear_cache(periodic_enc);
        assert(ptok_encode_ordinary(v, het, het_len, t_ref, het_len + 16U, &n_ref) == PTOK_OK);
        assert(ptok_encode_ordinary_parallel_reuse(
                 periodic_enc, het, het_len, 8U, t_par, het_len + 16U, &n_par) == PTOK_OK);
        assert(n_par == n_ref && memcmp(t_par, t_ref, n_ref * sizeof(uint32_t)) == 0);
      }
    }
    ptok_encoder_free(periodic_enc);
  }
  free(big_o);
  free(big_p);
  free(dec);
  free(t_par);
  free(t_ref);
  free(het);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

static void test_phase4_v3_wordpiece_unorm_clip_bitset(void) {
  /* 1. BERT WordPiece + BertNormalizer + BertPreTokenizer + WordPiece(cleanup=true) + PTOK v3 roundtrip */
  const char *bert_json =
    "{"
    "\"added_tokens\":["
      "{\"id\":0,\"content\":\"[UNK]\",\"special\":true},"
      "{\"id\":1,\"content\":\"[CLS]\",\"special\":true},"
      "{\"id\":2,\"content\":\"[SEP]\",\"special\":true},"
      "{\"id\":10,\"content\":\"[RAW]\",\"special\":false,\"normalized\":false},"
      "{\"id\":11,\"content\":\"[NORM]\",\"special\":false,\"normalized\":true}"
    "],"
    "\"normalizer\":{\"type\":\"BertNormalizer\",\"clean_text\":true,\"handle_chinese_chars\":true,\"strip_accents\":null,\"lowercase\":true},"
    "\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
    "\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":true},"
    "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":6,"
      "\"vocab\":{\"[UNK]\":0,\"[CLS]\":1,\"[SEP]\":2,\"play\":3,\"##ing\":4,\".\":5,\"cafe\":6,\"\\u4e2d\":7,\"\\u6587\":8,\"##s\":9}}"
    "}";
  ptok_vocab_t *v_bert = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)bert_json, strlen(bert_json), &v_bert) == PTOK_OK);
  assert(ptok_vocab_model_kind(v_bert) == PTOK_MODEL_WORDPIECE);
  assert(ptok_vocab_profile(v_bert) == PTOK_PROFILE_BERT);

  uint8_t *v3_img = NULL;
  size_t v3_len = 0U;
  assert(ptok_vocab_save_image_mem(v_bert, &v3_img, &v3_len) == PTOK_OK);
  assert(v3_img[4] == 3U); /* PTOK v3 */
  ptok_vocab_t *v_bert_m = NULL;
  assert(ptok_vocab_from_image_borrowed(v3_img, v3_len, true, &v_bert_m) == PTOK_OK);

  uint32_t toks[32];
  size_t nt = 0U;
  /* "PLAYING, Café 中文 [RAW] [NORM] superlong." ->
     "playing" (7 chars > max_input_chars_per_word=6 -> [UNK]=0), "," (unmapped -> [UNK]=0),
     "Café" -> "cafe"=6, "中文" -> "中"=7, "文"=8, "[RAW]"=10, "[NORM]" (norm->"[norm]")=11,
     "Plays." -> "play"=3, "##s"=9, "."=5 */
  const char *inp = "PLAYING Caf\xC3\xA9\xE4\xB8\xAD\xE6\x96\x87 [RAW] [NORM] Plays.";
  assert(ptok_encode_ordinary(v_bert_m, (const uint8_t *)inp, strlen(inp), toks, 32U, &nt) == PTOK_OK);
  assert(nt == 9U);
  assert(toks[0] == 0U && toks[1] == 6U && toks[2] == 7U && toks[3] == 8U &&
         toks[4] == 10U && toks[5] == 11U && toks[6] == 3U && toks[7] == 9U && toks[8] == 5U);

  /* Non-special AddedTokens must NOT trigger DISALLOW_ALL, while [CLS] does */
  ptok_encode_opts_t dis_opts = {PTOK_SPECIAL_DISALLOW_ALL, 0ULL, 0ULL, false};
  size_t err_off = 0U;
  assert(ptok_encode(v_bert_m, (const uint8_t *)"[RAW] [NORM]", 12U, &dis_opts, toks, 32U, &nt, &err_off) == PTOK_OK);
  assert(nt == 2U && toks[0] == 10U && toks[1] == 11U);
  assert(ptok_encode(v_bert_m, (const uint8_t *)"[RAW] [CLS]", 11U, &dis_opts, toks, 32U, &nt, &err_off) ==
         PTOK_ERR_DISALLOWED_SPECIAL && err_off == 6U);

  uint8_t dec_buf[128];
  size_t dec_len = 0U;
  const uint32_t wp_seq[3] = {3U, 9U, 5U}; /* ["play", "##s", "."] -> "plays." */
  assert(ptok_decode_text(v_bert_m, wp_seq, 3U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
  assert(dec_len == 6U && memcmp(dec_buf, "plays.", 6U) == 0);

  ptok_vocab_free(v_bert_m);
  free(v3_img);
  ptok_vocab_free(v_bert);

  /* 2. CLIP-style NFC + Replace(\s+, " ") + Strip + Lowercase + CLIP Split + ByteLevel + end_of_word_suffix="</w>" */
  const char *clip_json =
    "{"
    "\"added_tokens\":["
      "{\"id\":8,\"content\":\"<|startoftext|>\",\"special\":true},"
      "{\"id\":9,\"content\":\"<|endoftext|>\",\"special\":true}"
    "],"
    "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
      "{\"type\":\"NFC\"},"
      "{\"type\":\"Replace\",\"pattern\":{\"Regex\":\"\\\\s+\"},\"content\":\" \"},"
      "{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":true},"
      "{\"type\":\"Lowercase\"}"
    "]},"
    "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
      "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"<\\\\|startoftext\\\\|>|<\\\\|endoftext\\\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\\\p{L}]+|[\\\\p{N}]|[^\\\\s\\\\p{L}\\\\p{N}]+\"},\"behavior\":\"Removed\",\"invert\":true},"
      "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true}"
    "]},"
    "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"use_regex\":true},"
    "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<|endoftext|>\",\"end_of_word_suffix\":\"</w>\","
      "\"vocab\":{\"h\":0,\"e\":1,\"l\":2,\"o</w>\":3,\"he\":4,\"hel\":5,\"hell\":6,\"hello</w>\":7,\"<|startoftext|>\":8,\"<|endoftext|>\":9,\"a</w>\":10},"
      "\"merges\":[\"h e\",\"he l\",\"hel l\",\"hell o</w>\"]}"
    "}";
  ptok_vocab_t *v_clip = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)clip_json, strlen(clip_json), &v_clip) == PTOK_OK);
  assert(ptok_encode_ordinary(v_clip, (const uint8_t *)"  HELLO   A  ", 13U, toks, 32U, &nt) == PTOK_OK);
  assert(nt == 2U && toks[0] == 7U && toks[1] == 10U);
  ptok_vocab_free(v_clip);

  /* 3. Llama-2 / Mistral `Sequence([Replace("▁"," "), ByteFallback, Fuse, Strip(" ", 1, 0)])` decoder */
  const char *l2_json =
    "{"
    "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
      "{\"type\":\"Prepend\",\"prepend\":\"\\u2581\"},"
      "{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\\u2581\"}"
    "]},"
    "\"decoder\":{\"type\":\"Sequence\",\"decoders\":["
      "{\"type\":\"Replace\",\"pattern\":{\"String\":\"\\u2581\"},\"content\":\" \"},"
      "{\"type\":\"ByteFallback\"},"
      "{\"type\":\"Fuse\"},"
      "{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}"
    "]},"
    "\"model\":{\"type\":\"BPE\",\"byte_fallback\":true,"
      "\"vocab\":{\"\\u2581\":0,\"\\u2581hello\":1,\"<0xE2>\":2,\"<0x96>\":3,\"<0x81>\":4},"
      "\"merges\":[]}"
    "}";
  ptok_vocab_t *v_l2 = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)l2_json, strlen(l2_json), &v_l2) == PTOK_OK);
  const uint32_t l2_seq1[2] = {0U, 1U}; /* ["▁", "▁hello"] -> "  hello" -> Strip(" ",1,0) -> " hello" */
  assert(ptok_decode_text(v_l2, l2_seq1, 2U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
  assert(dec_len == 6U && memcmp(dec_buf, " hello", 6U) == 0);
  const uint32_t l2_seq2[3] = {2U, 3U, 4U}; /* [<0xE2>, <0x96>, <0x81>] -> "▁" (Replace ran BEFORE ByteFallback!) */
  assert(ptok_decode_text(v_l2, l2_seq2, 3U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
  assert(dec_len == 3U && dec_buf[0] == 0xE2U && dec_buf[1] == 0x96U && dec_buf[2] == 0x81U);
  ptok_vocab_free(v_l2);

  /* 4. 1,024-bit `ptok_encode_bitset` / `ptok_encode_bitset_reuse` for special index >= 64 (e.g. index 70) */
  ptok_special_def_t many_specs[75];
  char spec_bufs[75][16];
  for (uint32_t i = 0U; i < 75U; i++) {
    snprintf(spec_bufs[i], sizeof(spec_bufs[i]), "<|sp_%03u|>", i);
    many_specs[i].token_str = spec_bufs[i];
    many_specs[i].token_id = 300U + i;
  }
  char b64_buf[8192];
  size_t b64_len = build_256_base_lines(b64_buf, 0U);
  ptok_vocab_t *v_many = NULL;
  assert(ptok_vocab_load_tiktoken_mem(
           (const uint8_t *)b64_buf, b64_len, PTOK_PROFILE_CL100K, many_specs, 75U, &v_many) == PTOK_OK);
  ptok_special_bitset_opts_t bopts;
  memset(&bopts, 0, sizeof(bopts));
  bopts.special_mode = PTOK_SPECIAL_ALLOW_MASK;
  bopts.allowed_words[70U >> 6U] = (1ULL << (70U & 63U));
  assert(ptok_encode_bitset(v_many, (const uint8_t *)"a<|sp_070|>b", 12U, &bopts, toks, 32U, &nt, &err_off) == PTOK_OK);
  assert(nt == 3U && toks[1] == 370U);
  assert(ptok_encode_bitset(v_many, (const uint8_t *)"a<|sp_071|>b", 12U, &bopts, toks, 32U, &nt, &err_off) ==
         PTOK_ERR_DISALLOWED_SPECIAL && err_off == 1U);

  /* 5. Corrupt `.ptok` special token ID (`max_token_id + 1` and `UINT32_MAX`) with valid CRC32C:
        must return `PTOK_ERR_CORRUPT_VOCAB` without indexing `id_table[tid]` out of bounds! */
  {
    uint8_t *sp_img = NULL;
    size_t sp_img_len = 0U;
    assert(ptok_vocab_save_image_mem(v_many, &sp_img, &sp_img_len) == PTOK_OK);
    uint8_t sp_hexp = sp_img[6U];
    uint32_t sp_hcap = 1U << sp_hexp;
    uint32_t sp_max_id = ptok_read_le32(sp_img, sp_img_len, 16U);
    uint32_t sp_has_p2 = ptok_read_le32(sp_img, sp_img_len, 28U);
    size_t off_spec = 64U + 1024U + (sp_has_p2 ? 65536U * 4U : 0U) +
                      (size_t)sp_hcap * sizeof(ptok_hash_slot_t) +
                      ((size_t)sp_max_id + 1U) * sizeof(ptok_id_entry_t);
    ptok_special_entry_t *sp_tbl = (ptok_special_entry_t *)(void *)(sp_img + off_spec);
    uint32_t orig_tid = sp_tbl[0].token_id;
    ptok_vocab_t *v_bad_sp = NULL;

    #define RECOMPUTE_TEST_CRC(buf_p, total_n) do { \
      uint32_t c_ = 0xFFFFFFFFU; \
      for (size_t i_ = 0U; i_ < 36U; i_++) c_ = ptok_crc32c_byte_sw(c_, (buf_p)[i_]); \
      for (size_t i_ = 64U; i_ < (total_n); i_++) c_ = ptok_crc32c_byte_sw(c_, (buf_p)[i_]); \
      ptok_write_le32((buf_p), (total_n), 36U, ~c_); \
    } while (0)

    sp_tbl[0].token_id = sp_max_id + 1U;
    RECOMPUTE_TEST_CRC(sp_img, sp_img_len);
    assert(ptok_vocab_from_image_borrowed(sp_img, sp_img_len, true, &v_bad_sp) == PTOK_ERR_CORRUPT_VOCAB);
    assert(ptok_vocab_from_image_borrowed(sp_img, sp_img_len, false, &v_bad_sp) == PTOK_ERR_CORRUPT_VOCAB);

    sp_tbl[0].token_id = 0xFFFFFFFFU;
    RECOMPUTE_TEST_CRC(sp_img, sp_img_len);
    assert(ptok_vocab_from_image_borrowed(sp_img, sp_img_len, true, &v_bad_sp) == PTOK_ERR_CORRUPT_VOCAB);
    assert(ptok_vocab_from_image_borrowed(sp_img, sp_img_len, false, &v_bad_sp) == PTOK_ERR_CORRUPT_VOCAB);

    #undef RECOMPUTE_TEST_CRC

    sp_tbl[0].token_id = orig_tid;
    free(sp_img);
  }
  ptok_vocab_free(v_many);

  /* 6. Pre-normalizer `AddedToken("abc", special=false, normalized=false)` vs `AddedToken("bc", special=true)`
        unified leftmost-longest priority + `post_processor` `.ptok` v3 roundtrip + O(N) combining-mark sort */
  {
    const char *prio_json =
      "{"
      "\"added_tokens\":["
        "{\"id\":3,\"content\":\"abc\",\"special\":false,\"normalized\":false},"
        "{\"id\":4,\"content\":\"bc\",\"special\":true,\"normalized\":false},"
        "{\"id\":5,\"content\":\"[CLS]\",\"special\":true},"
        "{\"id\":6,\"content\":\"[SEP]\",\"special\":true}"
      "],"
      "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"NFC\"},{\"type\":\"Lowercase\"}]},"
      "\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
      "\"post_processor\":{\"type\":\"BertProcessing\",\"sep\":[\"[SEP]\",6],\"cls\":[\"[CLS]\",5]},"
      "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"c\":2},\"merges\":[]}"
      "}";
    ptok_vocab_t *v_prio = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)prio_json, strlen(prio_json), &v_prio) == PTOK_OK);

    ptok_encode_opts_t allow_all = {PTOK_SPECIAL_ALLOW_ALL, 0ULL, 0ULL, false};
    assert(ptok_encode(v_prio, (const uint8_t *)"abc", 3U, &allow_all, toks, 32U, &nt, NULL) == PTOK_OK);
    assert(nt == 1U && toks[0] == 3U);

    ptok_encode_opts_t dis_all = {PTOK_SPECIAL_DISALLOW_ALL, 0ULL, 0ULL, false};
    assert(ptok_encode(v_prio, (const uint8_t *)"abc", 3U, &dis_all, toks, 32U, &nt, &err_off) ==
           PTOK_ERR_DISALLOWED_SPECIAL && err_off == 1U);
    assert(ptok_encode(v_prio, (const uint8_t *)"abc bc", 6U, &dis_all, toks, 32U, &nt, &err_off) ==
           PTOK_ERR_DISALLOWED_SPECIAL && err_off == 1U);
    ptok_encode_opts_t ign_spec = {PTOK_SPECIAL_ALLOW_MASK, 0ULL, 0ULL, true};
    assert(ptok_encode(v_prio, (const uint8_t *)"abc", 3U, &ign_spec, toks, 32U, &nt, NULL) == PTOK_OK);
    assert(nt == 1U && toks[0] == 3U);

    /* Verify `post_processor` survives `.ptok` v3 save + reload */
    uint8_t *pimg = NULL;
    size_t pimg_len = 0U;
    assert(ptok_vocab_save_image_mem(v_prio, &pimg, &pimg_len) == PTOK_OK);
    ptok_vocab_t *v_prio_rel = NULL;
    assert(ptok_vocab_from_image_borrowed(pimg, pimg_len, true, &v_prio_rel) == PTOK_OK);
    bool unsup = true;
    const uint32_t *pre_ids = NULL, *suf_ids = NULL;
    size_t n_pre = 0U, n_suf = 0U;
    assert(ptok_vocab_post_processor(v_prio_rel, &unsup, &pre_ids, &n_pre, &suf_ids, &n_suf) == PTOK_OK);
    assert(!unsup && n_pre == 1U && pre_ids[0] == 5U && n_suf == 1U && suf_ids[0] == 6U);

    /* Exercise `run_len > 32` O(N) 256-bucket stable counting sort on 80 combining marks (`U+0301` CCC=230 before `U+0327` CCC=202) */
    uint8_t comb_in[1 + 80 * 2];
    comb_in[0] = 'a';
    for (size_t k = 0U; k < 40U; k++) {
      comb_in[1U + k * 2U] = 0xCCU; comb_in[2U + k * 2U] = 0x81U; /* U+0301 CCC=230 */
    }
    for (size_t k = 40U; k < 80U; k++) {
      comb_in[1U + k * 2U] = 0xCCU; comb_in[2U + k * 2U] = 0xA7U; /* U+0327 CCC=202 */
    }
    const uint8_t *nptr = NULL;
    size_t nlen = 0U;
    uint8_t *nowned = NULL;
    assert(ptok_normalize_span(v_prio_rel, NULL, comb_in, sizeof(comb_in), true, &nptr, &nlen, &nowned) == PTOK_OK);
    /* `a` + 40 `U+0327` (CCC=202) + first `U+0301` (CCC=230 > 202, unblocked!) composes `a + U+0301` into
       `á` (`U+00E1` = `0xC3 0xA1`), followed by 40 `U+0327` (`0xCC 0xA7`) and 39 `U+0301` (`0xCC 0x81`)! */
    assert(nlen == 2U + 40U * 2U + 39U * 2U);
    assert(nptr[0] == 0xC3U && nptr[1] == 0xA1U);
    assert(nptr[2] == 0xCCU && nptr[3] == 0xA7U);
    assert(nptr[2U + 40U * 2U] == 0xCCU && nptr[3U + 40U * 2U] == 0x81U);
    free(nowned);

    ptok_vocab_free(v_prio_rel);
    free(pimg);
    ptok_vocab_free(v_prio);

    /* `Sequence([WordPiece(cleanup=false), Strip(" ", 1, 0)])` without `Fuse` MUST be rejected,
       while `Sequence([WordPiece(cleanup=false), Fuse, Strip(" ", 1, 0)])` MUST succeed! */
    const char *wp_strip_nofuse =
      "{\"decoder\":{\"type\":\"Sequence\",\"decoders\":["
        "{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":false},"
        "{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}]},"
      "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"vocab\":{\"[UNK]\":0,\"a\":1,\"b\":2}}}";
    ptok_vocab_t *v_nofuse = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)wp_strip_nofuse, strlen(wp_strip_nofuse), &v_nofuse) ==
           PTOK_ERR_CORRUPT_VOCAB);

    const char *wp_strip_fuse =
      "{\"decoder\":{\"type\":\"Sequence\",\"decoders\":["
        "{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":false},"
        "{\"type\":\"Fuse\"},"
        "{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}]},"
      "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"vocab\":{\"[UNK]\":0,\"a\":1,\"b\":2}}}";
    ptok_vocab_t *v_fuse_ok = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)wp_strip_fuse, strlen(wp_strip_fuse), &v_fuse_ok) == PTOK_OK);
    const uint32_t ab_ids[2] = {1U, 2U};
    assert(ptok_decode_text(v_fuse_ok, ab_ids, 2U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
    assert(dec_len == 3U && memcmp(dec_buf, "a b", 3U) == 0);
    ptok_vocab_free(v_fuse_ok);

    /* Shared `model.vocab` ∩ `added_tokens` IDs (WordPiece continuation `##s` & BPE merge `ca`),
       `spec_raw_keys` v3 roundtrip for `AddedToken("HELLO", normalized=true)`, and all-or-nothing
       ByteLevel `AddedToken("Ġ🚀")` decoding */
    const char *shared_wp_json =
      "{"
      "\"added_tokens\":[{\"id\":2,\"content\":\"##s\",\"special\":false,\"normalized\":true}],"
      "\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
      "\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":false},"
      "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"vocab\":{\"[UNK]\":0,\"cat\":1,\"##s\":2}}"
      "}";
    ptok_vocab_t *v_swp = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)shared_wp_json, strlen(shared_wp_json), &v_swp) == PTOK_OK);
    assert(ptok_vocab_mergeable_count(v_swp) == 3U);
    assert(ptok_vocab_assigned_count(v_swp) == 3U);
    assert(ptok_encode_ordinary(v_swp, (const uint8_t *)"cats", 4U, toks, 32U, &nt) == PTOK_OK);
    assert(nt == 2U && toks[0] == 1U && toks[1] == 2U);
    ptok_vocab_free(v_swp);

    const char *norm_raw_json =
      "{"
      "\"added_tokens\":[{\"id\":2,\"content\":\"HELLO\",\"special\":false,\"normalized\":true}],"
      "\"normalizer\":{\"type\":\"Lowercase\"},"
      "\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
      "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"vocab\":{\"[UNK]\":0,\"world\":1}}"
      "}";
    ptok_vocab_t *v_nraw = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)norm_raw_json, strlen(norm_raw_json), &v_nraw) == PTOK_OK);
    assert(ptok_vocab_mergeable_count(v_nraw) == 2U && ptok_vocab_assigned_count(v_nraw) == 3U);
    uint8_t *nr_img = NULL;
    size_t nr_img_len = 0U;
    assert(ptok_vocab_save_image_mem(v_nraw, &nr_img, &nr_img_len) == PTOK_OK);
    ptok_vocab_t *v_nraw_rel = NULL;
    assert(ptok_vocab_from_image_borrowed(nr_img, nr_img_len, true, &v_nraw_rel) == PTOK_OK);
    const uint8_t *m_ptr = NULL, *rk_ptr = NULL;
    size_t m_len = 0U, rk_len = 0U;
    uint32_t m_tid = 0U;
    bool m_spec = true;
    assert(ptok_vocab_special_info(v_nraw_rel, 0U, &m_ptr, &m_len, &m_tid, &m_spec) == PTOK_OK);
    assert(m_tid == 2U && !m_spec && m_len == 5U && memcmp(m_ptr, "hello", 5U) == 0);
    assert(ptok_vocab_special_raw_key(v_nraw_rel, 0U, &rk_ptr, &rk_len) == PTOK_OK);
    assert(rk_len == 5U && memcmp(rk_ptr, "HELLO", 5U) == 0);
    uint32_t dummy_id = 0U;
    assert(ptok_encode_mergeable_token(v_nraw_rel, (const uint8_t *)"hello", 5U, &dummy_id) ==
           PTOK_ERR_INVALID_TOKEN_ID);
    ptok_vocab_free(v_nraw_rel);
    free(nr_img);
    ptok_vocab_free(v_nraw);

    const char *bl_aon_json =
      "{"
      "\"added_tokens\":["
        "{\"id\":2,\"content\":\"\xC4\xA0x\",\"special\":true},"
        "{\"id\":3,\"content\":\"\xC4\xA0\xF0\x9F\x9A\x80\",\"special\":true}"
      "],"
      "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false},"
      "\"decoder\":{\"type\":\"ByteLevel\"},"
      "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"\xC4\xA0\":1},\"merges\":[]}"
      "}";
    ptok_vocab_t *v_blaon = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)bl_aon_json, strlen(bl_aon_json), &v_blaon) == PTOK_OK);
    const uint32_t id2 = 2U, id3 = 3U;
    assert(ptok_decode_text(v_blaon, &id2, 1U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
    assert(dec_len == 2U && memcmp(dec_buf, " x", 2U) == 0);
    assert(ptok_decode_text(v_blaon, &id3, 1U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
    assert(dec_len == 6U && memcmp(dec_buf, "\xC4\xA0\xF0\x9F\x9A\x80", 6U) == 0);
    ptok_vocab_free(v_blaon);

    /* Round-3 regressions:
       (a) Shared `<0x41>` ByteFallback ID in `model.vocab` + `added_tokens` + `.ptok` reload
       (b) Disjoint matching stages (`HELLO` normalized=true vs `hello` normalized=false) allowed,
           while same-stage normalized collision (`HELLO` normalized=true vs `hello` normalized=true) rejected */
    const char *bf_shared_json =
      "{"
      "\"added_tokens\":[{\"id\":1,\"content\":\"<0x41>\",\"special\":false,\"normalized\":true}],"
      "\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
      "\"decoder\":{\"type\":\"ByteFallback\"},"
      "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":true,"
        "\"vocab\":{\"<unk>\":0,\"<0x41>\":1,\"b\":2},\"merges\":[]}"
      "}";
    ptok_vocab_t *v_bfs = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)bf_shared_json, strlen(bf_shared_json), &v_bfs) == PTOK_OK);
    assert(ptok_encode_ordinary(v_bfs, (const uint8_t *)"A", 1U, toks, 32U, &nt) == PTOK_OK);
    assert(nt == 1U && toks[0] == 1U);
    const uint32_t id1 = 1U;
    assert(ptok_decode_text(v_bfs, &id1, 1U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
    assert(dec_len == 1U && dec_buf[0] == 'A');
    ptok_vocab_free(v_bfs);

    const char *two_stage_json =
      "{"
      "\"added_tokens\":["
        "{\"id\":2,\"content\":\"HELLO\",\"special\":false,\"normalized\":true},"
        "{\"id\":3,\"content\":\"hello\",\"special\":false,\"normalized\":false}"
      "],"
      "\"normalizer\":{\"type\":\"Lowercase\"},"
      "\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
      "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"vocab\":{\"[UNK]\":0,\"x\":1}}"
      "}";
    ptok_vocab_t *v_2st = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)two_stage_json, strlen(two_stage_json), &v_2st) == PTOK_OK);
    uint8_t *st_img = NULL;
    size_t st_img_len = 0U;
    assert(ptok_vocab_save_image_mem(v_2st, &st_img, &st_img_len) == PTOK_OK);
    ptok_vocab_t *v_2st_rel = NULL;
    assert(ptok_vocab_from_image_borrowed(st_img, st_img_len, true, &v_2st_rel) == PTOK_OK);
    assert(ptok_encode(v_2st_rel, (const uint8_t *)"HELLO", 5U, &allow_all, toks, 32U, &nt, NULL) == PTOK_OK);
    assert(nt == 1U && toks[0] == 2U);
    assert(ptok_encode(v_2st_rel, (const uint8_t *)"hello", 5U, &allow_all, toks, 32U, &nt, NULL) == PTOK_OK);
    assert(nt == 1U && toks[0] == 3U);
    ptok_vocab_free(v_2st_rel);
    free(st_img);
    ptok_vocab_free(v_2st);

    const char *same_stage_dup_json =
      "{"
      "\"added_tokens\":["
        "{\"id\":2,\"content\":\"HELLO\",\"special\":false,\"normalized\":true},"
        "{\"id\":3,\"content\":\"hello\",\"special\":false,\"normalized\":true}"
      "],"
      "\"normalizer\":{\"type\":\"Lowercase\"},"
      "\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
      "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"vocab\":{\"[UNK]\":0,\"x\":1}}"
      "}";
    ptok_vocab_t *v_sdup = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)same_stage_dup_json, strlen(same_stage_dup_json), &v_sdup) ==
           PTOK_ERR_CORRUPT_VOCAB);

    /* Round-4 regressions:
       AddedToken-only multi-byte UTF-8 ByteFallback (`<0xC3>` + `<0xA9>` -> `"é"`) + `Lowercase`
       normalizer (`normalized=true`, lowering `<0xC3>` match key to `<0xc3>` while preserving
       raw key `<0xC3>` across `.ptok` v3 save & reload!) */
    const char *bf_added_multibyte_json =
      "{"
      "\"added_tokens\":["
        "{\"id\":2,\"content\":\"<0xC3>\",\"special\":false,\"normalized\":true},"
        "{\"id\":3,\"content\":\"<0xA9>\",\"special\":false,\"normalized\":true}"
      "],"
      "\"normalizer\":{\"type\":\"Lowercase\"},"
      "\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
      "\"decoder\":{\"type\":\"ByteFallback\"},"
      "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":true,"
        "\"vocab\":{\"<unk>\":0,\"a\":1,\"<0xC3>\":2},\"merges\":[]}"
      "}";
    ptok_vocab_t *v_bfm = NULL;
    assert(ptok_vocab_load_hf_json_mem(
             (const uint8_t *)bf_added_multibyte_json, strlen(bf_added_multibyte_json), &v_bfm) == PTOK_OK);
    uint8_t *bfm_img = NULL;
    size_t bfm_img_len = 0U;
    assert(ptok_vocab_save_image_mem(v_bfm, &bfm_img, &bfm_img_len) == PTOK_OK);
    ptok_vocab_t *v_bfm_rel = NULL;
    assert(ptok_vocab_from_image_borrowed(bfm_img, bfm_img_len, true, &v_bfm_rel) == PTOK_OK);
    const uint32_t ea_ids[2] = {2U, 3U};
    assert(ptok_decode_text(v_bfm_rel, ea_ids, 2U, dec_buf, sizeof(dec_buf), &dec_len) == PTOK_OK);
    assert(dec_len == 2U && dec_buf[0] == 0xC3U && dec_buf[1] == 0xA9U);
    ptok_vocab_free(v_bfm_rel);
    free(bfm_img);
    ptok_vocab_free(v_bfm);
  }
}

/* A `model` object without `type` follows HuggingFace `tokenizers` inference: `merges` selects BPE;
   `unk_token` + `continuing_subword_prefix` + `max_input_chars_per_word` selects WordPiece (the layout of
   `bert-base-uncased`); anything else is rejected instead of being read as BPE. */
static void test_hf_json_untyped_model_inference(void) {
#define UNTYPED_HEAD "{\"added_tokens\":[],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"WhitespaceSplit\"},\"decoder\":null,\"model\":{"
#define UNTYPED_VOCAB "\"vocab\":{\"[UNK]\":0,\"ab\":1,\"##c\":2,\"a\":3,\"b\":4,\"c\":5,\"##b\":6}"
  const char *text = "abc ab zz";
  uint32_t toks[16];
  size_t n = 0U;

  const char *wp_json[] = {
    UNTYPED_HEAD "\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100," UNTYPED_VOCAB "}}",
    UNTYPED_HEAD UNTYPED_VOCAB ",\"max_input_chars_per_word\":100,\"continuing_subword_prefix\":\"##\",\"unk_token\":\"[UNK]\"}}",
  };
  for (size_t i = 0U; i < sizeof(wp_json) / sizeof(wp_json[0]); i++) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)wp_json[i], strlen(wp_json[i]), &v) == PTOK_OK);
    assert(ptok_vocab_model_kind(v) == PTOK_MODEL_WORDPIECE);
    assert(ptok_encode_ordinary(v, (const uint8_t *)text, strlen(text), toks, 16U, &n) == PTOK_OK);
    assert(n == 4U && toks[0] == 1U && toks[1] == 2U && toks[2] == 1U && toks[3] == 0U);
    ptok_vocab_free(v);
  }

  const char *bpe_json[] = {
    UNTYPED_HEAD UNTYPED_VOCAB ",\"merges\":[]}}",
    UNTYPED_HEAD "\"merges\":[],\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100," UNTYPED_VOCAB "}}",
  };
  for (size_t i = 0U; i < sizeof(bpe_json) / sizeof(bpe_json[0]); i++) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)bpe_json[i], strlen(bpe_json[i]), &v) == PTOK_OK);
    assert(ptok_vocab_model_kind(v) == PTOK_MODEL_BPE_PAIRS);
    ptok_vocab_free(v);
  }

  const char *rejected_json[] = {
    UNTYPED_HEAD UNTYPED_VOCAB "}}",
    UNTYPED_HEAD "\"unk_token\":\"[UNK]\"," UNTYPED_VOCAB "}}",
    UNTYPED_HEAD "\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\"," UNTYPED_VOCAB "}}",
    UNTYPED_HEAD "\"unk_token\":\"[UNK]\",\"max_input_chars_per_word\":100," UNTYPED_VOCAB "}}",
    UNTYPED_HEAD "\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100," UNTYPED_VOCAB "}}",
    UNTYPED_HEAD "\"unk_token\":null,\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100," UNTYPED_VOCAB "}}",
    UNTYPED_HEAD "\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":null,\"max_input_chars_per_word\":100," UNTYPED_VOCAB "}}",
  };
  for (size_t i = 0U; i < sizeof(rejected_json) / sizeof(rejected_json[0]); i++) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)rejected_json[i], strlen(rejected_json[i]), &v) ==
           PTOK_ERR_CORRUPT_VOCAB);
    assert(v == NULL);
  }
#undef UNTYPED_HEAD
#undef UNTYPED_VOCAB
}

/* A small BERT WordPiece model for the chunked-path tests. `norm` is the normalizer object. */
#define BERT_EQ_VOCAB \
  "\"vocab\":{\"[UNK]\":0,\"a\":1,\"b\":2,\"ab\":3,\"##a\":4,\"##b\":5,\"c\":6,\"d\":7,\"##d\":8,\"9\":9," \
  "\"##9\":10,\"cd\":11,\"e\":12,\"##e\":13,\"\\u00e9\":14,\"\\u4e2d\":15,\"\\u6587\":16,\"!\":17,\"_\":18," \
  "\"#\":19,\"##c\":20,\"un\":21,\"##aff\":22,\"##able\":23,\"\\u00df\":24,\"i\":25,\"##\\u0307\":26," \
  "\"A\":27,\"##B\":28,\"B\":29,\"\\u00c9\":30,\"\\u8c48\":31,\"\\u3001\":32,\"##\\u0301\":33,\"E\":34," \
  "\"abc\":35,\"abcd\":36,\"abcde\":37,\"z\":38,\"abcdefgh\":39,\"##abcdefgh\":40,\"##cd\":41,\"##cde\":42," \
  "\"~\":43,\"f\":44,\"##f\":45,\"\\u304b\":46,\"##\\u304b\":47,\"\\u304b\\u306a\":48,\"##\\u306a\":49," \
  "\"\\u306a\":50,\"\\u03c9\":51,\"##\\u03c9\":52,\"\\u03c9a\":53,\"\\u304c\":54,\"\\u3002\":55," \
  "\"##\\u304b\\u306a\\u304b\":56,\"a\\u03c9\":57,\"\\u1112\":58,\"##\\u1161\":59,\"##\\u11ab\":60," \
  "\"##\\u11ad\":61,\"##\":62}"
#define BERT_EQ_JSON(norm) \
  "{\"added_tokens\":[{\"id\":0,\"content\":\"[UNK]\",\"special\":true}],\"normalizer\":" norm "," \
  "\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":false}," \
  "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\"," \
  "\"max_input_chars_per_word\":100," BERT_EQ_VOCAB "}}"
#define BERT_NORM(clean, chinese, strip, lower) \
  "{\"type\":\"BertNormalizer\",\"clean_text\":" clean ",\"handle_chinese_chars\":" chinese \
  ",\"strip_accents\":" strip ",\"lowercase\":" lower "}"

/* The BERT profile encodes raw text chunk by chunk through a cache when an encoder is supplied.
   The stateless API always takes the general path, so the two must agree on every input. */
static void test_bert_chunked_path_matches_general_path(void) {
  const char *configs[] = {
    BERT_EQ_JSON(BERT_NORM("true", "true", "null", "true")),
    BERT_EQ_JSON(BERT_NORM("true", "true", "false", "false")),
    BERT_EQ_JSON(BERT_NORM("false", "false", "false", "true")),
    BERT_EQ_JSON(BERT_NORM("true", "false", "true", "false")),
    /* Steps out of BertNormalizer order, and a step BertNormalizer never emits: the chunked path
       must stay off. */
    BERT_EQ_JSON("{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"NFD\"},{\"type\":\"Lowercase\"},{\"type\":\"StripAccents\"}]}"),
    BERT_EQ_JSON("{\"type\":\"NFKC\"}"),
  };
  /* 2: chunks also end at ideographs, 1: chunks end at ASCII separators only, 0: no chunking. */
  static const uint8_t want_chunk_mode[] = {2U, 2U, 1U, 1U, 0U, 0U};
  /* Fragments cover every byte class and the characters each normalizer step treats specially. */
  static const struct { const char *bytes; size_t len; } frags[] = {
    {"a", 1}, {"B", 1}, {"ab", 2}, {"Cd9", 3}, {"unaffable", 9}, {"zz", 2},
    {"A", 1}, {"Z", 1}, {"aaff", 4}, {"abcde", 5}, {"abcd9", 5}, {"f", 1}, {"~", 1},
    {" ", 1}, {"\t", 1}, {"\n", 1}, {"\r", 1}, {"\x0b", 1}, {"\x01", 1}, {"\x00", 1}, {"\x7f", 1},
    {"!", 1}, {"_", 1}, {"#", 1},
    {"\xc3\xa9", 2},         /* e with acute */
    {"\xc3\x89", 2},         /* E with acute */
    {"\xcc\x81", 2},         /* combining acute */
    {"\xc4\xb0", 2},         /* I with dot above: lower-cases to two code points */
    {"\xc3\x9f", 2},         /* sharp s */
    {"\xe4\xb8\xad", 3},     /* ideograph */
    {"\xef\xa4\x80", 3},     /* compatibility ideograph U+F900, decomposes to U+8C48 */
    {"\xe3\x80\x80", 3},     /* ideographic space */
    {"\xc2\xa0", 2},         /* no-break space */
    {"\xe3\x80\x81", 3},     /* ideographic comma */
    {"\xed\x95\x9c", 3},     /* Hangul syllable */
    {"\xf0\x9f\x9a\x80", 4}, /* emoji */
    {"\xff", 1},             /* not UTF-8 */
    {"\xe4\xb8", 2},         /* truncated sequence */
    {"\xe3\x81\x8b", 3},     /* hiragana ka: in the vocabulary, with and without ## */
    {"\xe3\x81\xaa", 3},     /* hiragana na */
    {"\xe3\x81\x8c", 3},     /* hiragana ga: NFD and accent stripping turn it into ka */
    {"\xce\xa9", 2},         /* capital omega: lower-cases to an entry */
    {"\xe3\x80\x82", 3},     /* ideographic full stop: punctuation */
    {"\xe3\x80\x8c", 3},     /* corner bracket: punctuation */
    {"\xe2\x80\x8b", 3},     /* zero-width space: format character */
    {"\xef\xac\x81", 3},     /* fi ligature: no canonical decomposition */
    {"\xce\xa3", 2},         /* capital sigma */
    {"\xed\x95\x9d", 3},     /* Hangul syllable next to the one above: NFD gives 9 bytes */
    {"\x80", 1},             /* continuation byte without a lead byte */
    /* Both sides of each range of ideographs (the chunk splitter decides them from the first two bytes),
       an overlong and a surrogate 3-byte sequence. */
    {"\xe3\x8f\xbf", 3},     /* U+33FF: not an ideograph */
    {"\xe3\x90\x80", 3},     /* U+3400: first of extension A */
    {"\xe4\xb6\xbf", 3},     /* U+4DBF: last of extension A */
    {"\xe4\xb7\x80", 3},     /* U+4DC0: hexagram, not an ideograph */
    {"\xe9\xbf\xbf", 3},     /* U+9FFF: last of the unified ideographs */
    {"\xea\x80\x80", 3},     /* U+A000: Yi syllable, not an ideograph */
    {"\xef\xa3\xbf", 3},     /* U+F8FF: private use */
    {"\xef\xab\xbf", 3},     /* U+FAFF: last compatibility ideograph */
    {"\xef\xac\x80", 3},     /* U+FB00: ff ligature */
    {"\xe0\x80\x80", 3},     /* overlong encoding of U+0000 */
    {"\xed\xa0\x80", 3},     /* encoded surrogate U+D800 */
  };
  enum { N_FRAGS = (int)(sizeof(frags) / sizeof(frags[0])), MAX_TEXT = 2100, MAX_TOKS = 600, N_EXTRA = 7 };
  uint8_t text[MAX_TEXT];
  static uint32_t want[MAX_TOKS];
  static uint32_t got[MAX_TOKS];

  for (size_t c = 0U; c < sizeof(configs) / sizeof(configs[0]); c++) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)configs[c], strlen(configs[c]), &v) == PTOK_OK);
    assert(ptok_vocab_model_kind(v) == PTOK_MODEL_WORDPIECE);
    ptok_encoder_t *enc = NULL;
    assert(ptok_encoder_create(v, &enc) == PTOK_OK);
    assert(enc->bert_chunk_mode == want_chunk_mode[c]);
    assert((enc->bert_chunk_cache != NULL) == (want_chunk_mode[c] != 0U));

    uint64_t rng = 0x9E3779B97F4A7C15ULL + (uint64_t)c;
    size_t n_cases = (size_t)N_FRAGS * (size_t)N_FRAGS * (size_t)N_FRAGS + 6000U + 8U + (size_t)N_EXTRA;
    for (size_t t = 0U; t < n_cases; t++) {
      size_t n = 0U;
      if (t < (size_t)N_FRAGS * (size_t)N_FRAGS * (size_t)N_FRAGS) {
        /* Every sequence of three fragments. */
        size_t idx = t;
        for (int k = 0; k < 3; k++) {
          memcpy(text + n, frags[idx % (size_t)N_FRAGS].bytes, frags[idx % (size_t)N_FRAGS].len);
          n += frags[idx % (size_t)N_FRAGS].len;
          idx /= (size_t)N_FRAGS;
        }
      } else if (t < (size_t)N_FRAGS * (size_t)N_FRAGS * (size_t)N_FRAGS + 6000U) {
        /* Random longer sequences. */
        rng ^= rng << 13U; rng ^= rng >> 7U; rng ^= rng << 17U;
        size_t count = 1U + (size_t)(rng % 40U);
        for (size_t k = 0U; k < count; k++) {
          rng ^= rng << 13U; rng ^= rng >> 7U; rng ^= rng << 17U;
          size_t f = (size_t)(rng % (uint64_t)N_FRAGS);
          memcpy(text + n, frags[f].bytes, frags[f].len);
          n += frags[f].len;
        }
      } else if (t < (size_t)N_FRAGS * (size_t)N_FRAGS * (size_t)N_FRAGS + 6000U + 8U) {
        /* One word at each size limit: cache key widths 16 and 128 bytes, and token counts around
           the small slot (10), the wide slot (64), and the per-word character limit (100). */
        static const size_t word_lens[8] = {10U, 11U, 16U, 17U, 64U, 65U, 100U, 101U};
        n = word_lens[t - ((size_t)N_FRAGS * (size_t)N_FRAGS * (size_t)N_FRAGS + 6000U)];
        memset(text, 'a', n);
      } else {
        /* Limits of the non-ASCII chunk path, which takes chunks of up to 128 bytes: a word of 55
           two-byte letters (110 bytes, under the character limit but over it in bytes), words of 100
           and 101 characters ("a" repeated, then omega), an ASCII word of 127 letters kept in a
           non-ASCII chunk by a control character, and a 2,000-byte chunk for the general path. */
        size_t e = t - ((size_t)N_FRAGS * (size_t)N_FRAGS * (size_t)N_FRAGS + 6000U + 8U);
        if (e == 0U || e == 6U) {
          size_t count = e == 0U ? 55U : 1000U;
          for (size_t k = 0U; k < count; k++) {
            text[n++] = 0xCFU;
            text[n++] = 0x89U;
          }
        } else if (e == 1U || e == 2U) {
          n = e == 1U ? 99U : 100U;
          memset(text, 'a', n);
          text[n++] = 0xCFU;
          text[n++] = 0x89U;
        } else if (e == 3U) {
          memset(text, 'a', 127U);
          n = 127U;
          text[n++] = 0x01U;
        } else if (e == 4U) {
          text[n++] = 0x01U;
          memset(text + n, 'a', 127U);
          n += 127U;
        } else {
          /* Both Hangul syllables twice, so the second use of each reads its memo entry back. */
          static const uint8_t hangul[12] = {0xED, 0x95, 0x9C, 0xED, 0x95, 0x9D, 0xED, 0x95, 0x9C, 0xED, 0x95, 0x9D};
          memcpy(text, hangul, sizeof(hangul));
          n = sizeof(hangul);
        }
      }
      assert(n <= (size_t)MAX_TEXT);

      size_t want_n = 0U;
      assert(ptok_encode_ordinary(v, text, n, want, (size_t)MAX_TOKS, &want_n) == PTOK_OK);
      assert(want_n <= (size_t)MAX_TOKS);

      /* The encoder reads the text from an allocation of exactly its size, so that a sanitizer
         build reports any read past the end of the input. */
      uint8_t *exact = (uint8_t *)malloc(n > 0U ? n : 1U);
      assert(exact != NULL);
      memcpy(exact, text, n);

      /* First call may fill the cache, the second reads it, and the third runs after a clear. */
      for (int pass = 0; pass < 3; pass++) {
        if (pass == 2 && (t % 7U) == 0U) {
          ptok_encoder_clear_cache(enc);
        }
        size_t got_n = 0U;
        memset(got, 0xA5, sizeof(got));
        assert(ptok_encode_ordinary_reuse(enc, exact, n, got, (size_t)MAX_TOKS, &got_n) == PTOK_OK);
        assert(got_n == want_n);
        assert(memcmp(got, want, want_n * sizeof(uint32_t)) == 0);
      }

      /* Counting without a buffer, and every buffer size around the point where the encoder
         stops writing without per-token bounds checks, give the outcome of the general path:
         the same status and count, and the same tokens whenever the buffer is large enough. */
      size_t count_only = 0U;
      ptok_status_t st_count = ptok_encode_ordinary_reuse(enc, exact, n, NULL, 0U, &count_only);
      free(exact);
      assert(count_only == want_n);
      assert(st_count == (want_n == 0U ? PTOK_OK : PTOK_ERR_BUFFER_TOO_SMALL));
      if ((t % 5U) == 0U || t >= (size_t)N_FRAGS * (size_t)N_FRAGS * (size_t)N_FRAGS) {
        for (size_t cap = want_n > 0U ? want_n - 1U : 0U; cap <= n + 12U && cap <= (size_t)MAX_TOKS; cap++) {
          size_t cap_want = 0U, cap_got = 0U;
          ptok_status_t st_want = ptok_encode_ordinary(v, text, n, want, cap, &cap_want);
          memset(got, 0xA5, sizeof(got));
          ptok_status_t st_got = ptok_encode_ordinary_reuse(enc, text, n, got, cap, &cap_got);
          assert(st_want == st_got && cap_want == cap_got);
          if (st_want == PTOK_OK) {
            assert(memcmp(got, want, cap_want * sizeof(uint32_t)) == 0);
          }
          /* Nothing is written past the end of the buffer. */
          assert(cap >= (size_t)MAX_TOKS || got[cap] == 0xA5A5A5A5U);
        }
        assert(ptok_encode_ordinary(v, text, n, want, (size_t)MAX_TOKS, &want_n) == PTOK_OK);
      }
    }
    ptok_encoder_free(enc);
    ptok_vocab_free(v);
  }
}

/* Slot of the small cache tier that holds `key` in the encoder's current generation, or NULL. */
static ptok_bert_chunk_slot_t *bert_small_slot(ptok_encoder_t *enc, const char *key) {
  size_t len = strlen(key);
  uint64_t words[2] = {0ULL, 0ULL};
  assert(len <= sizeof(words));
  memcpy(words, key, len);
  for (size_t i = 0U; i < (size_t)PTOK_BERT_CHUNK_CACHE_CAP; i++) {
    ptok_bert_chunk_slot_t *slot = &enc->bert_chunk_cache[i];
    if (slot->gen == enc->cache_gen && (size_t)slot->key_len == len &&
        slot->key[0] == words[0] && slot->key[1] == words[1]) {
      return slot;
    }
  }
  return NULL;
}

/* Slot of the wide cache tier that holds a key of `len` bytes starting like `key`, or NULL. */
static ptok_piece_cache_slot_t *bert_wide_slot(ptok_encoder_t *enc, const uint8_t *key, size_t len) {
  for (size_t i = 0U; i < (size_t)PTOK_BERT_WIDE_CACHE_CAP; i++) {
    ptok_piece_cache_slot_t *slot = &enc->bert_wide_cache[i];
    if (slot->gen == enc->cache_gen && (size_t)slot->key_len == len &&
        memcmp(slot->key, key, len < sizeof(slot->key) ? len : sizeof(slot->key)) == 0) {
      return slot;
    }
  }
  return NULL;
}

static size_t bert_small_live(const ptok_encoder_t *enc) {
  size_t live = 0U;
  for (size_t i = 0U; i < (size_t)PTOK_BERT_CHUNK_CACHE_CAP; i++) {
    live += (enc->bert_chunk_cache[i].gen == enc->cache_gen) ? 1U : 0U;
  }
  return live;
}

static size_t bert_encode_str(ptok_encoder_t *enc, const uint8_t *text, size_t len, uint32_t *out, size_t cap) {
  size_t n = 0U;
  assert(ptok_encode_ordinary_reuse(enc, text, len, out, cap, &n) == PTOK_OK);
  return n;
}

/* Every 3-byte sequence (lead 0xE0..0xEF, two continuation bytes, overlong and surrogate forms included)
   between two letters. The tokens are those of the general path either way, since the encoder of a chunk splits
   ideographs itself; the chunk boundaries show in the cache: "a" is a chunk of its own exactly when the sequence
   decodes to an ideograph (`ptok_is_bert_cjk_cp`), which the chunk splitter decides from its first two bytes. */
static void test_bert_chunk_split_every_3_byte_sequence(void) {
  const char *json = BERT_EQ_JSON(BERT_NORM("true", "true", "null", "true"));
  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, strlen(json), &v) == PTOK_OK);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  assert(enc->bert_chunk_mode == 2U);
  size_t n_ideographs = 0U;
  for (uint32_t code = 0U; code < 16U * 64U * 64U; code++) {
    uint8_t text[5] = {'a', 0U, 0U, 0U, 'b'};
    text[1] = (uint8_t)(0xE0U | (code >> 12U));
    text[2] = (uint8_t)(0x80U | ((code >> 6U) & 0x3FU));
    text[3] = (uint8_t)(0x80U | (code & 0x3FU));
    uint32_t cp = 0U;
    bool ideograph = PtokWire_utf8_decode_step(text + 1, 3U, 0U, &cp) == 3U && ptok_is_bert_cjk_cp(cp);
    n_ideographs += ideograph ? 1U : 0U;
    uint32_t want[16], got[16];
    size_t want_n = 0U;
    assert(ptok_encode_ordinary(v, text, sizeof(text), want, 16U, &want_n) == PTOK_OK);
    ptok_encoder_clear_cache(enc);
    size_t got_n = bert_encode_str(enc, text, sizeof(text), got, 16U);
    assert(got_n == want_n && memcmp(got, want, want_n * sizeof(uint32_t)) == 0);
    assert((bert_small_slot(enc, "a") != NULL) == ideograph);
  }
  assert(n_ideographs == 0x19C0U + 0x5200U + 0x200U); /* 3400-4DBF, 4E00-9FFF, F900-FAFF */
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

/* The WordPiece table by code point: for each BMP character, as the start of a word and after the "##" prefix,
   the token that is exactly that character (or none), and whether a longer entry starts with it. Both are
   recomputed here from the vocabulary: the token by the hash lookup the matcher would make, the flag by scanning
   every entry. */
static void test_bert_wordpiece_char_table(void) {
  const char *json = BERT_EQ_JSON(BERT_NORM("true", "true", "null", "true"));
  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, strlen(json), &v) == PTOK_OK);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  uint32_t out[8];
  assert(bert_encode_str(enc, (const uint8_t *)"ab", 2U, out, 8U) == 1U);
  assert(enc->bert_wp_cp == NULL); /* built on the first word with a non-ASCII byte */
  const uint8_t ka[3] = {0xE3U, 0x81U, 0x8BU};
  assert(bert_encode_str(enc, ka, 3U, out, 8U) == 1U && out[0] == 46U);
  assert(enc->bert_wp_cp != NULL);
  size_t n_single = 0U, n_longer = 0U;
  for (uint32_t cp = 0U; cp < 0x10000U; cp++) {
    if (cp >= 0xD800U && cp <= 0xDFFFU) {
      continue;
    }
    uint8_t key[2 + 3] = {'#', '#'};
    size_t clen = cp < 0x80U ? 1U : cp < 0x800U ? 2U : 3U;
    uint8_t *c = key + 2;
    if (clen == 1U) {
      c[0] = (uint8_t)cp;
    } else if (clen == 2U) {
      c[0] = (uint8_t)(0xC0U | (cp >> 6U));
      c[1] = (uint8_t)(0x80U | (cp & 0x3FU));
    } else {
      c[0] = (uint8_t)(0xE0U | (cp >> 12U));
      c[1] = (uint8_t)(0x80U | ((cp >> 6U) & 0x3FU));
      c[2] = (uint8_t)(0x80U | (cp & 0x3FU));
    }
    for (int cont = 0; cont < 2; cont++) {
      const uint8_t *k = cont ? key : c;
      size_t klen = cont ? clen + 2U : clen;
      uint32_t single = ptok_vocab_lookup_surface_prehashed(v, k, klen, ptok_hash_bytes32(k, klen));
      bool longer = false;
      for (uint32_t i = 0U; i < v->hash_cap; i++) {
        const ptok_hash_slot_t *slot = &v->hash_slots[i];
        if (slot->rank != PTOK_RANK_NONE && (size_t)slot->len > klen && memcmp(v->blob + slot->off, k, klen) == 0) {
          longer = true;
        }
      }
      uint32_t want = (longer ? PTOK_BERT_WP_LONGER : 0U) | (single == PTOK_RANK_NONE ? 0U : single + 1U);
      uint32_t got = cont ? enc->bert_wp_cp->cont[cp] : enc->bert_wp_cp->init[cp];
      assert(got == want);
      n_single += single != PTOK_RANK_NONE ? 1U : 0U;
      n_longer += longer ? 1U : 0U;
    }
  }
  /* The fixture has single characters in both forms, and longer entries after "ka" and "omega". */
  assert(n_single >= 30U && n_longer >= 5U);
  assert((enc->bert_wp_cp->init[0x304BU] & PTOK_BERT_WP_LONGER) != 0U && (enc->bert_wp_cp->init[0x304BU] & ~PTOK_BERT_WP_LONGER) == 47U);
  assert(enc->bert_wp_cp->init[0x306AU] == 51U && enc->bert_wp_cp->cont[0x306AU] == 50U);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

/* An ideograph is a chunk of one token, kept in a table by code point. The checks look at the table: an entry
   is written on first use, read back afterwards (a marker planted in it comes out), and ignored after a cache
   clear, including the one that wraps the generation counter around. */
static void test_bert_ideograph_table(void) {
  const char *json = BERT_EQ_JSON(BERT_NORM("true", "true", "null", "true"));
  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, strlen(json), &v) == PTOK_OK);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  assert(enc->bert_chunk_mode == 2U);
  enum { CAP = 16, MARK = 7 };
  uint32_t out[CAP];
  assert(bert_encode_str(enc, (const uint8_t *)"ab", 2U, out, CAP) == 1U);
  assert(enc->bert_ideo == NULL); /* allocated on the first ideograph */

  const uint8_t zhong_wen[6] = {0xE4U, 0xB8U, 0xADU, 0xE6U, 0x96U, 0x87U}; /* U+4E2D U+6587 */
  assert(bert_encode_str(enc, zhong_wen, 6U, out, CAP) == 2U && out[0] == 15U && out[1] == 16U);
  assert(enc->bert_ideo != NULL);
  assert(enc->bert_ideo[0x4E2DU].gen == enc->cache_gen && enc->bert_ideo[0x4E2DU].tok == 15U);
  assert(enc->bert_ideo[0x6587U].gen == enc->cache_gen && enc->bert_ideo[0x6587U].tok == 16U);
  enc->bert_ideo[0x4E2DU].tok = MARK;
  const uint8_t a_zhong_b[5] = {'a', 0xE4U, 0xB8U, 0xADU, 'b'};
  assert(bert_encode_str(enc, a_zhong_b, 5U, out, CAP) == 3U && out[0] == 1U && out[1] == MARK && out[2] == 2U);
  assert(bert_encode_str(enc, a_zhong_b, 5U, out, 3U) == 3U && out[1] == MARK); /* exact buffer */

  /* A compatibility ideograph normalizes to another one; an ideograph outside the vocabulary is [UNK]. */
  const uint8_t f900[3] = {0xEFU, 0xA4U, 0x80U};
  assert(bert_encode_str(enc, f900, 3U, out, CAP) == 1U && out[0] == 31U);
  assert(enc->bert_ideo[0xF900U].gen == enc->cache_gen && enc->bert_ideo[0xF900U].tok == 31U);
  const uint8_t yi[3] = {0xE4U, 0xB8U, 0x80U}; /* U+4E00 */
  assert(bert_encode_str(enc, yi, 3U, out, CAP) == 1U && out[0] == 0U);
  assert(enc->bert_ideo[0x4E00U].gen == enc->cache_gen && enc->bert_ideo[0x4E00U].tok == 0U);

  /* A clear makes the entries stale. */
  ptok_encoder_clear_cache(enc);
  assert(bert_encode_str(enc, zhong_wen, 3U, out, CAP) == 1U && out[0] == 15U);
  assert(enc->bert_ideo[0x4E2DU].tok == 15U);

  /* The clear that wraps the generation around resets the table, so an entry of the new first generation
     planted before it is not read. */
  enc->cache_gen = 0xFFFFFFFFU;
  enc->bert_ideo[0x4E2DU].gen = 1U;
  enc->bert_ideo[0x4E2DU].tok = MARK;
  ptok_encoder_clear_cache(enc);
  assert(enc->cache_gen == 1U);
  assert(bert_encode_str(enc, zhong_wen, 3U, out, CAP) == 1U && out[0] == 15U);
  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}

/* The chunk cache is invisible in the token output, so these checks look at the cache itself:
   which tier an entry lands in, and that a later call really reads the stored tokens (a stored
   token is overwritten with a marker value, which must then come back). */
static void test_bert_chunk_cache_tiers_and_reuse(void) {
  const char *json = BERT_EQ_JSON(BERT_NORM("true", "true", "null", "true"));
  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, strlen(json), &v) == PTOK_OK);
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  assert(enc->bert_chunk_mode == 2U && enc->bert_chunk_cache != NULL && enc->bert_wide_cache != NULL);
  assert(bert_small_live(enc) == 0U);
  enum { CAP = 400, MARK = 7 };
  uint32_t out[CAP];
  uint8_t word[200];

  /* A short word lands in the small tier, and the next call reads it from there on both the
     bounds-check-free write path (roomy buffer) and the checked one (exact buffer). */
  assert(bert_encode_str(enc, (const uint8_t *)"ab", 2U, out, CAP) == 1U && out[0] == 3U);
  ptok_bert_chunk_slot_t *small = bert_small_slot(enc, "ab");
  assert(small != NULL && small->n_toks == 1U && small->toks[0] == 3U);
  assert(bert_small_live(enc) == 1U);
  small->toks[0] = MARK;
  assert(bert_encode_str(enc, (const uint8_t *)"ab ab", 5U, out, CAP) == 2U && out[0] == MARK && out[1] == MARK);
  assert(bert_encode_str(enc, (const uint8_t *)"ab ab", 5U, out, 2U) == 2U && out[0] == MARK && out[1] == MARK);

  /* A stale first slot must not hide a live match in the second slot. */
  assert((small - enc->bert_chunk_cache) % 2 == 0);
  small[1] = small[0];
  small[1].toks[0] = MARK + 1U;
  assert(bert_encode_str(enc, (const uint8_t *)"ab", 2U, out, CAP) == 1U && out[0] == MARK);
  small[0].gen = 0U;
  assert(bert_encode_str(enc, (const uint8_t *)"ab", 2U, out, CAP) == 1U && out[0] == MARK + 1U);
  assert(bert_encode_str(enc, (const uint8_t *)"ab", 2U, out, 1U) == 1U && out[0] == MARK + 1U);

  /* Clearing the cache drops the entry: the word is encoded again. */
  ptok_encoder_clear_cache(enc);
  assert(bert_small_slot(enc, "ab") == NULL && bert_small_live(enc) == 0U);
  assert(bert_encode_str(enc, (const uint8_t *)"ab", 2U, out, CAP) == 1U && out[0] == 3U);

  /* Key length: 16 bytes fit the small tier, 17 go to the wide tier only. The first call uses an
     exact buffer, so the entry is stored by the bounds-checked path. */
  const char *key16 = "abcdefghabcdefgh";
  assert(bert_encode_str(enc, (const uint8_t *)key16, 16U, out, 2U) == 2U && out[0] == 39U && out[1] == 40U);
  assert(bert_small_slot(enc, key16) != NULL && bert_wide_slot(enc, (const uint8_t *)key16, 16U) == NULL);
  ptok_encoder_clear_cache(enc);
  assert(bert_encode_str(enc, (const uint8_t *)key16, 16U, out, CAP) == 2U && out[0] == 39U && out[1] == 40U);
  small = bert_small_slot(enc, key16);
  assert(small != NULL && small->n_toks == 2U && bert_wide_slot(enc, (const uint8_t *)key16, 16U) == NULL);
  small->toks[1] = MARK;
  assert(bert_encode_str(enc, (const uint8_t *)key16, 16U, out, CAP) == 2U && out[1] == MARK);
  size_t live_before = bert_small_live(enc);
  const uint8_t *key17 = (const uint8_t *)"abcdefghabcdefgha";
  assert(bert_encode_str(enc, key17, 17U, out, CAP) == 3U && out[2] == 4U);
  ptok_piece_cache_slot_t *wide = bert_wide_slot(enc, key17, 17U);
  assert(wide != NULL && wide->n_toks == 3U && bert_small_live(enc) == live_before);
  wide->toks[2] = MARK;
  assert(bert_encode_str(enc, key17, 17U, out, CAP) == 3U && out[2] == MARK);
  assert(bert_encode_str(enc, key17, 17U, out, 3U) == 3U && out[2] == MARK);

  /* Token count: 10 tokens fit a small slot; 11 leave a marker there and go to the wide tier. */
  memset(word, 'a', sizeof(word));
  assert(bert_encode_str(enc, word, 10U, out, CAP) == 10U);
  small = bert_small_slot(enc, "aaaaaaaaaa");
  assert(small != NULL && small->n_toks == 10U && small->toks[0] == 1U && small->toks[9] == 4U);
  assert(bert_wide_slot(enc, word, 10U) == NULL);
  small->toks[9] = MARK;
  assert(bert_encode_str(enc, word, 10U, out, CAP) == 10U && out[9] == MARK);
  assert(bert_encode_str(enc, word, 11U, out, CAP) == 11U && out[10] == 4U);
  small = bert_small_slot(enc, "aaaaaaaaaaa");
  wide = bert_wide_slot(enc, word, 11U);
  assert(small != NULL && small->n_toks == PTOK_BERT_CHUNK_IN_WIDE && wide != NULL && wide->n_toks == 11U);
  wide->toks[10] = MARK;
  assert(bert_encode_str(enc, word, 11U, out, CAP) == 11U && out[10] == MARK);
  assert(bert_encode_str(enc, word, 11U, out, 11U) == 11U && out[10] == MARK);

  /* The wide tier holds at most 64 tokens and 128 key bytes; anything larger is not cached. */
  assert(bert_encode_str(enc, word, 64U, out, CAP) == 64U);
  wide = bert_wide_slot(enc, word, 64U);
  assert(wide != NULL && wide->n_toks == 64U);
  wide->toks[63] = MARK;
  assert(bert_encode_str(enc, word, 64U, out, CAP) == 64U && out[63] == MARK);
  assert(bert_encode_str(enc, word, 65U, out, CAP) == 65U && bert_wide_slot(enc, word, 65U) == NULL);
  for (size_t i = 0U; i < sizeof(word); i++) {
    word[i] = (uint8_t)("abcdefgh"[i % 8U]);
  }
  /* A word over the model's 100-character limit is one unknown token. */
  assert(bert_encode_str(enc, word, 128U, out, CAP) == 1U && out[0] == 0U);
  wide = bert_wide_slot(enc, word, 128U);
  assert(wide != NULL && wide->n_toks == 1U);
  wide->toks[0] = MARK;
  assert(bert_encode_str(enc, word, 128U, out, CAP) == 1U && out[0] == MARK);
  assert(bert_encode_str(enc, word, 129U, out, CAP) == 1U && out[0] == 0U);
  assert(bert_wide_slot(enc, word, 129U) == NULL);

  /* Text split by a special token: a span can start after an earlier span has already filled
     or overflowed the buffer. Every buffer size gives the outcome of the stateless path and
     nothing is written past the buffer. */
  ptok_special_bitset_opts_t allow_all;
  memset(&allow_all, 0, sizeof(allow_all));
  allow_all.special_mode = PTOK_SPECIAL_ALLOW_ALL;
  const uint8_t *spans = (const uint8_t *)"ab cd9 [UNK] ab ! unaffable [UNK] abcde ab";
  size_t spans_len = strlen((const char *)spans);
  uint32_t spans_want[CAP];
  size_t spans_n = 0U;
  assert(ptok_encode_bitset(v, spans, spans_len, &allow_all, spans_want, CAP, &spans_n, NULL) == PTOK_OK);
  assert(spans_n > 6U);
  for (size_t cap = 1U; cap <= spans_len + 16U; cap++) {
    uint32_t tmp_want[CAP];
    size_t n_want = 0U, n_got = 0U;
    ptok_status_t st_want = ptok_encode_bitset(v, spans, spans_len, &allow_all, tmp_want, cap, &n_want, NULL);
    memset(out, 0xA5, sizeof(out));
    ptok_status_t st_got = ptok_encode_bitset_reuse(enc, spans, spans_len, &allow_all, out, cap, &n_got, NULL);
    assert(st_want == st_got && n_want == n_got);
    assert(st_want != PTOK_OK || memcmp(out, spans_want, spans_n * sizeof(uint32_t)) == 0);
    assert(out[cap] == 0xA5A5A5A5U);
  }

  /* Two chunks that share a set both stay cached: the older one moves to the second slot. */
  ptok_encoder_clear_cache(enc);
  static const char *singles[12] = {"a", "b", "c", "d", "e", "ab", "cd", "un", "i", "9", "z", "f"};
  for (size_t i = 0U; i < 12U; i++) {
    assert(bert_encode_str(enc, (const uint8_t *)singles[i], strlen(singles[i]), out, CAP) == 1U);
    assert(bert_small_slot(enc, singles[i]) != NULL);
  }
  assert(bert_small_live(enc) == ((size_t)PTOK_BERT_CHUNK_CACHE_CAP < 12U ? (size_t)PTOK_BERT_CHUNK_CACHE_CAP : 12U));
  /* Every entry still cached is read back, whichever slot of its set it is in. */
  for (size_t i = 0U; i < 12U; i++) {
    ptok_bert_chunk_slot_t *slot = bert_small_slot(enc, singles[i]);
    if (slot != NULL) {
      uint32_t real = slot->toks[0];
      slot->toks[0] = MARK + 100U;
      assert(bert_encode_str(enc, (const uint8_t *)singles[i], strlen(singles[i]), out, CAP) == 1U);
      assert(out[0] == MARK + 100U);
      slot->toks[0] = real;
    }
  }

  ptok_encoder_free(enc);
  ptok_vocab_free(v);
}
#undef BERT_EQ_VOCAB
#undef BERT_EQ_JSON
#undef BERT_NORM

/* A `Prepend` normalizer runs on every segment that a special token splits off, as in
   Hugging Face `tokenizers`; Metaspace `prepend_scheme: first` only at offset 0 of the input. */
static void test_prefix_rules_after_special_tokens(void) {
#define PFX_JSON(norm, pre) \
  "{\"added_tokens\":[{\"id\":1,\"content\":\"<s>\",\"special\":true,\"normalized\":false}]," \
  "\"normalizer\":" norm ",\"pre_tokenizer\":" pre ",\"decoder\":null,\"model\":{\"type\":\"BPE\"," \
  "\"unk_token\":\"<unk>\",\"fuse_unk\":true,\"vocab\":{\"<unk>\":0,\"<s>\":1,\"\\u2581\":2,\"a\":3,\"\\u2581a\":4}," \
  "\"merges\":[\"\\u2581 a\"]}}"
  const char *prepend = PFX_JSON(
    "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\",\"prepend\":\"\\u2581\"},"
    "{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\\u2581\"}]}", "null");
  const char *first = PFX_JSON(
    "null", "{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"first\",\"split\":false}");
  static const struct { const char *text; uint32_t prepend_want[4]; size_t prepend_n; uint32_t first_want[4]; size_t first_n; } cases[] = {
    {"a", {4}, 1, {4}, 1},
    {"<s>a", {1, 4}, 2, {1, 3}, 2},
    {"a<s>a", {4, 1, 4}, 3, {4, 1, 3}, 3},
    {"<s> a", {1, 2, 4}, 3, {1, 4}, 2},
    {"a<s><s>a", {4, 1, 1, 4}, 4, {4, 1, 1, 3}, 4},
  };
  ptok_special_bitset_opts_t allow_all;
  memset(&allow_all, 0, sizeof(allow_all));
  allow_all.special_mode = PTOK_SPECIAL_ALLOW_ALL;
  for (int which = 0; which < 2; which++) {
    const char *json = which == 0 ? prepend : first;
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, strlen(json), &v) == PTOK_OK);
    ptok_encoder_t *enc = NULL;
    assert(ptok_encoder_create(v, &enc) == PTOK_OK);
    for (size_t c = 0U; c < sizeof(cases) / sizeof(cases[0]); c++) {
      const uint32_t *want = which == 0 ? cases[c].prepend_want : cases[c].first_want;
      size_t want_n = which == 0 ? cases[c].prepend_n : cases[c].first_n;
      uint32_t got[8];
      size_t n = 0U;
      const uint8_t *t = (const uint8_t *)cases[c].text;
      assert(ptok_encode_bitset(v, t, strlen(cases[c].text), &allow_all, got, 8U, &n, NULL) == PTOK_OK);
      assert(n == want_n && memcmp(got, want, n * sizeof(uint32_t)) == 0);
      n = 0U;
      assert(ptok_encode_bitset_reuse(enc, t, strlen(cases[c].text), &allow_all, got, 8U, &n, NULL) == PTOK_OK);
      assert(n == want_n && memcmp(got, want, n * sizeof(uint32_t)) == 0);
    }
    ptok_encoder_free(enc);
    ptok_vocab_free(v);
  }
#undef PFX_JSON
}

/* The prefix rules around non-special added tokens, matched before (`normalized: false`) or after
   (`normalized: true`) normalization. Expected IDs come from `tokenizers` 0.23.3. With a `Prepend`
   normalizer, `tokenizers` matches a normalized added token against its own normalized form
   ("\u2581<x>"), so it is found only where the normalized text has that prefix. */
static void test_prefix_rules_around_added_tokens(void) {
#define PFXA_JSON(norm, pre, x_norm) \
  "{\"added_tokens\":[{\"id\":1,\"content\":\"<s>\",\"special\":true,\"normalized\":false}," \
  "{\"id\":5,\"content\":\"<x>\",\"special\":false,\"normalized\":" x_norm "}]," \
  "\"normalizer\":" norm ",\"pre_tokenizer\":" pre ",\"decoder\":null,\"model\":{\"type\":\"BPE\"," \
  "\"unk_token\":\"<unk>\",\"fuse_unk\":true,\"vocab\":{\"<unk>\":0,\"<s>\":1,\"\\u2581\":2,\"a\":3,\"\\u2581a\":4}," \
  "\"merges\":[\"\\u2581 a\"]}}"
#define PFXA_PREPEND \
  "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\",\"prepend\":\"\\u2581\"}," \
  "{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\\u2581\"}]}"
#define PFXA_META(scheme) \
  "{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"" scheme "\",\"split\":false}"
  static const char *const configs[6] = {
    PFXA_JSON(PFXA_PREPEND, "null", "true"),
    PFXA_JSON(PFXA_PREPEND, "null", "false"),
    PFXA_JSON("null", PFXA_META("first"), "true"),
    PFXA_JSON("null", PFXA_META("first"), "false"),
    PFXA_JSON("null", PFXA_META("always"), "true"),
    PFXA_JSON("null", PFXA_META("always"), "false"),
  };
  static const char *const texts[7] = {"a", "<x>a", "a<x>a", "<x> a", "a<x><x>a", "<s>a<x>a", "a <x>a"};
  static const struct { uint32_t ids[4]; size_t n; } want[6][7] = {
    {{{4}, 1}, {{5, 3}, 2}, {{4, 0, 3}, 3}, {{5, 4}, 2}, {{4, 0, 3}, 3}, {{1, 4, 0, 3}, 4}, {{4, 5, 3}, 3}},
    {{{4}, 1}, {{5, 4}, 2}, {{4, 5, 4}, 3}, {{5, 2, 4}, 3}, {{4, 5, 5, 4}, 4}, {{1, 4, 5, 4}, 4}, {{4, 2, 5, 4}, 4}},
    {{{4}, 1}, {{5, 3}, 2}, {{4, 5, 3}, 3}, {{5, 4}, 2}, {{4, 5, 5, 3}, 4}, {{1, 3, 5, 3}, 4}, {{4, 2, 5, 3}, 4}},
    {{{4}, 1}, {{5, 3}, 2}, {{4, 5, 3}, 3}, {{5, 4}, 2}, {{4, 5, 5, 3}, 4}, {{1, 3, 5, 3}, 4}, {{4, 2, 5, 3}, 4}},
    {{{4}, 1}, {{5, 4}, 2}, {{4, 5, 4}, 3}, {{5, 4}, 2}, {{4, 5, 5, 4}, 4}, {{1, 4, 5, 4}, 4}, {{4, 2, 5, 4}, 4}},
    {{{4}, 1}, {{5, 4}, 2}, {{4, 5, 4}, 3}, {{5, 4}, 2}, {{4, 5, 5, 4}, 4}, {{1, 4, 5, 4}, 4}, {{4, 2, 5, 4}, 4}},
  };
  ptok_special_bitset_opts_t allow_all;
  memset(&allow_all, 0, sizeof(allow_all));
  allow_all.special_mode = PTOK_SPECIAL_ALLOW_ALL;
  for (size_t c = 0U; c < 6U; c++) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)configs[c], strlen(configs[c]), &v) == PTOK_OK);
    ptok_encoder_t *enc = NULL;
    assert(ptok_encoder_create(v, &enc) == PTOK_OK);
    for (size_t t = 0U; t < 7U; t++) {
      uint32_t got[8];
      size_t n = 0U;
      const uint8_t *txt = (const uint8_t *)texts[t];
      assert(ptok_encode_bitset(v, txt, strlen(texts[t]), &allow_all, got, 8U, &n, NULL) == PTOK_OK);
      if (n != want[c][t].n || memcmp(got, want[c][t].ids, n * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "prefix/added config %zu text %zu: got", c, t);
        for (size_t i = 0U; i < n; i++) fprintf(stderr, " %u", got[i]);
        fprintf(stderr, "\n");
      }
      assert(n == want[c][t].n && memcmp(got, want[c][t].ids, n * sizeof(uint32_t)) == 0);
      n = 0U;
      assert(ptok_encode_bitset_reuse(enc, txt, strlen(texts[t]), &allow_all, got, 8U, &n, NULL) == PTOK_OK);
      assert(n == want[c][t].n && memcmp(got, want[c][t].ids, n * sizeof(uint32_t)) == 0);
      /* Without special tokens, the ordinary entry points split at the added tokens themselves. */
      if (strstr(texts[t], "<s>") == NULL) {
        n = 0U;
        assert(ptok_encode_ordinary(v, txt, strlen(texts[t]), got, 8U, &n) == PTOK_OK);
        assert(n == want[c][t].n && memcmp(got, want[c][t].ids, n * sizeof(uint32_t)) == 0);
        n = 0U;
        assert(ptok_encode_ordinary_reuse(enc, txt, strlen(texts[t]), got, 8U, &n) == PTOK_OK);
        assert(n == want[c][t].n && memcmp(got, want[c][t].ids, n * sizeof(uint32_t)) == 0);
      }
    }
    ptok_encoder_free(enc);
    ptok_vocab_free(v);
  }
  /* Parallel encoding splits long text into chunks; only the first chunk starts the input, so the
     prefix rules must match the one-thread result. Parallel encoding needs at least 64 KiB, a
     splitting pre-tokenizer, and no non-special added tokens, and repeated text takes another path,
     so the text is pseudo-random. */
  {
#define PAR_JSON(scheme) \
  "{\"added_tokens\":[{\"id\":1,\"content\":\"<s>\",\"special\":true,\"normalized\":false}]," \
  "\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\"," \
  "\"prepend_scheme\":\"" scheme "\",\"split\":true},\"decoder\":null,\"model\":{\"type\":\"BPE\"," \
  "\"unk_token\":\"<unk>\",\"fuse_unk\":true,\"vocab\":{\"<unk>\":0,\"<s>\":1,\"\\u2581\":2,\"a\":3," \
  "\"\\u2581a\":4,\"\\n\":5},\"merges\":[\"\\u2581 a\"]}}"
    static const char *const par_configs[2] = {PAR_JSON("first"), PAR_JSON("always")};
#undef PAR_JSON
    enum { PAR_LEN = 90000 };
    static uint8_t par_text[PAR_LEN];
    static uint32_t par_want[PAR_LEN + 8];
    static uint32_t par_got[PAR_LEN + 8];
    uint64_t rng = 0x2545F4914F6CDD1DULL;
    for (size_t i = 0U; i < PAR_LEN; i++) {
      rng ^= rng << 13U; rng ^= rng >> 7U; rng ^= rng << 17U;
      uint64_t r = rng % 16U;
      par_text[i] = r < 11U ? (uint8_t)'a' : r < 14U ? (uint8_t)' ' : (uint8_t)'\n';
    }
    for (size_t c = 0U; c < 2U; c++) {
      ptok_vocab_t *v = NULL;
      assert(ptok_vocab_load_hf_json_mem((const uint8_t *)par_configs[c], strlen(par_configs[c]), &v) == PTOK_OK);
      size_t want_n = 0U, got_n = 0U;
      assert(ptok_encode_ordinary(v, par_text, PAR_LEN, par_want, PAR_LEN + 8, &want_n) == PTOK_OK);
      assert(ptok_encode_ordinary_parallel(v, par_text, PAR_LEN, 4U, par_got, PAR_LEN + 8, &got_n) == PTOK_OK);
      assert(got_n == want_n && memcmp(par_got, par_want, want_n * sizeof(uint32_t)) == 0);
      /* The encoder's persistent worker pool takes a separate path. */
      ptok_encoder_t *par_enc = NULL;
      assert(ptok_encoder_create(v, &par_enc) == PTOK_OK);
      for (int pass = 0; pass < 2; pass++) {
        got_n = 0U;
        assert(ptok_encode_ordinary_parallel_reuse(par_enc, par_text, PAR_LEN, 4U, par_got, PAR_LEN + 8, &got_n) ==
               PTOK_OK);
        assert(got_n == want_n && memcmp(par_got, par_want, want_n * sizeof(uint32_t)) == 0);
      }
      ptok_encoder_free(par_enc);
      ptok_vocab_free(v);
    }
  }

  /* `Prepend` followed by a step other than `Replace` is not the Metaspace pattern and must run
     as a normalizer: "A b" -> "\u2581a b" -> [3, 5, 4] in `tokenizers`. */
  const char *prepend_lower =
    "{\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\",\"prepend\":\"\\u2581\"},"
    "{\"type\":\"Lowercase\"}]},\"pre_tokenizer\":null,\"decoder\":null,\"model\":{\"type\":\"BPE\","
    "\"unk_token\":\"<unk>\",\"fuse_unk\":true,\"vocab\":{\"<unk>\":0,\"\\u2581\":1,\"a\":2,\"\\u2581a\":3,"
    "\"b\":4,\" \":5,\"A\":6},\"merges\":[\"\\u2581 a\"]}}";
  ptok_vocab_t *v_pl = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)prepend_lower, strlen(prepend_lower), &v_pl) == PTOK_OK);
  uint32_t pl_got[8];
  size_t pl_n = 0U;
  assert(ptok_encode_ordinary(v_pl, (const uint8_t *)"A b", 3U, pl_got, 8U, &pl_n) == PTOK_OK);
  assert(pl_n == 3U && pl_got[0] == 3U && pl_got[1] == 5U && pl_got[2] == 4U);
  ptok_vocab_free(v_pl);
#undef PFXA_META
#undef PFXA_PREPEND
#undef PFXA_JSON
}

/* Added-token IDs must be the ones Hugging Face `tokenizers` assigns: the vocabulary ID for a
   token in the model vocabulary, otherwise the next ID after the vocabulary size. */
static void test_added_token_ids_follow_hf_assignment(void) {
#define ADDID_JSON(added, vocab) \
  "{\"added_tokens\":[" added "],\"normalizer\":null,\"pre_tokenizer\":null,\"decoder\":null," \
  "\"model\":{\"type\":\"BPE\",\"unk_token\":\"u\",\"merges\":[],\"vocab\":{" vocab "}}}"
  static const struct { const char *json; ptok_status_t want; } cases[] = {
    /* Accepted: new tokens take 3 and 4; a token in the vocabulary keeps its ID; a repeat keeps its ID. */
    {ADDID_JSON("{\"id\":3,\"content\":\"<a>\",\"special\":true},{\"id\":4,\"content\":\"<b>\",\"special\":true}",
                "\"u\":0,\"x\":1,\"y\":2"), PTOK_OK},
    {ADDID_JSON("{\"id\":1,\"content\":\"x\",\"special\":true},{\"id\":3,\"content\":\"<a>\",\"special\":true}",
                "\"u\":0,\"x\":1,\"y\":2"), PTOK_OK},
    {ADDID_JSON("{\"id\":3,\"content\":\"<a>\",\"special\":true},{\"id\":3,\"content\":\"<a>\",\"special\":true}",
                "\"u\":0,\"x\":1,\"y\":2"), PTOK_OK},
    /* A gap below the new IDs is fine when nothing collides. */
    {ADDID_JSON("{\"id\":3,\"content\":\"<a>\",\"special\":true}", "\"u\":0,\"x\":1,\"y\":7"), PTOK_OK},
    /* Rejected: a stated ID that Hugging Face would replace. */
    {ADDID_JSON("{\"id\":9,\"content\":\"<a>\",\"special\":true}", "\"u\":0,\"x\":1,\"y\":2"), PTOK_ERR_CORRUPT_VOCAB},
    {ADDID_JSON("{\"id\":4,\"content\":\"<a>\",\"special\":true},{\"id\":3,\"content\":\"<b>\",\"special\":true}",
                "\"u\":0,\"x\":1,\"y\":2"), PTOK_ERR_CORRUPT_VOCAB},
    {ADDID_JSON("{\"id\":2,\"content\":\"x\",\"special\":true}", "\"u\":0,\"x\":1,\"y\":2"), PTOK_ERR_CORRUPT_VOCAB},
    /* Rejected: the assigned ID lands on a vocabulary ID (a vocabulary with gaps). */
    {ADDID_JSON("{\"id\":3,\"content\":\"<a>\",\"special\":true}", "\"u\":0,\"x\":3,\"y\":7"), PTOK_ERR_CORRUPT_VOCAB},
    /* ... on the largest vocabulary ID, and in a one-entry vocabulary. */
    {ADDID_JSON("{\"id\":3,\"content\":\"<a>\",\"special\":true}", "\"u\":0,\"x\":1,\"y\":3"), PTOK_ERR_CORRUPT_VOCAB},
    {ADDID_JSON("{\"id\":1,\"content\":\"<a>\",\"special\":true}", "\"u\":1"), PTOK_ERR_CORRUPT_VOCAB},
  };
  for (size_t c = 0U; c < sizeof(cases) / sizeof(cases[0]); c++) {
    ptok_vocab_t *v = NULL;
    ptok_status_t st = ptok_vocab_load_hf_json_mem((const uint8_t *)cases[c].json, strlen(cases[c].json), &v);
    assert(st == cases[c].want);
    ptok_vocab_free(v);
  }
#undef ADDID_JSON
}

/* Decoder settings that Hugging Face `tokenizers` treats differently from a plain byte join. */
static void test_decoder_null_bytelevel_pairing_and_empty_prefix(void) {
  /* ByteLevel on only one side is rejected: one flag drives both encoding and decoding. */
  static const char *one_sided[] = {
    "{\"decoder\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"\\u0120\":2},\"merges\":[]}}",
    "{\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false},\"decoder\":null,"
    "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"\\u0120\":2},\"merges\":[]}}",
  };
  for (size_t i = 0U; i < 2U; i++) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)one_sided[i], strlen(one_sided[i]), &v) ==
           PTOK_ERR_CORRUPT_VOCAB);
    assert(v == NULL);
  }

  /* `decoder: null` (or no decoder key): token strings joined by one space. */
  static const char *no_decoder[] = {
    "{\"decoder\":null,\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"bc\":1},\"merges\":[]}}",
    "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"bc\":1},\"merges\":[]}}",
  };
  for (size_t i = 0U; i < 2U; i++) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)no_decoder[i], strlen(no_decoder[i]), &v) == PTOK_OK);
    const uint32_t ids[3] = {0U, 1U, 0U};
    uint8_t out[16];
    size_t n = 0U;
    assert(ptok_decode_text(v, ids, 3U, out, sizeof(out), &n) == PTOK_OK);
    assert(n == 6U && memcmp(out, "a bc a", 6U) == 0);
    assert(ptok_decode_text(v, ids, 3U, NULL, 0U, &n) == PTOK_ERR_BUFFER_TOO_SMALL && n == 6U);
    assert(ptok_decode_text(v, ids, 3U, out, 5U, &n) == PTOK_ERR_BUFFER_TOO_SMALL);
    assert(ptok_decode_text(v, ids, 3U, out, 6U, &n) == PTOK_OK && n == 6U);
    assert(ptok_decode_text(v, ids, 1U, out, sizeof(out), &n) == PTOK_OK && n == 1U && out[0] == 'a');
    assert(ptok_decode_text(v, ids, 0U, out, sizeof(out), &n) == PTOK_OK && n == 0U);
    ptok_vocab_free(v);
  }

  /* A WordPiece decoder with an empty prefix joins every token without a space. */
  const char *wp_empty =
    "{\"added_tokens\":[{\"id\":0,\"content\":\"[UNK]\",\"special\":true}],"
    "\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
    "\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"\",\"cleanup\":false},"
    "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"\","
    "\"vocab\":{\"[UNK]\":0,\"a\":1,\"b\":2}}}";
  ptok_vocab_t *v_wp = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)wp_empty, strlen(wp_empty), &v_wp) == PTOK_OK);
  const uint32_t wp_ids[3] = {1U, 2U, 1U};
  uint8_t wp_out[16];
  size_t wp_n = 0U;
  assert(ptok_decode_text(v_wp, wp_ids, 3U, wp_out, sizeof(wp_out), &wp_n) == PTOK_OK);
  assert(wp_n == 3U && memcmp(wp_out, "aba", 3U) == 0);

  /* The v3 image keeps the decoder flags; a value above every defined flag is rejected. */
  uint8_t *img = NULL;
  size_t img_len = 0U;
  assert(ptok_vocab_save_image_mem(v_wp, &img, &img_len) == PTOK_OK);
  const size_t dec_flags_off = PTOK_IMAGE_HEADER_BYTES + PTOK_V2_EXT_HDR_BYTES + 4U;
  const uint32_t saved_flags = ptok_read_le32(img, img_len, dec_flags_off);
  ptok_vocab_t *v_img = NULL;
  ptok_write_le32(img, img_len, dec_flags_off, PTOK_V3_DEC_FLAGS_MAX);
  assert(ptok_vocab_from_image_borrowed(img, img_len, false, &v_img) == PTOK_OK);
  ptok_vocab_free(v_img);
  v_img = NULL;
  ptok_write_le32(img, img_len, dec_flags_off, PTOK_V3_DEC_FLAGS_MAX + 1U);
  assert(ptok_vocab_from_image_borrowed(img, img_len, false, &v_img) == PTOK_ERR_CORRUPT_VOCAB);
  ptok_write_le32(img, img_len, dec_flags_off, saved_flags);
  assert(ptok_vocab_from_image_borrowed(img, img_len, false, &v_img) == PTOK_OK);
  ptok_vocab_free(v_img);
  free(img);
  ptok_vocab_free(v_wp);

  /* With the prefix "##", the first token keeps its prefix and a bare "##" adds nothing, as in
     `tokenizers` (`["##b", "a"]` -> "##b a", `["a", "##", "##b"]` -> "ab"). */
  const char *wp_hash =
    "{\"added_tokens\":[{\"id\":0,\"content\":\"[UNK]\",\"special\":true}],"
    "\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
    "\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":false},"
    "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\","
    "\"vocab\":{\"[UNK]\":0,\"a\":1,\"##b\":2,\"##\":3}}}";
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)wp_hash, strlen(wp_hash), &v_wp) == PTOK_OK);
  const uint32_t lead_ids[2] = {2U, 1U};
  assert(ptok_decode_text(v_wp, lead_ids, 2U, wp_out, sizeof(wp_out), &wp_n) == PTOK_OK);
  assert(wp_n == 5U && memcmp(wp_out, "##b a", 5U) == 0);
  const uint32_t bare_ids[3] = {1U, 3U, 2U};
  assert(ptok_decode_text(v_wp, bare_ids, 3U, wp_out, sizeof(wp_out), &wp_n) == PTOK_OK);
  assert(wp_n == 2U && memcmp(wp_out, "ab", 2U) == 0);
  ptok_vocab_free(v_wp);
}

#ifndef PTOK_CBMC
/* Symbols for the ASCII pre-tokenizer checks: every ASCII class, and non-ASCII characters of each category
   that can continue or end an ASCII run (Ll, Lu, Lt, Lm, Lo, M, Nd, Sc, NBSP, NEL, U+3000, long s, and
   ill-formed bytes). */
static const char *const pretok_symbols[] = {
  "a", "s", "t", "l", "e", "Z", "S", "0", "9", " ", "\t", "\n", "\r", "'", "(", "/", "\v",
  "\xC3\xA9", "\xC3\x89", "\xC7\x85", "\xCA\xB0", "\xE4\xB8\xAD", "\xCC\x81", "\xD9\xA3", "\xE2\x82\xAC",
  "\xC2\xA0", "\xC2\x85", "\xE3\x80\x80", "\xC5\xBF", "\xFF", "\x80",
};
#define PRETOK_N_SYMBOLS (sizeof(pretok_symbols) / sizeof(pretok_symbols[0]))
#define PRETOK_N_ASCII_SYMBOLS 17U

static void check_ascii_pretok_at_every_position(const uint8_t *text, size_t len) {
  for (size_t pos = 0U; pos < len; pos++) {
    size_t cl = ptok_pretok_next_piece(PTOK_PROFILE_CL100K, text, len, pos, NULL);
    size_t o2 = ptok_pretok_next_piece(PTOK_PROFILE_O200K, text, len, pos, NULL);
    if (ptok_pretok_next_cl100k_bytes(text, len, pos) != cl || ptok_pretok_next_o200k_bytes(text, len, pos) != o2) {
      fprintf(stderr, "ascii pretok mismatch at %zu of len %zu:", pos, len);
      for (size_t i = 0U; i < len; i++) fprintf(stderr, " %02X", text[i]);
      fprintf(stderr, "\n");
      assert(0);
    }
  }
}

/* Every string of `depth` symbols drawn from the first `n_symbols`. */
static void check_ascii_pretok_strings(size_t n_symbols, size_t depth) {
  size_t idx[8] = {0U};
  uint8_t buf[64];
  for (;;) {
    size_t len = 0U;
    for (size_t d = 0U; d < depth; d++) {
      const char *sym = pretok_symbols[idx[d]];
      size_t sl = strlen(sym);
      memcpy(buf + len, sym, sl);
      len += sl;
    }
    check_ascii_pretok_at_every_position(buf, len);
    size_t d = 0U;
    while (d < depth && ++idx[d] == n_symbols) {
      idx[d++] = 0U;
    }
    if (d == depth) {
      return;
    }
  }
}

static void test_ascii_pretok_exhaustive(void) {
  for (size_t depth = 1U; depth <= 4U; depth++) {
    check_ascii_pretok_strings(PRETOK_N_SYMBOLS, depth);
  }
  check_ascii_pretok_strings(PRETOK_N_ASCII_SYMBOLS, 5U);

  /* Letter runs of every length around the 8-byte word scan, ended by each symbol or by the input end. */
  const char *const run_letters[] = {"a", "Z", "aZ", "Za"};
  for (size_t kind = 0U; kind < 4U; kind++) {
    for (size_t run = 1U; run <= 20U; run++) {
      for (size_t end = 0U; end <= PRETOK_N_SYMBOLS; end++) {
        for (size_t lead = 0U; lead < 3U; lead++) {
          uint8_t buf[64];
          size_t len = 0U;
          if (lead == 1U) buf[len++] = ' ';
          if (lead == 2U) buf[len++] = '(';
          for (size_t i = 0U; i < run; i++) {
            buf[len++] = (uint8_t)run_letters[kind][i % strlen(run_letters[kind])];
          }
          if (end < PRETOK_N_SYMBOLS) {
            size_t sl = strlen(pretok_symbols[end]);
            memcpy(buf + len, pretok_symbols[end], sl);
            len += sl;
          }
          check_ascii_pretok_at_every_position(buf, len);
        }
      }
    }
  }

  /* Long random strings, weighted towards ASCII so that runs get long. */
  uint64_t rng = 0x9E3779B97F4A7C15ULL;
  for (size_t trial = 0U; trial < 20000U; trial++) {
    uint8_t buf[256];
    size_t len = 0U;
    while (len < 200U) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t r = (uint32_t)(rng >> 33U);
      size_t sym = (r % 8U) != 0U ? (size_t)((r >> 3U) % PRETOK_N_ASCII_SYMBOLS) : (size_t)((r >> 3U) % PRETOK_N_SYMBOLS);
      const char *ss = pretok_symbols[sym];
      size_t sl = strlen(ss);
      memcpy(buf + len, ss, sl);
      len += sl;
    }
    check_ascii_pretok_at_every_position(buf, len);
  }
}
#endif

#ifndef PTOK_CBMC
/* The parallel encoder runs at most one worker per online CPU (and at most 16); the output does not change. */
static void test_parallel_worker_cap(void) {
  ptok_vocab_t *v = build_synthetic_vocab(PTOK_PROFILE_CL100K);
  const char line[] = "Alpha beta gamma 123, delta(x) { return x; }\n";
  size_t line_len = sizeof(line) - 1U;
  size_t text_len = line_len * 8000U;
  uint8_t *text = (uint8_t *)malloc(text_len);
  uint32_t *ref = (uint32_t *)malloc((text_len + 64U) * sizeof(uint32_t));
  uint32_t *got = (uint32_t *)malloc((text_len + 64U) * sizeof(uint32_t));
  assert(text != NULL && ref != NULL && got != NULL);
  for (size_t i = 0U; i < text_len; i++) {
    text[i] = (uint8_t)line[i % line_len];
  }
  /* A changed byte in each line keeps the input from being periodic. */
  for (size_t l = 0U; l < 8000U; l++) {
    text[l * line_len + 14U] = (uint8_t)('0' + (l * 7U) % 10U);
    text[l * line_len + 15U] = (uint8_t)('0' + l % 10U);
  }
  size_t ref_n = 0U;
  assert(ptok_encode_ordinary(v, text, text_len, ref, text_len + 64U, &ref_n) == PTOK_OK);
  const struct { size_t cpus, requested, workers; } cases[] = {
    {3U, 8U, 2U}, {1U, 8U, 0U}, {16U, 4U, 3U}, {5U, 0U, 4U}, {16U, 1U, 0U}, {20U, 20U, 15U}, {8U, 8U, 7U},
  };
  for (size_t c = 0U; c < sizeof(cases) / sizeof(cases[0]); c++) {
    ptok_test_online_cpus = cases[c].cpus;
    ptok_encoder_t *enc = NULL;
    assert(ptok_encoder_create(v, &enc) == PTOK_OK);
    size_t n = 0U;
    assert(ptok_encode_ordinary_parallel_reuse(enc, text, text_len, cases[c].requested, got, text_len + 64U, &n) ==
           PTOK_OK);
    assert(n == ref_n && memcmp(got, ref, ref_n * sizeof(uint32_t)) == 0);
    assert(ptok_test_pool_workers(enc) == cases[c].workers);
    assert(ptok_encode_ordinary_parallel(v, text, text_len, cases[c].requested, got, text_len + 64U, &n) == PTOK_OK);
    assert(n == ref_n && memcmp(got, ref, ref_n * sizeof(uint32_t)) == 0);
    ptok_encoder_free(enc);
  }
  /* One long piece (letters without spaces) keeps the requested count: its parts get cheaper as they get
     shorter, so it is split eight ways even on two CPUs. */
  uint64_t rng = 0x243F6A8885A308D3ULL;
  for (size_t i = 0U; i < text_len; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    text[i] = (uint8_t)('a' + (rng >> 33U) % 26U);
  }
  assert(ptok_encode_ordinary(v, text, text_len, ref, text_len + 64U, &ref_n) == PTOK_OK);
  ptok_test_online_cpus = 2U;
  ptok_encoder_t *enc = NULL;
  assert(ptok_encoder_create(v, &enc) == PTOK_OK);
  size_t n = 0U;
  assert(ptok_encode_ordinary_parallel_reuse(enc, text, text_len, 8U, got, text_len + 64U, &n) == PTOK_OK);
  assert(n == ref_n && memcmp(got, ref, ref_n * sizeof(uint32_t)) == 0);
  assert(ptok_test_pool_workers(enc) == 7U);
  ptok_encoder_free(enc);
  ptok_test_online_cpus = 16U;
  free(text);
  free(ref);
  free(got);
  ptok_vocab_free(v);
}
#endif

static void test_hf_invalid_model_settings(void) {
  const char *invalid[] = {
    "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[],\"unk_token\":\"<unk>\"}}",
    "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[],\"unk_token\":\"<unk>\",\"unk_id\":0}}",
    "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[],\"unk_token\":\"<unk>\"},\"added_tokens\":[{\"id\":1,\"content\":\"<unk>\",\"special\":true,\"normalized\":false,\"single_word\":false,\"lstrip\":false,\"rstrip\":false}]}",
    "{\"model\":{\"type\":\"WordPiece\",\"vocab\":{\"a\":0},\"unk_token\":\"<unk>\"},\"added_tokens\":[{\"id\":1,\"content\":\"<unk>\",\"special\":true,\"normalized\":false,\"single_word\":false,\"lstrip\":false,\"rstrip\":false}]}",
    "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]},\"normalizer\":{\"type\":\"Prepend\",\"prepend\":\"X\",\"content\":\"\\u2581\"}}",
    "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]},\"normalizer\":{\"type\":\"Prepend\",\"prepend\":\"X\",\"replacement\":\"\\u2581\"}}",
    "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]},\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"X\",\"prepend\":\"\\u2581\"}}",
  };
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
    ptok_vocab_t *v = NULL;
    assert(ptok_vocab_load_hf_json_mem((const uint8_t *)invalid[i], strlen(invalid[i]), &v) ==
           PTOK_ERR_CORRUPT_VOCAB);
  }
}

/* The 16-byte scan for JSON strings, for every byte value at every position, alone and before a second stop. */
static void test_json_string_scan_kernels(void) {
  uint8_t buf[16];
  for (unsigned value = 0U; value <= UINT8_MAX; value++) {
    bool stop = value < 0x20U || value == 0x22U || value == 0x5CU || value >= 0x80U;
    for (uint32_t at = 0U; at < 16U; at++) {
      memset(buf, 'a', sizeof(buf));
      buf[at] = (uint8_t)value;
      assert(ptok_simd_first_json_str_special16(buf) == (stop ? at : 16U));
      assert(ptok_simd_any_non_ascii16(buf) == (value >= 0x80U ? 1U : 0U));
      for (uint32_t later = at + 1U; later < 16U; later++) {
        buf[later] = (uint8_t)'"';
        assert(ptok_simd_first_json_str_special16(buf) == (stop ? at : later));
        buf[later] = (uint8_t)'a';
      }
    }
  }
}

/* JSON strings around the 16-byte steps of the loader: every length up to 40 with one special element at every
   position, in a vocabulary key that is kept and in an unknown field that is skipped. Inputs are exact-size
   allocations, so that a sanitizer build reports any read past the end. The unknown field comes last, so its string
   ends 2 bytes before the end of the input. */
static void test_hf_json_string_blocks(void) {
  static const struct {
    const char *json;
    const char *bytes; /* NULL when the loader must refuse the string */
  } kinds[] = {
    {"b", "b"},           {"\\\"", "\""},   {"\\\\", "\\"},
    {"\\n", "\n"},       {"\\u3042", "\xE3\x81\x82"}, {"\xE3\x81\x82", "\xE3\x81\x82"},
    {"\x7F", "\x7F"},     {" ", " "},       {"\x1F", NULL},
    {"\x80", NULL},       {"\\x", NULL},   {"\" ", NULL},
  };
  for (size_t k = 0U; k < sizeof(kinds) / sizeof(kinds[0]); k++) {
    for (size_t len = 1U; len <= 40U; len++) {
      for (size_t at = 0U; at < len; at++) {
        char str[64];
        char want[64];
        size_t ns = 0U;
        size_t nw = 0U;
        for (size_t i = 0U; i < len; i++) {
          const char *js = i == at ? kinds[k].json : "a";
          const char *by = i == at ? (kinds[k].bytes != NULL ? kinds[k].bytes : "") : "a";
          memcpy(str + ns, js, strlen(js));
          ns += strlen(js);
          memcpy(want + nw, by, strlen(by));
          nw += strlen(by);
        }
        for (int skipped = 0; skipped < 2; skipped++) {
          char json[256];
          int jn = skipped != 0
            ? snprintf(json, sizeof(json),
                "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]},\"zz\":\"%.*s\"}", (int)ns, str)
            : snprintf(json, sizeof(json),
                "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"%.*s\":0},\"merges\":[]}}", (int)ns, str);
          assert(jn > 0 && (size_t)jn < sizeof(json));
          uint8_t *exact = (uint8_t *)malloc((size_t)jn);
          assert(exact != NULL);
          memcpy(exact, json, (size_t)jn);
          ptok_vocab_t *v = NULL;
          ptok_status_t st = ptok_vocab_load_hf_json_mem(exact, (size_t)jn, &v);
          if (kinds[k].bytes == NULL) {
            assert(st == PTOK_ERR_CORRUPT_VOCAB && v == NULL);
          } else {
            assert(st == PTOK_OK);
            const uint8_t *got = NULL;
            size_t got_len = 0U;
            assert(ptok_decode_single_token(v, 0U, &got, &got_len) == PTOK_OK);
            if (skipped != 0) {
              assert(got_len == 1U && got[0] == (uint8_t)'a');
            } else {
              assert(got_len == nw && memcmp(got, want, nw) == 0);
            }
            ptok_vocab_free(v);
            /* Cut inside the string: no closing quote before the end of the input. */
            size_t cut = (size_t)jn - (skipped != 0 ? 2U : 18U);
            uint8_t *part = (uint8_t *)malloc(cut);
            assert(part != NULL);
            memcpy(part, json, cut);
            v = NULL;
            assert(ptok_vocab_load_hf_json_mem(part, cut, &v) == PTOK_ERR_CORRUPT_VOCAB && v == NULL);
            free(part);
          }
          free(exact);
        }
      }
    }
  }
}

/* NFC must run whenever a text has a non-ASCII byte, at any distance from the 16-byte steps of the ASCII check.
   "e" is not in the vocabulary, so an unnormalized "e" + U+0301 gives other tokens than the composed U+00E9. The
   text is an exact-size allocation, so that a sanitizer build reports any read past the end. */
static void test_nfc_ascii_check_blocks(void) {
  const char *json =
    "{\"normalizer\":{\"type\":\"NFC\"},\"model\":{\"type\":\"BPE\",\"unk_token\":null,"
    "\"vocab\":{\"a\":0,\"\\u00e9\":1},\"merges\":[]}}";
  ptok_vocab_t *v = NULL;
  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)json, strlen(json), &v) == PTOK_OK);
  for (size_t len = 1U; len <= 50U; len++) {
    for (size_t at = 0U; at <= len; at++) { /* at == len: ASCII only */
      size_t n = at == len ? len : len + 2U;
      uint8_t *text = (uint8_t *)malloc(n);
      assert(text != NULL);
      memset(text, 'a', n);
      if (at < len) memcpy(text + at, "e\xCC\x81", 3U);
      uint32_t toks[64];
      size_t nt = 0U;
      assert(ptok_encode_ordinary(v, text, n, toks, 64U, &nt) == PTOK_OK && nt == len);
      for (size_t i = 0U; i < len; i++) assert(toks[i] == (i == at ? 1U : 0U));
      free(text);
    }
  }
  ptok_vocab_free(v);
}

int main(void) {
  test_hf_invalid_model_settings();
  test_json_string_scan_kernels();
  test_hf_json_string_blocks();
  test_nfc_ascii_check_blocks();
#ifndef PTOK_CBMC
  /* The tests below expect the worker counts they request, on any machine. */
  ptok_test_online_cpus = 16U;
#endif
  test_ucat_and_utf8_boundaries();
  test_vocab_files_presets_and_corruption();
  test_vocab_and_gap_invariants();
  test_pretok_profiles_and_simd_boundaries();
#ifndef PTOK_CBMC
  test_ascii_pretok_exhaustive();
#endif
  test_bpe_small_vs_heap_and_specials();
  test_piece_cache_sizes_and_churn();
  test_piece_cache_lookup_and_limits();
#ifndef PTOK_CBMC
  test_parallel_worker_cap();
#endif
  test_small_thread_stack_safety();
  test_hf_json_v2_unigram_and_parallel();
  test_linear_backtrack_seam_parallel_and_decode_canary();
  test_bt_tables_and_encoder_match_reference();
  test_bt_tables_are_built_lazily();
  test_bt_tables_refuse_rank_inversion();
  test_metaspace_first_after_deleting_normalizer();
  test_wordpiece_over_byte_level();
  test_bt_edges_exact_fit_and_memo_zero_key();
#if !defined(_WIN32)
  test_bt_tables_concurrent_first_build();
#endif
  test_phase4_v3_wordpiece_unorm_clip_bitset();
  test_hf_json_untyped_model_inference();
  test_bert_chunked_path_matches_general_path();
  test_bert_chunk_split_every_3_byte_sequence();
  test_bert_ideograph_table();
  test_bert_wordpiece_char_table();
  test_bert_chunk_cache_tiers_and_reuse();
  test_prefix_rules_after_special_tokens();
  test_prefix_rules_around_added_tokens();
  test_added_token_ids_follow_hf_assignment();
  test_decoder_null_bytelevel_pairing_and_empty_prefix();
  printf("All pulsetok C11 unit & integration tests passed.\n");
  return 0;
}
