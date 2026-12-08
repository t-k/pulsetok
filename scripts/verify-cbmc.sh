#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

if [ -x /usr/bin/clang ]; then
  PATH="/usr/bin:$PATH"
  export PATH
fi

cbmc_bin=${CBMC_EXE:-$(command -v cbmc 2>/dev/null || echo /opt/homebrew/bin/cbmc)}
if [ ! -x "$cbmc_bin" ]; then
  echo "cbmc binary not found at $cbmc_bin" >&2
  exit 1
fi

COMMON_FLAGS="--slice-formula --bounds-check --pointer-check --memory-leak-check --signed-overflow-check --div-by-zero-check --unwinding-assertions --malloc-may-fail --malloc-fail-null --object-bits 12"
INC_FLAGS="-Inative/runtime -Inative/include -Inative/generated -Inative/src"

BPE_BYTES_ONLY="-DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_BPE_PAIRS=1 -DPTOK_CBMC_NO_WORDPIECE=1"

for fn in proof_pretok_r50k proof_pretok_cl100k proof_pretok_o200k proof_pretok_qwen2 proof_pretok_metaspace; do
  echo "[cbmc] verify_bpe_codec.c ($fn) ..."
  # shellcheck disable=SC2086
  "$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY --unwind 6 \
    --function "$fn" verification/cbmc/verify_bpe_codec.c
done

echo "[cbmc] verify_bpe_codec.c (proof_bpe_roundtrip_and_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,bpe_merge_large_heap_cached_into.2:8,hash_table_lookup_slot_prehashed.0:9 \
  --unwind 6 \
  --function proof_bpe_roundtrip_and_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_bpe_homogeneous_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 \
  --unwind 5 \
  --function proof_bpe_homogeneous_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_bpe_homogeneous_inv_fallback) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,proof_bpe_homogeneous_inv_fallback.0:9 \
  --unwind 5 \
  --function proof_bpe_homogeneous_inv_fallback verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_piece_cache_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=3U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_encoder_clear_cache.0:5,ptok_encoder_clear_cache.1:5,ptok_encoder_clear_cache.2:5,proof_piece_cache_equiv.1:5 \
  --unwind 4 \
  --function proof_piece_cache_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_encoder_oom_atomicity) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 \
  --unwind 6 \
  --function proof_encoder_oom_atomicity verification/cbmc/verify_bpe_codec.c

for fn in proof_special_disallow proof_special_allow_roundtrip; do
  echo "[cbmc] verify_bpe_codec.c ($fn) ..."
  # shellcheck disable=SC2086
  "$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=2U \
    --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_hash_bytes32.0:4,special_filter_is_empty.0:33,populate_valid_special_mask_words.0:33,populate_valid_special_mask_words.1:3,encode_with_specials_impl.0:33,encode_with_special_filters.0:4,encode_pretok_loop.0:3,find_earliest_special.0:4,PtokWire_slice_memeq_step.0:3,bpe_merge_small_stack_cached.0:3,bpe_merge_small_stack_cached.1:2,bpe_merge_small_stack_cached.2:2,bpe_merge_small_stack_cached.3:1,ptok_bpe_find_min_small.0:2,ptok_bpe_compact_left.0:2,ptok_decode_bytes.0:4 \
    --unwind 3 \
    --function "$fn" verification/cbmc/verify_bpe_codec.c
done

echo "[cbmc] verify_bpe_codec.c (proof_wire_base64_and_rank) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY --unwind 5 \
  --function proof_wire_base64_and_rank verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_bpe_pairs_and_metaspace_roundtrip) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_WORDPIECE=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1 -DPTOK_SMALL_BPE_MAX=8U \
  --unwindset proof_bpe_pairs_and_metaspace_roundtrip.0:9,proof_bpe_pairs_and_metaspace_roundtrip.1:5,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,pair_merge_lookup_slot.0:5,ptok_hash_bytes32.0:7,slice_eq_fast.0:7,pretok_metaspace_split.0:7,bpe_pairs_init_symbols.1:7,bpe_pairs_init_symbols.2:5,bpe_pairs_init_symbols.3:5,ptok_decode_text.0:7,ptok_decode_text.1:7,ptok_decode_text.2:7,ptok_decode_text.3:7,ptok_decode_text.4:7,ptok_decode_text.5:7,ptok_decode_text.6:7,ptok_decode_text.7:7,ptok_decode_text.8:7,ptok_decode_text.9:7,ptok_decode_text.10:7,ptok_decode_text.11:7,ptok_decode_text.12:7,ptok_decode_text.13:7,ptok_decode_text.14:7 \
  --unwind 4 \
  --function proof_bpe_pairs_and_metaspace_roundtrip verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_unigram_viterbi_roundtrip) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_CBMC_NO_BPE_PAIRS=1 -DPTOK_CBMC_NO_WORDPIECE=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1 \
  --unwind 4 \
  --function proof_unigram_viterbi_roundtrip verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_parallel_split_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=3U \
  --unwindset proof_parallel_split_equiv.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 \
  --unwind 4 \
  --function proof_parallel_split_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_bpe_linear_backtrack_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS $BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=6U \
  --unwindset proof_bpe_linear_backtrack_equiv.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,bpe_merge_linear_backtrack_into.2:6 \
  --unwind 4 \
  --function proof_bpe_linear_backtrack_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_wordpiece_and_bert_pretok_roundtrip) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_BPE_PAIRS=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1 \
  --unwindset proof_wordpiece_and_bert_pretok_roundtrip.0:9,insert_fixture_mergeable.0:2,hash_table_lookup_slot_prehashed.0:4,ptok_hash_bytes32.0:6,slice_eq_fast.0:6,pretok_bert.0:4,pretok_bert.1:4,encode_pretok_loop.0:4,encode_pretok_loop.1:4,ptok_wordpiece_encode_piece.0:4,ptok_wordpiece_encode_piece.1:3,ptok_wordpiece_encode_piece.2:3,ptok_wordpiece_encode_piece.3:3,ptok_wordpiece_encode_piece.4:3,ptok_wordpiece_encode_piece.5:3,ptok_decode_text.0:3,ptok_decode_text.1:6,ptok_decode_text.2:4,ptok_decode_text.3:6,ptok_decode_text.4:7,ptok_decode_text.5:3,apply_wp_cleanup_in_place.0:7,apply_wp_cleanup_in_place.1:7,apply_wp_cleanup_in_place.2:7,apply_wp_cleanup_in_place.3:7 \
  --unwind 3 \
  --function proof_wordpiece_and_bert_pretok_roundtrip verification/cbmc/verify_bpe_codec.c

echo "All 18 CBMC proofs succeeded."
