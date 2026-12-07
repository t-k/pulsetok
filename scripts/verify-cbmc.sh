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

COMMON_FLAGS="--bounds-check --pointer-check --memory-leak-check --signed-overflow-check --div-by-zero-check --unwinding-assertions --malloc-may-fail --malloc-fail-null --object-bits 12"
INC_FLAGS="-Inative/runtime -Inative/include -Inative/generated -Inative/src"

for fn in proof_pretok_r50k proof_pretok_cl100k proof_pretok_o200k; do
  echo "[cbmc] verify_bpe_codec.c ($fn) ..."
  # shellcheck disable=SC2086
  "$cbmc_bin" $COMMON_FLAGS $INC_FLAGS --unwind 6 \
    --function "$fn" verification/cbmc/verify_bpe_codec.c
done

echo "[cbmc] verify_bpe_codec.c (proof_bpe_roundtrip_and_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_SMALL_BPE_MAX=4U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,bpe_merge_large_heap_into.2:8,hash_table_lookup_slot_prehashed.0:9 \
  --unwind 6 \
  --function proof_bpe_roundtrip_and_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_bpe_homogeneous_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_SMALL_BPE_MAX=4U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 \
  --unwind 5 \
  --function proof_bpe_homogeneous_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_bpe_homogeneous_inv_fallback) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_SMALL_BPE_MAX=4U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,proof_bpe_homogeneous_inv_fallback.0:9 \
  --unwind 5 \
  --function proof_bpe_homogeneous_inv_fallback verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_piece_cache_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_SMALL_BPE_MAX=3U \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_encoder_clear_cache.0:5,proof_piece_cache_equiv.1:5 \
  --unwind 4 \
  --function proof_piece_cache_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_encoder_oom_atomicity) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 \
  --unwind 6 \
  --function proof_encoder_oom_atomicity verification/cbmc/verify_bpe_codec.c

for fn in proof_special_disallow proof_special_allow_roundtrip; do
  echo "[cbmc] verify_bpe_codec.c ($fn) ..."
  # shellcheck disable=SC2086
  "$cbmc_bin" $COMMON_FLAGS $INC_FLAGS -DPTOK_SMALL_BPE_MAX=2U \
    --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_hash_bytes32.0:4,encode_with_specials_impl.0:4,encode_span_ordinary.0:3,find_earliest_special.0:4,PtokWire_slice_memeq_step.0:3,bpe_merge_small_stack_cached.0:3,bpe_merge_small_stack_cached.1:2,bpe_merge_small_stack_cached.2:2,bpe_merge_small_stack_cached.3:1,ptok_bpe_find_min_small.0:2,ptok_bpe_compact_left.0:2,ptok_decode_bytes.0:4 \
    --unwind 3 \
    --function "$fn" verification/cbmc/verify_bpe_codec.c
done

echo "[cbmc] verify_bpe_codec.c (proof_wire_base64_and_rank) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS --unwind 5 \
  --function proof_wire_base64_and_rank verification/cbmc/verify_bpe_codec.c

echo "All CBMC proofs succeeded."
