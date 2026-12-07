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

COMMON_FLAGS="--bounds-check --pointer-check --signed-overflow-check --div-by-zero-check --unwinding-assertions --malloc-may-fail --malloc-fail-null --object-bits 12"
INC_FLAGS="-Inative/runtime -Inative/include -Inative/generated -Inative/src"

for fn in proof_pretok_r50k proof_pretok_cl100k proof_pretok_o200k; do
  echo "[cbmc] verify_bpe_codec.c ($fn) ..."
  # shellcheck disable=SC2086
  "$cbmc_bin" $COMMON_FLAGS $INC_FLAGS --unwind 6 \
    --function "$fn" verification/cbmc/verify_bpe_codec.c
done

echo "[cbmc] verify_bpe_codec.c (proof_bpe_roundtrip_and_equiv) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,bpe_merge_large_heap_into.2:8,ptok_vocab_lookup_bytes.0:9 \
  --unwind 6 \
  --function proof_bpe_roundtrip_and_equiv verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_encoder_oom_atomicity) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,bpe_merge_large_heap_into.2:8,ptok_vocab_lookup_bytes.0:9 \
  --unwind 6 \
  --function proof_encoder_oom_atomicity verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_special_and_gap_reject) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS \
  --unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,ptok_vocab_lookup_bytes.0:9,encode_with_specials_impl.0:3,encode_span_ordinary.0:3,find_earliest_special.0:3 \
  --unwind 5 \
  --function proof_special_and_gap_reject verification/cbmc/verify_bpe_codec.c

echo "[cbmc] verify_bpe_codec.c (proof_wire_base64_and_rank) ..."
# shellcheck disable=SC2086
"$cbmc_bin" $COMMON_FLAGS $INC_FLAGS --unwind 5 \
  --function proof_wire_base64_and_rank verification/cbmc/verify_bpe_codec.c

echo "All CBMC proofs succeeded."
