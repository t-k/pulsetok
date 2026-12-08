#!/bin/sh
set -eu

corpus=$(mktemp -d build/fuzz-corpus.XXXXXX)
trap 'find "$corpus" -type f -delete; rmdir "$corpus"' EXIT
for model in bpe unigram wordpiece; do
  cp "test/fuzz_vocab_$model.json" "$corpus/$model.json"
  ./build/ptok_cli compile-hf "$corpus/$model.json" "$corpus/$model.ptok"
done
mkdir -p build/fuzz-artifacts

./build/fuzz_vocab "$corpus" -seed=1 -runs="$1" -max_total_time="$2" \
  -max_len=4096 -timeout=5 -rss_limit_mb=2048 -artifact_prefix=build/fuzz-artifacts/
