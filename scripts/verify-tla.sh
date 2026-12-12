#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

tla_bin=${TLA2TOOLS_EXE:-$(command -v tla2tools 2>/dev/null || echo "$HOME/.local/bin/tla2tools")}
if [ ! -x "$tla_bin" ]; then
  echo "tla2tools not found" >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for model in BpeMergeHeap ParallelSlotLimit BertChunkCache LazyTablePublish PieceCacheRing HfFixturePublish TokenizerCache; do
  echo "[tla] $model ..."
  "$tla_bin" -workers auto -metadir "$tmp/$model" \
    -config "verification/tla/$model.cfg" "verification/tla/$model.tla"
  echo "[tla] $model ... OK"
done
