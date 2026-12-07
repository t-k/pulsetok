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

echo "[tla] BpeMergeHeap ..."
"$tla_bin" -workers auto -metadir "$tmp/BpeMergeHeap" \
  -config "verification/tla/BpeMergeHeap.cfg" "verification/tla/BpeMergeHeap.tla"
echo "[tla] BpeMergeHeap ... OK"
