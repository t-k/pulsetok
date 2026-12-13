#!/bin/sh
# Run PulseEquiv verified equivalence proofs for pulsetok (all 9 theorems of
# verification/smt/verify_simd_equiv.smt2 plus header/source mutation guards).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
PEQUIV_DIR=${PEQUIV_DIR:-"$ROOT/../pulse-equiv"}

if [ ! -f "$PEQUIV_DIR/tools/pequiv-suite.py" ]; then
  echo "verify-pequiv: PulseEquiv not found at $PEQUIV_DIR (set PEQUIV_DIR to override)" >&2
  exit 1
fi

mkdir -p "$ROOT/build"
exec python3 "$PEQUIV_DIR/tools/pequiv-suite.py" \
  "$ROOT/verification/pequiv.json" \
  --repo-root "$ROOT" \
  --jobs "${PEQUIV_JOBS:-8}" \
  --report "$ROOT/build/pequiv-report.json" \
  "$@"
