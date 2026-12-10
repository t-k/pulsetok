#!/bin/sh
# Regression test for the verification gates: a failing verifier must fail the script and must
# not leave a success stamp. Uses stand-in `pal` and `fstar` executables, so no toolchain is needed.
set -eu
cd "$(dirname "$0")/.."

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin" "$work/pal_root/pulse"

# Stand-in PAL: writes an empty F* module for each `--only-function`, or fails when asked to.
cat >"$work/bin/pal" <<'PAL'
#!/bin/sh
[ "${FAKE_PAL_RC:-0}" = "0" ] || exit "$FAKE_PAL_RC"
out=""
fns=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out=$2; shift ;;
    --only-function) fns="$fns $2"; shift ;;
  esac
  shift
done
mkdir -p "$out"
for fn in $fns; do
  printf 'module Func_%s\n' "$fn" >"$out/Func_${fn}.fst"
done
PAL
# Stand-in F*: reports a version, and otherwise exits with FAKE_FSTAR_RC.
cat >"$work/bin/fstar" <<'FSTAR'
#!/bin/sh
if [ "${1:-}" = "--version" ]; then echo "F* stand-in"; exit 0; fi
exit "${FAKE_FSTAR_RC:-0}"
FSTAR
chmod +x "$work/bin/pal" "$work/bin/fstar"

run_pal() {
  rm -rf "$work/cache"
  PAL_EXE="$work/bin/pal" PAL_ROOT="$work/pal_root" FSTAR_EXE="$work/bin/fstar" \
    PAL_PROOF_CACHE="$work/cache" sh scripts/verify-pal.sh --no-cache >"$work/out.log" 2>&1
}

stamps() {
  find "$work/cache" -maxdepth 1 -name '*.ok' 2>/dev/null | wc -l | tr -d ' '
}

fail() {
  echo "[gates] FAILED: $1" >&2
  cat "$work/out.log" >&2
  exit 1
}

# 1. Every verifier succeeds: the gate passes and stamps all five kernels.
FAKE_FSTAR_RC=0 FAKE_PAL_RC=0 run_pal || fail "verify-pal.sh failed although every verifier succeeded"
[ "$(stamps)" = "5" ] || fail "expected 5 success stamps, found $(stamps)"

# 2. F* fails every proof: the gate fails and leaves no stamp.
if FAKE_FSTAR_RC=42 FAKE_PAL_RC=0 run_pal; then
  fail "verify-pal.sh exited 0 although F* failed"
fi
[ "$(stamps)" = "0" ] || fail "F* failed but $(stamps) success stamps were written"
grep -q "FAILED (exit=42)" "$work/out.log" || fail "the F* exit status was not reported"

# 3. PAL fails: the gate fails and leaves no stamp.
if FAKE_FSTAR_RC=0 FAKE_PAL_RC=3 run_pal; then
  fail "verify-pal.sh exited 0 although PAL failed"
fi
[ "$(stamps)" = "0" ] || fail "PAL failed but $(stamps) success stamps were written"

echo "[gates] verify-pal.sh propagates PAL and F* failures (3 scenarios)"

# verify-smt.sh: a solver that prints the expected verdicts but exits non-zero must fail the gate.
cat >"$work/bin/z3" <<'Z3'
#!/bin/sh
i=0
while [ "$i" -lt "${FAKE_Z3_UNSAT:-9}" ]; do echo unsat; i=$((i + 1)); done
exit "${FAKE_Z3_RC:-0}"
Z3
chmod +x "$work/bin/z3"

run_smt() {
  Z3_EXE="$work/bin/z3" sh scripts/verify-smt.sh >"$work/out.log" 2>&1
}

# 4. Nine unsat and exit 0: the gate passes.
FAKE_Z3_RC=0 run_smt || fail "verify-smt.sh failed although the solver reported every unsat"

# 5. Nine unsat but exit 42: the gate fails and reports the exit status.
if FAKE_Z3_RC=42 run_smt; then
  fail "verify-smt.sh exited 0 although the solver exited 42"
fi
grep -q "exit=42" "$work/out.log" || fail "the solver exit status was not reported"

# 6. Eight unsat and exit 0: the gate fails.
if FAKE_Z3_RC=0 FAKE_Z3_UNSAT=8 run_smt; then
  fail "verify-smt.sh exited 0 with one verdict missing"
fi

echo "[gates] verify-smt.sh checks both the solver exit status and its verdicts (3 scenarios)"
