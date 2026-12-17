#!/bin/sh
# Replay the pulse-superopt proof bundles with the LRAT checker extracted from F*. No SAT solver runs.
# With --source, also prove that each kernel in ptok_simd.h still equals its bundle; this needs Clang and CaDiCaL.
set -eu
cd "$(dirname "$0")/.."

with_source=0
for arg in "$@"; do
  case "$arg" in
    --source) with_source=1 ;;
    *)
      echo "Unknown option: $arg (supported: --source)" >&2
      exit 1
      ;;
  esac
done

superopt=${PULSE_SUPEROPT_EXE:-pulse-superopt}
if ! command -v "$superopt" >/dev/null 2>&1; then
  echo "verify-superopt: pulse-superopt not found (pip install pulse-superopt==0.8.2 && pulse-superopt setup-checkers)" >&2
  exit 1
fi

count=0
for manifest in verification/pulse-superopt/*/bundle_*/manifest.json; do
  [ -f "$manifest" ] || continue
  bundle=$(dirname "$manifest")
  echo "[superopt] $bundle"
  if [ "$with_source" = "1" ]; then
    # The directory is named after the kernel; a yes/no kernel is compared at its `!= 0` use.
    kernel=$(basename "$(dirname "$bundle")")
    case "$kernel" in
      any_*) use_site=ne0 ;;
      *) use_site=none ;;
    esac
    "$superopt" replay --bundle "$bundle" --source native/runtime/ptok_simd.h --fn "ptok_simd_$kernel" \
      --use-site "$use_site" --cpu apple-m5 --prove-drift
  else
    "$superopt" replay --bundle "$bundle"
  fi
  count=$((count + 1))
done
if [ "$count" -eq 0 ]; then
  echo "verify-superopt: no proof bundles found" >&2
  exit 1
fi
echo "[superopt] $count bundles replayed"
