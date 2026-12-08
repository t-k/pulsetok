#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

if [ -x /usr/bin/clang ]; then
  PATH="/usr/bin:$PATH"
  export PATH
fi

no_cache=${PTOK_VERIFY_NOCACHE:-0}
for arg in "$@"; do
  case "$arg" in
    --no-cache|--force) no_cache=1 ;;
    *)
      echo "Unknown option: $arg (supported: --no-cache)" >&2
      exit 1
      ;;
  esac
done

pal=${PAL_EXE:-$(command -v pal 2>/dev/null || echo "$HOME/.local/share/toolchains/pal/target/release/pal")}
pal_root=${PAL_ROOT:-"$HOME/.local/share/toolchains/pal"}
fstar=${FSTAR_EXE:-$(command -v fstar.exe 2>/dev/null || echo "$HOME/.local/share/toolchains/fstar/current/bin/fstar.exe")}
pulse_lib=${PULSE_LIB:-"$HOME/.local/share/toolchains/fstar/current/lib/pulse"}
cc_pre=${CC_PRE:-$(command -v clang 2>/dev/null || command -v cc)}

if [ ! -x "$pal" ]; then
  echo "pal binary not found at $pal" >&2
  exit 1
fi
if [ ! -d "$pal_root/pulse" ]; then
  echo "PAL pulse library directory not found at $pal_root/pulse" >&2
  exit 1
fi

sha256_stdin() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  else
    openssl dgst -sha256 | awk '{print $NF}'
  fi
}

inc_fstar="--include $pal_root/pulse"
if [ -d "$pulse_lib" ]; then
  inc_fstar="$inc_fstar --include $pulse_lib"
fi

cache=${PAL_PROOF_CACHE:-build/pal-proof}
mkdir -p "$cache"
scratch=$(mktemp -d "$cache/run.XXXXXX")
trap 'rm -rf "$scratch"' EXIT

INC="-Inative/runtime -Inative/include -Inative/generated -Inative/src"
FSTAR_VER=$("$fstar" --version 2>/dev/null | head -n 1 || echo unknown)
PAL_ID=$(shasum -a 256 "$pal" 2>/dev/null | awk '{print $1}' || echo unknown)

verify_kernel_bg() {
  idx=$1
  label=$2
  src=$3
  shift 3
  fns="$*"
  logf="$scratch/${idx}_${label}.log"
  rcf="$scratch/${idx}_${label}.rc"
  mod_cache="$cache/fstar_${label}"
  mkdir -p "$mod_cache"

  digest=$(
    {
      # `gate=2`: stamps written before failures were propagated (gate 1) are not trusted.
      printf 'gate=2\npal=%s\nfstar=%s\nlabel=%s\nfns=%s\n' "$PAL_ID" "$FSTAR_VER" "$label" "$fns"
      # shellcheck disable=SC2086
      "$cc_pre" -E -P $INC -DC2PULSE -DPTOK_SCALAR_SCANS "$src"
    } | sha256_stdin
  )
  short_dig=$(printf '%.12s' "$digest")
  stamp="$cache/${label}_${digest}.ok"

  if [ "$no_cache" = "0" ] && [ -f "$stamp" ]; then
    printf '[pal %d/5] %-18s CACHED (%s) [%s]\n' "$idx" "$label" "$short_dig" "$fns" >"$logf"
    echo 0 >"$rcf"
    return 0
  fi

  out="$scratch/$label"
  mkdir -p "$out"
  only_args=""
  for fn in "$@"; do
    only_args="$only_args --only-function $fn"
  done

  t0=$(date +%s)
  # `set -e` does not apply inside a command list tested by `&&` or `||`, so every step checks
  # its own exit status and leaves the subshell with it.
  status=0
  (
    # shellcheck disable=SC2086
    "$pal" -q --portable $INC -DC2PULSE -DPTOK_SCALAR_SCANS $only_args "$src" -o "$out" || exit $?
    for fn in "$@"; do
      verified=0
      for fst in "$out/Func_${fn}.fst" "$out/FuncImpl_${fn}.fst"; do
        if [ -f "$fst" ]; then
          # shellcheck disable=SC2086
          "$fstar" --report_assumes error --z3rlimit 40 --warn_error -241-247-271-288 \
            $inc_fstar --include "$out" \
            --cache_checked_modules --cache_dir "$mod_cache" "$fst" || exit $?
          verified=1
        fi
      done
      if [ "$verified" -eq 0 ]; then
        echo "[pal] ERROR: no generated .fst found for function '$fn' in $out" >&2
        exit 1
      fi
    done
    exit 0
  ) >"${logf}.raw" 2>&1 || status=$?

  if [ "$status" -eq 0 ]; then
    t1=$(date +%s)
    dt=$((t1 - t0))
    rm -f "$cache/${label}_"*.ok
    printf 'ok\n' >"$stamp"
    printf '[pal %d/5] %-18s OK (%ss) [%s]\n' "$idx" "$label" "$dt" "$fns" >"$logf"
    rm -f "${logf}.raw"
    echo 0 >"$rcf"
  else
    {
      printf '[pal %d/5] %-18s FAILED (exit=%d)\n' "$idx" "$label" "$status"
      cat "${logf}.raw"
    } >"$logf"
    rm -f "${logf}.raw"
    echo "$status" >"$rcf"
  fi
}

PIDS=""
verify_kernel_bg 1 "ptok_utf8_ucat" "native/src/ptok_utf8_ucat.c" \
  ptok_ucat_is_letter ptok_ucat_is_word_o200k ptok_ucat_is_ws ptok_ucat_is_non_ws_l_n ptok_ascii_lower_byte ptok_is_bert_cjk_cp &
PIDS="$!"

verify_kernel_bg 2 "ptok_pretok" "native/src/ptok_pretok.c" \
  ptok_match_contraction ptok_scan_crlf_run ptok_scan_crlf_or_slash_run ptok_ws_resolve_tail \
  ptok_is_safe_newline_split ptok_is_safe_word_space_split ptok_metaspace_expanded_len &
PIDS="$PIDS $!"

verify_kernel_bg 3 "ptok_vocab" "native/src/ptok_vocab.c" \
  ptok_checked_add_bounded ptok_align_up8_bounded ptok_parse_rank_u32 ptok_crc32c_byte_sw ptok_write_le32 ptok_read_le32 &
PIDS="$PIDS $!"

verify_kernel_bg 4 "ptok_bpe" "native/src/ptok_bpe.c" \
  ptok_bpe_heap_less ptok_bpe_find_min_small ptok_bpe_compact_left ptok_bpe_heap_entry_is_valid &
PIDS="$PIDS $!"

verify_kernel_bg 5 "ptok_unigram" "native/src/ptok_unigram.c" \
  ptok_json_hex_nibble ptok_viterbi_score_better &
PIDS="$PIDS $!"

for pid in $PIDS; do
  wait "$pid" || true
done

# Every kernel must leave a status file with 0; a missing file (a crashed job) is a failure.
failed=0
for kernel in 1_ptok_utf8_ucat 2_ptok_pretok 3_ptok_vocab 4_ptok_bpe 5_ptok_unigram; do
  if [ -f "$scratch/${kernel}.log" ]; then
    cat "$scratch/${kernel}.log"
  fi
  if [ ! -f "$scratch/${kernel}.rc" ] || [ "$(cat "$scratch/${kernel}.rc")" != "0" ]; then
    echo "[pal] $kernel did not report success" >&2
    failed=1
  fi
done

if [ "$failed" != "0" ]; then
  echo "C-with-PAL verification FAILED." >&2
  exit 1
fi

echo "All 25 C-with-PAL kernels verified (unbounded separation-logic & arithmetic proofs, zero assumes)."
