#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

if [ -x /usr/bin/clang ]; then
  PATH="/usr/bin:$PATH"
  export PATH
fi

pal=${PAL_EXE:-$(command -v pal 2>/dev/null || echo "$HOME/.local/share/toolchains/pal/target/release/pal")}
pal_root=${PAL_ROOT:-"$HOME/.local/share/toolchains/pal"}
fstar=${FSTAR_EXE:-$(command -v fstar.exe 2>/dev/null || echo "$HOME/.local/share/toolchains/fstar/current/bin/fstar.exe")}
pulse_lib=${PULSE_LIB:-"$HOME/.local/share/toolchains/fstar/current/lib/pulse"}

if [ ! -x "$pal" ]; then
  echo "pal binary not found at $pal" >&2
  exit 1
fi
if [ ! -d "$pal_root/pulse" ]; then
  echo "PAL pulse library directory not found at $pal_root/pulse" >&2
  exit 1
fi

inc_fstar="--include $pal_root/pulse"
if [ -d "$pulse_lib" ]; then
  inc_fstar="$inc_fstar --include $pulse_lib"
fi

cache=build/pal-proof
mkdir -p "$cache"
scratch=$(mktemp -d "$cache/run.XXXXXX")
trap 'rm -rf "$scratch"' EXIT

INC="-Inative/runtime -Inative/include -Inative/generated -Inative/src"

verify_kernel() {
  label=$1
  src=$2
  shift 2
  out="$scratch/$label"
  mkdir -p "$out"
  echo "[pal] $label ($*) ..."
  only_args=""
  for fn in "$@"; do
    only_args="$only_args --only-function $fn"
  done
  # shellcheck disable=SC2086
  "$pal" -q --portable $INC -DC2PULSE -DPTOK_SCALAR_SCANS $only_args "$src" -o "$out"
  for fn in "$@"; do
    verified=0
    for fst in "$out/Func_${fn}.fst" "$out/FuncImpl_${fn}.fst"; do
      if [ -f "$fst" ]; then
        # shellcheck disable=SC2086
        "$fstar" --report_assumes error --z3rlimit 40 --warn_error -241-247-271-288 \
          $inc_fstar --include "$out" \
          --cache_checked_modules --cache_dir "$cache" "$fst"
        verified=1
      fi
    done
    if [ "$verified" -eq 0 ]; then
      echo "[pal] ERROR: no generated .fst found for function '$fn' in $out" >&2
      /bin/ls -la "$out" >&2
      exit 1
    fi
  done
  echo "[pal] $label ... OK"
}

# 1. ptok_utf8_ucat.c (6 kernels)
verify_kernel "ptok_utf8_ucat" "native/src/ptok_utf8_ucat.c" \
  ptok_ucat_is_letter ptok_ucat_is_word_o200k ptok_ucat_is_ws ptok_ucat_is_non_ws_l_n ptok_ascii_lower_byte ptok_is_bert_cjk_cp

# 2. ptok_pretok.c (6 kernels)
verify_kernel "ptok_pretok" "native/src/ptok_pretok.c" \
  ptok_match_contraction ptok_scan_crlf_run ptok_scan_crlf_or_slash_run ptok_ws_resolve_tail \
  ptok_is_safe_newline_split ptok_metaspace_expanded_len

# 3. ptok_vocab.c (6 kernels)
verify_kernel "ptok_vocab" "native/src/ptok_vocab.c" \
  ptok_checked_add_bounded ptok_align_up8_bounded ptok_parse_rank_u32 ptok_crc32c_byte_sw ptok_write_le32 ptok_read_le32

# 4. ptok_bpe.c (4 kernels)
verify_kernel "ptok_bpe" "native/src/ptok_bpe.c" \
  ptok_bpe_heap_less ptok_bpe_find_min_small ptok_bpe_compact_left ptok_bpe_heap_entry_is_valid

# 5. ptok_unigram.c (2 kernels)
verify_kernel "ptok_unigram" "native/src/ptok_unigram.c" \
  ptok_json_hex_nibble ptok_viterbi_score_better

echo "All 24 C-with-PAL kernels verified (unbounded separation-logic & arithmetic proofs, zero assumes)."
