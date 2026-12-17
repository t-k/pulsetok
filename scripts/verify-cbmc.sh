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

cbmc_bin=${CBMC_EXE:-$(command -v cbmc 2>/dev/null || echo /opt/homebrew/bin/cbmc)}
if [ ! -x "$cbmc_bin" ]; then
  echo "cbmc binary not found at $cbmc_bin" >&2
  exit 1
fi
cc_pre=${CC_PRE:-$(command -v clang 2>/dev/null || command -v cc)}

# Auto-detect modern external CDCL SAT solver (`cadical` / `kissat`) when available.
# `PTOK_CBMC_SOLVER` accepts: `auto` (default), `cadical`, `kissat`, or `builtin` (MiniSAT 2.2.1).
solver_pref=${PTOK_CBMC_SOLVER:-auto}
ext_solver_bin=""
solver_id="builtin-minisat2"
find_solver() {
  for cand in "$(command -v "$1" 2>/dev/null || true)" "/opt/homebrew/bin/$1" "/usr/local/bin/$1" "/usr/bin/$1"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

case "$solver_pref" in
  builtin)
    ext_solver_bin=""
    solver_id="builtin-minisat2"
    ;;
  cadical)
    ext_solver_bin=$(find_solver cadical) || { echo "cadical not found" >&2; exit 1; }
    solver_id="cadical:$("$ext_solver_bin" --version 2>/dev/null | head -n 1 || echo unknown)"
    ;;
  kissat)
    ext_solver_bin=$(find_solver kissat) || { echo "kissat not found" >&2; exit 1; }
    solver_id="kissat:$("$ext_solver_bin" --version 2>/dev/null | head -n 1 || echo unknown)"
    ;;
  auto)
    if ext_solver_bin=$(find_solver cadical); then
      solver_id="auto-cadical:$("$ext_solver_bin" --version 2>/dev/null | head -n 1 || echo unknown)"
    elif ext_solver_bin=$(find_solver kissat); then
      solver_id="auto-kissat:$("$ext_solver_bin" --version 2>/dev/null | head -n 1 || echo unknown)"
    fi
    ;;
  *)
    echo "Unsupported PTOK_CBMC_SOLVER=$solver_pref (expected auto|cadical|kissat|builtin)" >&2
    exit 1
    ;;
esac

sha256_stdin() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  else
    openssl dgst -sha256 | awk '{print $NF}'
  fi
}

detect_jobs() {
  if [ -n "${PTOK_VERIFY_JOBS:-}" ]; then
    echo "$PTOK_VERIFY_JOBS"
    return
  fi
  n=$(sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
  if [ "$n" -gt 8 ] 2>/dev/null; then
    n=8
  elif [ "$n" -lt 1 ] 2>/dev/null; then
    n=1
  fi
  echo "$n"
}

JOBS=$(detect_jobs)

# Memory budget for the jobs running at once, in MiB: three quarters of physical memory unless
# PTOK_VERIFY_MEM_MB says otherwise. Running heavy harnesses side by side on a 16 GB GitHub runner starved it of
# memory and the runner lost contact (the Formal Verification run of v0.4.1).
detect_mem_budget_mb() {
  if [ -n "${PTOK_VERIFY_MEM_MB:-}" ]; then
    echo "$PTOK_VERIFY_MEM_MB"
    return
  fi
  bytes=$(sysctl -n hw.memsize 2>/dev/null || true)
  if [ -n "$bytes" ]; then
    echo $((bytes / 1048576 * 3 / 4))
    return
  fi
  kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || true)
  if [ -n "$kb" ]; then
    echo $((kb / 1024 * 3 / 4))
    return
  fi
  echo 12288
}

MEM_BUDGET_MB=$(detect_mem_budget_mb)

# Expected peak memory of a harness in MiB: the peak resident size measured with CBMC 6.11 on macOS (2026-12-10),
# rounded up by about a quarter. Every harness not listed peaked below 2 GB.
harness_mem_mb() {
  case "$1" in
    proof_bpe_roundtrip_and_equiv) echo 14000 ;;
    proof_bpe_linear_backtrack_equiv) echo 8000 ;;
    proof_parallel_split_equiv) echo 7000 ;;
    proof_bpe_homogeneous_equiv) echo 5000 ;;
    proof_bt_encode_equiv) echo 4500 ;;
    proof_special_allow_roundtrip) echo 4000 ;;
    proof_piece_cache_equiv) echo 3500 ;;
    *) echo 2500 ;;
  esac
}
CBMC_VER=$("$cbmc_bin" --version 2>/dev/null | tr '\n' ' ')
CACHE_DIR="build/cbmc-cache"
mkdir -p "$CACHE_DIR"
SCRATCH=$(mktemp -d "${CACHE_DIR}/run.XXXXXX")
trap 'rm -rf "$SCRATCH"' EXIT

if "$cbmc_bin" --help 2>/dev/null | grep -q -- "--no-malloc-may-fail"; then
  cbmc_has_no_malloc_may_fail=1
else
  cbmc_has_no_malloc_may_fail=0
fi
COMMON_FLAGS="--slice-formula --bounds-check --pointer-check --memory-leak-check --signed-overflow-check --div-by-zero-check --unwinding-assertions --malloc-may-fail --malloc-fail-null --object-bits 12"
INC_FLAGS="-Inative/runtime -Inative/include -Inative/generated -Inative/src"
BPE_BYTES_ONLY="-DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_BPE_PAIRS=1 -DPTOK_CBMC_NO_WORDPIECE=1"
SRC_FILE="verification/cbmc/verify_bpe_codec.c"

run_one_harness() {
  idx=$1
  fn=$2
  use_heavy_solver=$3
  extra_cpp=$4
  cbmc_args=$5
  # Runs of one harness under different -D flags need their own name for the cache and the log.
  label=${6:-$fn}

  # A harness can ask for allocations that never fail with --no-malloc-may-fail. CBMC 5.x (the Ubuntu package on
  # the GitHub runners) has no such option; there, drop --malloc-may-fail and --malloc-fail-null from the common
  # flags instead. Versions that have the option get exactly the arguments written below.
  common_flags=$COMMON_FLAGS
  if [ "$cbmc_has_no_malloc_may_fail" = "0" ]; then
    case " $cbmc_args " in
      *" --no-malloc-may-fail "*)
        common_flags=$(printf '%s\n' "$COMMON_FLAGS" | sed 's/ --malloc-may-fail --malloc-fail-null / /')
        cbmc_args=$(printf '%s\n' "$cbmc_args" | sed 's/--no-malloc-may-fail *//')
        ;;
    esac
  fi

  solver_flags=""
  eff_solver="builtin-minisat2"
  if [ -n "$ext_solver_bin" ]; then
    if [ "$solver_pref" != "auto" ] || [ "$use_heavy_solver" = "1" ]; then
      solver_flags="--external-sat-solver $ext_solver_bin"
      eff_solver="$solver_id"
    fi
  fi

  # Compute content-addressed SHA-256 over CBMC version, solver, exact CBMC flags, and
  # preprocessed C translation unit (`clang -E -P` under this harness's exact `-D` flags).
  digest=$(
    {
      printf 'cbmc=%s\nsolver=%s\ncommon=%s\ncpp=%s\nargs=%s\nfn=%s\n' \
        "$CBMC_VER" "$eff_solver" "$common_flags" "$extra_cpp" "$cbmc_args" "$fn"
      # shellcheck disable=SC2086
      "$cc_pre" -E -P $INC_FLAGS $extra_cpp "$SRC_FILE"
    } | sha256_stdin
  )
  short_dig=$(printf '%.12s' "$digest")
  stamp="${CACHE_DIR}/${label}_${digest}.ok"
  logf="${SCRATCH}/${idx}_${label}.log"
  rcf="${SCRATCH}/${idx}_${label}.rc"

  if [ "$no_cache" = "0" ] && [ -f "$stamp" ]; then
    printf '[cbmc %02d] %-48s CACHED (%s)\n' "$idx" "$label" "$short_dig" >"$logf"
    echo 0 >"$rcf"
    return 0
  fi

  t0=$(date +%s)
  # shellcheck disable=SC2086
  if "$cbmc_bin" $solver_flags $common_flags $INC_FLAGS $extra_cpp $cbmc_args \
      --function "$fn" "$SRC_FILE" >"${logf}.raw" 2>&1; then
    t1=$(date +%s)
    dt=$((t1 - t0))
    summary=$(grep -E '^\*\* [0-9]+ of [0-9]+ failed' "${logf}.raw" | tail -n 1 || true)
    rm -f "${CACHE_DIR}/${label}_"*.ok
    printf '%s\n' "$summary" >"$stamp"
    printf '[cbmc %02d] %-48s OK (%ss, %s) %s\n' "$idx" "$label" "$dt" "$eff_solver" "$summary" >"$logf"
    rm -f "${logf}.raw"
    echo 0 >"$rcf"
  else
    rc=$?
    {
      printf '[cbmc %02d] %-48s FAILED (exit=%d)\n' "$idx" "$label" "$rc"
      cat "${logf}.raw"
    } >"$logf"
    rm -f "${logf}.raw"
    echo "$rc" >"$rcf"
  fi
}

HARNESS_COUNT=0
PIDS=""
ACTIVE=0
MEM_IN_USE_MB=0

# A job is done when its harness wrote its status file, or when its process is gone or a zombie (a crashed job
# leaves no status file, which the summary below reports as a failure). Waiting for whichever job ends first keeps
# every slot busy: waiting for the oldest one let a 21-minute harness hold up the free slots (55 min instead of 17).
job_done() {
  if [ -f "$2" ]; then
    return 0
  fi
  st=$(ps -o stat= -p "$1" 2>/dev/null || true)
  case "$st" in
    ""|Z*) return 0 ;;
  esac
  return 1
}

wait_any_job() {
  while [ "$ACTIVE" -gt 0 ]; do
    still=""
    freed=0
    for entry in $PIDS; do
      pid=${entry%%:*}
      rest=${entry#*:}
      mb=${rest%%:*}
      rcf=${rest#*:}
      if job_done "$pid" "$rcf"; then
        wait "$pid" || true
        freed=$((freed + 1))
        MEM_IN_USE_MB=$((MEM_IN_USE_MB - mb))
      else
        still="${still:+$still }$entry"
      fi
    done
    PIDS=$still
    ACTIVE=$((ACTIVE - freed))
    if [ "$freed" -gt 0 ]; then
      return 0
    fi
    sleep 1
  done
}

schedule_harness() {
  fn=$1
  heavy=$2
  extra_cpp=$3
  cbmc_args=$4
  label=${5:-$fn}
  HARNESS_COUNT=$((HARNESS_COUNT + 1))
  need_mb=$(harness_mem_mb "$fn")
  # A harness that needs more than the whole budget still runs, alone.
  while [ "$ACTIVE" -ge "$JOBS" ] ||
    { [ "$ACTIVE" -gt 0 ] && [ $((MEM_IN_USE_MB + need_mb)) -gt "$MEM_BUDGET_MB" ]; }; do
    wait_any_job
  done
  run_one_harness "$HARNESS_COUNT" "$fn" "$heavy" "$extra_cpp" "$cbmc_args" "$label" &
  PIDS="${PIDS:+$PIDS }$!:${need_mb}:${SCRATCH}/${HARNESS_COUNT}_${label}.rc"
  ACTIVE=$((ACTIVE + 1))
  MEM_IN_USE_MB=$((MEM_IN_USE_MB + need_mb))
}

# 1..5: Pre-tokenizer proofs
for fn in proof_pretok_r50k proof_pretok_cl100k proof_pretok_o200k proof_pretok_qwen2 proof_pretok_metaspace; do
  schedule_harness "$fn" 0 "$BPE_BYTES_ONLY" "--unwind 6"
done

# 5b: The ASCII paths of the cl100k and o200k entry points match the general scanner on every input of up to 6 bytes
for fn in proof_ascii_pretok_cl100k proof_ascii_pretok_o200k; do
  schedule_harness "$fn" 0 "$BPE_BYTES_ONLY -DPTOK_CBMC_ASCII_PRETOK=1" \
    "--unwind 8"
done

# 6: Symbolic 0..4-byte stack vs lazy-heap BPE equivalence & round-trip
schedule_harness "proof_bpe_roundtrip_and_equiv" 1 \
  "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U" \
  "--unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,bpe_merge_large_heap_cached_into.2:8,hash_table_lookup_slot_prehashed.0:9 --unwind 6"

# 7: Homogeneous run BPE equivalence
schedule_harness "proof_bpe_homogeneous_equiv" 0 \
  "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U" \
  "--unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 --unwind 5"

# 8: Non-monotonic rank-inversion fallback
schedule_harness "proof_bpe_homogeneous_inv_fallback" 0 \
  "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U" \
  "--unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,proof_bpe_homogeneous_inv_fallback.0:9 --unwind 5"

# 9: The piece cache in the encoder (miss, hit, clear, generation wraparound, overwritten record)
UW_PIECE_CACHE="piece_cache_find.0:5,piece_cache_find.1:5,piece_cache_store.0:5,piece_cache_store.1:5,piece_cache_store.2:5"
schedule_harness "proof_piece_cache_equiv" 1 \
  "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=2U" \
  "--unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_hash_bytes32.0:4,ptok_encoder_clear_cache.0:5,ptok_encoder_clear_cache.1:3,$UW_PIECE_CACHE,proof_piece_cache_equiv.1:5,bpe_merge_small_stack_cached.0:3,bpe_merge_small_stack_cached.1:2,bpe_merge_small_stack_cached.2:2,bpe_merge_small_stack_cached.3:1,ptok_bpe_find_min_small.0:2,ptok_bpe_compact_left.0:2 --unwind 3"

# 9b: The piece cache's ring arena: symbolic stores and clears of three keys with symbolic hashes,
# lengths and tokens in an arena of symbolic capacity; a hit is always the key's own tokens
schedule_harness "proof_piece_cache_ring" 0 "$BPE_BYTES_ONLY" \
  "--unwindset $UW_PIECE_CACHE,proof_piece_cache_ring.0:5,proof_piece_cache_ring.1:5,proof_piece_cache_ring.2:4,proof_piece_cache_ring.3:5,proof_piece_cache_ring.4:4,proof_piece_cache_ring.5:4,proof_piece_cache_ring.6:4,proof_piece_cache_ring.7:5,proof_piece_cache_ring.8:4,proof_piece_cache_ring.9:4 --unwind 2"

# 10: Encoder scratch growth OOM rollback atomicity
schedule_harness "proof_encoder_oom_atomicity" 0 \
  "$BPE_BYTES_ONLY" \
  "--unwindset init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 --unwind 6"

# 11..12: Special token disallow & allow round-trip
UW_SPEC="init_cbmc_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_hash_bytes32.0:4,special_filter_is_empty.0:33,populate_valid_special_mask_words.0:33,populate_valid_special_mask_words.1:3,encode_with_specials_impl.0:33,encode_with_special_filters.0:4,encode_pretok_loop.0:3,find_earliest_special.0:4,PtokWire_slice_memeq_step.0:3,bpe_merge_small_stack_cached.0:3,bpe_merge_small_stack_cached.1:2,bpe_merge_small_stack_cached.2:2,bpe_merge_small_stack_cached.3:1,ptok_bpe_find_min_small.0:2,ptok_bpe_compact_left.0:2,ptok_decode_bytes.0:4"
for fn in proof_special_disallow proof_special_allow_roundtrip; do
  schedule_harness "$fn" 0 "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=2U" "--unwindset $UW_SPEC --unwind 3"
done

# 13: Base64 & decimal rank wire parser
schedule_harness "proof_wire_base64_and_rank" 0 "$BPE_BYTES_ONLY" "--unwind 5"

# 14..16: Compositional BPE_PAIRS + Metaspace expansion + symbolic ByteFallback/UTF-8 text decode
UW_BP_BASE="init_bpe_pairs_fixture.0:257,init_bpe_pairs_fixture.1:9,init_bpe_pairs_fixture.2:5,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:4,pair_merge_lookup_slot.0:3,ptok_hash_bytes32.0:6,slice_eq_fast.0:6,bpe_pairs_init_symbols.1:6,bpe_pairs_init_symbols.2:5,bpe_pairs_init_symbols.3:5"
schedule_harness "proof_bpe_pairs_and_metaspace_roundtrip" 1 \
  "-DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_WORDPIECE=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1 -DPTOK_SMALL_BPE_MAX=4U" \
  "--unwindset ${UW_BP_BASE},pretok_metaspace_split.0:5 --unwind 3"

schedule_harness "proof_bpe_pairs_cascade" 0 \
  "-DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_WORDPIECE=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1 -DPTOK_SMALL_BPE_MAX=5U" \
  "--unwindset ${UW_BP_BASE},bpe_pairs_encode_piece_into.3:4 --unwind 3"

# Loop numbers count every loop in ptok_decode_text, so adding a decoder branch shifts them
# (`cbmc --show-loops` lists them): .10 is the Metaspace byte loop and .14 the byte-fallback run.
schedule_harness "proof_decode_text_bytefallback_and_metaspace" 0 \
  "-DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_BPE_PAIRS=1 -DPTOK_CBMC_NO_WORDPIECE=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1" \
  "--unwindset proof_decode_text_bytefallback_and_metaspace.0:257,ptok_decode_text.10:5,ptok_decode_text.14:5 --unwind 3"

# 17: Unigram Viterbi DP round-trip
schedule_harness "proof_unigram_viterbi_roundtrip" 0 \
  "-DPTOK_CBMC_NO_BPE_PAIRS=1 -DPTOK_CBMC_NO_WORDPIECE=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1" \
  "--unwind 4"

# 18: Parallel newline split equivalence
schedule_harness "proof_parallel_split_equiv" 0 \
  "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=3U" \
  "--unwindset proof_parallel_split_equiv.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9 --unwind 4"

# 19..20: Linear backtracking BPE equivalence (1..2B symbolic + 3B concrete backtrack/orphan)
schedule_harness "proof_bpe_linear_backtrack_equiv" 1 \
  "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=2U" \
  "--unwindset proof_bpe_linear_backtrack_equiv.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_hash_bytes32.0:4,bpe_merge_linear_backtrack_into.2:4 --unwind 3"

schedule_harness "proof_bpe_linear_backtrack_concrete3" 0 \
  "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=6U" \
  "--unwindset proof_bpe_linear_backtrack_concrete3.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,bpe_merge_linear_backtrack_into.2:6 --unwind 4"

# 20: WordPiece greedy longest-match & BERT pre-tokenizer round-trip
schedule_harness "proof_wordpiece_and_bert_pretok_roundtrip" 0 \
  "-DPTOK_CBMC_NO_UNIGRAM=1 -DPTOK_CBMC_NO_BPE_PAIRS=1 -DPTOK_CBMC_ONLY_NON_BPE_BYTES=1" \
  "--unwindset proof_wordpiece_and_bert_pretok_roundtrip.0:9,insert_fixture_mergeable.0:2,hash_table_lookup_slot_prehashed.0:4,ptok_hash_bytes32.0:6,slice_eq_fast.0:6,pretok_bert.0:4,pretok_bert.1:4,encode_pretok_loop.0:4,encode_pretok_loop.1:4,ptok_wordpiece_encode_piece.0:4,ptok_wordpiece_encode_piece.1:3,ptok_wordpiece_encode_piece.2:3,ptok_wordpiece_encode_piece.3:3,ptok_wordpiece_encode_piece.4:3,ptok_wordpiece_encode_piece.5:3,ptok_decode_text.0:3,ptok_decode_text.1:6,ptok_decode_text.2:4,ptok_decode_text.3:6,ptok_decode_text.4:7,ptok_decode_text.5:3,apply_wp_cleanup_in_place.0:7,apply_wp_cleanup_in_place.1:7,apply_wp_cleanup_in_place.2:7,apply_wp_cleanup_in_place.3:7 --unwind 3"

# 22..25: Backtracking BPE: tables and pair validity, the encoder (1..2 bytes symbolic, all 3-byte pieces), and
# a failed allocation at each point of the table build (11 allocations; k = 12 builds completely). Allocation
# failure everywhere makes the whole build symbolic and out of reach, so 22..24 turn it off and 25 fails one
# allocation per run.
UW_BT="bt_build_tables.0:257,bt_build_tables.4:17,bt_build_tables.1:7,bt_build_tables.6:7,bt_build_tables.9:7,bt_build_tables.11:7,init_bt_fixture.0:9,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_bt_valid_pair.0:4,bt_canon_get.0:4,bt_edge_get.0:5,bt_edge_get.1:5"
schedule_harness "proof_bt_tables_and_pairs" 0 "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U" \
  "--no-malloc-may-fail --unwindset $UW_BT --unwind 5"
schedule_harness "proof_bt_encode_equiv" 0 "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U" \
  "--no-malloc-may-fail --unwindset $UW_BT,ptok_bt_encode_piece.0:4,ptok_bt_encode_piece.1:6,ptok_bt_encode_piece.2:3,ptok_bt_longest_prefix.0:3 --unwind 5"
schedule_harness "proof_bt_encode_all3" 0 "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U" \
  "--no-malloc-may-fail --unwindset $UW_BT,ptok_bt_encode_piece.0:4,ptok_bt_encode_piece.1:8,ptok_bt_encode_piece.2:4,ptok_bt_longest_prefix.0:4,proof_bt_encode_all3.0:28,proof_bt_encode_all3.1:28 --unwind 5"
for k in 1 2 3 4 5 6 7 8 9 10 11 12; do
  schedule_harness "proof_bt_build_oom" 0 "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=4U -DPTOK_CBMC_FAIL_ALLOC_AT=$k" \
    "--no-malloc-may-fail --unwindset $UW_BT --unwind 5" "proof_bt_build_oom_fail$k"
done

# 26..27: Backtracking BPE under each of the 24 rank orders of four tokens over {a, b}, some of which rank a token
# below a part of its last merge and must leave the tables unbuilt: pair validity, and the encoder on every string
# of 1..5 bytes. One run per order (a symbolic order makes the table build symbolic and did not finish in 40 min).
UW_RO="bt_build_tables.0:257,bt_build_tables.4:17,bt_build_tables.1:7,bt_build_tables.6:7,bt_build_tables.9:7,bt_build_tables.11:7,insert_fixture_mergeable.0:9,hash_table_lookup_slot_prehashed.0:9,ptok_bt_valid_pair.0:6,bt_canon_get.0:17,bt_edge_get.0:5,bt_edge_get.1:5,init_bt_rank_order_fixture.0:5,init_bt_rank_order_fixture.1:5,init_bt_rank_order_fixture.2:9,init_bt_rank_order_fixture.3:5,proof_bt_rank_order_pairs.0:7,proof_bt_rank_order_pairs.1:7,proof_bt_rank_order_encode.0:6,proof_bt_rank_order_encode.1:33,proof_bt_rank_order_encode.2:33,proof_bt_rank_order_encode.3:6,proof_bt_rank_order_encode.4:6,ptok_bt_encode_piece.0:6,ptok_bt_encode_piece.1:11,ptok_bt_encode_piece.2:6,ptok_bt_longest_prefix.0:6"
for k in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23; do
  for h in pairs encode; do
    schedule_harness "proof_bt_rank_order_$h" 0 "$BPE_BYTES_ONLY -DPTOK_SMALL_BPE_MAX=8U -DPTOK_CBMC_RANK_ORDER=$k" \
      "--no-malloc-may-fail --unwindset $UW_RO --unwind 9" "proof_bt_rank_order_${h}_$k"
  done
done

# 28: The 16-byte step of the tokenizer.json string reader. Each job reads SRC_FILE when it starts.
SRC_FILE="verification/cbmc/verify_hf_json.c"
schedule_harness "proof_json_take_plain16" 0 "" "--unwind 21"

while [ "$ACTIVE" -gt 0 ]; do
  wait_any_job
done

failed=0
i=1
while [ "$i" -le "$HARNESS_COUNT" ]; do
  for lf in "${SCRATCH}/${i}_"*.log; do
    cat "$lf"
  done
  for rf in "${SCRATCH}/${i}_"*.rc; do
    rc_val=$(cat "$rf")
    if [ "$rc_val" != "0" ]; then
      failed=1
    fi
  done
  i=$((i + 1))
done

if [ "$failed" != "0" ]; then
  echo "CBMC verification FAILED." >&2
  exit 1
fi

echo "All ${HARNESS_COUNT} CBMC proofs succeeded (jobs=${JOBS}, memory budget=${MEM_BUDGET_MB} MiB, solver=${solver_id})."
