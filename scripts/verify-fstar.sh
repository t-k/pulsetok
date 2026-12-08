#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

fstar=${FSTAR_EXE:-$(command -v fstar.exe 2>/dev/null || echo "$HOME/.local/share/toolchains/fstar/current/bin/fstar.exe")}
krml=${KARAMEL_EXE:-$(command -v krml 2>/dev/null || echo "$HOME/.local/share/toolchains/fstar/current/bin/krml")}
pulse_lib=${PULSE_LIB:-"$HOME/.local/share/toolchains/fstar/current/lib/pulse"}

if [ ! -x "$fstar" ]; then
  echo "fstar.exe not found at $fstar" >&2
  exit 1
fi
if [ ! -x "$krml" ]; then
  echo "krml not found at $krml" >&2
  exit 1
fi

inc_args="--include proof/fstar"
if [ -d "$pulse_lib" ]; then
  inc_args="$inc_args --include $pulse_lib"
fi

cache=build/fstar-proof
if [ "${PTOK_VERIFY_NOCACHE:-0}" = "1" ]; then
  # Check every module again instead of reusing `.checked` files from an earlier run.
  mkdir -p build
  cache=$(mktemp -d build/fstar-proof-nocache.XXXXXX)
fi
mkdir -p "$cache"
scratch=$(mktemp -d "$cache/extract.XXXXXX")
if [ "$cache" = build/fstar-proof ]; then
  trap 'rm -rf "$scratch"' EXIT
else
  trap 'rm -rf "$cache"' EXIT
fi

for module in PtokBpeSpec PtokHfUnigramSpec PtokWire; do
  echo "[fstar] Verifying proof/fstar/$module.fst ..."
  # shellcheck disable=SC2086
  "$fstar" --report_assumes error --z3rlimit 30 --warn_error -288 \
    $inc_args --cache_checked_modules --cache_dir "$cache" \
    "proof/fstar/$module.fst"
done

update=${1:-}

extract_bundle() {
  bundle=$1
  src_fst=$2
  dest=$3
  shift 3

  extract_dir="$scratch/$bundle"
  mkdir -p "$extract_dir"
  echo "[krml] Extracting $bundle -> $dest/$bundle.{c,h} ..."
  entry_args=""
  for fn in "$@"; do
    entry_args="$entry_args --custard_entry ${bundle}.${fn}"
  done

  # shellcheck disable=SC2086
  "$fstar" $inc_args --cache_dir "$cache" --codegen KrmlC \
    $entry_args -o "$extract_dir/${bundle}.krml" "$src_fst"

  "$krml" -minimal -drop Prims -ftail-calls -add-early-include '"ptok_krml_runtime.h"' \
    -bundle "Custard=*[rename=${bundle},rename-prefix]" \
    -skip-compilation -tmpdir "$extract_dir" "$extract_dir/${bundle}.krml"

  if grep -q 'init_globals' "$extract_dir/${bundle}.h"; then
    echo "ERROR: Extracted ${bundle}.h must not require mutable global initialization" >&2
    exit 1
  fi

  mkdir -p "$extract_dir/stable"
  for file in "${bundle}.c" "${bundle}.h"; do
    sed 's/[[:blank:]]*$//; /KaRaMeL invocation:/d; ${/^$/d;}' "$extract_dir/$file" > "$extract_dir/stable/$file"
  done

  if [ "$update" = "--update" ]; then
    mkdir -p "$dest"
    cp "$extract_dir/stable/${bundle}.c" "$extract_dir/stable/${bundle}.h" "$dest/"
    echo "[krml] Updated $dest/${bundle}.{c,h}"
  else
    diff -u "$dest/${bundle}.c" "$extract_dir/stable/${bundle}.c"
    diff -u "$dest/${bundle}.h" "$extract_dir/stable/${bundle}.h"
    echo "[krml] $bundle extraction diff verified OK"
  fi
}

extract_bundle "PtokWire" "proof/fstar/PtokWire.fst" "native/generated" \
  utf8_decode_step b64std_decode_byte slice_memeq gpt2_byte_to_cp gpt2_cp_to_byte parse_hex_byte_token ptok_check_magic8
