#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

PY_VER="3.12"
PYINC=$(uv run --no-project --python "$PY_VER" python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
EXTSUF=$(uv run --no-project --python "$PY_VER" python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

mkdir -p build

# macOS and Linux differ in the compiler path, how a CPython extension is linked, and the shared
# library suffix. Other systems are not supported by this script.
case "$(uname -s)" in
  Darwin)
    CC_BENCH=/usr/bin/clang
    OPT_BENCH=-O2
    CXX_BENCH=/usr/bin/clang++
    EXT_LINK="-bundle -undefined dynamic_lookup"
    STRIP_LINK="-Wl,-dead_strip,-x"
    SECTION_FLAGS=""
    SHLIB_EXT=dylib
    SHLIB_LINK="-dynamiclib"
    BF_PLATFORM="-DBLING_FIRE_MAC"
    PCRE2_PREFIX=/opt/homebrew/opt/pcre2
    ;;
  Linux)
    CC_BENCH=${CC:-cc}
    OPT_BENCH=-O3
    CXX_BENCH=${CXX:-c++}
    EXT_LINK="-shared -pthread"
    STRIP_LINK="-Wl,--gc-sections,-s"
    SECTION_FLAGS="-ffunction-sections -fdata-sections"
    SHLIB_EXT=so
    SHLIB_LINK="-shared"
    BF_PLATFORM=""
    PCRE2_PREFIX=/usr
    ;;
  *)
    echo "make bench supports macOS and Linux only (found $(uname -s))" >&2
    exit 1
    ;;
esac

# Use the wheel's flags (setup.py: -O2 on macOS, -O3 on Linux, LTO, hidden visibility, and on Linux unused
# sections removed) for the CPython extension. The only difference is the symbol stripping at link time.
# shellcheck disable=SC2086
"$CC_BENCH" -std=c11 $OPT_BENCH -flto -fvisibility=hidden $SECTION_FLAGS -Wall -Wextra -Werror \
  $EXT_LINK -fPIC \
  -Inative/runtime -Inative/include -Inative/generated -Inative/src -I"$PYINC" \
  native/generated/PtokWire.c \
  native/src/ptok_utf8_ucat.c \
  native/src/ptok_pretok.c \
  native/src/ptok_unorm.c \
  native/src/ptok_vocab.c \
  native/src/ptok_unigram.c \
  native/src/ptok_hf_json.c \
  native/src/ptok_bpe.c \
  tools/pulsetok_pyext.c \
  $STRIP_LINK \
  -o "build/_pulsetok_pyext${EXTSUF}"

# Optionally build TokenDagger 0.1.1 (C++17 + PCRE2 JIT) if pcre2 headers/libs are installed
TD_ROOT="build/tokendagger_ext/tokendagger-0.1.1"
if [ -f "${PCRE2_PREFIX}/include/pcre2.h" ] && [ ! -f "${TD_ROOT}/tokendagger/_tokendagger_core${EXTSUF}" ]; then
  uv run --no-project --python "$PY_VER" python3 -c '
import io, json, pathlib, tarfile, urllib.request
dst = pathlib.Path("build/tokendagger_ext")
dst.mkdir(parents=True, exist_ok=True)
with urllib.request.urlopen("https://pypi.org/pypi/tokendagger/json", timeout=15) as r:
    url = json.load(r)["releases"]["0.1.1"][0]["url"]
with urllib.request.urlopen(url, timeout=15) as r:
    raw = r.read()
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    for m in tf.getmembers():
        if not m.name.endswith((".o", ".a", ".so")):
            tf.extract(m, dst, filter="data")
'
  # shellcheck disable=SC2086
  "$CXX_BENCH" -std=c++17 -O3 $EXT_LINK -fPIC -w \
    -I"${TD_ROOT}/src/tiktoken" -I"${TD_ROOT}/src" -I"${TD_ROOT}/extern/pybind11/include" \
    -I"$PYINC" -I"${PCRE2_PREFIX}/include" \
    "${TD_ROOT}/src/tiktoken/tiktoken.cpp" "${TD_ROOT}/src/py_binding.cpp" \
    -L"${PCRE2_PREFIX}/lib" -lpcre2-8 \
    -o "${TD_ROOT}/tokendagger/_tokendagger_core${EXTSUF}"
fi

# Build BlingFire's tokenizer library from a pinned commit: its PyPI wheel has no arm64 macOS binary.
# The benchmark reports BlingFire as n/a when this build is unavailable.
BF_ROOT="build/blingfire"
BF_COMMIT="18e9a19e586095fb60d629fa850fb610d5bca605"
if [ ! -f "${BF_ROOT}/libblingfiretokdll.${SHLIB_EXT}" ]; then
  mkdir -p "${BF_ROOT}/src"
  if (cd "${BF_ROOT}/src" && git init -q . && \
      git fetch -q --depth 1 https://github.com/microsoft/BlingFire.git "$BF_COMMIT" && \
      git checkout -q FETCH_HEAD); then
    # shellcheck disable=SC2086
    "$CXX_BENCH" -std=c++11 -O3 -DNDEBUG -DHAVE_ICONV_LIB -DHAVE_NO_SPECSTRINGS \
      -DBLING_FIRE_NOAP -DBLING_FIRE_NOWINDOWS $BF_PLATFORM $SHLIB_LINK -fPIC -w \
      -I"${BF_ROOT}/src/blingfireclient.library/inc" -I"${BF_ROOT}/src/blingfirecompile.library/inc" \
      "${BF_ROOT}"/src/blingfireclient.library/src/*.cpp "${BF_ROOT}"/src/blingfiretools/blingfiretokdll/*.cpp \
      -o "${BF_ROOT}/libblingfiretokdll.${SHLIB_EXT}" || echo "BlingFire build failed; continuing without it" >&2
  else
    echo "BlingFire source fetch failed; continuing without it" >&2
  fi
fi

# The `pulsetok` package imports an extension inside `python/pulsetok` before the one in `build/`, so a
# copy left there by an in-place build (`pip install -e .`, or a `uv run` without `--no-project`) is
# replaced with this run's build. This runs last so that nothing above can leave an older copy behind.
if [ -f "python/pulsetok/_pulsetok_pyext${EXTSUF}" ]; then
  cp "build/_pulsetok_pyext${EXTSUF}" "python/pulsetok/_pulsetok_pyext${EXTSUF}"
fi

uv run --no-project --python "$PY_VER" --no-build \
  --with tiktoken==0.14.0 \
  --with gigatoken==0.11.0 \
  --with rs-bpe==0.1.0 \
  --with splintr-rs==0.22.2 \
  --with quicktok-v1==0.4.0 \
  --with tokenizers==0.23.3 \
  --with regex \
  --with numpy \
  --with tokie==0.3.0 \
  --with kitoken==0.11.1 \
  --with "tensorflow>=2.21,<2.22" \
  --with tensorflow-text==2.21.1 \
  python3 tools/bench_compare.py
