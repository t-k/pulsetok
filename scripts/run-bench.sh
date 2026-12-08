#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

PY_VER="3.12"
PYINC=$(uv run --no-project --python "$PY_VER" python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
EXTSUF=$(uv run --no-project --python "$PY_VER" python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

mkdir -p build

# Use the wheel's optimization and visibility settings for the CPython extension.
/usr/bin/clang -std=c11 -Os -flto -fvisibility=hidden -Wall -Wextra -Werror \
  -bundle -undefined dynamic_lookup -fPIC \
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
  -Wl,-dead_strip,-x \
  -o "build/_pulsetok_pyext${EXTSUF}"

# Optionally build TokenDagger 0.1.1 (C++17 + PCRE2 JIT) if pcre2 headers/libs are installed
TD_ROOT="build/tokendagger_ext/tokendagger-0.1.1"
if [ -f /opt/homebrew/opt/pcre2/include/pcre2.h ] && [ ! -f "${TD_ROOT}/tokendagger/_tokendagger_core${EXTSUF}" ]; then
  uv run --python "$PY_VER" python3 -c '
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
  /usr/bin/clang++ -std=c++17 -O3 -bundle -undefined dynamic_lookup -fPIC -w \
    -I"${TD_ROOT}/src/tiktoken" -I"${TD_ROOT}/src" -I"${TD_ROOT}/extern/pybind11/include" \
    -I"$PYINC" -I/opt/homebrew/opt/pcre2/include \
    "${TD_ROOT}/src/tiktoken/tiktoken.cpp" "${TD_ROOT}/src/py_binding.cpp" \
    -L/opt/homebrew/opt/pcre2/lib -lpcre2-8 \
    -o "${TD_ROOT}/tokendagger/_tokendagger_core${EXTSUF}"
fi

uv run --no-project --python "$PY_VER" --no-build \
  --with tiktoken==0.14.0 \
  --with gigatoken==0.11.0 \
  --with rs-bpe==0.1.0 \
  --with splintr-rs==0.22.2 \
  --with quicktok-v1==0.4.0 \
  --with tokenizers==0.23.3 \
  --with regex \
  python3 tools/bench_compare.py
