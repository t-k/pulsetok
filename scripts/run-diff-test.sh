#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

uv run --no-project --python 3.12 --no-build \
  --with tiktoken==0.14.0 \
  --with tokenizers==0.23.3 \
  --with regex \
  python3 tools/diff_oracle.py
