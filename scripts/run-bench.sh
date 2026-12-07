#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

uv run --with tiktoken python3 tools/bench_compare.py
