#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

uv run --with tiktoken==0.14.0 --with regex python3 tools/bench_compare.py
