#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

uv run --no-project --with tiktoken==0.14.0 --with regex python3 tools/gen_ucat_table.py --check
uv run --no-project --with tokenizers==0.23.3 python3 tools/gen_unorm_table.py --check
