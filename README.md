# pulsetok

`pulsetok` is a dependency-free, formally verified C11 Byte-Level BPE tokenizer compatible with OpenAI `tiktoken` (`r50k_base` / `gpt2` / `p50k_base`, `cl100k_base`, and `o200k_base`).

It combines **Pure F\***, **Pulse + unpatched KaRaMeL C11 extraction**, **C-with-PAL (`c2pulse`)**, **Z3 `QF_BV` SIMD/bit-vector equivalence proofs**, **CBMC bounded model checking (`--malloc-may-fail`)**, **TLA+ / TLC**, **PICT**, **Targeted Mutation Testing**, and an exhaustive **differential oracle against `tiktoken` 0.14.0**.

## Key Properties & Head-to-Head Results (Apple Silicon ARM64)

- **33.4x smaller binary**: `libpulsetok.dylib` is **85.8 KiB** vs `_tiktoken` Rust extension's **2,867.1 KiB**.
- **28x–610x faster cold initialization**: zero-copy `PTOK` v1 `mmap` image loads `o200k_base` in **0.20 ms** (`3.80 ms` with full hardware CRC32C + structural table audit) vs `tiktoken`'s **122.5 ms**.
- **Zero regex engine dependency**: deterministic linear-time pre-tokenizers for `r50k_base`, `cl100k_base`, and `o200k_base` backed by an exact 8-class Unicode lookup table verified across all **1,112,064** Unicode scalar values against `tiktoken` 0.14.0 (`CoreBPE`), accelerated by Z3-verified 16-byte ARM64 NEON / x86-64 SSE2 scanners.
- **Faster encoding & decoding across workloads** (in-process buffer API comparison against `tiktoken` 0.14.0):

| Encoding | Workload | `tiktoken` (MiB/s) | `pulsetok` (MiB/s) | Encode Speedup | Decode Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 24.7 | 143.7 | **5.82x** | **3.39x** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 9.7 | 112.9 | **11.59x** | **3.02x** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 28.2 | 75.2 | **2.66x** | **4.35x** |
| `cl100k_base` | Adversarial Long Piece (64 KiB) | 8.0 | 10.6 | **1.33x** | **3.72x** |
| `o200k_base` | English Prose (1 MiB) | 37.0 | 191.4 | **5.17x** | **3.34x** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 25.4 | 99.9 | **3.94x** | **3.06x** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 24.8 | 46.0 | **1.85x** | **3.79x** |
| `o200k_base` | Adversarial Long Piece (64 KiB) | 7.9 | 10.8 | **1.36x** | **3.75x** |

## Building & Running Verification Gates

```sh
make build           # Builds test_main, ptok_cli, and libpulsetok.dylib (-std=c11 -O3 -flto -Wall -Wextra -Werror)
make test            # Runs C11 unit & boundary integration tests
make diff-test       # Runs 9,834+ differential checks across r50k/cl100k/o200k against tiktoken 0.14.0
make bench           # Runs head-to-head benchmark vs Rust tiktoken
make verify-all      # Runs PICT, TLA+, Z3 QF_BV, F*/Pulse+KaRaMeL, C-with-PAL, CBMC, unit, and diff tests
make verify-mutation # Runs targeted-mutation-fstar and targeted-mutation-c (tmtc)
```

See [VERIFICATION.md](VERIFICATION.md) for the complete verification matrix and explicit Trusted Computing Base (TCB) boundaries.
