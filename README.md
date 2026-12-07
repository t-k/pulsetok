# pulsetok

`pulsetok` is a dependency-free C11 Byte-Level BPE tokenizer compatible with OpenAI `tiktoken` (`r50k_base` / `gpt2` / `p50k_base` / `p50k_edit`, `cl100k_base`, and `o200k_base`), engineered with a **layered formal verification architecture**.

It combines **Pure F\*** BPE round-trip and unassigned-gap proofs, **Pulse + unpatched KaRaMeL C11 extraction**, **19 C-with-PAL (`c2pulse --portable`) separation-logic kernels**, **Z3 `QF_BV` SIMD/CRC32C/heap-key equivalence proofs**, **8 CBMC bounded model-checking harnesses (`--memory-leak-check --malloc-may-fail`)**, **TLA+ / TLC** lazy-heap protocol verification, **PICT** pairwise models, **Targeted Mutation Testing** (`targeted-mutation-fstar` + `tmtc`), and **9,870 differential checks** against `tiktoken` 0.14.0.

## Key Properties & Head-to-Head Results vs Rust `tiktoken` 0.14.0 (Apple Silicon ARM64)

- **28.1x smaller compiled binary**: `libpulsetok.dylib` is **101.9 KiB** (`104,368` bytes) vs `_tiktoken.cpython-314-darwin.so` at **2,867.1 KiB** (`2,935,904` bytes).
- **Zero regex engine dependency**: deterministic linear-time pre-tokenizers for `r50k_base`, `cl100k_base`, and `o200k_base` (including the sole non-ASCII Unicode contraction fold `U+017F` `'ſ'`) backed by a two-stage 8-class Unicode table exhaustively verified across all **1,112,064** Unicode scalar values against `tiktoken` 0.14.0 (`CoreBPE`), accelerated by Z3-verified 16-byte ARM64 NEON / x86-64 SSE2 scanners.
- **Faster warm-cache initialization in both `.tiktoken` and `.ptok` `mmap` modes**:

| Encoding | `tiktoken` `.tiktoken` Parse + Build | `pulsetok` `.tiktoken` Parse + Build | `pulsetok` `.ptok` `mmap` + Full Audit (`verify_crc=true`) | `pulsetok` Trusted `.ptok` `mmap` (`verify_crc=false`) |
| --- | ---: | ---: | ---: | ---: |
| `cl100k_base` | 36.78 ms | **8.90 ms (4.13x)** | **3.82 ms (9.6x)** | **0.015 ms (2,418x)** |
| `o200k_base` | 91.53 ms | **22.82 ms (4.01x)** | **9.05 ms (10.1x)** | **0.023 ms (4,046x)** |

- **Faster encoding across all workloads in both Buffer API and End-to-End Python `list[int]` views**:
  - **Buffer API View (`Buf`)**: compares `tiktoken` `CoreBPE.encode_to_tiktoken_buffer(text, set())` (its fastest zero-Python-list Rust `u32` buffer wrapper API from Python `str`) against `ptok_encode_ordinary_reuse` on UTF-8 byte buffers into a caller-reused C `uint32_t` buffer, and `CoreBPE.decode_bytes` against `ptok_decode_bytes` into a caller-reused C `uint8_t` buffer.
  - **End-to-End Python View (`Py`)**: compares `CoreBPE.encode_ordinary(text) -> list[int]` (compiled PyO3 CPython extension) against calling `libpulsetok.dylib` through stock Python `ctypes` **including** per-call `text.encode("utf-8")`, fresh output buffer allocation, and materializing a fresh Python `list[int]`. *(Note: for decoding from a Python `list[int]`, stock `ctypes` varargs `(c_uint32 * N)(*ids)` unpacks $N$ Python integers in bytecode at `38–189 MiB/s`; passing contiguous `uint32_t` buffers / NumPy arrays runs at the C buffer decode rates shown below.)*

| Encoding | Workload | `tiktoken` Buf (MiB/s) | `pulsetok` Buf (MiB/s) | Buf Encode Speedup | `tiktoken` Py `list[int]` (MiB/s) | `pulsetok` `ctypes` `list[int]` (MiB/s) | Py Encode Speedup | Buf Decode (`pulsetok` vs `tiktoken`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 30.6 | 204.8 | **6.69x** | 28.4 | 107.7 | **3.80x** | 1484.0 vs 436.0 MiB/s (**3.40x**) |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 17.6 | 139.5 | **7.92x** | 16.5 | 71.9 | **4.37x** | 544.7 vs 175.9 MiB/s (**3.10x**) |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 30.5 | 66.4 | **2.18x** | 27.3 | 41.1 | **1.50x** | 980.9 vs 211.8 MiB/s (**4.63x**) |
| `cl100k_base` | Adversarial Long Piece (64 KiB) | 8.7 | 12.9 | **1.48x** | 9.7 | 12.6 | **1.31x** | 3835.4 vs 903.2 MiB/s (**4.25x**) |
| `o200k_base` | English Prose (1 MiB) | 42.6 | 196.8 | **4.62x** | 38.6 | 118.3 | **3.06x** | 1558.4 vs 439.1 MiB/s (**3.55x**) |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 31.7 | 170.2 | **5.36x** | 29.3 | 87.4 | **2.98x** | 616.7 vs 212.4 MiB/s (**2.90x**) |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 41.8 | 68.6 | **1.64x** | 37.8 | 51.3 | **1.36x** | 1459.4 vs 383.9 MiB/s (**3.80x**) |
| `o200k_base` | Adversarial Long Piece (64 KiB) | 12.0 | 16.2 | **1.34x** | 11.9 | 15.8 | **1.33x** | 4480.3 vs 1045.9 MiB/s (**4.28x**) |

## Building & Running Verification Gates

```sh
make build           # Builds test_main, ptok_cli, and libpulsetok.dylib (-std=c11 -O3 -flto -Wall -Wextra -Werror)
make test            # Runs C11 unit, corruption, and boundary integration tests
make diff-test       # Runs 9,870+ differential checks across r50k/cl100k/o200k against tiktoken 0.14.0
make bench           # Runs head-to-head benchmark vs Rust tiktoken (saves build/bench_results.json)
make verify-all      # Runs verify-ucat, PICT, TLA+, Z3 QF_BV, F*/Pulse+KaRaMeL, C-with-PAL, CBMC, unit, and diff tests
make verify-mutation # Runs targeted-mutation-fstar and targeted-mutation-c (tmtc)
```

See [VERIFICATION.md](VERIFICATION.md) for the complete verification matrix and explicit Trusted Computing Base (TCB) boundaries.
