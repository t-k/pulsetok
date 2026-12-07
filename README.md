# pulsetok

`pulsetok` is a dependency-free C11 Byte-Level BPE tokenizer compatible with OpenAI `tiktoken` (`r50k_base` / `gpt2` / `p50k_base` / `p50k_edit`, `cl100k_base`, and `o200k_base`), engineered with a **layered formal verification architecture**.

It combines **Pure F\*** BPE round-trip and unassigned-gap proofs, **Pulse + unpatched KaRaMeL C11 extraction**, **19 C-with-PAL (`c2pulse --portable`) separation-logic kernels**, **Z3 `QF_BV` SIMD/CRC32C/heap-key equivalence proofs**, **8 CBMC bounded model-checking harnesses (`--memory-leak-check --malloc-may-fail`)**, **TLA+ / TLC** lazy-heap protocol verification, **PICT** pairwise models, **Targeted Mutation Testing** (`targeted-mutation-fstar` + `tmtc`), and **9,870 differential checks** against `tiktoken` 0.14.0.

## Key Properties & Head-to-Head Results vs Rust `tiktoken` 0.14.0 (Apple Silicon ARM64)

- **28.1x smaller compiled binary**: `libpulsetok.dylib` is **101.9 KiB** (`104,368` bytes) vs `_tiktoken.cpython-314-darwin.so` at **2,867.1 KiB** (`2,935,904` bytes).
- **Zero regex engine dependency**: deterministic linear-time pre-tokenizers for `r50k_base`, `cl100k_base`, and `o200k_base` (including the sole non-ASCII Unicode contraction fold `U+017F` `'ſ'`) backed by a two-stage 8-class Unicode table exhaustively verified across all **1,112,064** Unicode scalar values against `tiktoken` 0.14.0 (`CoreBPE`), accelerated by Z3-verified 16-byte ARM64 NEON / x86-64 SSE2 scanners.
- **Faster warm-cache initialization in both `.tiktoken` and `.ptok` `mmap` modes**:

| Encoding | `tiktoken` `.tiktoken` Parse + Build | `pulsetok` `.tiktoken` Parse + Build | `pulsetok` `.ptok` `mmap` + Full Audit (`verify_crc=true`) | `pulsetok` Trusted `.ptok` `mmap` (`verify_crc=false`) |
| --- | ---: | ---: | ---: | ---: |
| `cl100k_base` | 35.46 ms | **8.60 ms (4.12x)** | **3.54 ms (10.0x)** | **0.075 ms (470.5x)** |
| `o200k_base` | 76.91 ms | **17.89 ms (4.30x)** | **7.17 ms (10.7x)** | **0.129 ms (598.3x)** |

- **Faster encoding across all workloads in both C Buffer and End-to-End Python `list[int]` views**:
  - **Buffer View (`Buf`)**: compares `tiktoken` `CoreBPE.encode_to_tiktoken_buffer` (its zero-Python-list Rust `u32` buffer path) against `ptok_encode_ordinary_reuse` into a caller-reused `uint32_t` buffer, and `CoreBPE.decode_bytes` against `ptok_decode_bytes` into a caller-reused `uint8_t` buffer.
  - **End-to-End Python View (`Py`)**: compares `CoreBPE.encode_ordinary(text) -> list[int]` (compiled PyO3 CPython extension) against calling `libpulsetok.dylib` through stock Python `ctypes` **including** `text.encode("utf-8")`, per-call output buffer allocation, and materializing a fresh Python `list[int]`. *(Note: for decoding from a Python `list[int]`, stock `ctypes` varargs `(c_uint32 * N)(*ids)` unpacks $N$ Python integers in bytecode at `48–185 MiB/s`; passing contiguous `uint32_t` buffers / NumPy arrays runs at the C buffer decode rates shown below.)*

| Encoding | Workload | `tiktoken` Buf (MiB/s) | `pulsetok` Buf (MiB/s) | Buf Encode Speedup | `tiktoken` Py `list[int]` (MiB/s) | `pulsetok` `ctypes` `list[int]` (MiB/s) | Py Encode Speedup | Buf Decode (`pulsetok` vs `tiktoken`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 34.3 | 236.9 | **6.92x** | 32.2 | 123.2 | **3.83x** | 1656.7 vs 488.0 MiB/s (**3.39x**) |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 20.8 | 169.4 | **8.13x** | 18.8 | 83.6 | **4.46x** | 611.2 vs 208.0 MiB/s (**2.94x**) |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 38.1 | 80.7 | **2.12x** | 34.0 | 52.5 | **1.54x** | 1120.1 vs 265.7 MiB/s (**4.22x**) |
| `cl100k_base` | Adversarial Long Piece (64 KiB) | 11.9 | 16.4 | **1.38x** | 11.8 | 15.9 | **1.35x** | 4781.6 vs 1079.6 MiB/s (**4.43x**) |
| `o200k_base` | English Prose (1 MiB) | 50.3 | 249.4 | **4.95x** | 49.3 | 120.9 | **2.45x** | 1566.8 vs 472.3 MiB/s (**3.32x**) |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 30.9 | 173.8 | **5.62x** | 28.4 | 86.7 | **3.05x** | 624.6 vs 205.8 MiB/s (**3.03x**) |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 41.7 | 69.2 | **1.66x** | 37.7 | 42.3 | **1.12x** | 1367.5 vs 313.7 MiB/s (**4.36x**) |
| `o200k_base` | Adversarial Long Piece (64 KiB) | 9.5 | 14.2 | **1.50x** | 9.7 | 15.1 | **1.56x** | 3904.2 vs 1007.8 MiB/s (**3.87x**) |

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
