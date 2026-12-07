# pulsetok

`pulsetok` is a dependency-free C11 Byte-Level BPE tokenizer compatible with OpenAI `tiktoken` (`r50k_base` / `gpt2` / `p50k_base` / `p50k_edit`, `cl100k_base`, and `o200k_base`), engineered with a **layered formal verification architecture**.

It combines **Pure F\*** BPE round-trip and unassigned-gap proofs, **Pulse + unpatched KaRaMeL C11 extraction**, **19 C-with-PAL (`c2pulse --portable`) separation-logic kernels**, **Z3 `QF_BV` SIMD/CRC32C/heap-key equivalence proofs**, **10 CBMC bounded model-checking harnesses (`--memory-leak-check --malloc-may-fail`)**, **TLA+ / TLC** lazy-heap protocol verification, **PICT** pairwise models, **Targeted Mutation Testing** (`targeted-mutation-fstar` + `tmtc`), and **9,870 differential checks** against `tiktoken` 0.14.0.

## Head-to-Head Comparison Across 7 BPE Engines (Apple Silicon ARM64, Single-Thread)

Benchmarked via `make bench` (`tools/bench_compare.py`) against **6 major Rust and C++ OSS BPE engines**:
- **OpenAI `tiktoken` 0.14.0** (Rust + `fancy-regex`)
- **GitHub `rs-bpe` 0.1.0** (Rust non-backtracking automaton + linear DP)
- **`splintr-rs` 0.22.2** (Rust custom pre-tokenizer + piece memoization cache)
- **`Quicktok` (`quicktok-v1` 0.4.0)** (C++ handwritten scanner + 2-byte trie + validity memos)
- **`TokenDagger` 0.1.1** (C++17 + PCRE2 JIT)
- **HuggingFace `tokenizers` 0.23.3** (Rust `tokenizers`)

### 1. Compiled Native Binary Footprint & `tiktoken` Exactness

| Engine | Language | Native Binary Size | Relative Size | `tiktoken` Token-Exact? |
| --- | --- | ---: | ---: | --- |
| **`pulsetok` (`libpulsetok.dylib`)** | **Verified C11** | **102.2 KiB** (`104,672` B) | **1.0x** | **Yes (9,870/9,870 diff checks)** |
| **`pulsetok` (`_pulsetok_pyext.so`)** | **Verified C11 + CPython API** | **120.7 KiB** (`123,560` B) | **1.2x** | **Yes** |
| `Quicktok` (`_quicktok.so`) | C++ | 326.8 KiB (`334,624` B) | 3.2x | Yes |
| `TokenDagger` (`_tokendagger_core.so`) | C++17 + `libpcre2-8` | 346.0 KiB (+ `libpcre2`) | 3.4x+ | Yes |
| OpenAI `tiktoken` (`_tiktoken.so`) | Rust | 2,849.1 KiB (`2,917,472` B) | 27.9x | Reference |
| HuggingFace `tokenizers` (`tokenizers.abi3.so`) | Rust | 9,393.8 KiB (`9,619,248` B) | 91.9x | **No** (token differences observed on `cl100k_base`) |
| `splintr-rs` (`_core.abi3.so`, bundled vocabs) | Rust | 36,420.0 KiB (`37,294,032` B) | 356.3x | Yes |
| GitHub `rs-bpe` (`bpe.so`, bundled vocabs) | Rust | 48,374.5 KiB (`49,535,472` B) | 473.2x | Yes |

### 2. Warm-Cache Vocabulary Initialization Latency

| Encoding | `tiktoken` `.tiktoken` Parse + Build | `pulsetok` `.tiktoken` Parse + Build | `pulsetok` `.ptok` `mmap` + Full Bijective Audit | `pulsetok` Trusted `.ptok` `mmap` |
| --- | ---: | ---: | ---: | ---: |
| `cl100k_base` | 33.61 ms | **8.46 ms (3.97x)** | **3.67 ms (9.2x)** | **0.0139 ms (2,415x)** |
| `o200k_base` | 69.21 ms | **17.28 ms (4.01x)** | **7.40 ms (9.4x)** | **0.0197 ms (3,512x)** |

### 3. Single-Thread Encoding Throughput (MiB/s — Per-Call Cold Piece Cache)

To avoid cross-iteration whole-document cache inflation, HuggingFace `tokenizers`, `splintr-rs`, and `pulsetok` all clear their internal BPE / piece memoization caches **before every call** in the table below (`splintr` cold vs `pulsetok Py` cold & `pulsetok Buf(C)` cold).
- **`pulsetok Py`**: CPython C-API extension (`_pulsetok_pyext.so`) taking a Python `str` and materializing a fresh Python `list[int]`, matching the exact Python interface of `HF`, `tiktoken`, `TokenDagger`, `rs-bpe`, `splintr`, and `Quicktok`.
- **`pulsetok Buf(C)`**: Direct C API (`ptok_encode_ordinary_reuse`) writing `uint32_t` token IDs into a caller-reused buffer without Python `PyLong` list allocation. (For comparison, `tiktoken`'s zero-list buffer API `encode_to_tiktoken_buffer` runs at `11.8–55.7 MiB/s`, and `splintr.encode_raw` runs at `125.5–268.9 MiB/s` on prose/code/Japanese.)

| Encoding | Workload | HF `tokenizers` | `tiktoken` | `TokenDagger` | `rs-bpe` | `splintr-rs` | `Quicktok` | **`pulsetok` Py** | **`pulsetok` Buf (C)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 6.4* | 32.5 | 24.4 | 75.1 | 248.7 | 276.1 | **276.9** | **514.4** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 5.0* | 20.5 | 22.0 | 48.7 | 132.4 | 153.3 | 128.2 | **200.5** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 7.2* | 34.8 | 22.3 | 72.2 | 202.3 | 168.8 | 136.1 | **192.8** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 6.4 | 11.9 | 0.06 | 209.2 | 29.5 | 549.8 | **837.9** | **3694.0** |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 6.5 | 11.5 | 0.07 | 72.3 | 27.3 | **190.5** | 16.0 | 16.1 |
| `o200k_base` | English Prose (1 MiB) | 6.4 | 51.6 | 23.8 | 80.9 | 265.3 | 285.5 | **295.3** | **484.9** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 4.9 | 29.9 | 21.3 | 47.9 | 120.0 | 134.4 | 127.3 | **196.6** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 7.4 | 38.2 | 20.6 | 80.1 | 216.0 | 166.3 | 171.5 | **265.9** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 6.5 | 12.0 | 0.06 | 212.1 | 29.4 | 427.6 | **851.4** | **5060.7** |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 6.3 | 11.4 | 0.07 | 53.4 | 25.7 | **125.9** | 15.5 | 15.6 |

*\*HuggingFace `tokenizers` constructed via `Split(Regex(pat_str)) + ByteLevel` exhibits minor token-sequence divergences from `tiktoken` on `cl100k_base` prose/code/Japanese corpora (`hf_tokenizers_tiktoken_exact: false` in `bench_results.json`).*

### 4. Decoding Throughput (`list[int] -> bytes` & C Buffer `uint32_t* -> uint8_t*`, MiB/s)

| Encoding | Workload | `Quicktok` Py | `tiktoken` Py | `splintr-rs` Py | **`pulsetok` Py** | **`pulsetok` Buf (C)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 373.0 | 513.3 | 545.0 | **1166.4** | **1670.5** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 199.9 | 213.4 | 282.9 | **511.0** | **603.4** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 194.9 | 262.8 | 301.7 | **745.0** | **1151.8** |
| `o200k_base` | English Prose (1 MiB) | 391.8 | 526.2 | 567.5 | **1216.8** | **1735.1** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 196.8 | 211.1 | 272.9 | **501.5** | **597.4** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 293.5 | 393.9 | 435.5 | **956.2** | **1470.7** |

## Building & Running Verification Gates

```sh
make build           # Builds test_main, ptok_cli, and libpulsetok.dylib (-std=c11 -O3 -flto -Wall -Wextra -Werror)
make test            # Runs C11 unit, corruption, cache, and boundary integration tests
make diff-test       # Runs 9,870+ differential checks across r50k/cl100k/o200k against tiktoken 0.14.0
make bench           # Runs 7-engine head-to-head benchmark (saves build/bench_results.json)
make verify-all      # Runs verify-ucat, PICT, TLA+, Z3 QF_BV, F*/Pulse+KaRaMeL, C-with-PAL, CBMC, unit, and diff tests
make verify-mutation # Runs targeted-mutation-fstar and targeted-mutation-c (tmtc)
```

See [VERIFICATION.md](VERIFICATION.md) for the complete verification matrix and explicit Trusted Computing Base (TCB) boundaries.
