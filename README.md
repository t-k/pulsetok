# pulsetok

`pulsetok` is a zero-dependency, formally verified **C11 LLM Tokenizer** (`libpulsetok.dylib` = **153.1 KiB**) supporting:
- **Phase 1 — OpenAI `tiktoken` Byte-Level BPE**: `r50k_base` / `gpt2` / `p50k_base` / `p50k_edit`, `cl100k_base`, and `o200k_base`, plus precompiled zero-copy `PTOK` v1 `mmap` images and special-token policies.
- **Phase 2 — HuggingFace `tokenizer.json` BPE**: Pure C11 RFC 8259 fail-close loader (`ptok_vocab_load_hf_json_{mem,file}`) and zero-copy `PTOK` v2 `mmap` images supporting GPT-2 / RoBERTa (`ByteLevel` `use_regex=true|false`, `add_prefix_space=true|false`) / Llama 3 (`ignore_merges=true`, up to `1,024` special tokens) / Qwen 2.5–3 & DeepSeek (`ByteLevel` + `IndividualDigits`), Llama 2 / Mistral / Gemma (`Metaspace` `▁` + `<0xXX>` `byte_fallback` + `Prepend/Replace` normalizer), explicit `(left_id, right_id) -> (rank, merged_id)` merges (`rank != merged_id`), and streaming zero-allocation `ptok_decode_text`.
- **Phase 3 — SentencePiece / HuggingFace `Unigram` Viterbi DP & Spec-Locked Extreme Optimization**: Optimal log-likelihood Viterbi forward-backward dynamic programming (`"type": "Unigram"`, `<0xXX>` `byte_fallback`, `fuse_unk`, `ByteLevel` Unigram), 4-ary (`d=4`) Floyd-heapified min-heap + L1-resident 32 KiB dynamic `(left_id, right_id) -> rank` pair cache, and `ptok_encode_ordinary_parallel` (POSIX `pthreads` chunk parallelism splitting only at PAL-verified independent `[0x21..0x7E]\n + \p{L}` or Metaspace `' '` boundaries, producing **bit-for-bit identical token IDs** to single-thread encoding).

Engineered with a **layered formal verification stack**:
- **Pure F\*** (`PtokBpeSpec.fst`, `PtokHfUnigramSpec.fst`) — BPE round-trip, unassigned-gap rejection, GPT-2 256-byte ↔ Unicode bijection, `<0xXX>` canonical bijection, Metaspace `never`/`always` round-trip, and integer-score Unigram Viterbi soundness & Bellman optimal substructure (`targeted-mutation-fstar`: **12/12 + 63/63 killed, 0 `SPEC GAP`s**).
- **Pulse + Unpatched KaRaMeL C11 Extraction** (`PtokWire.fst` → `native/generated/PtokWire.{c,h}`) — RFC 3629 UTF-8 decoder, RFC 4648 Base64 decoder, GPT-2 ByteLevel codec, `<0xXX>` parser, subslice equality, and `PTOK` v1/v2 first-8-byte header validator (**114/114 v2 header mutants killed, 0 `SPEC GAP`s**).
- **23 C-with-PAL (`c2pulse --portable`) Separation-Logic Kernels** — verified with `--report_assumes error` (zero assumes).
- **16 CBMC Bounded Model-Checking Harnesses** — `--bounds-check --pointer-check --memory-leak-check --malloc-may-fail --unwinding-assertions`.
- **Z3 `QF_BV` SIMD / CRC32C / Heap-Key Equivalence Proofs** (`7/7 unsat`), **TLA+ / TLC** (`20,080` reachable states), **PICT** (`101` rows), **Exhaustive 1,112,064-Scalar Unicode Audit**, **ASan / UBSan / TSan**, and **16,268 Differential Oracle Checks** against `tiktoken` 0.14.0 and HuggingFace `tokenizers` 0.23.3 (**0 divergences**).

## Head-to-Head Comparison Across 8 Tokenizer Engines (Apple Silicon ARM64)

Benchmarked via `make bench` (`tools/bench_compare.py`) against **7 major Rust and C++ OSS tokenizer engines**:
1. **`Gigatoken` 0.11.0** (Rust, Rayon multi-threading + 512 MiB persistent worker-local piece cache)
2. **`Quicktok` (`quicktok-v1` 0.4.0)** (C++ handwritten scanner + 2-byte trie + validity memos)
3. **`splintr-rs` 0.22.2** (Rust custom pre-tokenizer + piece memoization cache)
4. **GitHub `rs-bpe` 0.1.0** (Rust non-backtracking automaton + linear DP)
5. **`TokenDagger` 0.1.1** (C++17 + PCRE2 JIT)
6. **OpenAI `tiktoken` 0.14.0** (Rust `CoreBPE` + `fancy-regex`)
7. **HuggingFace `tokenizers` 0.23.3** (Rust `tokenizers`, BPE & Unigram)

### 1. Compiled Native Binary Footprint & Capabilities

| Engine | Language | Native Binary Size | Relative Size | `tiktoken` Exact? | HF `tokenizer.json` BPE & Unigram? |
| --- | --- | ---: | ---: | --- | --- |
| **`pulsetok` (`libpulsetok.dylib`)** | **Verified C11** | **153.1 KiB** (`156,800` B) | **1.0x** | **Yes (16,268/16,268 diff checks)** | **Yes (BPE + Metaspace + Unigram)** |
| **`pulsetok` (`_pulsetok_pyext.so`)** | **Verified C11 + CPython API** | **172.3 KiB** (`176,392` B) | **1.1x** | **Yes** | **Yes (BPE + Metaspace + Unigram)** |
| `Quicktok` (`_quicktok.so`) | C++ | 326.8 KiB (`334,624` B) | 2.1x | Yes | `.tiktoken` only |
| `TokenDagger` (`_tokendagger_core.so`) | C++17 + `libpcre2-8` | 346.0 KiB (+ `libpcre2`) | 2.3x+ | Yes | `.tiktoken` only |
| OpenAI `tiktoken` (`_tiktoken.so`) | Rust | 2,849.1 KiB (`2,917,472` B) | 18.6x | Reference | `.tiktoken` only |
| `Gigatoken` (`gigatoken.abi3.so`) | Rust | 9,257.4 KiB (`9,479,568` B) | 60.5x | Yes | BPE only (**no Unigram**) |
| HuggingFace `tokenizers` (`tokenizers.abi3.so`) | Rust | 9,393.8 KiB (`9,619,248` B) | 61.3x | **No** (`cl100k` lookahead divergence) | Reference (BPE + Unigram) |
| `splintr-rs` (`_core.abi3.so`, bundled vocabs) | Rust | 36,420.0 KiB (`37,294,032` B) | 237.8x | Yes | Built-in presets |
| GitHub `rs-bpe` (`bpe.so`, bundled vocabs) | Rust | 48,374.5 KiB (`49,535,472` B) | 315.9x | Yes | OpenAI presets |

### 2. Warm-Cache Vocabulary Initialization Latency

| Encoding | `Gigatoken` Parse + Build | `tiktoken` Parse + Build | `pulsetok` Parse + Build | `pulsetok` `.ptok` `mmap` + Bijective Audit | `pulsetok` Trusted `.ptok` `mmap` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | 43.34 ms | 34.14 ms | **8.27 ms (5.2x vs Giga)** | **3.57 ms (12.1x vs Giga)** | **0.0184 ms (2,355x vs Giga)** |
| `o200k_base` | 102.37 ms | 70.48 ms | **17.37 ms (5.9x vs Giga)** | **7.28 ms (14.1x vs Giga)** | **0.0240 ms (4,265x vs Giga)** |

### 3A. Single-Thread Cold-Cache Encoding Throughput (MiB/s — Per-Call Cache Cleared)

Before timing every row, `tools/bench_compare.py` asserts exact token-for-token equality against `tiktoken` across all 7 `tiktoken`-exact engines (`*` marks rows where HuggingFace `tokenizers` diverges from `tiktoken` on `cl100k_base` whitespace lookahead) plus lossless decoded byte equality. HuggingFace `tokenizers`, `splintr-rs`, and `pulsetok` clear their piece memoization caches before every call below (`Quicktok`, `rs-bpe`, `TokenDagger`, and `tiktoken` are stateless per call; `Gigatoken` uses a Rayon global worker pool and is compared in Table 3B).

| Encoding | Workload | HF `tokenizers` | `tiktoken` | `TokenDagger` | `rs-bpe` | `splintr-rs` | `Quicktok` | **`pulsetok` 1T Py (`list[int]`)** | **`pulsetok` 1T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 6.5* | 31.9 | 24.1 | 74.6 | 245.9 | 268.3 | **283.2** | **562.0** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 5.0* | 20.5 | 21.9 | 49.2 | 123.7 | 138.9 | 123.2 | **192.2** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 7.3* | 34.7 | 22.1 | 72.9 | 213.1 | 174.1 | 154.4 | **246.9** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 6.4 | 12.1 | 0.06 | 203.7 | 29.3 | 558.4 | **845.6** | **6110.8** |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 6.5 | 11.8 | 0.07 | 70.6 | 27.2 | **190.1** | 24.4 | 24.5 |
| `o200k_base` | English Prose (1 MiB) | 6.6 | 51.6 | 23.6 | 80.6 | 254.0 | 281.1 | **293.3** | **523.4** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 4.9 | 30.1 | 21.1 | 49.0 | 115.2 | 132.6 | 126.1 | **190.9** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 7.5 | 38.5 | 20.1 | 78.6 | 219.6 | 165.7 | 194.7 | **344.1** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 6.4 | 12.0 | 0.06 | 203.0 | 29.1 | 408.3 | **833.3** | **5976.1** |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 6.4 | 11.3 | 0.07 | 54.2 | 26.5 | **126.5** | 23.8 | 24.9 |

### 3B. Warm-Cache & Multi-Thread Peak Throughput (`pulsetok` 8T vs `Gigatoken` Warm Multi-Thread, MiB/s)

Output & concurrency contracts:
- **`Gigatoken` (`list[int]`)** and **`pulsetok` 8T Py (`list[int]`)**: both return a newly allocated Python `list[int]`.
- **`Gigatoken` (`ndarray[u32]`)**: uses Gigatoken's default Rayon thread pool + 512 MiB persistent worker-local piece cache and returns a newly allocated NumPy `uint32` array.
- **`pulsetok` 1T (warm C `u32[]`)** and **`pulsetok` 8T (C `u32[]`)**: `1T` writes directly into a caller-supplied C `uint32_t[]` buffer; `8T` encodes independent `[0x21..0x7E]\n + \p{L}` chunks across 8 POSIX `pthreads` into per-worker buffers (+ 512 KiB per-worker fixed-slot cache) and copies (`memcpy`) the concatenated IDs into the caller-supplied C `uint32_t[]` buffer without Python/NumPy object allocation.

| Encoding | Workload | `tiktoken` (buf) | `splintr` (warm) | `Gigatoken` (`list[int]`) | `Gigatoken` (`ndarray[u32]`) | **`pulsetok` 1T (warm C `u32[]`)** | **`pulsetok` 8T Py (`list[int]`)** | **`pulsetok` 8T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 34.0 | 252.2 | 386.3 | 1398.3 | 588.8 | **436.2 (1.13x vs Giga list)** | **2894.0 (2.07x vs Giga u32)** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 21.9 | 131.6 | 244.0 | 877.0 | 204.8 | **244.2 (1.00x vs Giga list)** | **984.6 (1.12x vs Giga u32)** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 38.2 | 209.6 | 229.4 | 639.6 | 242.0 | **306.9 (1.34x vs Giga list)** | **1389.5 (2.17x vs Giga u32)** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 12.1 | 1023.2 | 809.5 | 3052.5 | **5728.1** | **902.1**† | 2620.8† |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 11.8 | 564.4 | 447.8 | **2947.0**‡ | 25.7 | 23.8† | 25.5† |
| `o200k_base` | English Prose (1 MiB) | 56.3 | 266.3 | 392.3 | 1153.9 | 523.5 | **504.3 (1.29x vs Giga list)** | **2707.8 (2.35x vs Giga u32)** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 32.6 | 123.4 | 233.4 | 713.4 | 191.7 | **250.4 (1.07x vs Giga list)** | **968.1 (1.36x vs Giga u32)** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 42.1 | 218.8 | 218.6 | 451.3 | 342.3 | **342.8 (1.57x vs Giga list)** | **1926.2 (4.27x vs Giga u32)** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 11.9 | 885.2 | 655.5 | 1656.4 | **5719.4** | **894.3**† | **2802.3**† |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 11.6 | 434.3 | 376.8 | **1690.7**‡ | 25.0 | 23.8† | 25.0† |

*\*`†` On newline-free 64 KiB single-piece inputs, `ptok_encode_ordinary_parallel` finds 0 safe newline split boundaries and executes as 1 chunk. `‡` On repeated 64 KiB single-piece calls, `Gigatoken` and `splintr (warm)` cache the entire 64 KiB piece inside their unbounded/512 MiB persistent piece cache after warmup (`pulsetok` bounds cached piece keys to `<= 52` bytes so `ptok_piece_cache_slot_t` stays fixed-size 128 B = 512 KiB total).*

### 4. Phase 2 (`tokenizer.json` BPE) & Phase 3 (`SentencePiece Unigram` Viterbi DP) Throughput (MiB/s)

| Model Architecture | Workload (1 MiB) | HF `tokenizers` (cold) | HF `tokenizers` (warm) | **`pulsetok` Py (`list[int]`)** | **`pulsetok` 1T (C `u32[]`)** | **`pulsetok` 8T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | English Prose | 4.2 | 4.2 | **166.2** | **482.6** | **2162.5** |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | Japanese + Emoji | 5.6 | 5.6 | **137.0** | **341.9** | **1723.3** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | English Prose | 5.8 | 5.8 | **134.3** | **308.7** | **1633.9** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | Japanese + Emoji | 8.4 | 8.4 | **120.0** | **151.7** | **861.9** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | English Prose | 5.7 | 5.7 | **188.8** | **368.5** | **1779.0** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | Japanese + Emoji | 8.9 | 8.9 | **172.3** | **231.6** | **1172.3** |

## Building & Running Verification Gates

```sh
make build           # Builds test_main, ptok_cli, and libpulsetok.dylib (-std=c11 -O3 -flto -Wall -Wextra -Werror)
make test            # Runs C11 unit, PTOK v1/v2 tamper, 300-special, 64 KiB thread stack, and 16-thread parallel tests
make diff-test       # Runs 16,268 differential checks across tiktoken 0.14.0 & HuggingFace tokenizers 0.23.3 + 8T Py stress
make bench           # Runs 8-engine head-to-head benchmark (saves build/bench_results.json)
make verify-all      # Runs verify-ucat, PICT, TLA+, Z3 QF_BV, F*/Pulse+KaRaMeL, 23 PAL kernels, 16 CBMC proofs, unit, and diff tests
make verify-mutation # Runs targeted-mutation-fstar and targeted-mutation-c (tmtc)
```

See [VERIFICATION.md](VERIFICATION.md) for the complete verification matrix and explicit Trusted Computing Base (TCB) boundaries.
