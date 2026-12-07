# pulsetok

`pulsetok` is a zero-dependency, formally verified **C11 LLM Tokenizer** (`libpulsetok.dylib` = **136.7 KiB**) supporting:
- **Phase 1 — OpenAI `tiktoken` Byte-Level BPE**: `r50k_base` / `gpt2` / `p50k_base` / `p50k_edit`, `cl100k_base`, and `o200k_base`, plus precompiled zero-copy `PTOK` v1 `mmap` images and special-token policies.
- **Phase 2 — HuggingFace `tokenizer.json` BPE**: Pure C11 RFC 8259 loader (`ptok_vocab_load_hf_json_{mem,file}`) and zero-copy `PTOK` v2 `mmap` images supporting GPT-2 / Llama 3 (`ignore_merges=true`, up to `1,024` special tokens) / Qwen 2.5–3 & DeepSeek (`ByteLevel` + `IndividualDigits`), Llama 2 / Mistral / Gemma (`Metaspace` `▁` + `<0xXX>` `byte_fallback`), explicit `(left_id, right_id) -> (rank, merged_id)` merges (`rank != merged_id`), and streaming zero-allocation `ptok_decode_text`.
- **Phase 3 — SentencePiece / HuggingFace `Unigram` Viterbi DP & Spec-Locked Extreme Optimization**: Optimal log-likelihood Viterbi forward-backward dynamic programming (`"type": "Unigram"`, `<0xXX>` `byte_fallback` & `fuse_unk`), 4-ary (`d=4`) Floyd-heapified min-heap + L1-resident 32 KiB dynamic `(left_id, right_id) -> rank` pair cache, and `ptok_encode_ordinary_parallel` (POSIX `pthreads` chunk parallelism splitting only at verified independent `\n + \p{L}` or Metaspace `' '` boundaries, producing **bit-for-bit identical token IDs** to single-thread encoding).

Engineered with a **layered formal verification stack**:
- **Pure F\*** (`PtokBpeSpec.fst`, `PtokHfUnigramSpec.fst`) — BPE round-trip, unassigned-gap rejection, GPT-2 256-byte ↔ Unicode bijection, `<0xXX>` canonical bijection, Metaspace `never`/`always` round-trip, and Unigram Viterbi soundness & optimal substructure (`targeted-mutation-fstar`: **12/12 + 63/63 killed, 0 `SPEC GAP`s**).
- **Pulse + Unpatched KaRaMeL C11 Extraction** (`PtokWire.fst` → `native/generated/PtokWire.{c,h}`) — RFC 3629 UTF-8 decoder, RFC 4648 Base64 decoder, GPT-2 ByteLevel codec, `<0xXX>` parser, subslice equality, and `PTOK` v1/v2 8-byte header validator (**0 `SPEC GAP`s**).
- **23 C-with-PAL (`c2pulse --portable`) Separation-Logic Kernels** — verified with `--report_assumes error` (zero assumes).
- **16 CBMC Bounded Model-Checking Harnesses** — `--bounds-check --pointer-check --memory-leak-check --malloc-may-fail --unwinding-assertions`.
- **Z3 `QF_BV` SIMD / CRC32C / Heap-Key Equivalence Proofs** (`7/7 unsat`), **TLA+ / TLC** (`20,080` reachable states), **PICT** (`101` rows), **Exhaustive 1,112,064-Scalar Unicode Audit**, and **12,075 Differential Oracle Checks** against `tiktoken` 0.14.0 and HuggingFace `tokenizers` 0.23.3 (**0 divergences**).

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
| **`pulsetok` (`libpulsetok.dylib`)** | **Verified C11** | **136.7 KiB** (`140,016` B) | **1.0x** | **Yes (12,075/12,075 diff checks)** | **Yes (BPE + Metaspace + Unigram)** |
| **`pulsetok` (`_pulsetok_pyext.so`)** | **Verified C11 + CPython API** | **172.0 KiB** (`176,120` B) | **1.3x** | **Yes** | **Yes (BPE + Metaspace + Unigram)** |
| `Quicktok` (`_quicktok.so`) | C++ | 326.8 KiB (`334,624` B) | 2.4x | Yes | `.tiktoken` only |
| `TokenDagger` (`_tokendagger_core.so`) | C++17 + `libpcre2-8` | 346.0 KiB (+ `libpcre2`) | 2.5x+ | Yes | `.tiktoken` only |
| OpenAI `tiktoken` (`_tiktoken.so`) | Rust | 2,849.1 KiB (`2,917,472` B) | 20.8x | Reference | `.tiktoken` only |
| `Gigatoken` (`gigatoken.abi3.so`) | Rust | 9,257.4 KiB (`9,479,568` B) | 67.7x | Yes | BPE only (**no Unigram**) |
| HuggingFace `tokenizers` (`tokenizers.abi3.so`) | Rust | 9,393.8 KiB (`9,619,248` B) | 68.7x | **No** (`cl100k` lookahead divergence) | Reference (BPE + Unigram) |
| `splintr-rs` (`_core.abi3.so`, bundled vocabs) | Rust | 36,420.0 KiB (`37,294,032` B) | 266.4x | Yes | Built-in presets |
| GitHub `rs-bpe` (`bpe.so`, bundled vocabs) | Rust | 48,374.5 KiB (`49,535,472` B) | 353.8x | Yes | OpenAI presets |

### 2. Warm-Cache Vocabulary Initialization Latency

| Encoding | `Gigatoken` Parse + Build | `tiktoken` Parse + Build | `pulsetok` Parse + Build | `pulsetok` `.ptok` `mmap` + Bijective Audit | `pulsetok` Trusted `.ptok` `mmap` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | 42.71 ms | 33.09 ms | **8.38 ms (5.1x vs Giga)** | **3.54 ms (12.1x vs Giga)** | **0.0131 ms (3,260x vs Giga)** |
| `o200k_base` | 99.95 ms | 68.67 ms | **17.13 ms (5.8x vs Giga)** | **7.14 ms (14.0x vs Giga)** | **0.0171 ms (5,845x vs Giga)** |

### 3A. Single-Thread Cold-Cache Encoding Throughput (MiB/s — Per-Call Cache Cleared)

HuggingFace `tokenizers`, `splintr-rs`, and `pulsetok` clear their piece memoization caches before every call below (`Quicktok`, `rs-bpe`, `TokenDagger`, and `tiktoken` are stateless per call). *(Note: `Gigatoken` uses internal Rayon multi-threading + a 512 MiB process-global worker cache; in a fresh process with `set_max_cache_bytes(0)` before worker initialization it runs at ~`186 MiB/s` on 1 MiB prose and `19.4 MiB/s` on uncached random 64 KiB pieces; its warm multi-thread numbers are compared head-to-head against `pulsetok` 8-thread in Table 3B.)*

| Encoding | Workload | HF `tokenizers` | `tiktoken` | `TokenDagger` | `rs-bpe` | `splintr-rs` | `Quicktok` | **`pulsetok` 1T Py** | **`pulsetok` 1T (C)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 6.7* | 33.0 | 24.5 | 75.7 | 254.2 | 279.8 | **288.6** | **572.1** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 5.6* | 20.6 | 22.1 | 49.5 | 123.7 | 142.1 | 125.6 | **197.3** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 7.4* | 34.8 | 22.3 | 72.9 | 204.5 | 171.5 | 149.8 | **243.1** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 6.6 | 12.1 | 0.06 | 210.2 | 30.0 | 564.3 | **841.2** | **4294.7** |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 6.7 | 11.8 | 0.07 | 72.8 | 28.1 | **193.7** | 24.2 | 25.3 |
| `o200k_base` | English Prose (1 MiB) | 6.6 | 52.1 | 24.2 | 80.8 | 258.9 | 277.9 | **298.5** | **519.3** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 5.4 | 30.4 | 21.5 | 49.7 | 115.5 | 137.0 | 131.5 | **194.0** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 7.6 | 38.4 | 20.3 | 78.3 | 212.6 | 160.6 | 191.5 | **335.9** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 6.5 | 12.0 | 0.06 | 211.6 | 29.6 | 435.1 | **859.2** | **5485.1** |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 6.5 | 11.6 | 0.07 | 54.1 | 26.6 | **127.5** | 23.7 | 24.7 |

### 3B. Warm-Cache & Multi-Thread Peak Throughput (`pulsetok` 8T vs `Gigatoken` Warm Multi-Thread, MiB/s)

Compares `Gigatoken` 0.11.0 (multi-thread + 512 MiB persistent worker cache, returning either `numpy.ndarray[uint32]` or `.tolist()` `list[int]`) directly against `pulsetok` (`ptok_encode_ordinary_parallel` with 8 POSIX threads, using verified `\n + \p{L}` independent chunk splits + 512 KiB per-worker cache):

| Encoding | Workload | `tiktoken` (buf) | `splintr` (warm) | `Gigatoken` (`list[int]`) | `Gigatoken` (`ndarray[u32]`) | **`pulsetok` 1T (warm C)** | **`pulsetok` 8T Py (`list[int]`)** | **`pulsetok` 8T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 35.1 | 259.6 | 386.0 | 1464.2 | 574.9 | **454.4** | **2878.9 (1.97x vs Giga)** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 21.9 | 133.1 | 238.9 | 933.4 | 205.3 | **240.4** | **1103.7 (1.18x vs Giga)** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 38.2 | 209.1 | 222.8 | 660.9 | 242.9 | **299.7** | **1378.8 (2.09x vs Giga)** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 12.2 | 1073.8 | 832.3 | 3026.6 | **4386.8** | **883.7** | 2723.6 |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 12.1 | 554.4 | 452.1 | **2921.7*** | 25.6 | 24.5 | 25.6 |
| `o200k_base` | English Prose (1 MiB) | 56.9 | 265.0 | 399.2 | 1205.1 | 520.8 | **505.7** | **2772.0 (2.30x vs Giga)** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 33.2 | 123.4 | 240.1 | 729.4 | 200.7 | **269.0** | **1104.5 (1.51x vs Giga)** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 41.8 | 213.1 | 211.3 | 454.9 | 335.2 | **344.5** | **1988.7 (4.37x vs Giga)** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 12.2 | 882.2 | 705.7 | 1913.4 | **5957.1** | **861.8** | **3094.1** |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 11.9 | 436.7 | 366.9 | **1754.2*** | 25.2 | 23.2 | 25.0 |

*\*On the repeated 64 KiB single-piece benchmark, `Gigatoken` and `splintr (warm)` cache the entire 64 KiB string inside their unbounded/512 MiB persistent piece cache after the warmup call (`pulsetok` bounds cached piece keys to `<= 52` bytes so `ptok_piece_cache_slot_t` stays fixed-size 128 B = 512 KiB total).*

### 4. Phase 2 (`tokenizer.json` BPE) & Phase 3 (`SentencePiece Unigram` Viterbi DP) Throughput (MiB/s)

| Model Architecture | Workload (1 MiB) | HF `tokenizers` (cold) | HF `tokenizers` (warm) | **`pulsetok` Py (`list[int]`)** | **`pulsetok` 1T (C)** | **`pulsetok` 8T (C)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | English Prose | 4.2 | 4.2 | **172.2** | **478.3** | **2162.9** |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | Japanese + Emoji | 5.7 | 5.7 | **137.5** | **348.0** | **1713.8** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | English Prose | 5.8 | 5.8 | **133.5** | **310.3** | **1613.4** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | Japanese + Emoji | 8.3 | 8.3 | **117.4** | **149.9** | **894.2** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | English Prose | 5.7 | 5.7 | **197.5** | **365.2** | **1746.7** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | Japanese + Emoji | 8.9 | 8.9 | **185.4** | **265.2** | **1300.9** |

## Building & Running Verification Gates

```sh
make build           # Builds test_main, ptok_cli, and libpulsetok.dylib (-std=c11 -O3 -flto -Wall -Wextra -Werror)
make test            # Runs C11 unit, PTOK v1/v2 tamper, 300-special, 64 KiB thread stack, and 16-thread parallel tests
make diff-test       # Runs 12,075 differential checks across tiktoken 0.14.0 & HuggingFace tokenizers 0.23.3
make bench           # Runs 8-engine head-to-head benchmark (saves build/bench_results.json)
make verify-all      # Runs verify-ucat, PICT, TLA+, Z3 QF_BV, F*/Pulse+KaRaMeL, 23 PAL kernels, 16 CBMC proofs, unit, and diff tests
make verify-mutation # Runs targeted-mutation-fstar and targeted-mutation-c (tmtc)
```

See [VERIFICATION.md](VERIFICATION.md) for the complete verification matrix and explicit Trusted Computing Base (TCB) boundaries.
