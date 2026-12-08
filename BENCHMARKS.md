# Benchmarks

Throughput and size comparisons between `pulsetok` and seven other tokenizer engines on Apple Silicon. Higher throughput is better.

Most inputs are one string of about 1 MiB made by repeating a short paragraph, and the adversarial inputs are 64 KiB of letters without spaces. Repeated text favors engines with caches, so ordinary text with more distinct words tokenizes more slowly in every engine.

Sections 1 to 4 report an earlier local Apple Silicon run. Section 5 was measured later on an Apple M5 Max. Relative throughput depends on the CPU, tokenizer, workload, and Python or C API. The [v0.2.2 benchmark run](https://github.com/t-k/pulsetok/actions/runs/48053449523) reports results for the three-CPU GitHub-hosted runner. Benchmarked via `make bench` (`tools/bench_compare.py`) against **7 major Rust and C++ OSS tokenizer engines**:
1. **`Gigatoken` 0.11.0** (Rust, Rayon multi-threading + 512 MiB persistent worker-local piece cache)
2. **`Quicktok` (`quicktok-v1` 0.4.0)** (C++ handwritten scanner + 2-byte trie + validity memos)
3. **`splintr-rs` 0.22.2** (Rust custom pre-tokenizer + piece memoization cache)
4. **GitHub `rs-bpe` 0.1.0** (Rust non-backtracking automaton + linear DP)
5. **`TokenDagger` 0.1.1** (C++17 + PCRE2 JIT)
6. **OpenAI `tiktoken` 0.14.0** (Rust `CoreBPE` + `fancy-regex`)
7. **HuggingFace `tokenizers` 0.23.3** (Rust `tokenizers`, BPE & Unigram)

## 1. Compiled Native Binary Footprint & Capabilities

| Engine | Language | Native Binary Size | Relative Size | `tiktoken` Exact? | HF `tokenizer.json` Models |
| --- | --- | ---: | ---: | --- | --- |
| **`pulsetok` (`libpulsetok.dylib` / `.so`)** | **Verified C11** | **317.6 KiB** (`325,248` B, incl. full Unicode NFC–NFKD tables) | **1.0x** | **Yes (all 7 presets + 16,913/16,913 diff checks)** | **Yes (BPE + Metaspace + Unigram + WordPiece + CLIP + Normalizers)** |
| **`pulsetok` (`_pulsetok_pyext.so`)** | **Verified C11 + CPython API** | **373.8 KiB** (`382,728` B; wheel `185.5 KiB`) | **1.2x** | **Yes (`import pulsetok as tiktoken`)** | **Yes (BPE + Metaspace + Unigram + WordPiece + CLIP + Normalizers)** |
| `Quicktok` (`_quicktok.so`) | C++ | 326.8 KiB (`334,624` B) | 1.03x | Yes | `.tiktoken` only |
| `TokenDagger` (`_tokendagger_core.so`) | C++17 + `libpcre2-8` | 346.0 KiB (+ `libpcre2`) | 1.1x+ | Yes | `.tiktoken` only |
| OpenAI `tiktoken` (`_tiktoken.so`) | Rust | 2,849.1 KiB (`2,917,472` B) | 9.0x | Reference | `.tiktoken` only |
| `Gigatoken` (`gigatoken.abi3.so`) | Rust | 9,257.4 KiB (`9,479,568` B) | 29.1x | Yes | BPE only (**no Unigram / no WordPiece**) |
| HuggingFace `tokenizers` (`tokenizers.abi3.so`) | Rust | 9,393.8 KiB (`9,619,248` B) | 29.6x | **No** (`cl100k` lookahead divergence) | Reference (BPE + Unigram + WordPiece) |
| `splintr-rs` (`_core.abi3.so`, bundled vocabs) | Rust | 36,420.0 KiB (`37,294,032` B) | 114.7x | Yes | Built-in presets |
| GitHub `rs-bpe` (`bpe.so`, bundled vocabs) | Rust | 48,374.5 KiB (`49,535,472` B) | 152.3x | Yes | OpenAI presets |

## 2. Warm-Cache Vocabulary Initialization Latency

| Encoding | `Gigatoken` Parse + Build | `tiktoken` Parse + Build | `pulsetok` Parse + Build | `pulsetok` `.ptok` `mmap` + Bijective Audit | `pulsetok` Trusted `.ptok` `mmap` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | 68.11 ms | 41.24 ms | **9.60 ms (7.1x vs Giga)** | **3.94 ms (17.3x vs Giga)** | **0.0188 ms (3,623x vs Giga)** |
| `o200k_base` | 102.43 ms | 68.39 ms | **17.32 ms (5.9x vs Giga)** | **7.28 ms (14.1x vs Giga)** | **0.0188 ms (5,448x vs Giga)** |

## 3A. Single-Thread Cold-Cache Encoding Throughput (MiB/s — Per-Call Cache Cleared, 10/10 Cells Won in Both Python & C)

Before timing every row, `tools/bench_compare.py` asserts exact token-for-token equality against `tiktoken` across all 7 `tiktoken`-exact engines (`*` marks rows where HuggingFace `tokenizers` diverges from `tiktoken` on `cl100k_base` whitespace lookahead) plus lossless decoded byte equality. HuggingFace `tokenizers`, `splintr-rs`, and `pulsetok` clear their input piece memoization caches before every call below (`Quicktok`, `rs-bpe`, `TokenDagger`, and `tiktoken` are stateless per call; `Gigatoken` uses a Rayon global worker pool and is compared in Table 3B).

| Encoding | Workload | HF `tokenizers` | `tiktoken` | `TokenDagger` | `rs-bpe` | `splintr-rs` | `Quicktok` | **`pulsetok` 1T Py (`list[int]`)** | **`pulsetok` 1T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 6.2* | 32.5 | 24.7 | 73.9 | 250.4 | 277.9 | **434.2** | **495.1** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 5.2* | 20.8 | 21.5 | 49.8 | 119.1 | 141.3 | **148.0** | **180.4** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 7.2* | 34.8 | 22.4 | 73.0 | 200.0 | 169.9 | **502.1** | **712.3** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 6.5 | 11.9 | 0.10 | 207.6 | 29.2 | 555.5 | **1,685.6** | **4,112.6** |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 6.4 | 11.3 | 0.10 | 72.3 | 27.0 | 187.2 | **399.4** | **501.3** |
| `o200k_base` | English Prose (1 MiB) | 6.5 | 52.0 | 23.7 | 80.2 | 256.1 | 279.7 | **427.8** | **510.4** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 5.1 | 30.7 | 21.6 | 49.7 | 111.3 | 133.2 | **152.1** | **179.7** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 6.7 | 38.5 | 20.5 | 79.9 | 212.7 | 159.0 | **494.6** | **691.1** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 6.5 | 12.0 | 0.10 | 210.4 | 29.5 | 428.1 | **1,846.1** | **5,127.6** |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 6.4 | 11.4 | 0.10 | 53.2 | 26.0 | 127.2 | **395.2** | **475.9** |

## 3B. Warm-Cache & Multi-Thread Peak Throughput (`pulsetok` 8T vs `Gigatoken` Warm Multi-Thread, MiB/s — 10/10 Cells Won)

Output & concurrency contracts:
- **`splintr` (warm)**, **`Gigatoken` (`list[int]`)**, **`pulsetok` 1T Py**, and **`pulsetok` 8T Py (`list[int]`)**: all return a newly allocated Python `list[int]`.
- **`Gigatoken` (`ndarray[u32]`)**: uses Gigatoken's default Rayon thread pool (all CPU cores) + 512 MiB persistent worker-local piece cache and returns a newly allocated NumPy `uint32` array.
- **`pulsetok` 1T (warm C `u32[]`)** and **`pulsetok` 8T (C `u32[]`)**: `1T` (`ptok_encode_ordinary_reuse`) and `8T` (`ptok_encode_ordinary_parallel_reuse`, 8 persistent POSIX `pthreads` + per-encoder bounded caches) write into a caller-supplied C `uint32_t[]` buffer without Python/NumPy object allocation (`†` = newline-free 64 KiB single piece handled via warm bounded large-piece cache / seam-verified parallel linear BPE).

| Encoding | Workload | `tiktoken` (buf) | `splintr` (warm) | `Gigatoken` (`list[int]`) | **`pulsetok` 1T Py** | **`pulsetok` 8T Py (`list[int]`)** | `Gigatoken` (`ndarray[u32]`) | **`pulsetok` 1T (warm C)** | **`pulsetok` 8T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 34.5 | 253.7 | 385.5 | 434.2 | **1,499.5 (3.89x vs Giga list)** | 1,440.1 | 496.2 | **3,114.4 (2.16x vs Giga u32)** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 22.1 | 133.0 | 254.5 | 148.2 | **427.4 (1.68x vs Giga list)** | 884.3 | 190.4 | **1,186.6 (1.34x vs Giga u32)** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 38.2 | 203.8 | 218.2 | 506.6 | **1,129.4 (5.18x vs Giga list)** | 655.8 | 716.0 | **3,914.8 (5.97x vs Giga u32)** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 12.1 | 990.2 | 797.6 | 1,510.2 | **2,103.0† (2.12x vs splintr)** | 3,115.5 | **3,796.8** | **4,564.8† (1.47x vs Giga u32)** |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 11.6 | 543.1 | 460.5 | 1,116.7 | **1,402.0† (2.58x vs splintr)** | 2,892.4 | **3,431.7** | **4,345.3† (1.50x vs Giga u32)** |
| `o200k_base` | English Prose (1 MiB) | 56.4 | 262.6 | 397.4 | 428.8 | **1,526.6 (3.84x vs Giga list)** | 1,193.9 | 514.9 | **3,265.5 (2.74x vs Giga u32)** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 32.6 | 123.6 | 258.9 | 158.3 | **432.9 (1.67x vs Giga list)** | 850.9 | 192.4 | **1,187.7 (1.40x vs Giga u32)** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 42.3 | 207.5 | 214.5 | 498.4 | **1,156.3 (5.39x vs Giga list)** | 489.3 | 695.3 | **4,126.5 (8.43x vs Giga u32)** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 12.2 | 850.8 | 694.4 | 1,689.1 | **2,140.4† (2.52x vs splintr)** | 1,914.7 | **5,124.1** | **5,563.8† (2.91x vs Giga u32)** |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 11.7 | 417.4 | 360.9 | 1,467.1 | **1,690.7† (4.05x vs splintr)** | 1,454.3 | **4,325.3** | **5,246.6† (3.61x vs Giga u32)** |

## 3C. Exact Byte Decode Throughput (MiB/s — 10/10 Cells Won in C `u8[]` & 10/10 Among Python `list[int]` Decoders)

*Note on input contracts: `tiktoken`, `Quicktok`, `splintr`, and `pulsetok` Py unbox a Python `list[int]` on every call (`pulsetok` Py wins 10/10 among `list[int]` decoders), whereas `Gigatoken` (`ndarray[u32]`) decodes a pre-packed contiguous NumPy `uint32[]` buffer and `pulsetok` 1T (C) decodes a contiguous C `uint32_t[]` buffer (`pulsetok` 1T (C) wins 10/10 overall).*

| Encoding | Workload | `tiktoken` (`list[int]`) | `Quicktok` (`list[int]`) | `splintr` (`list[int]`) | `Gigatoken` (`ndarray[u32]`) | **`pulsetok` Py (`list[int]`)** | **`pulsetok` 1T (C `u8[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English Prose (1 MiB) | 512.8 | 365.5 | 549.8 | 1,446.0 | **1,697.5** | **4,807.9 (3.32x vs Giga)** |
| `cl100k_base` | Source Code C/F\*/Py (1 MiB) | 198.4 | 201.5 | 260.6 | 536.7 | **586.1** | **790.1 (1.47x vs Giga)** |
| `cl100k_base` | Japanese + ASCII + Emoji (1 MiB) | 276.5 | 193.8 | 289.0 | 1,475.4 | **929.6 (3.22x vs splintr)** | **2,626.9 (1.78x vs Giga)** |
| `cl100k_base` | Adversarial Homogeneous (64 KiB) | 1,090.1 | 875.7 | 1,209.9 | 1,613.0 | **3,489.5** | **10,071.6 (6.24x vs Giga)** |
| `cl100k_base` | Adversarial Heterogeneous (64 KiB) | 490.7 | 356.0 | 476.2 | 1,493.6 | **1,484.3 (3.02x vs tiktoken)** | **4,375.7 (2.93x vs Giga)** |
| `o200k_base` | English Prose (1 MiB) | 540.4 | 382.9 | 560.2 | 1,470.7 | **1,817.6** | **5,325.0 (3.62x vs Giga)** |
| `o200k_base` | Source Code C/F\*/Py (1 MiB) | 191.7 | 199.8 | 261.3 | 525.5 | **618.9** | **805.6 (1.53x vs Giga)** |
| `o200k_base` | Japanese + ASCII + Emoji (1 MiB) | 400.0 | 288.8 | 440.6 | 1,496.8 | **1,220.7 (2.77x vs splintr)** | **3,337.7 (2.23x vs Giga)** |
| `o200k_base` | Adversarial Homogeneous (64 KiB) | 1,111.1 | 895.5 | 1,290.9 | 1,595.5 | **3,562.4** | **9,740.3 (6.10x vs Giga)** |
| `o200k_base` | Adversarial Heterogeneous (64 KiB) | 476.3 | 340.0 | 482.7 | 1,382.0 | **1,405.4** | **4,016.1 (2.91x vs Giga)** |

## 4. Hugging Face `tokenizer.json` BPE & Unigram Throughput (MiB/s — 6/6 Cells Won)

These models use small test vocabularies with the pre-tokenizer, decoder, and byte-fallback settings of each architecture. Section 5 uses published vocabularies.

| Model Architecture | Workload (1 MiB) | HF `tokenizers` (cold) | HF `tokenizers` (warm) | **`pulsetok` Py (`list[int]`)** | **`pulsetok` 1T (C `u32[]`)** | **`pulsetok` 8T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | English Prose | 3.9 | 4.1 | **293.5** | **486.0** | **2,598.0 (634x vs HF)** |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | Japanese + Emoji | 5.6 | 5.6 | **295.0** | **505.1** | **2,645.5 (472x vs HF)** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | English Prose | 5.6 | 5.7 | **217.6** | **305.2** | **1,790.0 (314x vs HF)** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | Japanese + Emoji | 8.3 | 8.3 | **120.1** | **156.3** | **968.1 (117x vs HF)** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | English Prose | 5.7 | 5.7 | **224.1** | **347.3** | **1,914.8 (336x vs HF)** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | Japanese + Emoji | 8.8 | 8.7 | **189.4** | **244.7** | **1,331.0 (153x vs HF)** |

## 5. Published BERT WordPiece & CLIP BPE Throughput (MiB/s)

These rows use the published `tokenizer.json` of [`bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json) and [`clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/tokenizer.json), pinned by revision and SHA-256. Hugging Face `tokenizers` is the only other engine measured. Before timing, the benchmark checks that the token IDs and the decoded text equal those of `tokenizers`.

Cold `pulsetok` calls clear the encoder caches first, so the repeated input is tokenized again on every call. `tokenizers` has no cache for WordPiece, and clearing its BPE cache does not change the CLIP result.

| Tokenizer | Workload (1 MiB) | HF `tokenizers` (cold) | HF `tokenizers` (warm) | **`pulsetok` Py cold (`list[int]`)** | **`pulsetok` Py warm** | **`pulsetok` 1T cold (C `u32[]`)** | **`pulsetok` 1T warm (C)** | **`pulsetok` 8T cold (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bert-base-uncased` WordPiece | English Prose | 5.2 | 5.2 | **42.6 (8.1x vs HF)** | **43.4** | **72.1** | **73.9** | **430.0** |
| `bert-base-uncased` WordPiece | Japanese + Emoji | 4.5 | 4.5 | **50.9 (11.3x vs HF)** | **50.9** | **65.2** | **65.4** | **409.4** |
| `clip-vit-base-patch32` BPE | English Prose | 3.4 | 3.4 | **51.7 (15.3x vs HF)** | **51.5** | **89.2** | **87.1** | 88.8 |
| `clip-vit-base-patch32` BPE | Japanese + Emoji | 4.1 | 4.1 | **58.0 (14.3x vs HF)** | **58.7** | **80.5** | **81.0** | 80.8 |

Notes:
- CLIP text is not split across threads, so the 8T column equals the 1T column.
- `pulsetok` does not load the published CLIP file, because `<|startoftext|>` is both `special` and `normalized`. The benchmark clears that flag for `pulsetok` only and checks that its token IDs equal those of `tokenizers` reading the unmodified file.
- `bert-base-uncased` maps most Japanese words to `[UNK]`, so the Japanese row measures normalization and pre-tokenization more than vocabulary lookup.

## Reproducing

```sh
make bench   # writes build/bench_results.json
```

`make bench` needs [`uv`](https://docs.astral.sh/uv/) and network access for the pinned vocabulary files. To run it on a GitHub-hosted Apple Silicon runner, open [Actions → Benchmark](https://github.com/t-k/pulsetok/actions/workflows/benchmark.yml) and select **Run workflow**. The run summary shows `pulsetok` throughput and its gap to the fastest measured rival for each workload.
