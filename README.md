# pulsetok

`pulsetok` is a zero-dependency, cross-platform (**macOS, Linux `glibc`/`musl`, and Windows MSVC/MinGW**), formally verified **C11 LLM Tokenizer & Drop-In Python Package** compared with 7 Rust and C++ tokenizers and combining layered formal verification (Pure F\*, Pulse + unpatched KaRaMeL, C-with-PAL, CBMC, Z3 `QF_BV`, and TLA+) with exact token-ID compatibility:
- **Drop-In `tiktoken` & HuggingFace Python Package (`pip install pulsetok`)**:
  - `import pulsetok as tiktoken`: Full drop-in replacement supporting all 7 official presets (`gpt2`, `r50k_base`, `p50k_base`, `p50k_edit`, `cl100k_base`, `o200k_base`, `o200k_harmony` with `1,091` special tokens), `get_encoding`, `encoding_for_model`, `encoding_name_for_model`, `list_encoding_names`, custom `Encoding(name, pat_str=..., mergeable_ranks=..., special_tokens=...)` extensions, 2,048-bit arbitrary `allowed_special` / `disallowed_special` sets, GIL-free multi-threaded C11 `encode_batch` / `encode_ordinary_batch` / `count_batch`, zero-overhead `encode_to_numpy`, `decode_with_offsets`, automatic SHA-256-verified `.tiktoken` fetching (`TIKTOKEN_CACHE_DIR` / `DATA_GYM_CACHE_DIR` compatible), and automatic `.ptok` `mmap` caching (`0.019 ms` warm startup).
  - `from pulsetok import Tokenizer`: `Tokenizer.from_file`, `Tokenizer.from_str`, `Tokenizer.from_buffer`, `Tokenizer.from_pretrained("org/model")`, `.as_tiktoken()`, and `.as_hf()`.
- **Phase 1 — OpenAI `tiktoken` Byte-Level BPE**: `r50k_base` / `gpt2` / `p50k_base` / `p50k_edit`, `cl100k_base`, `o200k_base`, and `o200k_harmony`, plus precompiled zero-copy `PTOK` v1/v3 `mmap` images and 2,048-bit special-token policies (`ptok_encode_bitset`).
- **Phase 2 & 3 — HuggingFace `tokenizer.json` BPE & Unigram**: Pure C11 RFC 8259 fail-close loader (`ptok_vocab_load_hf_json_{mem,file}`) and zero-copy `PTOK` v2/v3 `mmap` images supporting GPT-2 / RoBERTa (`ByteLevel`), Llama 3 (`PTOK_PROFILE_LLAMA3`, `ignore_merges=true`), Qwen 2.5–3 & DeepSeek (`ByteLevel` + `IndividualDigits`), Llama 2 / Mistral / Gemma (`Metaspace` `▁` + `<0xXX>` `byte_fallback` + `Sequence([Replace("▁"," "), ByteFallback, Fuse, Strip(" ",1,0)])`), SentencePiece / HuggingFace `Unigram` Viterbi DP (`T5`, `mT5`, `XLM-RoBERTa`, `DeBERTa-v2`, `ALBERT`), **Pair-Verified Bounded Linear Backtracking BPE**, **Seam-Verified Multi-Thread Single-Piece Parallel BPE**, and persistent cross-platform worker pools (`pthreads` on POSIX, Win32 `_beginthreadex` + `SRWLOCK` + `CONDITION_VARIABLE` on Windows).
- **Phase 4 — WordPiece, Unicode Normalizers, CLIP, Extended Pre-Tokenizers & Non-Special `AddedToken`s**:
  - **Models & Affixes**: Greedy longest-match-first `WordPiece` (`bert-base-*`, `all-MiniLM-*`, `BAAI/bge-*`, `Electra`, `max_input_chars_per_word`, `continuing_subword_prefix`) and affixed `BPE` (`continuing_subword_prefix="##"`, `end_of_word_suffix="</w>"` for OpenAI `CLIP` & `CharBPETokenizer`).
  - **Unicode Normalizers (verified across all `1,112,064` Unicode scalars)**: `NFC`, `NFD`, `NFKC`, `NFKD` (including UAX #15 Hangul Jamo composition/decomposition and SIMD pure-ASCII fast path), `Lowercase` (including `U+0130` `'İ' -> "i\u0307"`), `StripAccents`, `BertNormalizer` (`clean_text`, `handle_chinese_chars`, `strip_accents`, `lowercase`), `Strip`, `Replace(Regex("\\s+"), " ")`, `Replace(" ", "▁")`, `Prepend("▁")`, and `Sequence`.
  - **Pre-Tokenizers, Decoders & AddedVocabulary**: `BertPreTokenizer`, `WhitespaceSplit`, `Punctuation` (`[WhitespaceSplit, Punctuation]`), `Whitespace`, OpenAI `CLIP` `Split(..., behavior="Removed", invert=true)`, `WordPiece` decoder (`cleanup=true|false`), `BPEDecoder`, `Strip` decoder, and non-special `AddedToken` (`special: false`, both `normalized: false` pre-normalizer and `normalized: true` post-normalizer, e.g. DeepSeek-R1 `<think>` / Qwen `<tool_call>`).

Engineered with a **layered formal verification stack**:
- **Pure F\*** (`PtokBpeSpec.fst`, `PtokHfUnigramSpec.fst`) — BPE round-trip, unassigned-gap rejection, **Local-to-Global Pair-Boundary BPE Optimality Theorem (`lemma_local_windows_imply_global_bpe`, `theorem_pair_verified_bpe_encode_piece`)**, GPT-2 256-byte ↔ Unicode bijection, `<0xXX>` canonical bijection, Metaspace round-trip, Unigram Viterbi soundness & Bellman optimal substructure, **UAX #15 Hangul syllable ↔ Jamo decomposition/composition bijection (`lemma_hangul_decomp_compose_roundtrip`, `lemma_hangul_compose_decomp_roundtrip`)**, and **WordPiece greedy subword soundness & boundary completeness (`spec_wordpiece_encode_word`, `lemma_wordpiece_two_piece_at_max_chars`)** (`targeted-mutation-fstar`: **42/42 + 81/81 killed, 0 `SPEC GAP`s**).
- **Pulse + Unpatched KaRaMeL C11 Extraction** (`PtokWire.fst` → `native/generated/PtokWire.{c,h}`) — RFC 3629 UTF-8 decoder, RFC 4648 Base64 decoder, GPT-2 ByteLevel codec, `<0xXX>` parser, subslice equality, and `PTOK` v1/v2/v3 first-8-byte header validator (**616/616 module mutants killed, 0 `SPEC GAP`s**).
- **25 C-with-PAL (`c2pulse --portable`) Separation-Logic Kernels** — verified with `--report_assumes error` (zero assumes).
- **21 CBMC Bounded Model-Checking Harnesses** — `--bounds-check --pointer-check --memory-leak-check --malloc-may-fail --unwinding-assertions` (parallel content-cached runner with CaDiCaL 3.1 covering all 11 pre-tokenizer families, BPE variants, Unigram Viterbi, `ByteFallback` multi-byte UTF-8 fusion, and WordPiece + `cleanup` round-trip).
- **Z3 `QF_BV` SIMD / CRC32C / Heap-Key Equivalence Proofs** (`9/9 unsat`), **TLA+ / TLC** (`20,080` reachable states), **PICT** (`101` rows), **Exhaustive 1,112,064-Scalar Unicode Category & Normalization Audit**, **ASan / UBSan / TSan**, **6-Target Linux/Windows Cross-Compilation + Linux MicroVM Execution**, and **16,913 Differential Oracle Checks** against `tiktoken` 0.14.0 and HuggingFace `tokenizers` 0.23.3 (**0 divergences**).

## Head-to-Head Comparison Across 8 Tokenizer Engines (Apple Silicon ARM64)

The tables below report a local Apple Silicon run. Relative throughput depends on the CPU, tokenizer, workload, and Python or C API. The [v0.2.2 benchmark run](https://github.com/t-k/pulsetok/actions/runs/48053449523) reports results for the three-CPU GitHub-hosted runner. Benchmarked via `make bench` (`tools/bench_compare.py`) against **7 major Rust and C++ OSS tokenizer engines**:
1. **`Gigatoken` 0.11.0** (Rust, Rayon multi-threading + 512 MiB persistent worker-local piece cache)
2. **`Quicktok` (`quicktok-v1` 0.4.0)** (C++ handwritten scanner + 2-byte trie + validity memos)
3. **`splintr-rs` 0.22.2** (Rust custom pre-tokenizer + piece memoization cache)
4. **GitHub `rs-bpe` 0.1.0** (Rust non-backtracking automaton + linear DP)
5. **`TokenDagger` 0.1.1** (C++17 + PCRE2 JIT)
6. **OpenAI `tiktoken` 0.14.0** (Rust `CoreBPE` + `fancy-regex`)
7. **HuggingFace `tokenizers` 0.23.3** (Rust `tokenizers`, BPE & Unigram)

### 1. Compiled Native Binary Footprint & Capabilities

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

### 2. Warm-Cache Vocabulary Initialization Latency

| Encoding | `Gigatoken` Parse + Build | `tiktoken` Parse + Build | `pulsetok` Parse + Build | `pulsetok` `.ptok` `mmap` + Bijective Audit | `pulsetok` Trusted `.ptok` `mmap` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | 68.11 ms | 41.24 ms | **9.60 ms (7.1x vs Giga)** | **3.94 ms (17.3x vs Giga)** | **0.0188 ms (3,623x vs Giga)** |
| `o200k_base` | 102.43 ms | 68.39 ms | **17.32 ms (5.9x vs Giga)** | **7.28 ms (14.1x vs Giga)** | **0.0188 ms (5,448x vs Giga)** |

### 3A. Single-Thread Cold-Cache Encoding Throughput (MiB/s — Per-Call Cache Cleared, 10/10 Cells Won in Both Python & C)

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

### 3B. Warm-Cache & Multi-Thread Peak Throughput (`pulsetok` 8T vs `Gigatoken` Warm Multi-Thread, MiB/s — 10/10 Cells Won)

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

### 3C. Exact Byte Decode Throughput (MiB/s — 10/10 Cells Won in C `u8[]` & 10/10 Among Python `list[int]` Decoders)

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

### 4. Phase 2 (`tokenizer.json` BPE) & Phase 3 (`SentencePiece Unigram` Viterbi DP) Throughput (MiB/s — 6/6 Cells Won)

| Model Architecture | Workload (1 MiB) | HF `tokenizers` (cold) | HF `tokenizers` (warm) | **`pulsetok` Py (`list[int]`)** | **`pulsetok` 1T (C `u32[]`)** | **`pulsetok` 8T (C `u32[]`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | English Prose | 3.9 | 4.1 | **293.5** | **486.0** | **2,598.0 (634x vs HF)** |
| Qwen2 `ByteLevel` BPE (`rank != merged_id`) | Japanese + Emoji | 5.6 | 5.6 | **295.0** | **505.1** | **2,645.5 (472x vs HF)** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | English Prose | 5.6 | 5.7 | **217.6** | **305.2** | **1,790.0 (314x vs HF)** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | Japanese + Emoji | 8.3 | 8.3 | **120.1** | **156.3** | **968.1 (117x vs HF)** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | English Prose | 5.7 | 5.7 | **224.1** | **347.3** | **1,914.8 (336x vs HF)** |
| SentencePiece `Unigram` Viterbi + `<0xXX>` | Japanese + Emoji | 8.8 | 8.7 | **189.4** | **244.7** | **1,331.0 (153x vs HF)** |

## Python Quickstart (`tiktoken` & HuggingFace Drop-In)

Install [`pulsetok` from PyPI](https://pypi.org/project/pulsetok/) with Python 3.9 or newer:

```sh
pip install pulsetok
```

```python
# 1. Drop-in `tiktoken` replacement (all 7 OpenAI presets + custom Encoding extensions)
import pulsetok as tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
ids = enc.encode("Hello world! 日本語 🚀", allowed_special="all")
assert enc.decode(ids) == "Hello world! 日本語 🚀"
batch_ids = enc.encode_batch(["doc 1", "doc 2"], num_threads=8)

# 2. HuggingFace `tokenizer.json` (Llama 3, Qwen 3, Mistral, Gemma, T5 Unigram, BERT/BGE WordPiece, CLIP)
from pulsetok import Tokenizer

tok = Tokenizer.from_file("path/to/tokenizer.json")
# or: tok = Tokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
ids = tok.encode("Formally verified C11 tokenization.")
text = tok.decode(ids)
hf_compat = tok.as_hf()        # `.encode(s).ids` / `.tokens`
tk_compat = tok.as_tiktoken()  # `tiktoken.Encoding` interface
```

## C11 Native Integration (Single-File Amalgamation or CMake)

For C/C++, Go (`cgo`), Zig, Rust, or embedded deployments, each GitHub Release ships a zero-dependency **SQLite-style 2-file C11 amalgamation** (`pulsetok.c` + `pulsetok.h`, generated via `python3 tools/make_amalgamation.py --verify`) as well as a standard `CMakeLists.txt` (`pulsetok::pulsetok` target compatible with `FetchContent` / `add_subdirectory`):

```sh
# Generate and verify pulsetok.c + pulsetok.h locally:
python3 tools/make_amalgamation.py --out-dir build/amalgamation --verify

# Or build via CMake (macOS / Linux / Windows MSVC):
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake
```

## Building & Running Verification Gates

From a source checkout, install the Python package with `pip install .` or build a standalone wheel with `uv build --wheel`.

To run the eight-engine benchmark on a GitHub-hosted Apple Silicon runner, open [Actions → Benchmark](https://github.com/t-k/pulsetok/actions/workflows/benchmark.yml) and select **Run workflow**. The run summary shows pulsetok throughput and its gap to the fastest measured rival for each workload. The JSON report and runner log are available for one day.

```sh
make build           # Builds test_main, ptok_cli, and libpulsetok.{dylib,so} (-std=c11 -O3 -flto -Wall -Wextra -Werror)
make test            # Runs C11 unit, PTOK v1/v2/v3 tamper, WordPiece/CLIP/Unorm, and 16-thread parallel tests
make fuzz-smoke      # Uses Clang/libFuzzer with ASan and UBSan to exercise the vocabulary loaders
make diff-test       # Runs 16,913 differential checks across tiktoken 0.14.0 & HuggingFace tokenizers 0.23.3 + drop-in package
make bench           # Runs 8-engine head-to-head benchmark (saves build/bench_results.json)
make verify-all      # Runs verify-ucat, PICT, TLA+, Z3 QF_BV, F*/Pulse+KaRaMeL, 25 PAL kernels, 21 CBMC proofs, unit, and diff tests
make verify-mutation # Runs targeted-mutation-fstar and targeted-mutation-c (tmtc)
```

See [VERIFICATION.md](VERIFICATION.md) for the complete verification matrix and explicit Trusted Computing Base (TCB) boundaries.
