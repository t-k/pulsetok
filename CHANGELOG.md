# Changelog

All notable changes to `pulsetok` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.2] - 2026-12-17

### Changed

- Load `tokenizer.json` files faster by reading their strings up to 16 bytes at a time. Loading the BERT, CLIP, and Gemma 2 tokenizers is 3% to 13% faster on an Apple M5 Max and 1% to 3% faster on x86-64 Linux.

## [0.5.1] - 2026-12-12

### Changed

- Speed up cl100k and o200k encoding of short pieces, including identifiers in source code.
- Avoid redundant scans when encoding long, repeating lowercase ASCII words in parallel.
- Speed up BERT tokenization by skipping the second cache lookup when the first slot matches.

## [0.5.0] - 2026-12-12

### Added

- Load Gemma 2 with the C11 tokenizer. Use `as_hf()` to access attention masks and overlapping truncation windows.
- Install `pulsetok[hf]` to load fast Transformers tokenizers with their model settings, character offsets, padded attention masks, and sentence pairs. This includes the published T5, XLM-RoBERTa, Gemma 2, and RoBERTa tokenizers.

### Changed

- Python `Tokenizer` now applies the padding and truncation saved in `tokenizer.json` to single sequences and batches. Token counts and output lengths can change. Load the JSON to retain these settings when using the compiled vocabulary cache.
- The native loader rejects BPE and WordPiece models whose declared unknown token is missing from the model vocabulary.

### Fixed

- Resolve unknown tokens from the model vocabulary and read each normalizer field independently.
- Populate explicit tiktoken cache directories and recover from invalid UTF-8 in Hugging Face cache metadata.

## [0.4.1] - 2026-12-10

This release fixes cases where accepted input got token IDs other than those of `tiktoken` or Hugging Face `tokenizers`. They need a custom vocabulary or an unusual `tokenizer.json`; the published encodings and tokenizers listed in the README are unaffected.

### Fixed

- A custom `Encoding` whose `mergeable_ranks` rank a token below a part of its last merge (for example `abba` at 257 below `abb` at 259; `tiktoken` accepts this, the merge just happens later) got other IDs than `tiktoken` for pieces with non-ASCII bytes. The exact backtracking encoder compares a token's rank with those of its parts, so it now declines such a vocabulary when building its tables, and every piece takes the merge loop.
- `as_hf().encode(a, b)` read `b` as `add_special_tokens` and dropped the second sequence, and `encode(a, None)` turned special tokens off. `as_hf()` now takes the positional order of `tokenizers` and raises `NotImplementedError` for a pair or for `is_pretokenized=True`; `encode_batch` likewise refuses tuples and lists.
- A `Metaspace` pre-tokenizer with `prepend_scheme: "first"` added `▁` after a normalizer had deleted the first character of the input (`Strip` on leading whitespace, `StripAccents` on a leading combining mark, `BertNormalizer` on a leading control character). `tokenizers` adds it only when the normalized text still starts at offset 0 of the input.
- A `WordPiece` model behind a `ByteLevel` pre-tokenizer scanned UTF-8 characters instead of the one character per byte that `ByteLevel` produces, so a non-ASCII character that the vocabulary splits into byte pieces became `[UNK]`, and `max_input_chars_per_word` counted characters instead of bytes.
- `decode_with_offsets` on the `as_tiktoken()` view of a `tokenizer.json` returned the raw token bytes joined together, which differed from `decode` (`"helloworld"` for `"hello world"`). It now raises `NotImplementedError`.
- `make verify-smt` ignored the exit status of `z3`, so a solver that printed the expected `unsat` lines and then failed passed the gate.

### Changed

- Linux wheels are compiled with link-time optimization, hidden symbol visibility, and removal of unused sections, the flags `make bench` already used, so benchmark numbers describe the installed wheel.
- The real-document benchmark also reports short texts encoded once in order with caches cleared before the first, as a service receiving unseen texts would.

## [0.4.0] - 2026-12-10

This release adds a setting for the size of the piece cache and makes short Japanese texts, source code, and parallel encoding faster. Token IDs are unchanged.

### Added

- `Encoding.set_cache_bytes(n_bytes)` and `Encoding.cache_bytes` set and read the size of an encoder's piece cache; `Tokenizer` has the same two. In C, `ptok_encoder_set_cache_bytes` and `ptok_encoder_cache_bytes`. The default is 4 MiB; 0 turns the cache off, sizes below 4 KiB are raised to 4 KiB, and sizes above 1 GiB are refused. The workers of parallel and batch calls use the same size. `get_encoding` returns a shared `Encoding`, so a size set on it applies to all its users.

### Changed

- The piece cache keeps the tokens of each piece as a variable-length record in a ring, with a third of its bytes for a 4-way index, instead of 4,096 fixed slots of 396 bytes (1.5 MiB). It also holds pieces of up to 512 bytes instead of 128. With the default 4 MiB, one encoder keeps every piece of the benchmark's Japanese novel (about 17,700 pieces), so short texts that repeat its phrases are encoded from the cache: in C, `cl100k_base` and `o200k_base` take about a quarter of the cycles of 0.3.1 on the novel split into short texts. Each encoder uses up to 4 MiB for the cache, allocated when the encoder is created; memory pages are touched only as the cache fills.
- The OpenAI pre-tokenizers check Unicode categories inline, and decode 3-byte UTF-8 characters inline in their letter loops. On the Japanese novel this saves about 10% of instructions.
- The `cl100k_base` and `o200k_base` pre-tokenizers decide a piece that starts with an ASCII byte in a small function of their own, and go back to the general scanner only when a byte at or above 0x80 could change the piece. Source code, whose pieces are short and mostly ASCII, takes about a quarter fewer instructions to encode.
- Parallel encoding (`ptok_encode_ordinary_parallel` and the long-text and batch paths that use it) splits text into at most as many chunks of lines as there are online CPUs, instead of as many as requested (still at most 16). Extra workers only time-sliced the same cores, and each extra chunk started with a cold cache. A text that is a single long piece is still split into the requested number of parts. On the GitHub-hosted Linux x86-64 runner (4 vCPUs), cold-cache encoding of the benchmark's source code with 8 requested threads went from about 220 MiB/s to 320 to 360 MiB/s; on the macOS arm64 runner (3 CPUs) the results varied between runs.

## [0.3.1] - 2026-12-09

This release makes Japanese and other text without spaces much faster. Token IDs are unchanged.

### Changed

- With the OpenAI encodings, pieces with non-ASCII bytes are encoded by an exact backtracking BPE instead of the merge loop. On the benchmark's Japanese novel, `cl100k_base` and `o200k_base` are about 4 times faster than in 0.3.0 and faster than Quicktok and splintr-rs as whole documents, on an Apple M5 Max and on the GitHub-hosted macOS arm64 and Linux x86-64 runners. The tables for this are built once per vocabulary on the first such piece and shared by all encoders: 5 MiB for `r50k_base`, 9.5 MiB for `cl100k_base`, and 20.4 MiB for `o200k_base`, built in 30 to 200 ms. Each encoder also keeps a 512 KiB memo. Hugging Face BPE tokenizers, such as those of Qwen and Llama 3, still use the merge loop.
- BERT WordPiece with an encoder is about 1.6 times faster than in 0.3.0 on Japanese text. On the GitHub-hosted runners, `bert-base-uncased` is now faster than tokie on every measured input, including the Japanese novel on macOS arm64, where 0.3.0 was slower. Each encoder for a BERT model allocates two more tables as they are first needed: 512 KiB for ideographs and 512 KiB for WordPiece by character.
- The macOS wheels are compiled at `-O2` instead of `-Os`. The extension is 48 KiB larger.
- `make bench` builds its extension with the same optimization level as the wheels on each platform.

## [0.3.0] - 2026-12-09

This release fixes several cases where `pulsetok` returned token IDs or text different from Hugging Face `tokenizers`, and refuses some `tokenizer.json` files that it used to accept with different results.

### Fixed

- A `Prepend` normalizer now applies to every segment that a special token or a non-normalized added token splits off, and ByteLevel `add_prefix_space` and Metaspace `prepend_scheme: always` to every pre-tokenizer split, as in Hugging Face `tokenizers`. They used to apply only at the start of the input, so Llama 2 style files such as TinyLlama gave different IDs after `<s>` and `</s>` (for example `"<s>Hello"` gave `[1, 10994]` instead of `[1, 15043]`). Metaspace `prepend_scheme: first` still applies only at the start of the input.
- `Tokenizer.id_to_token` returns the vocabulary spelling `<0xXX>` for byte-fallback tokens instead of the decoded byte, so it round-trips through `token_to_id`.
- `decoder: null`, or no decoder, now joins token strings with one space as Hugging Face does, instead of concatenating them.
- A `WordPiece` decoder with an empty prefix no longer inserts spaces between tokens.
- `tokenizer.json` files whose `model` has no `type`, such as `bert-base-uncased` and `bert-base-multilingual-cased`, now load as WordPiece. They were read as BPE and produced character-level token IDs. A map vocabulary without `type` that Hugging Face would not read as BPE or WordPiece is refused.
- The PAL verification gate (`scripts/verify-pal.sh`) reported success and wrote its success cache when F\* or PAL failed. Failures now fail the gate, stamps from the old gate are not reused, and `make verify-gates` tests this in CI.

### Changed

- **Breaking:** `as_hf().decode()` and `as_hf().decode_batch()` default to `skip_special_tokens=True`, the default of `tokenizers.Tokenizer`. `Tokenizer.decode` keeps its own default.
- **Breaking:** `tokenizer.json` files are refused when an added token's `id` differs from the ID Hugging Face assigns it (its vocabulary ID, or the next ID after the vocabulary), or when ByteLevel appears only in the pre-tokenizer or only in the decoder. Hugging Face gives such files different IDs or text than `pulsetok` did. All published tokenizers listed in the README load as before.
- **Breaking:** a custom `Encoding` whose special tokens include one that is a prefix of another is refused. `tiktoken` chooses between such tokens by hash order, so the same IDs cannot be guaranteed.
- BERT WordPiece encoding with an encoder (the Python package and `ptok_encode_ordinary_reuse`) is about 10 to 20 times faster on repeated text. On the benchmark's real documents, `bert-base-uncased` now encodes at 103 to 252 MiB/s from Python on an Apple M5 Max, against 5 to 6 MiB/s for `tokenizers` and 101 to 200 MiB/s for `tokie`. Text is split at ASCII whitespace, ASCII punctuation, and ideographs, and the tokens of each chunk are cached by its raw bytes. A chunk that misses the cache is normalized code point by code point through a per-encoder table instead of the general path. Each encoder for a BERT model reserves a 4 MiB cache and, after its first non-ASCII chunk, a 384 KiB table; both are touched only as they fill.
- Cached `.ptok` files use a new name, so images written by 0.2.x are rebuilt.
- Rewrote the README for users and moved the full benchmark tables to `BENCHMARKS.md`.

### Added

- `Encoding` and `Tokenizer` support `pickle` and `copy.deepcopy`, so they can be passed to process pools. A standard encoding is stored by name; other objects store their compiled `.ptok` image.
- Benchmarks for published `bert-base-uncased` and `clip-vit-base-patch32` files with `kitoken`, `tokie`, TensorFlow Text `FastBertTokenizer`, and BlingFire, and a section with non-repeating documents (a Japanese novel, English documentation, source code), short texts, and chat prompts with special tokens.
- `make bench` runs on Linux, and the Benchmark workflow has a Linux x86-64 job.

## [0.2.2] - 2026-12-08

### Changed

- Accelerated CL100K and O200K byte-level BPE with packed ASCII scans, a short-piece cache, and faster paths for long repetitive input.
- Improved parallel encoding by balancing chunks, reusing unchanged input spans, and yielding CPU time to runnable workers when oversubscribed.
- Sped up Python decoding of token lists and reduced the macOS Python extension size.

### Added

- An on-demand eight-engine benchmark and a libFuzzer smoke test for the JSON and PTOK vocabulary loaders.

## [0.2.1] - 2026-12-08

The first public release includes all features described in the [0.2.0 changelog](https://github.com/t-k/pulsetok/blob/v0.2.1/CHANGELOG.md#020---2026-12-08).

### Fixed

- Updated the PyPI publishing action to 1.14.3 to remove the revoked emSign root certificate and pick up the GitHub Actions expression-handling fix.

## [0.2.0] - 2026-12-08

The publishing workflow for this tag was canceled before publication.

### Added

- **Cross-Platform Zero-Dependency C11 Runtime (`macOS`, `Linux glibc/musl`, `Windows MSVC/MinGW`)**:
  - Native OS abstraction (`native/runtime/ptok_plat.h`, `native/runtime/ptok_simd.h`) supporting POSIX (`pthreads`, `mmap`) and Windows (`_beginthreadex`, `SRWLOCK`, `CONDITION_VARIABLE`, `CreateFileMappingW`/`MapViewOfFile`, UTF-8 `_wfopen`, ARM64 `/volatile:iso`-safe `Interlocked*` atomics, `_BitScanReverse`, and MSVC/GCC/Clang x86_64 SSE2 & ARM64 NEON intrinsics).
  - Standalone CMake build (`CMakeLists.txt` for `FetchContent` / `add_subdirectory`) and SQLite-style single-file C11 amalgamation generator (`tools/make_amalgamation.py` producing `pulsetok.c` + `pulsetok.h`).
- **Expanded HuggingFace `tokenizer.json` Support (`PTOK` v3 Binary `mmap` Format)**:
  - `WordPiece` greedy longest-match-first subword models (`bert-base-*`, `all-MiniLM-*`, `BAAI/bge-*`, `Electra`) and affixed `BPE` (`continuing_subword_prefix="##"`, `end_of_word_suffix="</w>"`).
  - Unicode normalizers verified across all `1,112,064` Unicode scalar values: `NFC`, `NFD`, `NFKC`, `NFKD` (including UAX #15 Hangul syllable composition/decomposition, SIMD pure-ASCII fast path, and $O(N)$ 256-bucket stable counting sort for combining-mark sequences), `Lowercase` (including `U+0130`), `StripAccents`, `BertNormalizer`, `Strip`, `Replace(Regex("\\s+"), " ")`, `Replace(" ", "▁")`, `Prepend("▁")`, and `Sequence`.
  - Pre-tokenizers: `BertPreTokenizer`, `WhitespaceSplit`, `[WhitespaceSplit, Punctuation]`, `Whitespace`, and OpenAI `CLIP`.
  - Decoders & post-processors: `WordPiece` (`cleanup=true|false`), `BPEDecoder`, `Sequence([..., Fuse, Strip])`, `BertProcessing`, `RobertaProcessing`, `TemplateProcessing`, and `ByteLevel`.
  - Non-special and shared-ID `AddedToken` entries (`special: false`, pre-normalizer `normalized: false` and post-normalizer `normalized: true`, shared `model.vocab` ∩ `added_tokens` IDs, and multi-byte `<0xXX>` `ByteFallback` fusion).
- **Drop-In `tiktoken` & HuggingFace Python Package (`pulsetok`)**:
  - `import pulsetok as tiktoken`: all 7 official presets (`gpt2`, `r50k_base`, `p50k_base`, `p50k_edit`, `cl100k_base`, `o200k_base`, `o200k_harmony`), `get_encoding`, `encoding_for_model`, custom `Encoding(...)`, 2,048-bit `allowed_special`/`disallowed_special` bitsets, GIL-free C11 multi-threaded `encode_batch`/`encode_ordinary_batch`/`count_batch`, `encode_to_numpy`, `decode_with_offsets`, SHA-256-verified `.tiktoken` fetching, and private `.ptok` `mmap` caching.
  - `from pulsetok import Tokenizer`: `from_file`, `from_str`, `from_buffer`, `from_pretrained` (with ETag revalidation, `local_files_only`, cross-origin `Authorization` stripping, POSIX ancestor/ACL and Windows SDDL/reparse-point cache verification), `.as_tiktoken()`, and `.as_hf()`.
- **Formal Verification & Differential Testing**:
  - Pure F\* theorems (`PtokBpeSpec.fst`, `PtokHfUnigramSpec.fst`), unpatched Pulse/KaRaMeL C11 extraction (`PtokWire.fst`, 100% mutant kill rate with 0 `SPEC GAP`s), 24 C-with-PAL separation-logic kernels, 21 parallel content-cached CBMC bounded model-checking proofs, Z3 `QF_BV` SIMD equivalence proofs, TLA+ lazy-heap model checking, PICT combinatorial coverage, and `16,913` end-to-end differential checks against `tiktoken` 0.14.0 and HuggingFace `tokenizers` 0.23.3 (`0` divergences).
