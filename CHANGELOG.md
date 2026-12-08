# Changelog

All notable changes to `pulsetok` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `tokenizer.json` files whose `model` has no `type`, such as `bert-base-uncased` and `bert-base-multilingual-cased`, now load as WordPiece. They were read as BPE and produced character-level token IDs. A map vocabulary without `type` that Hugging Face `tokenizers` would not read as BPE or WordPiece is now refused.

### Added

- Benchmark rows for the published `bert-base-uncased` and `clip-vit-base-patch32` tokenizers, in `make bench` and the benchmark workflow summary, with `kitoken`, `tokie`, TensorFlow Text `FastBertTokenizer`, and BlingFire measured next to Hugging Face `tokenizers`.

### Changed

- BERT WordPiece encoding with an encoder (the Python package and `ptok_encode_ordinary_reuse`) is about 10 to 20 times faster. Text is split at ASCII whitespace, ASCII punctuation, and ideographs, and the tokens of each chunk are cached by its raw bytes, so normalization runs once per distinct chunk. Token IDs are unchanged. Each encoder for a BERT model reserves a 4 MiB cache that is touched only as it fills.
- Rewrote the README for users: installation, quickstart, the tokenizers checked against published files, and known limitations. The full benchmark tables moved to `BENCHMARKS.md`.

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
