# pulsetok

`pulsetok` is a fast tokenizer for LLM text, written in C11 with no dependencies and shipped as a Python package. It is a drop-in replacement for OpenAI `tiktoken` and loads Hugging Face `tokenizer.json` files, returning the same token IDs as those libraries.

- **Drop-in for `tiktoken`**: `import pulsetok as tiktoken` supports all seven OpenAI encodings and the `tiktoken` API.
- **Hugging Face `tokenizer.json`**: BPE, WordPiece, and Unigram models, including the published tokenizers of Llama 3, Qwen, DeepSeek-R1, Mistral, and the BERT family.
- **Same token IDs**: every change is checked against `tiktoken` 0.14.0 and Hugging Face `tokenizers` 0.23.3 with 17,136 differential checks.
- **Fast**: on the measured inputs, 5 to 14 times the single-thread throughput of `tiktoken` and 8 to 15 times that of Hugging Face `tokenizers` for BERT and CLIP vocabularies. See [Performance](#performance).
- **Small and portable**: one native library of about 320 KiB for macOS, Linux (`glibc` and `musl`), and Windows. The C library is also available as a two-file amalgamation.
- **Formally verified core**: the encoding and decoding kernels are proved with F\*, Pulse, CBMC, and Z3. See [Verification](#verification).

## Installation

`pulsetok` needs Python 3.9 or newer. Wheels are published for macOS (arm64, x86_64), Linux (x86_64, aarch64), and Windows (AMD64, ARM64).

```sh
pip install pulsetok
```

`encode_to_numpy` needs NumPy, which you can install with `pip install "pulsetok[numpy]"`.

## Quickstart

### Replace `tiktoken`

```python
import pulsetok as tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
ids = enc.encode("Hello world! 日本語 🚀")
assert enc.decode(ids) == "Hello world! 日本語 🚀"

# Encode many documents on several threads without holding the GIL.
batch_ids = enc.encode_batch(["doc 1", "doc 2"], num_threads=8)
counts = enc.count_batch(["doc 1", "doc 2"], num_threads=8)
```

The first use of an encoding downloads its `.tiktoken` file, checks its SHA-256, and caches it. `TIKTOKEN_CACHE_DIR` and `DATA_GYM_CACHE_DIR` work as they do in `tiktoken`.

### Load a Hugging Face tokenizer

```python
from pulsetok import Tokenizer

tok = Tokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
# or: tok = Tokenizer.from_file("path/to/tokenizer.json")

ids = tok.encode("Formally verified C11 tokenization.")
text = tok.decode(ids)

with_special = tok.encode("a sentence", add_special_tokens=True)  # adds [CLS] and [SEP]
```

`Tokenizer.encode` does not add special tokens unless you pass `add_special_tokens=True`. For code written against other libraries, `tok.as_hf()` returns an object with the Hugging Face `tokenizers` call style (`encode(text).ids`, `.tokens`), and `tok.as_tiktoken()` returns a `tiktoken`-style `Encoding`.

## Supported tokenizers

### OpenAI encodings

`gpt2`, `r50k_base`, `p50k_base`, `p50k_edit`, `cl100k_base`, `o200k_base`, and `o200k_harmony`, with `get_encoding`, `encoding_for_model`, `encoding_name_for_model`, and `list_encoding_names`. Custom encodings built with `Encoding(name, pat_str=..., mergeable_ranks=..., special_tokens=...)` are supported, as are `allowed_special` and `disallowed_special`.

### Hugging Face `tokenizer.json`

| Model type | Components | Published tokenizers checked against `tokenizers` 0.23.3 |
| --- | --- | --- |
| Byte-level BPE | `ByteLevel`, digit splitting, `ignore_merges` | Llama 3, Qwen 2.5, Qwen 3, DeepSeek-R1 (Qwen distill) |
| BPE with `Metaspace` and byte fallback | `▁` prefix, `<0xXX>` byte tokens | Llama 2 (TinyLlama), Mistral 7B v0.3 |
| WordPiece | `BertNormalizer`, `BertPreTokenizer`, `WordPiece` decoder | `bert-base-uncased`, `bert-base-cased`, `bert-base-multilingual-cased`, ELECTRA, `all-MiniLM-L6-v2`, `bge-small-en-v1.5` |
| Unigram | Viterbi segmentation with `Metaspace` and byte fallback | Checked with test vocabularies only |

For each published tokenizer in the table, token IDs with and without special tokens and the decoded text matched `tokenizers` on English, Japanese, Korean, emoji, whitespace, and source code samples.

The loader also supports these components:

- **Normalizers**: `NFC`, `NFD`, `NFKC`, `NFKD`, `Lowercase`, `StripAccents`, `BertNormalizer`, `Strip`, `Replace`, `Prepend`, and `Sequence`.
- **Pre-tokenizers**: `ByteLevel`, `Metaspace`, `BertPreTokenizer`, `Whitespace`, `WhitespaceSplit`, `Punctuation`, `Digits`, and regex `Split` patterns used by the models above and by CLIP.
- **Decoders**: `ByteLevel`, `Metaspace`, `ByteFallback`, `Fuse`, `Strip`, `WordPiece`, `BPEDecoder`, and `Sequence`.
- **Post-processors**: `BertProcessing`, `RobertaProcessing`, `TemplateProcessing`, `ByteLevel`, and `Sequence`.
- **Added tokens**: special and non-special tokens, matched before or after normalization.

### Limitations

`pulsetok` refuses to load a `tokenizer.json` that uses something it does not implement. Loading raises `ValueError`; it never falls back to approximate token IDs. These published tokenizers are currently refused:

| Tokenizer | Reason |
| --- | --- |
| OpenAI CLIP (`clip-vit-base-patch32`, `clip-vit-large-patch14`), GPT-2 (`openai-community/gpt2`), RoBERTa (`roberta-base`) | An added token is both `special` and `normalized`. RoBERTa also sets `lstrip` on `<mask>`. |
| T5 (`t5-small`), XLM-RoBERTa (`xlm-roberta-base`), ALBERT (`albert-base-v2`) | The `Precompiled` normalizer is not implemented. |
| Gemma 2 | The `Split` pre-tokenizer with `MergedWithPrevious` behavior is not implemented. |

Other differences from Hugging Face `tokenizers`:

- Added tokens with `single_word`, `lstrip`, or `rstrip` are refused.
- `truncation` and `padding` settings in `tokenizer.json` are not applied. `pulsetok` returns token IDs only, without attention masks, type IDs, or offsets.
- Use `tiktoken.get_encoding("gpt2")` for GPT-2 token IDs.

## Performance

All numbers are throughput in MiB/s on Apple Silicon, where higher is better. Each input is one string of about 1 MiB made by repeating a short paragraph, so ordinary text with more distinct words will tokenize more slowly in every engine. Before a row is timed, the benchmark checks that the token IDs are identical across engines.

### OpenAI encodings, one thread, Python

Each engine returns a Python `list[int]`. Engines with a cache start every call with the cache empty.

| Encoding | Input | `tiktoken` | Fastest other engine | **`pulsetok`** |
| --- | --- | ---: | ---: | ---: |
| `cl100k_base` | English prose | 32.5 | 277.9 (Quicktok) | **434.2** |
| `cl100k_base` | Source code | 20.8 | 141.3 (Quicktok) | **148.0** |
| `cl100k_base` | Japanese, ASCII, and emoji | 34.8 | 200.0 (splintr-rs) | **502.1** |
| `o200k_base` | English prose | 52.0 | 279.7 (Quicktok) | **427.8** |
| `o200k_base` | Source code | 30.7 | 133.2 (Quicktok) | **152.1** |
| `o200k_base` | Japanese, ASCII, and emoji | 38.5 | 212.7 (splintr-rs) | **494.6** |

The other engines measured are Gigatoken, Quicktok, splintr-rs, rs-bpe, TokenDagger, and Hugging Face `tokenizers`.

### BERT WordPiece and CLIP BPE

These rows use the published `tokenizer.json` of `bert-base-uncased` and `clip-vit-base-patch32`, measured on an Apple M5 Max. `pulsetok` clears its caches before every call. Hugging Face `tokenizers` is the only other engine measured here.

| Tokenizer | Input | HF `tokenizers` (Python) | **`pulsetok` (Python)** | **`pulsetok` (C, 1 thread)** | **`pulsetok` (C, 8 threads)** |
| --- | --- | ---: | ---: | ---: | ---: |
| `bert-base-uncased` | English prose | 5.2 | **42.6** (8.1x) | **72.1** | **430.0** |
| `bert-base-uncased` | Japanese and emoji | 4.5 | **50.9** (11.3x) | **65.2** | **409.4** |
| `clip-vit-base-patch32` | English prose | 3.4 | **51.7** (15.3x) | **89.2** | 88.8 |
| `clip-vit-base-patch32` | Japanese and emoji | 4.1 | **58.0** (14.3x) | **80.5** | 80.8 |

The ratios compare the two Python columns. CLIP text is not split across threads, so eight threads give no speedup. `pulsetok` does not load the published CLIP file (see [Limitations](#limitations)), so the benchmark clears the `normalized` flag of `<|startoftext|>` for `pulsetok` and checks that its token IDs equal those of `tokenizers` reading the unmodified file.

[BENCHMARKS.md](https://github.com/t-k/pulsetok/blob/main/BENCHMARKS.md) has the full tables: binary size, load time, warm-cache and multi-thread encoding, decoding, and other Hugging Face models. To run the benchmark on a GitHub-hosted Apple Silicon runner, open [Actions → Benchmark](https://github.com/t-k/pulsetok/actions/workflows/benchmark.yml) and select **Run workflow**.

## Using the C library

Each [GitHub Release](https://github.com/t-k/pulsetok/releases) includes a two-file amalgamation, `pulsetok.c` and `pulsetok.h`, that builds with any C11 compiler. The repository also has a `CMakeLists.txt` that defines the `pulsetok::pulsetok` target for `FetchContent` or `add_subdirectory`.

```c
#include <stdio.h>
#include <string.h>
#include "pulsetok.h"

int main(void) {
  ptok_vocab_t *vocab = NULL;
  if (ptok_vocab_load_hf_json_file("tokenizer.json", &vocab) != PTOK_OK) return 1;

  const char *text = "Hello world";
  uint32_t ids[64];
  size_t n = 0;
  if (ptok_encode_ordinary(vocab, (const uint8_t *)text, strlen(text), ids, 64, &n) != PTOK_OK) return 1;

  uint8_t out[256];
  size_t out_len = 0;
  if (ptok_decode_text(vocab, ids, n, out, sizeof(out), &out_len) != PTOK_OK) return 1;
  printf("%zu tokens: %.*s\n", n, (int)out_len, (const char *)out);

  ptok_vocab_free(vocab);
  return 0;
}
```

```sh
cc -std=c11 -O2 example.c pulsetok.c -o example
```

`pulsetok.h` also declares loaders for `.tiktoken` files, precompiled `.ptok` images that load with `mmap`, special-token policies, and multi-thread encoding.

## Verification

The proofs cover the encoding and decoding kernels:

- **F\* and Pulse**: BPE round-trip and merge order, Unigram Viterbi optimality, WordPiece segmentation, and the UTF-8 and Base64 decoders, whose C code is extracted from the proofs with KaRaMeL.
- **C-with-PAL**: 25 kernels proved memory-safe in separation logic with no assumptions.
- **CBMC**: 21 bounded model-checking harnesses for bounds, overflow, memory leaks, and behavior when allocation fails.
- **Z3**: 9 equivalence proofs for the SIMD scanners and hash keys.

The vocabulary loaders and the Python binding are covered by tests instead: the differential checks against `tiktoken` and `tokenizers`, an audit of all 1,112,064 Unicode scalar values, sanitizers, fuzzing, and mutation testing. [VERIFICATION.md](https://github.com/t-k/pulsetok/blob/main/VERIFICATION.md) lists every gate and what is trusted without proof.

## Building from source

```sh
pip install .        # build and install the Python package from a checkout

make build           # build the C library, ptok_cli, and the unit tests
make test            # run the C unit and integration tests
make diff-test       # run the differential checks against tiktoken and Hugging Face tokenizers
make bench           # run the benchmark and write build/bench_results.json
make verify-all      # run every proof gate, then the unit and differential tests
```

`make diff-test` and `make bench` need [`uv`](https://docs.astral.sh/uv/). `make verify-all` needs the proof tools listed in [VERIFICATION.md](https://github.com/t-k/pulsetok/blob/main/VERIFICATION.md).

## License

MIT. See [LICENSE](https://github.com/t-k/pulsetok/blob/main/LICENSE).
