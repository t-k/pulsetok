# pulsetok

`pulsetok` is a fast tokenizer for LLM text, written in C11 with no dependencies and shipped as a Python package. It is a drop-in replacement for OpenAI `tiktoken` and loads Hugging Face `tokenizer.json` files, returning the same token IDs as those libraries.

- **Drop-in for `tiktoken`**: `import pulsetok as tiktoken` supports all seven OpenAI encodings and the `tiktoken` API.
- **Hugging Face `tokenizer.json`**: BPE, WordPiece, and Unigram models, including the published tokenizers of Llama 3, Qwen, DeepSeek-R1, Mistral, and the BERT family.
- **Same token IDs**: every change is checked against `tiktoken` 0.14.0 and Hugging Face `tokenizers` 0.23.3 with 63,090 differential checks.
- **Fast**: on GitHub-hosted macOS arm64 and Linux x86-64 runners, English, Japanese, and source code encode faster than with every other engine measured, as whole documents and as short texts, with the OpenAI encodings and with BERT WordPiece, at 1.1 to 3.5 times the fastest of them. See [Performance](#performance).
- **Small and portable**: one native library of about 350 to 410 KiB for macOS, Linux (`glibc` and `musl`), and Windows. The C library is also available as a two-file amalgamation.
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

On first use, pulsetok verifies the SHA-256 of each downloaded vocabulary before caching it. Set `TIKTOKEN_CACHE_DIR` to share the raw files with `tiktoken`. It takes precedence over `DATA_GYM_CACHE_DIR`. An empty value disables raw file caching and causes a fresh download on first use in each process, even if a compiled image exists. Compiled images use a separate cache controlled by `PULSETOK_CACHE_DIR`.

Each encoder caches the tokens of the pieces it has encoded, in 4 MiB by default. `enc.set_cache_bytes(64 << 20)` sets the size and `enc.set_cache_bytes(0)` turns the cache off. `get_encoding` and `encoding_for_model` return a shared `Encoding`, so a size set on it applies to all its users.

### Load a Hugging Face tokenizer

```python
from pulsetok import Tokenizer

tok = Tokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
# or: tok = Tokenizer.from_file("path/to/tokenizer.json")

ids = tok.encode("Formally verified C11 tokenization.")
text = tok.decode(ids)

with_special = tok.encode("a sentence", add_special_tokens=True)  # adds [CLS] and [SEP]
```

`Tokenizer.encode` does not add special tokens unless you pass `add_special_tokens=True`. For code written against other libraries, `tok.as_hf()` returns an object with the Hugging Face `tokenizers` call style and defaults (`encode(text).ids`, `.tokens`, `.attention_mask`, and a `decode` that skips special tokens), and `tok.as_tiktoken()` returns a `tiktoken`-style `Encoding`. `as_hf()` takes the positional arguments in the order of `tokenizers` (`encode(sequence, pair, is_pretokenized, add_special_tokens)` and `encode_batch(input, is_pretokenized, add_special_tokens)`). A sentence pair or pre-tokenized input raises `NotImplementedError`.

### Prepare Hugging Face training inputs

Install `pulsetok[hf]` on Python 3.10 or later. `hf.from_pretrained` accepts a Hub repository or a local model directory and loads the fast Transformers tokenizer with the model's special tokens and settings. It supports the published T5, XLM-RoBERTa, Gemma 2, and RoBERTa tokenizers. Use `auth_token` for gated Hub repositories.

```python
from pulsetok import hf
from transformers import DataCollatorWithPadding

tok = hf.from_pretrained("FacebookAI/roberta-base")
batch = tok(
    ["A question", "Short"], ["An answer", "Pair"], padding=True,
    truncation=True, max_length=512, return_offsets_mapping=True,
)
examples = [tok(text, return_offsets_mapping=True) for text in ["A training example", "Short"]]
model_inputs = [{k: v for k, v in example.items() if k != "offset_mapping"} for example in examples]
collate = DataCollatorWithPadding(tok, return_tensors="np")
training_batch = collate(model_inputs)
```

Use `offset_mapping` to align labels or answers to the source text. When padding individual examples with `DataCollatorWithPadding`, keep the offsets separate from the model inputs so that ragged offset arrays stay out of tensor conversion. Batch tokenization with `return_offsets_mapping=True` handles offset padding directly.

Use `hf.from_file("tokenizer.json")` to load a standalone JSON as a low-level Hugging Face Rust tokenizer. `hf.backend_from_pretrained` also exposes that API for Hub repositories and local directories.

Use the C11 `Tokenizer` for fast ID-only encoding and counting on supported models, including Gemma 2.

## Supported tokenizers

### OpenAI encodings

`gpt2`, `r50k_base`, `p50k_base`, `p50k_edit`, `cl100k_base`, `o200k_base`, and `o200k_harmony`, with `get_encoding`, `encoding_for_model`, `encoding_name_for_model`, and `list_encoding_names`. Custom encodings built with `Encoding(name, pat_str=..., mergeable_ranks=..., special_tokens=...)` are supported, as are `allowed_special` and `disallowed_special`. `Encoding` objects can be pickled and passed to process pools.

Differences from `tiktoken`:

- `pat_str` must be one of the official patterns (`r50k_base`/`p50k_base`, `cl100k_base`, or `o200k_base`). Other regular expressions raise `ValueError`.
- A custom `Encoding` whose special tokens include one that is a prefix of another (such as `"a"` and `"ab"`) raises `ValueError`. `tiktoken` chooses between such tokens by hash order, so the same IDs cannot be guaranteed.
- `encode_with_unstable` and the `tiktoken.core` module are not provided.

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

The C11 loader raises `ValueError` for unsupported `tokenizer.json` pipelines. Use `pulsetok.hf` for these published tokenizers:

| Tokenizer | Reason |
| --- | --- |
| OpenAI CLIP (`clip-vit-base-patch32`, `clip-vit-large-patch14`), GPT-2 (`openai-community/gpt2`), RoBERTa (`roberta-base`) | An added token is both `special` and `normalized`. RoBERTa also sets `lstrip` on `<mask>`. |
| T5 (`t5-small`), XLM-RoBERTa (`xlm-roberta-base`), ALBERT (`albert-base-v2`) | The `Precompiled` normalizer is not implemented. |

Other differences from Hugging Face `tokenizers`:

- Added tokens with `single_word`, `lstrip`, or `rstrip` are refused.
- A file is refused when an added token's `id` differs from the ID `tokenizers` assigns it, which is the token's vocabulary ID or the next ID after the vocabulary, or when `ByteLevel` appears only in the pre-tokenizer or only in the decoder. `tokenizers` gives such files other IDs or text than they state.
- Python `Tokenizer.encode`, `encode_batch`, `count`, and `count_batch` honor saved truncation and padding for single sequences. The `as_hf()` adapter also exposes `attention_mask` and `overflowing` windows with the configured stride. Use `pulsetok.hf` for character offsets and type IDs.
- Load the original JSON to retain these settings. Standalone `.ptok` files and the C API contain the underlying tokenizer only. The Python loader also supports arbitrary standalone `Prepend` strings without added tokens. More complex pipelines require the native `▁` prefix.
- Sentence pairs (`encode(a, b)`) are not supported. `as_hf()` raises `NotImplementedError` for them.
- `decode_with_offsets` on `as_tiktoken()` raises `NotImplementedError`, because a Hugging Face decoder can change the text (WordPiece joins words with spaces and removes `##`).
- Use `tiktoken.get_encoding("gpt2")` for GPT-2 token IDs.

## Performance

All numbers are single-thread throughput in MiB/s, where higher is better, with Python `list[int]` output. Before a row is timed, the benchmark checks that every engine returns the same token IDs. [BENCHMARKS.md](https://github.com/t-k/pulsetok/blob/main/BENCHMARKS.md) has every table, the engine versions, and how to run the benchmark yourself.

### Real documents

These inputs do not repeat: a Japanese novel (936 KiB), English documentation from the CPython tutorial (160 KiB), and CPython source code (385 KiB). A document is encoded in one call with caches cleared first, or split into short texts at blank lines and encoded one call per text. The numbers below are from the benchmark workflow on GitHub-hosted runners (macOS arm64 and Linux x86-64) for this release. A ratio is `pulsetok` divided by the fastest other engine; bold marks rows where `pulsetok` is faster.

| Tokenizer | Input | macOS: fastest other | macOS: `pulsetok` | macOS: ratio | Linux: fastest other | Linux: `pulsetok` | Linux: ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | Japanese novel as one document | 48.7 (Quicktok) | **62.5** | 1.28× | 38.2 (Quicktok) | **58.1** | 1.52× |
| `cl100k_base` | Japanese novel as short texts | 77.8 (splintr-rs) | **154.6** | 1.99× | 68.8 (splintr-rs) | **156.7** | 2.28× |
| `cl100k_base` | English documentation as one document | 72.4 (Quicktok) | **102.4** | 1.41× | 81.7 (Quicktok) | **187.2** | 2.29× |
| `cl100k_base` | English documentation as short texts | 72.9 (splintr-rs) | **129.6** | 1.78× | 78.9 (splintr-rs) | **90.3** | 1.15× |
| `cl100k_base` | Source code as one document | 84.2 (Quicktok) | **133.1** | 1.58× | 87.2 (Quicktok) | **242.4** | 2.78× |
| `cl100k_base` | Source code as short texts | 76.9 (Quicktok) | **157.1** | 2.04× | 86.8 (splintr-rs) | **112.0** | 1.29× |
| `o200k_base` | Japanese novel as one document | 38.6 (Quicktok) | **57.4** | 1.49× | 32.8 (Quicktok) | **52.8** | 1.61× |
| `o200k_base` | Japanese novel as short texts | 94.1 (splintr-rs) | **197.4** | 2.10× | 72.5 (splintr-rs) | **257.0** | 3.54× |
| `o200k_base` | English documentation as one document | 63.4 (Quicktok) | **106.9** | 1.69× | 77.7 (Quicktok) | **175.4** | 2.26× |
| `o200k_base` | English documentation as short texts | 58.5 (splintr-rs) | **101.4** | 1.73× | 72.0 (splintr-rs) | **87.8** | 1.22× |
| `o200k_base` | Source code as one document | 61.4 (Quicktok) | **129.2** | 2.10× | 86.6 (Quicktok) | **248.9** | 2.87× |
| `o200k_base` | Source code as short texts | 71.8 (splintr-rs) | **114.9** | 1.60× | 78.3 (splintr-rs) | **108.7** | 1.39× |
| `bert-base-uncased` | Japanese novel as one document | 51.0 (tokie) | **55.0** | 1.08× | 44.2 (tokie) | **89.3** | 2.02× |
| `bert-base-uncased` | Japanese novel as short texts | 54.4 (tokie) | **76.5** | 1.41× | 53.3 (tokie) | **106.3** | 2.00× |
| `bert-base-uncased` | English documentation as one document | 91.7 (tokie) | **118.8** | 1.30× | 102.6 (tokie) | **121.7** | 1.19× |
| `bert-base-uncased` | English documentation as short texts | 65.5 (tokie) | **101.1** | 1.54× | 55.3 (tokie) | **69.5** | 1.26× |
| `bert-base-uncased` | Source code as one document | 92.3 (tokie) | **130.3** | 1.41× | 94.1 (tokie) | **152.4** | 1.62× |
| `bert-base-uncased` | Source code as short texts | 67.9 (tokie) | **129.1** | 1.90× | 57.2 (tokie) | **89.9** | 1.57× |

For reference, `tiktoken` encoded these documents at 7.3 to 20.1 MiB/s and Hugging Face `tokenizers` encoded `bert-base-uncased` at 1.1 to 3.0 MiB/s on the same runners. Chat prompts with special tokens encode at 59.9 to 64.5 MiB/s for Qwen2.5 (`tokenizers`: 2.3 to 3.6) and 22.2 to 24.3 MiB/s for TinyLlama (`tokenizers`: 3.3 to 3.9).

Japanese text has no spaces, so the OpenAI pre-tokenizer produces long pieces. `pulsetok` encodes them with an exact backtracking BPE. Each encoder also keeps the tokens of the pieces it has encoded, up to 512 bytes long, in a 4 MiB cache by default, which holds every piece of the Japanese novel; short texts that repeat earlier phrases are then encoded from the cache. `set_cache_bytes` changes the size.

### Other engines measured

- OpenAI encodings: `tiktoken`, Quicktok, splintr-rs, Gigatoken, rs-bpe, TokenDagger, and Hugging Face `tokenizers`.
- BERT WordPiece: Hugging Face `tokenizers`, tokie, kitoken, TensorFlow Text `FastBertTokenizer`, and BlingFire. On the repeated-text inputs in BENCHMARKS.md, `pulsetok` is the fastest of these on every input.

To run the benchmark on GitHub-hosted runners, open [Actions → Benchmark](https://github.com/t-k/pulsetok/actions/workflows/benchmark.yml) and select **Run workflow**. It has a macOS arm64 job and a Linux x86-64 job.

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

`pulsetok.h` also declares loaders for `.tiktoken` files, precompiled `.ptok` images that load with `mmap`, special-token policies, multi-thread encoding, and reusable encoders whose piece cache size `ptok_encoder_set_cache_bytes` sets.

## Verification

The proofs cover the encoding and decoding kernels:

- **F\* and Pulse**: BPE round-trip and merge order, Unigram Viterbi optimality, WordPiece segmentation, and the UTF-8 and Base64 decoders, whose C code is extracted from the proofs with KaRaMeL.
- **C-with-PAL**: 25 kernels proved memory-safe in separation logic with no assumptions.
- **CBMC**: 31 bounded model-checking harnesses for bounds, overflow, memory leaks, and behavior when allocation fails.
- **Z3**: 9 equivalence proofs for the SIMD scanners and hash keys.
- **PulseEquiv and pulse-superopt**: equivalence of the compiled NEON, SSE2, and scalar kernels, with proofs checked by a checker extracted from F\*.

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
