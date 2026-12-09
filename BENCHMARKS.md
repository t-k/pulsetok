# Benchmarks

Throughput and size comparisons between `pulsetok` and other tokenizer engines. Higher throughput is better. Sections 1 to 6 come from one `make bench` run of `pulsetok` 0.3.0 on an Apple M5 Max (macOS, arm64) on 2026-12-09. Section 7 comes from the benchmark workflow for `pulsetok` 0.3.1 on GitHub-hosted runners. 0.3.1 changed only how text with non-ASCII bytes is encoded, so its rows for Japanese text supersede the Japanese rows of sections 3, 5, and 6. The other rows were measured with the 0.3.0 extension, which was built at `-Os` on macOS; 0.3.1 builds it at `-O2`, which makes it about 48 KiB larger than in section 1. Relative results depend on the CPU, tokenizer, input, and API, so run the benchmark on your own hardware before relying on a ratio.

Engines measured:

| Engine | Version | Implementation | Measured in |
| --- | --- | --- | --- |
| OpenAI `tiktoken` | 0.14.0 | Rust `CoreBPE` + `fancy-regex` | 1–3, 6, 7 |
| Hugging Face `tokenizers` | 0.23.3 | Rust | 1, 3–7 |
| `Quicktok` (`quicktok-v1`) | 0.4.0 | C++ | 1, 3, 6, 7 |
| `splintr-rs` | 0.22.2 | Rust | 1, 3, 6, 7 |
| `Gigatoken` | 0.11.0 | Rust, Rayon thread pool | 1–3 |
| GitHub `rs-bpe` | 0.1.0 | Rust | 1, 3 |
| `TokenDagger` | 0.1.1 | C++17 + PCRE2 | 1, 3 |
| `tokie` | 0.3.0 | Rust | 5–7 |
| `kitoken` | 0.11.1 | Rust | 5 |
| TensorFlow Text `FastBertTokenizer` | 2.21.1 | C++ (LinMaxMatch) | 5 |
| BlingFire | commit `18e9a19` | C++ | 5 |

Before a row is timed, the benchmark checks every engine's token IDs against the reference (`tiktoken` for OpenAI encodings, `tokenizers` for `tokenizer.json` files). A `*` marks an engine whose IDs differ; its throughput is shown but it is not counted as a rival.

Sections 3 to 5 use inputs of about 1 MiB made by repeating a short passage, and 64 KiB adversarial inputs of letters without spaces. A repeated input lets an engine with a cache reuse results within one call, which favors `pulsetok`. Section 6 uses documents that do not repeat and is the better guide to ordinary workloads.

## 1. Native binary size

| Engine | Native library | Size |
| --- | --- | ---: |
| **`pulsetok`** | `_pulsetok_pyext` (Python extension) | **312.4 KiB** |
| **`pulsetok`** | `libpulsetok.dylib` (C library) | **337.8 KiB** |
| `Quicktok` | `_quicktok.so` | 326.8 KiB |
| `TokenDagger` | `_tokendagger_core.so` (plus `libpcre2`) | 346.0 KiB |
| `tiktoken` | `_tiktoken.so` | 2,849.1 KiB |
| `Gigatoken` | `gigatoken.abi3.so` | 9,257.4 KiB |
| `tokenizers` | `tokenizers.abi3.so` | 9,393.8 KiB |
| `splintr-rs` | `_core.abi3.so` (bundled vocabularies) | 36,420.0 KiB |
| `rs-bpe` | `bpe.so` (bundled vocabularies) | 48,374.5 KiB |

The `pulsetok` libraries include the full Unicode normalization tables.

## 2. Vocabulary load time (ms)

| Encoding | `Gigatoken` parse + build | `tiktoken` parse + build | **`pulsetok` parse + build** | **`pulsetok` `.ptok` `mmap` + audit** | **`pulsetok` trusted `.ptok` `mmap`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | 43.91 | 33.51 | **8.62** | **3.69** | **0.014** |
| `o200k_base` | 104.17 | 70.46 | **17.87** | **7.53** | **0.018** |

## 3. OpenAI encodings (repeated input)

### 3A. One thread, caches cleared before every call (MiB/s)

`tokenizers`, `splintr-rs`, and `pulsetok` clear their caches before every call. The other engines keep no state between calls. `*` marks the rows where `tokenizers` gives IDs different from `tiktoken`.

| Encoding | Input | `tokenizers` | `tiktoken` | `TokenDagger` | `rs-bpe` | `splintr-rs` | `Quicktok` | **`pulsetok` Python** | **`pulsetok` C** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English prose | 6.6* | 32.6 | 24.6 | 76.2 | 250.2 | 274.2 | **577.7** | **813.9** |
| `cl100k_base` | Source code | 4.3* | 17.3 | 21.4 | 43.8 | 117.1 | 134.7 | **173.6** | **233.3** |
| `cl100k_base` | Japanese, ASCII, and emoji | 7.2* | 34.8 | 22.7 | 72.8 | 205.9 | 168.2 | **519.7** | **877.1** |
| `cl100k_base` | Adversarial, one letter (64 KiB) | 6.4 | 11.9 | 0.1 | 208.1 | 29.6 | 560.2 | **1,811.9** | **8,542.1** |
| `cl100k_base` | Adversarial, mixed letters (64 KiB) | 6.4 | 11.5 | 0.1 | 72.5 | 27.7 | 193.9 | **369.4** | **542.8** |
| `o200k_base` | English prose | 6.4 | 52.1 | 24.2 | 80.6 | 258.1 | 275.3 | **550.8** | **758.2** |
| `o200k_base` | Source code | 4.3 | 25.8 | 20.7 | 41.9 | 104.9 | 123.8 | **176.7** | **237.1** |
| `o200k_base` | Japanese, ASCII, and emoji | 7.1 | 38.4 | 20.6 | 79.2 | 215.8 | 166.7 | **501.5** | **851.3** |
| `o200k_base` | Adversarial, one letter (64 KiB) | 6.5 | 11.8 | 0.1 | 207.0 | 29.1 | 430.7 | **2,544.1** | **8,751.5** |
| `o200k_base` | Adversarial, mixed letters (64 KiB) | 6.4 | 11.3 | 0.1 | 53.9 | 26.3 | 127.2 | **422.4** | **507.9** |

The Python columns return a `list[int]`; the C column writes into a caller-supplied `uint32_t` buffer.

### 3B. Warm caches and eight threads (MiB/s)

`splintr-rs` (warm), `Gigatoken` (list), and the `pulsetok` Python columns return a `list[int]`. `Gigatoken` (u32) returns a NumPy `uint32` array and uses its default Rayon pool on all cores. The `pulsetok` C columns write into a caller-supplied `uint32_t` buffer. `†` marks inputs without newlines, which are not split across threads.

| Encoding | Input | `tiktoken` | `splintr-rs` (warm) | `Gigatoken` (list) | **`pulsetok` Python 1T** | **`pulsetok` Python 8T** | `Gigatoken` (u32) | **`pulsetok` C 1T** | **`pulsetok` C 8T** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English prose | 34.5 | 258.7 | 383.0 | **574.7** | **2,745.0** | 1,434.4 | **823.4** | **31,639.7** |
| `cl100k_base` | Source code | 18.2 | 123.9 | 212.8 | 176.9 | **766.6** | 686.9 | 240.0 | **20,294.4** |
| `cl100k_base` | Japanese, ASCII, and emoji | 38.0 | 209.1 | 211.3 | **515.7** | **1,578.5** | 646.7 | **897.7** | **23,881.0** |
| `cl100k_base` | Adversarial, one letter | 12.0 | 1,032.7 | 809.7 | **2,690.1** | **3,800.0†** | 3,123.7 | **9,398.5** | **28,661.9†** |
| `cl100k_base` | Adversarial, mixed letters | 11.6 | 561.6 | 451.5 | **1,081.5** | **2,011.0†** | 2,747.7 | **9,554.1** | **24,076.4†** |
| `o200k_base` | English prose | 56.4 | 263.0 | 397.8 | **557.9** | **3,002.5** | 1,194.9 | **758.8** | **32,257.8** |
| `o200k_base` | Source code | 27.5 | 111.0 | 210.2 | 179.1 | **762.4** | 671.4 | 234.7 | **21,623.9** |
| `o200k_base` | Japanese, ASCII, and emoji | 42.2 | 220.1 | 221.7 | **504.9** | **1,625.4** | 483.1 | **859.1** | **27,934.1** |
| `o200k_base` | Adversarial, one letter | 11.6 | 833.4 | 699.1 | **3,466.9** | **3,659.1†** | 1,923.6 | **9,161.2** | **28,444.4†** |
| `o200k_base` | Adversarial, mixed letters | 11.6 | 432.3 | 375.0 | **1,881.8** | **1,957.5†** | 1,514.5 | **9,242.1** | **23,547.6†** |

The eight-thread C calls reuse the results of earlier calls on the same input, so on repeated input they measure the cache more than tokenization. Section 6 shows throughput on text that does not repeat.

### 3C. Decoding (MiB/s)

The first four columns decode a Python `list[int]` (`Gigatoken` decodes a NumPy array); the last decodes a C `uint32_t` buffer.

| Encoding | Input | `tiktoken` | `Quicktok` | `splintr-rs` | `Gigatoken` (u32) | **`pulsetok` Python** | **`pulsetok` C** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | English prose | 510.5 | 379.1 | 556.2 | 1,424.2 | **1,466.0** | **4,878.1** |
| `cl100k_base` | Source code | 180.7 | 180.8 | 260.5 | **561.6** | 535.1 | **758.9** |
| `cl100k_base` | Japanese, ASCII, and emoji | 269.1 | 195.3 | 288.0 | **1,450.2** | 807.6 | **2,585.9** |
| `cl100k_base` | Adversarial, one letter | 1,105.0 | 842.3 | 1,270.6 | 1,602.8 | **3,437.7** | **10,194.9** |
| `cl100k_base` | Adversarial, mixed letters | 514.0 | 353.9 | 485.3 | 1,376.9 | **1,641.0** | **4,370.6** |
| `o200k_base` | English prose | 530.3 | 389.0 | 584.7 | 1,452.5 | **1,582.2** | **4,997.3** |
| `o200k_base` | Source code | 186.0 | 180.2 | 253.1 | **557.6** | 517.3 | **752.6** |
| `o200k_base` | Japanese, ASCII, and emoji | 385.3 | 295.0 | 445.0 | **1,493.2** | 1,130.4 | **3,173.6** |
| `o200k_base` | Adversarial, one letter | 1,123.9 | 808.3 | 1,259.0 | 1,685.5 | **3,569.7** | **10,053.6** |
| `o200k_base` | Adversarial, mixed letters | 465.4 | 336.2 | 506.7 | 1,370.9 | **1,471.6** | **3,736.0** |

## 4. Hugging Face BPE and Unigram with test vocabularies (MiB/s)

These rows use small test vocabularies with the pre-tokenizer, decoder, and byte-fallback settings of each architecture. Sections 5 and 6 use published vocabularies.

| Model architecture | Input (1 MiB) | `tokenizers` (cold) | `tokenizers` (warm) | **`pulsetok` Python** | **`pulsetok` C 1T** | **`pulsetok` C 8T** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2 `ByteLevel` BPE | English prose | 4.1 | 4.1 | **276.9** | **499.9** | **10,836.6** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | English prose | 5.3 | 5.5 | **189.9** | **303.9** | **11,169.0** |
| Llama/Mistral `Metaspace` + `<0xXX>` BPE | Japanese and emoji | 7.9 | 8.1 | **102.2** | **162.7** | **10,665.9** |
| SentencePiece `Unigram` + `<0xXX>` | English prose | 5.6 | 5.6 | **198.9** | **349.5** | **10,521.1** |
| SentencePiece `Unigram` + `<0xXX>` | Japanese and emoji | 8.8 | 8.8 | **161.2** | **244.3** | **10,955.6** |

## 5. Published BERT WordPiece and CLIP BPE (repeated input, MiB/s)

These rows use the published `tokenizer.json` of [`bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json) and [`clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/tokenizer.json), pinned by revision and SHA-256. `pulsetok` clears its caches before every call, but the repeated input still hits its chunk cache within the call, so section 6 is the fairer comparison for BERT.

| Tokenizer | Input | `tokenizers` | `kitoken` | BlingFire | tf-text | `tokie` (list) | `tokie` (u32) | **`pulsetok` Python (list)** | **`pulsetok` Python (u32)** | **`pulsetok` C 1T** | **`pulsetok` C 8T** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bert-base-uncased` | English prose | 5.2 | 34.9 | 52.5 | 113.1 | 216.0 | 370.5 | **846.6** | **544.7** | **1,177.0** | **5,226.4** |
| `bert-base-uncased` | Japanese and emoji | 4.5 | 0.03 | 68.6 | 82.8 | 112.7 | 157.2 | **478.8** | **371.6** | **699.6** | **3,488.6** |
| `bert-base-uncased` | Source code | 4.0 | 22.5 | 40.2* | 57.5* | 130.2 | 275.3 | **351.8** | **260.5** | **513.5** | **1,620.5** |
| `clip-vit-base-patch32` | English prose | 3.4 | 22.5 | n/a | n/a | n/a | n/a | **51.9** | **53.3** | **88.7** | **89.2** |
| `clip-vit-base-patch32` | Japanese and emoji | 4.1 | 24.2 | n/a | n/a | n/a | n/a | **59.0** | **61.9** | **80.8** | **80.8** |

Notes:

- tf-text is TensorFlow Text `FastBertTokenizer` with `lower_case_nfd_strip_accents=True`. It and BlingFire's `bert_base_tok.bin` model give different IDs from `tokenizers` on the source code input. BlingFire ships its own model file rather than reading `tokenizer.json`.
- `kitoken` slows down sharply on long Japanese input: it handles the first 64 KiB in under half a second but takes about 30 seconds for the 1 MiB input.
- `tokie` cannot load the CLIP file (its `Replace` normalizer uses a regular expression), and BlingFire and tf-text only provide BERT.
- CLIP text is not split across threads, so the 8T column equals the 1T column.
- `pulsetok` does not load the published CLIP file, because `<|startoftext|>` is both `special` and `normalized`. The benchmark clears that flag for `pulsetok` only and checks that its token IDs equal those of `tokenizers` reading the unmodified file.

## 6. Real documents, short texts, and chat prompts (MiB/s)

One thread, Python `list[int]` output. The inputs do not repeat:

- **Japanese novel**: Natsume Sōseki, *I Am a Cat*, from [Aozora Bunko](https://www.aozora.gr.jp/cards/000148/card789.html), with the Aozora header, footer, ruby, and editor notes removed (936 KiB).
- **English documentation**: six chapters of the CPython 3.12 tutorial in reStructuredText (160 KiB).
- **Source code**: `typing.py`, `argparse.py`, and `dictobject.c` from CPython 3.12 (385 KiB).
- **Chat prompts**: 2,000 multi-turn prompts in each model's chat template, encoded with special tokens recognized.

"Whole document" is one call per document with caches cleared first. "Short texts" splits the documents at blank lines and makes one call per text, keeping caches between calls as an application would.

| Tokenizer | Input | Reference | Other engines | **`pulsetok`** |
| --- | --- | ---: | --- | ---: |
| `cl100k_base` | Japanese novel, whole document | `tiktoken` 23.4 | Quicktok 93.2, splintr-rs 41.1 | 29.2 |
| `cl100k_base` | Japanese novel, short texts | `tiktoken` 23.6 | splintr-rs 187.4, Quicktok 94.7 | 29.4 |
| `cl100k_base` | English documentation, whole document | `tiktoken` 27.3 | Quicktok 190.4, splintr-rs 146.4 | **509.9** |
| `cl100k_base` | English documentation, short texts | `tiktoken` 25.9 | splintr-rs 175.3, Quicktok 164.7 | **225.2** |
| `cl100k_base` | Source code, whole document | `tiktoken` 26.7 | Quicktok 187.4, splintr-rs 154.1 | **696.3** |
| `cl100k_base` | Source code, short texts | `tiktoken` 25.7 | splintr-rs 180.5, Quicktok 166.8 | **235.3** |
| `o200k_base` | Japanese novel, whole document | `tiktoken` 23.2 | Quicktok 86.3, splintr-rs 37.6 | 23.1 |
| `o200k_base` | Japanese novel, short texts | `tiktoken` 23.2 | splintr-rs 196.6, Quicktok 88.3 | 22.6 |
| `o200k_base` | English documentation, whole document | `tiktoken` 40.1 | Quicktok 165.3, splintr-rs 125.4 | **485.2** |
| `o200k_base` | English documentation, short texts | `tiktoken` 37.6 | Quicktok 154.1, splintr-rs 148.5 | **231.4** |
| `o200k_base` | Source code, whole document | `tiktoken` 39.8 | Quicktok 175.6, splintr-rs 145.6 | **709.5** |
| `o200k_base` | Source code, short texts | `tiktoken` 37.7 | splintr-rs 155.9, Quicktok 154.2 | **245.3** |
| `bert-base-uncased` | Japanese novel, whole document | `tokenizers` 5.1 | tokie 101.2 | **103.5** |
| `bert-base-uncased` | Japanese novel, short texts | `tokenizers` 6.5 | tokie 103.6 | **124.1** |
| `bert-base-uncased` | English documentation, whole document | `tokenizers` 5.8 | tokie 200.2 | **233.0** |
| `bert-base-uncased` | English documentation, short texts | `tokenizers` 5.9 | tokie 138.3 | **215.4** |
| `bert-base-uncased` | Source code, whole document | `tokenizers` 5.8 | tokie 181.8 | **252.4** |
| `bert-base-uncased` | Source code, short texts | `tokenizers` 6.2 | tokie 136.5 | **238.6** |
| Qwen2.5-0.5B-Instruct | Chat prompts | `tokenizers` 7.4 | | **83.6** |
| TinyLlama-1.1B-Chat-v1.0 | Chat prompts | `tokenizers` 8.1 | | **21.7** |

In 0.3.0, `pulsetok` was the slowest engine except `tiktoken` on Japanese text with `cl100k_base` and `o200k_base`. Japanese sentences have no spaces, so the OpenAI pre-tokenizer produces long pieces, and the merge loop for long non-ASCII pieces was no faster than `tiktoken`'s. 0.3.1 encodes these pieces with an exact backtracking BPE; section 7 has the results. The TinyLlama row is slow for a similar reason: a `Metaspace` tokenizer without a split pattern encodes each text segment as one piece, and such pieces still go through the merge loop.

## 7. GitHub-hosted runners, `pulsetok` 0.3.1 (MiB/s)

The section 6 inputs and method, measured by the Benchmark workflow ([run 48226734413](https://github.com/t-k/pulsetok/actions/runs/48226734413)) on a macOS arm64 runner and a Linux x86-64 runner. A ratio is `pulsetok` divided by the fastest other engine; bold marks rows where `pulsetok` is faster. Runners are slower and noisier than the M5 Max of sections 1 to 6, so compare ratios rather than absolute numbers across sections.

| Tokenizer | Input | macOS: fastest other | macOS: `pulsetok` | macOS: ratio | Linux: fastest other | Linux: `pulsetok` | Linux: ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl100k_base` | Japanese novel as one document | 39.6 (Quicktok) | **58.1** | 1.47× | 31.8 (Quicktok) | **53.8** | 1.69× |
| `cl100k_base` | Japanese novel as short texts | 65.7 (splintr-rs) | 65.5 | 1.00× | 59.5 (splintr-rs) | **60.5** | 1.02× |
| `cl100k_base` | English documentation as one document | 43.5 (Quicktok) | **51.3** | 1.18× | 67.5 (Quicktok) | **141.4** | 2.10× |
| `cl100k_base` | English documentation as short texts | 64.5 (splintr-rs) | 64.4 | 1.00× | 63.2 (splintr-rs) | **66.5** | 1.05× |
| `cl100k_base` | Source code as one document | 74.4 (Quicktok) | **113.2** | 1.52× | 76.3 (Quicktok) | **187.1** | 2.45× |
| `cl100k_base` | Source code as short texts | 75.3 (splintr-rs) | **90.6** | 1.20× | 67.8 (splintr-rs) | **80.5** | 1.19× |
| `o200k_base` | Japanese novel as one document | 34.7 (Quicktok) | **49.8** | 1.43× | 31.0 (Quicktok) | **52.4** | 1.69× |
| `o200k_base` | Japanese novel as short texts | 80.1 (splintr-rs) | 51.2 | 0.64× | 72.3 (splintr-rs) | 59.9 | 0.83× |
| `o200k_base` | English documentation as one document | 62.9 (Quicktok) | **69.8** | 1.11× | 64.6 (Quicktok) | **144.7** | 2.24× |
| `o200k_base` | English documentation as short texts | 69.9 (splintr-rs) | **90.9** | 1.30× | 59.0 (splintr-rs) | **65.1** | 1.10× |
| `o200k_base` | Source code as one document | 68.0 (Quicktok) | **136.4** | 2.01× | 69.3 (Quicktok) | **193.5** | 2.79× |
| `o200k_base` | Source code as short texts | 66.5 (splintr-rs) | **108.9** | 1.64× | 67.1 (splintr-rs) | **82.7** | 1.23× |
| `bert-base-uncased` | Japanese novel as one document | 55.4 (tokie) | **67.4** | 1.22× | 39.9 (tokie) | **72.6** | 1.82× |
| `bert-base-uncased` | Japanese novel as short texts | 50.6 (tokie) | **83.8** | 1.66× | 46.1 (tokie) | **89.4** | 1.94× |
| `bert-base-uncased` | English documentation as one document | 99.8 (tokie) | **110.6** | 1.11× | 77.4 (tokie) | **105.7** | 1.37× |
| `bert-base-uncased` | English documentation as short texts | 58.3 (tokie) | **108.4** | 1.86× | 44.4 (tokie) | **61.5** | 1.38× |
| `bert-base-uncased` | Source code as one document | 94.2 (tokie) | **127.0** | 1.35× | 72.4 (tokie) | **129.3** | 1.79× |
| `bert-base-uncased` | Source code as short texts | 70.8 (tokie) | **128.0** | 1.81× | 47.5 (tokie) | **78.6** | 1.65× |

On the same runners, `tiktoken` encoded these documents at 9 to 18 MiB/s, Hugging Face `tokenizers` encoded `bert-base-uncased` at 1.2 to 2.8 MiB/s, and chat prompts encoded at 35.9 to 37.5 MiB/s for Qwen2.5 (`tokenizers`: 2.2 to 3.4) and about 12 MiB/s for TinyLlama (`tokenizers`: 2.9 to 3.8).

With Japanese short texts, splintr-rs is as fast as `pulsetok` with `cl100k_base` and faster with `o200k_base`. It keeps every piece it has seen in a cache, so a novel's pieces are encoded once; `pulsetok` keeps a fixed cache of a few thousand pieces per encoder.

## Reproducing

```sh
make bench   # writes build/bench_results.json
```

`make bench` runs on macOS and Linux and needs [`uv`](https://docs.astral.sh/uv/) and network access for the pinned vocabulary files and documents. To run it on GitHub-hosted runners (macOS arm64 and Linux x86-64), open [Actions → Benchmark](https://github.com/t-k/pulsetok/actions/workflows/benchmark.yml) and select **Run workflow**. The run summary shows `pulsetok` throughput and its gap to the fastest measured rival for each workload.
