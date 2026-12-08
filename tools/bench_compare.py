#!/usr/bin/env python3
"""8-engine head-to-head tokenizer benchmark (OpenAI encodings, Hugging Face BPE and Unigram, BERT and CLIP):
Compares pulsetok (formally verified C11) against:
  - Gigatoken 0.11.0 (Rust, multi-threaded + 512 MiB persistent worker cache)
  - Quicktok 0.4.0 (C++)
  - splintr-rs 0.22.2 (Rust)
  - rs-bpe / bpe-openai 0.1.0 (Rust)
  - TokenDagger 0.1.1 (C++17 + PCRE2 JIT)
  - OpenAI tiktoken 0.14.0 (Rust CoreBPE)
  - HuggingFace tokenizers 0.23.3 (Rust, BPE & SentencePiece Unigram)
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import filecmp
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

import gigatoken as gt
import quicktok
import rs_bpe
import splintr
import tiktoken
import tokenizers
from tokenizers import Regex, Tokenizer as HFTokenizer, decoders, models, pre_tokenizers
from tokenizers.pre_tokenizers import ByteLevel, Split

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
CLI = BUILD_DIR / "ptok_cli"
# Built by `make bench` as `build/libpulsetok.dylib` on macOS and `build/libpulsetok.so` elsewhere.
SHLIB_EXT = "dylib" if sys.platform == "darwin" else "so"
DYLIB = BUILD_DIR / f"libpulsetok.{SHLIB_EXT}"
VOCAB_DIR = BUILD_DIR / "vocab"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BUILD_DIR))
import _pulsetok_pyext  # type: ignore[import-not-found]
from tools.diff_oracle import build_hf_test_models  # noqa: E402

TD_DIR = BUILD_DIR / "tokendagger_ext" / "tokendagger-0.1.1"
HAS_TOKENDAGGER = False
if TD_DIR.exists():
    sys.path.insert(0, str(TD_DIR))
    try:
        import tokendagger  # type: ignore[import-not-found]

        HAS_TOKENDAGGER = getattr(tokendagger, "core", None) is not None
    except Exception:
        HAS_TOKENDAGGER = False

# Other WordPiece / CLIP engines for section 5. Each is optional: a missing engine shows as n/a.
try:
    import numpy as np
except Exception:
    np = None  # type: ignore[assignment]
try:
    import tokie  # type: ignore[import-not-found]
except Exception:
    tokie = None  # type: ignore[assignment]
try:
    import kitoken  # type: ignore[import-not-found]
except Exception:
    kitoken = None  # type: ignore[assignment]
try:
    import tensorflow as tf  # type: ignore[import-not-found]
    import tensorflow_text as tf_text  # type: ignore[import-not-found]
except Exception:
    tf = None  # type: ignore[assignment]
    tf_text = None  # type: ignore[assignment]

# BlingFire is built from source by scripts/run-bench.sh; its bundled model matches bert-base-uncased.
BLINGFIRE_DIR = BUILD_DIR / "blingfire"
BLINGFIRE_LIB = BLINGFIRE_DIR / f"libblingfiretokdll.{SHLIB_EXT}"
BLINGFIRE_BERT_MODEL = BLINGFIRE_DIR / "src" / "dist-pypi" / "blingfire" / "bert_base_tok.bin"
BERT_SPECIAL_LITERAL = re.compile(r"\[(UNK|CLS|SEP|PAD|MASK)\]")

TIKTOKEN_URLS = {
    "cl100k_base": ("https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken", "gpt4"),
    "o200k_base": ("https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken", "o200k"),
}

# Published `tokenizer.json` files, pinned by repository revision and SHA-256.
HF_HUB_MODELS = {
    "bert-base-uncased": (
        "BERT WordPiece (bert-base-uncased)",
        "https://huggingface.co/google-bert/bert-base-uncased/resolve/"
        "86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json",
        "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    ),
    "clip-vit-base-patch32": (
        "CLIP BPE (clip-vit-base-patch32)",
        "https://huggingface.co/openai/clip-vit-base-patch32/resolve/"
        "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/tokenizer.json",
        "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    ),
}


def fetch_hub_tokenizer_json(key: str) -> str:
    """Return the pinned `tokenizer.json` text, downloading it into `build/vocab` on first use."""
    _label, url, want_sha = HF_HUB_MODELS[key]
    path = VOCAB_DIR / f"hub_{key}.tokenizer.json"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != want_sha:
        with urllib.request.urlopen(url, timeout=60) as resp:
            raw = resp.read(64 * 1024 * 1024)
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != want_sha:
            raise RuntimeError(f"{url}: SHA-256 {got_sha} does not match the pinned {want_sha}")
        path.write_bytes(raw)
    return path.read_text(encoding="utf-8")


def pulsetok_loadable_spec(key: str, json_text: str) -> str:
    """Return the JSON text pulsetok compiles for `key`.

    pulsetok rejects an added token that is both `special` and `normalized`, which CLIP declares for
    `<|startoftext|>`. The benchmark clears that flag for pulsetok only. HuggingFace `tokenizers` reads the
    published file, and every timed input is first checked for identical token IDs.
    """
    if key != "clip-vit-base-patch32":
        return json_text
    spec = json.loads(json_text)
    patched = 0
    for tok in spec["added_tokens"]:
        if tok.get("special") and tok.get("normalized"):
            tok["normalized"] = False
            patched += 1
    assert patched == 1, f"expected one special normalized added token in {key}, found {patched}"
    return json.dumps(spec, ensure_ascii=False)


def load_pulsetok_ctypes() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(DYLIB))
    lib.ptok_vocab_load_tiktoken_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ptok_vocab_load_tiktoken_file.restype = ctypes.c_int
    lib.ptok_vocab_load_hf_json_file.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ptok_vocab_load_hf_json_file.restype = ctypes.c_int
    lib.ptok_preset_lookup.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_preset_lookup.restype = ctypes.c_int
    lib.ptok_vocab_mmap_image_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ptok_vocab_mmap_image_file.restype = ctypes.c_int
    lib.ptok_vocab_free.argtypes = [ctypes.c_void_p]
    lib.ptok_encoder_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.ptok_encoder_create.restype = ctypes.c_int
    lib.ptok_encoder_clear_cache.argtypes = [ctypes.c_void_p]
    lib.ptok_encoder_free.argtypes = [ctypes.c_void_p]

    lib.ptok_encode_ordinary_reuse.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_encode_ordinary_reuse.restype = ctypes.c_int

    lib.ptok_encode_ordinary_parallel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_encode_ordinary_parallel.restype = ctypes.c_int

    lib.ptok_encode_ordinary_parallel_reuse.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_encode_ordinary_parallel_reuse.restype = ctypes.c_int

    lib.ptok_decode_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_decode_bytes.restype = ctypes.c_int
    return lib


def build_hf_from_tiktoken(enc: tiktoken.Encoding) -> HFTokenizer:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    vocab = {"".join(b2u[b] for b in tok_bytes): rank for tok_bytes, rank in enc._mergeable_ranks.items()}
    merges: list[tuple[str, str]] = []
    for tok_bytes, rank in sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1]):
        if len(tok_bytes) < 2:
            continue
        parts = [bytes([b]) for b in tok_bytes]
        while len(parts) > 2:
            best_i, best_r = -1, 1 << 30
            for i in range(len(parts) - 1):
                r = enc._mergeable_ranks.get(parts[i] + parts[i + 1])
                if r is not None and r < rank and r < best_r:
                    best_r, best_i = r, i
            if best_i < 0:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        if len(parts) == 2 and parts[0] in enc._mergeable_ranks and parts[1] in enc._mergeable_ranks:
            merges.append(("".join(b2u[b] for b in parts[0]), "".join(b2u[b] for b in parts[1])))
    tok = HFTokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            Split(Regex(enc._pat_str), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def build_corpora() -> list[tuple[str, str, int]]:
    prose_unit = (
        "Formal verification locks down the mathematical specification of a system—such as "
        "lossless round-trip tokenization, UTF-8 boundary soundness, and OOM rollback atomicity—"
        "so engineers and AI agents aren't afraid to aggressively optimize SIMD kernels! "
        "In 2026, we've verified 23 C-with-PAL kernels, 393 F*/Pulse mutants, and 20,080 TLA+ states.\n"
    )
    prose = prose_unit * (1048576 // len(prose_unit.encode("utf-8")))

    code_chunks: list[str] = []
    for p in sorted(ROOT.rglob("*")):
        if (
            "build" not in p.parts
            and p.suffix in {".c", ".h", ".fst", ".py", ".tla"}
            and "ptok_ucat_table.h" not in p.name
        ):
            code_chunks.append(p.read_text(encoding="utf-8").replace("<|", "< |"))
    code_base = "\n".join(code_chunks)
    code = code_base * max(1, (1048576 // len(code_base.encode("utf-8"))))

    ja_unit = (
        "仕様さえ維持していれば最適化が圧倒的に楽になる。Pure F*とPulseでコア仕様を機械証明し、"
        "C-with-PALとCBMCでポインタ境界・OOM耐性を保証し、ARM64 NEONの16バイトSIMDスキャナを"
        "Z3 QF_BVで全2^128入力ビット完全一致証明したC11トークナイザ実装🚀🇯🇵✨ (2026-12-07)\n"
    )
    ja_mix = ja_unit * (1048576 // len(ja_unit.encode("utf-8")))

    adv_homo = "a" * 65536
    het_seed = "alphabeta" + "gamma" + "delta" + "epsilon" + "zeta" + "eta" + "theta"
    adv_hetero = (het_seed * ((65536 // len(het_seed)) + 1))[:65536]

    return [
        ("English Prose (1 MiB)", prose, 15),
        ("Source Code C/F*/Py (1 MiB)", code, 15),
        ("Japanese + ASCII + Emoji (1 MiB)", ja_mix, 15),
        ("Adversarial Homogeneous (64 KiB)", adv_homo, 15),
        ("Adversarial Heterogeneous (64 KiB)", adv_hetero, 10),
    ]


def median_mbs(n_bytes: int, iters: int, fn, rounds: int = 5) -> float:
    fn()  # warmup
    times: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    best_med = times[len(times) // 2]
    return (n_bytes * iters / (1024.0 * 1024.0)) / best_med


def rival_mbs(n_bytes: int, text: str, make_call) -> tuple[float, bool]:
    """Throughput of another engine's call, and whether it had to be timed with a single run.

    `make_call(text)` returns a zero-argument callable. An engine that takes more than about half a second on the
    first 64 KiB of the input is timed once on the whole input instead of repeatedly.
    """
    head = text.encode("utf-8")[:65536].decode("utf-8", "ignore")
    head_call = make_call(head)
    t0 = time.perf_counter()
    head_call()
    if time.perf_counter() - t0 > 0.5:
        call = make_call(text)
        t0 = time.perf_counter()
        call()
        return (n_bytes / (1024.0 * 1024.0)) / (time.perf_counter() - t0), True
    return median_mbs(n_bytes, 4, make_call(text), 3), False


def build_section5_rivals(mkey: str, json_path: pathlib.Path) -> list[tuple[str, str, object, object]]:
    """Engines other than HuggingFace `tokenizers` that can load this model.

    Each entry is `(json_key, label, make_call, to_ids)`: `make_call(text)` returns the timed callable and `to_ids`
    turns its result into a list of token IDs for the comparison with HuggingFace.
    """
    rivals: list[tuple[str, str, object, object]] = []
    if kitoken is not None:
        try:
            kt = kitoken.Kitoken.from_tokenizers_file(str(json_path))
            rivals.append(("kitoken_py", "kitoken", lambda text: (lambda: kt.encode(text, True)), list))
        except BaseException as exc:  # noqa: BLE001 - an engine that cannot load the file is reported as n/a
            print(f"  (kitoken cannot load {mkey}: {str(exc)[:120]})")
    if tokie is not None:
        try:
            tk = tokie.Tokenizer.from_json(str(json_path))
            rivals.append(("tokie_u32", "tokie(u32)", lambda text: (lambda: tk.encode(text)), lambda a: a.tolist()))
            rivals.append(("tokie_list", "tokie(lst)", lambda text: (lambda: tk.encode(text).tolist()), list))
        except BaseException as exc:  # noqa: BLE001
            print(f"  (tokie cannot load {mkey}: {str(exc)[:120]})")
    if mkey == "bert-base-uncased" and tf is not None and tf_text is not None:
        vocab = json.loads(json_path.read_text(encoding="utf-8"))["model"]["vocab"]
        fast_bert = tf_text.FastBertTokenizer(
            vocab=[tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])],
            lower_case_nfd_strip_accents=True,
            token_out_type=tf.int32,
        )

        def tf_call(text: str):
            tensor = tf.constant([text])
            return lambda: fast_bert.tokenize(tensor)

        rivals.append(("tf_text_fast_bert", "tf-text", tf_call, lambda r: r.flat_values.numpy().tolist()))
    if mkey == "bert-base-uncased" and np is not None and BLINGFIRE_LIB.exists() and BLINGFIRE_BERT_MODEL.exists():
        bf = ctypes.CDLL(str(BLINGFIRE_LIB))
        bf.LoadModel.restype = ctypes.c_void_p
        bf.LoadModel.argtypes = [ctypes.c_char_p]
        bf.TextToIds.restype = ctypes.c_int
        bf.TextToIds.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        bf_model = bf.LoadModel(str(BLINGFIRE_BERT_MODEL).encode())

        def bf_call(text: str):
            raw = text.encode("utf-8")
            out = np.zeros(len(raw) + 64, dtype=np.int32)
            return lambda: out[: bf.TextToIds(bf_model, raw, len(raw), out.ctypes.data, len(out), 100)]

        rivals.append(("blingfire_buf", "BlingFire", bf_call, lambda a: a.tolist()))
    return rivals


def module_native_bytes(mod: object) -> int:
    f = getattr(mod, "__file__", None)
    if not f:
        return 0
    p = pathlib.Path(f)
    if p.name == "__init__.py":
        return sum(s.stat().st_size for s in p.parent.rglob("*.so"))
    return p.stat().st_size


def main() -> int:
    sys.path.insert(0, str(ROOT))
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = pathlib.Path(tempfile.gettempdir()) / "data-gym-cache"
    lib = load_pulsetok_ctypes()

    ptok_pyext_so = pathlib.Path(_pulsetok_pyext.__file__)
    sizes = {
        "pulsetok_c11_dylib": DYLIB.stat().st_size,
        "pulsetok_cpython_so": ptok_pyext_so.stat().st_size,
        "quicktok_cpp_so": module_native_bytes(quicktok),
        "tiktoken_rust_so": module_native_bytes(tiktoken._tiktoken),
        "gigatoken_rust_so": module_native_bytes(gt),
        "hf_tokenizers_rust_so": module_native_bytes(tokenizers),
        "splintr_rs_rust_so": module_native_bytes(splintr),
        "rs_bpe_rust_so": module_native_bytes(rs_bpe),
    }
    if HAS_TOKENDAGGER:
        sizes["tokendagger_cpp_so"] = module_native_bytes(tokendagger)  # type: ignore[name-defined]

    print("=== 1. Native Compiled Binary Size Comparison (8 Engines, macOS ARM64) ===")
    for k, sz in sorted(sizes.items(), key=lambda kv: kv[1]):
        ratio = sz / sizes["pulsetok_c11_dylib"]
        print(f"  {k:24s}: {sz:11,d} bytes ({sz / 1024:8.1f} KiB)  [{ratio:5.1f}x vs {DYLIB.name}]")
    print()

    corpora = build_corpora()
    report: dict[str, object] = {
        "binary_sizes_bytes": sizes,
        "init_latency_ms": {},
        "workloads": [],
        "phase2_phase3_hf_workloads": [],
        "hf_wordpiece_clip_workloads": [],
        "real_text_workloads": [],
    }
    default_gt_cache = gt.get_max_cache_bytes()

    for enc_name, (url, gt_pretok) in TIKTOKEN_URLS.items():
        enc = tiktoken.get_encoding(enc_name)
        raw_tiktoken = cache_dir / hashlib.sha1(url.encode("utf-8")).hexdigest()
        ptok_path = VOCAB_DIR / f"{enc_name}.ptok"
        subprocess.run([str(CLI), "compile", enc_name, str(raw_tiktoken), str(ptok_path)], check=True)

        from tiktoken.load import load_tiktoken_bpe

        _ = load_tiktoken_bpe(url)
        tik_init_times: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            ranks = load_tiktoken_bpe(url)
            built_core = tiktoken._tiktoken.CoreBPE(ranks, enc._special_tokens, enc._pat_str)
            tik_init_times.append((time.perf_counter() - t0) * 1000.0)
            del built_core, ranks
        tik_init_times.sort()
        tiktoken_init_ms = tik_init_times[2]

        gt_init_times: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            g_tmp = gt.Tokenizer.from_tiktoken(
                str(raw_tiktoken), pretokenizer=gt_pretok, special_tokens=enc._special_tokens
            )
            gt_init_times.append((time.perf_counter() - t0) * 1000.0)
            del g_tmp
        gt_init_times.sort()
        gigatoken_init_ms = gt_init_times[2]

        prof_c = ctypes.c_int()
        specs_c = ctypes.c_void_p()
        nspecs_c = ctypes.c_size_t()
        assert (
            lib.ptok_preset_lookup(
                enc_name.encode(), ctypes.byref(prof_c), ctypes.byref(specs_c), ctypes.byref(nspecs_c)
            )
            == 0
        )

        vocab_ptr = ctypes.c_void_p()
        raw_times: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            assert (
                lib.ptok_vocab_load_tiktoken_file(
                    str(raw_tiktoken).encode(), prof_c.value, specs_c, nspecs_c.value, ctypes.byref(vocab_ptr)
                )
                == 0
            )
            raw_times.append((time.perf_counter() - t0) * 1000.0)
            lib.ptok_vocab_free(vocab_ptr)
        raw_times.sort()
        ptok_raw_ms = raw_times[2]

        mmap_audit_times: list[float] = []
        for _ in range(9):
            t0 = time.perf_counter()
            assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), True, ctypes.byref(vocab_ptr)) == 0
            mmap_audit_times.append((time.perf_counter() - t0) * 1000.0)
            lib.ptok_vocab_free(vocab_ptr)
        mmap_audit_times.sort()
        ptok_mmap_audit_ms = mmap_audit_times[4]

        mmap_fast_times: list[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), False, ctypes.byref(vocab_ptr)) == 0
            mmap_fast_times.append((time.perf_counter() - t0) * 1000.0)
            lib.ptok_vocab_free(vocab_ptr)
        mmap_fast_times.sort()
        ptok_mmap_fast_ms = mmap_fast_times[12]

        report["init_latency_ms"][enc_name] = {  # type: ignore[index]
            "tiktoken_parse_build_ms": round(tiktoken_init_ms, 3),
            "gigatoken_parse_build_ms": round(gigatoken_init_ms, 3),
            "pulsetok_parse_build_ms": round(ptok_raw_ms, 3),
            "pulsetok_mmap_audited_ms": round(ptok_mmap_audit_ms, 3),
            "pulsetok_mmap_trusted_ms": round(ptok_mmap_fast_ms, 4),
        }

        print(f"=== 2. {enc_name} Warm-Cache Init Latency ===")
        print(f"  tiktoken  (.tiktoken parse + CoreBPE):     {tiktoken_init_ms:8.2f} ms")
        print(f"  gigatoken (.tiktoken parse + build):       {gigatoken_init_ms:8.2f} ms")
        print(f"  pulsetok  (.tiktoken parse + table build): {ptok_raw_ms:8.2f} ms ({tiktoken_init_ms / ptok_raw_ms:.2f}x)")
        print(f"  pulsetok  (.ptok mmap + bijective audit):  {ptok_mmap_audit_ms:8.3f} ms ({tiktoken_init_ms / ptok_mmap_audit_ms:.1f}x)")
        print(f"  pulsetok  (trusted .ptok mmap, zero-copy): {ptok_mmap_fast_ms:8.4f} ms ({tiktoken_init_ms / ptok_mmap_fast_ms:.0f}x)\n")

        # Instantiate all 8 engines
        hf_tok = build_hf_from_tiktoken(enc)
        t_rs = getattr(rs_bpe.bpe.openai, enc_name)()
        t_sp = splintr.Tokenizer.from_pretrained(enc_name)
        t_qt = quicktok.get_encoding(enc_name)
        t_gt = gt.Tokenizer.from_tiktoken(
            str(raw_tiktoken), pretokenizer=gt_pretok, special_tokens=enc._special_tokens
        )
        t_pt = _pulsetok_pyext.Encoder(str(ptok_path), True)
        t_td = (
            tokendagger.Encoding(  # type: ignore[name-defined]
                enc_name,
                pat_str=enc._pat_str,
                mergeable_ranks=enc._mergeable_ranks,
                special_tokens=enc._special_tokens,
            )
            if HAS_TOKENDAGGER
            else None
        )

        assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), True, ctypes.byref(vocab_ptr)) == 0
        enc_ptr = ctypes.c_void_p()
        par_enc_ptr = ctypes.c_void_p()
        assert lib.ptok_encoder_create(vocab_ptr, ctypes.byref(enc_ptr)) == 0
        assert lib.ptok_encoder_create(vocab_ptr, ctypes.byref(par_enc_ptr)) == 0

        print(f"=== 3A. {enc_name} Single-Thread Cold-Cache / Per-Call Throughput (MiB/s) ===")
        print("  (* = HF tokenizers token-ID divergence from tiktoken; all other engines verified 100% ID-exact)")
        hdr = (
            f"{'Workload':35} | {'HF':>6} | {'tiktoken':>8} | {'TDagger':>7} | {'rs-bpe':>7} | "
            f"{'splintr':>7} | {'quicktok':>8} | {'ptok Py':>8} | {'ptok 1T(C)':>10}"
        )
        print(hdr)
        print("-" * len(hdr))

        core = enc._core_bpe
        empty_special: set[str] = set()
        warm_mt_rows: list[str] = []
        dec_rows: list[str] = []

        for label, text, iters in corpora:
            raw_bytes = text.encode("utf-8")
            n_bytes = len(raw_bytes)
            out_cap = n_bytes + 64
            tok_arr = (ctypes.c_uint32 * out_cap)()
            dec_arr = (ctypes.c_uint8 * out_cap)()
            out_len = ctypes.c_size_t()

            exp_ids = enc.encode_ordinary(text)
            n_toks = len(exp_ids)

            # Verify exact token-for-token equivalence across all tiktoken-exact engines!
            assert t_rs.encode(text) == exp_ids, f"rs-bpe mismatch on {label}"
            assert t_sp.encode_ordinary(text) == exp_ids, f"splintr mismatch on {label}"
            assert t_qt.encode_ordinary(text) == exp_ids, f"quicktok mismatch on {label}"
            assert t_gt.encode(text).tolist() == exp_ids, f"gigatoken mismatch on {label}"
            assert t_pt.encode_ordinary_cold(text) == exp_ids, f"pulsetok cold mismatch on {label}"
            assert t_pt.encode_ordinary(text) == exp_ids, f"pulsetok warm mismatch on {label}"
            assert t_pt.encode_ordinary_parallel(text, 8) == exp_ids, f"pulsetok parallel mismatch on {label}"
            assert t_pt.decode_bytes(exp_ids) == raw_bytes, f"pulsetok py decode mismatch on {label}"
            if t_td is not None:
                assert t_td.encode_ordinary(text) == exp_ids, f"tokendagger mismatch on {label}"

            lib.ptok_encoder_clear_cache(enc_ptr)
            assert (
                lib.ptok_encode_ordinary_reuse(enc_ptr, raw_bytes, n_bytes, tok_arr, out_cap, ctypes.byref(out_len))
                == 0
                and list(tok_arr[: out_len.value]) == exp_ids
            )
            assert (
                lib.ptok_encode_ordinary_parallel(
                    vocab_ptr, raw_bytes, n_bytes, 8, tok_arr, out_cap, ctypes.byref(out_len)
                )
                == 0
                and list(tok_arr[: out_len.value]) == exp_ids
            )
            assert (
                lib.ptok_encode_ordinary_parallel_reuse(
                    par_enc_ptr, raw_bytes, n_bytes, 8, tok_arr, out_cap, ctypes.byref(out_len)
                )
                == 0
                and list(tok_arr[: out_len.value]) == exp_ids
            )
            assert (
                lib.ptok_decode_bytes(vocab_ptr, tok_arr, n_toks, dec_arr, out_cap, ctypes.byref(out_len)) == 0
                and out_len.value == n_bytes
                and bytes(dec_arr[: out_len.value]) == raw_bytes
            )

            hf_ids = hf_tok.encode(text, add_special_tokens=False).ids
            hf_exact = hf_ids == exp_ids

            # 1. Cold-cache measurements
            hf_mbs = median_mbs(
                n_bytes,
                max(2, iters // 3),
                lambda: (hf_tok.model._clear_cache(), hf_tok.encode(text, add_special_tokens=False).ids)[1],
            )
            tik_py_mbs = median_mbs(n_bytes, iters, lambda: core.encode_ordinary(text))
            tik_buf_mbs = median_mbs(n_bytes, iters, lambda: core.encode_to_tiktoken_buffer(text, empty_special))
            td_py_mbs = (
                median_mbs(n_bytes, max(3, iters // 2), lambda: t_td.encode_ordinary(text))
                if t_td is not None
                else None
            )
            rs_py_mbs = median_mbs(n_bytes, iters, lambda: t_rs.encode(text))

            t_sp.clear_cache()
            sp_cold_mbs = median_mbs(n_bytes, iters, lambda: (t_sp.clear_cache(), t_sp.encode_ordinary(text))[1])
            sp_warm_mbs = median_mbs(n_bytes, iters, lambda: t_sp.encode_ordinary(text))
            sp_raw_mbs = median_mbs(n_bytes, iters, lambda: t_sp.encode_raw(text))

            qt_py_mbs = median_mbs(n_bytes, iters, lambda: t_qt.encode_ordinary(text))

            # Gigatoken floors a zero budget at its vocabulary seed and retains cache entries across calls.
            gt.set_max_cache_bytes(0)
            t_gt_cold = gt.Tokenizer.from_tiktoken(
                str(raw_tiktoken), pretokenizer=gt_pretok, special_tokens=enc._special_tokens
            )
            gt_min_budget_u32_mbs = median_mbs(n_bytes, max(3, iters // 2), lambda: t_gt_cold.encode(text))
            del t_gt_cold
            gt.set_max_cache_bytes(default_gt_cache)
            _ = t_gt.encode(text)  # populate Gigatoken persistent worker-local cache
            gt_warm_u32_mbs = median_mbs(n_bytes, iters, lambda: t_gt.encode(text))
            gt_warm_list_mbs = median_mbs(n_bytes, iters, lambda: t_gt.encode(text).tolist())

            pt_py_cold_mbs = median_mbs(n_bytes, iters, lambda: t_pt.encode_ordinary_cold(text))
            pt_py_warm_mbs = median_mbs(n_bytes, iters, lambda: t_pt.encode_ordinary(text))
            pt_py_par_mbs = median_mbs(n_bytes, iters, lambda: t_pt.encode_ordinary_parallel(text, 8))

            def c_buf_cold() -> int:
                lib.ptok_encoder_clear_cache(enc_ptr)
                return lib.ptok_encode_ordinary_reuse(
                    enc_ptr, raw_bytes, n_bytes, tok_arr, out_cap, ctypes.byref(out_len)
                )

            pt_buf_cold_mbs = median_mbs(n_bytes, iters, c_buf_cold)
            pt_buf_warm_mbs = median_mbs(
                n_bytes,
                iters,
                lambda: lib.ptok_encode_ordinary_reuse(
                    enc_ptr, raw_bytes, n_bytes, tok_arr, out_cap, ctypes.byref(out_len)
                ),
            )
            def c_buf_par_cold() -> int:
                lib.ptok_encoder_clear_cache(par_enc_ptr)
                return lib.ptok_encode_ordinary_parallel_reuse(
                    par_enc_ptr, raw_bytes, n_bytes, 8, tok_arr, out_cap, ctypes.byref(out_len)
                )

            pt_buf_par_cold_mbs = median_mbs(n_bytes, iters, c_buf_par_cold)
            pt_buf_par_mbs = median_mbs(
                n_bytes,
                iters,
                lambda: lib.ptok_encode_ordinary_parallel_reuse(
                    par_enc_ptr, raw_bytes, n_bytes, 8, tok_arr, out_cap, ctypes.byref(out_len)
                ),
            )

            # Decode throughput
            gt_arr = t_gt.encode(text)
            tik_dec_mbs = median_mbs(n_bytes, iters, lambda: core.decode_bytes(exp_ids))
            qt_dec_mbs = median_mbs(n_bytes, iters, lambda: t_qt.decode_bytes(exp_ids))
            sp_dec_mbs = median_mbs(n_bytes, iters, lambda: t_sp.decode_bytes(exp_ids))
            gt_dec_mbs = median_mbs(n_bytes, iters, lambda: t_gt.decode(gt_arr))
            pt_py_dec_mbs = median_mbs(n_bytes, iters, lambda: t_pt.decode_bytes(exp_ids))
            pt_buf_dec_mbs = median_mbs(
                n_bytes,
                iters,
                lambda: lib.ptok_decode_bytes(vocab_ptr, tok_arr, n_toks, dec_arr, out_cap, ctypes.byref(out_len)),
            )

            td_cell = f"{td_py_mbs:7.1f}" if td_py_mbs is not None else f"{'N/A':>7}"
            hf_cell = f"{hf_mbs:5.1f}{' ' if hf_exact else '*'}"
            is_single_chunk = True
            if n_bytes >= 65536:
                import unicodedata

                start_scan = max(2, n_bytes // 8)
                pos_nl = raw_bytes.find(b"\n", start_scan - 1, n_bytes - 4096)
                while pos_nl != -1 and pos_nl + 1 < n_bytes - 4096:
                    cand = pos_nl + 1
                    if cand >= start_scan and 33 <= raw_bytes[cand - 2] <= 126:
                        nxt_b = raw_bytes[cand]
                        if 97 <= (nxt_b | 0x20) <= 122:
                            is_single_chunk = False
                            break
                        if nxt_b >= 0x80:
                            try:
                                ch = raw_bytes[cand : cand + 4].decode("utf-8", errors="ignore")
                                if ch and unicodedata.category(ch[0]).startswith("L"):
                                    is_single_chunk = False
                                    break
                            except Exception:
                                pass
                    pos_nl = raw_bytes.find(b"\n", pos_nl + 1, n_bytes - 4096)
            par_tag = "†" if is_single_chunk else " "
            print(
                f"{label:35} | {hf_cell:>6} | {tik_py_mbs:8.1f} | {td_cell} | {rs_py_mbs:7.1f} | "
                f"{sp_cold_mbs:7.1f} | {qt_py_mbs:8.1f} | "
                f"{pt_py_cold_mbs:8.1f} | {pt_buf_cold_mbs:10.1f}"
            )
            warm_mt_rows.append(
                f"{label:35} | {tik_buf_mbs:8.1f} | {sp_warm_mbs:8.1f} | {gt_warm_list_mbs:9.1f} | "
                f"{pt_py_warm_mbs:9.1f} | {pt_py_par_mbs:8.1f}{par_tag} | "
                f"{gt_warm_u32_mbs:10.1f} | {pt_buf_warm_mbs:10.1f} | {pt_buf_par_mbs:9.1f}{par_tag}"
            )
            dec_rows.append(
                f"{label:35} | {tik_dec_mbs:8.1f} | {qt_dec_mbs:8.1f} | {sp_dec_mbs:8.1f} | "
                f"{gt_dec_mbs:10.1f} | {pt_py_dec_mbs:8.1f} | {pt_buf_dec_mbs:10.1f}"
            )

            report["workloads"].append(  # type: ignore[attr-defined]
                {
                    "encoding": enc_name,
                    "workload": label,
                    "bytes": n_bytes,
                    "tokens": n_toks,
                    "hf_tokenizers_py_mbs": round(hf_mbs, 2),
                    "hf_tokenizers_tiktoken_exact": hf_exact,
                    "tiktoken_py_mbs": round(tik_py_mbs, 2),
                    "tiktoken_buf_mbs": round(tik_buf_mbs, 2),
                    "tokendagger_py_mbs": round(td_py_mbs, 2) if td_py_mbs is not None else None,
                    "rs_bpe_py_mbs": round(rs_py_mbs, 2),
                    "splintr_py_cold_mbs": round(sp_cold_mbs, 2),
                    "splintr_py_warm_mbs": round(sp_warm_mbs, 2),
                    "splintr_raw_warm_mbs": round(sp_raw_mbs, 2),
                    "quicktok_py_mbs": round(qt_py_mbs, 2),
                    "gigatoken_min_budget_u32_mbs": round(gt_min_budget_u32_mbs, 2),
                    "gigatoken_nocache_u32_mbs": round(gt_min_budget_u32_mbs, 2),  # Legacy JSON key.
                    "gigatoken_warm_u32_mbs": round(gt_warm_u32_mbs, 2),
                    "gigatoken_warm_list_mbs": round(gt_warm_list_mbs, 2),
                    "pulsetok_py_cold_mbs": round(pt_py_cold_mbs, 2),
                    "pulsetok_py_warm_mbs": round(pt_py_warm_mbs, 2),
                    "pulsetok_py_parallel_8t_mbs": round(pt_py_par_mbs, 2),
                    "pulsetok_c_buf_cold_mbs": round(pt_buf_cold_mbs, 2),
                    "pulsetok_c_buf_warm_mbs": round(pt_buf_warm_mbs, 2),
                    "pulsetok_c_buf_parallel_cold_8t_mbs": round(pt_buf_par_cold_mbs, 2),
                    "pulsetok_c_buf_parallel_8t_mbs": round(pt_buf_par_mbs, 2),
                    "decode_tiktoken_py_mbs": round(tik_dec_mbs, 2),
                    "decode_quicktok_py_mbs": round(qt_dec_mbs, 2),
                    "decode_splintr_py_mbs": round(sp_dec_mbs, 2),
                    "decode_gigatoken_u32_mbs": round(gt_dec_mbs, 2),
                    "decode_pulsetok_py_mbs": round(pt_py_dec_mbs, 2),
                    "decode_pulsetok_c_buf_mbs": round(pt_buf_dec_mbs, 2),
                }
            )
        print()
        print(f"=== 3B. {enc_name} Warm-Cache & Multi-Thread Peak Throughput (MiB/s) ===")
        print("  (Contracts: spl(wrm)/giga(lst)/ptok 1TPy/8TPy -> Python list[int]; giga(u32) -> fresh NumPy u32[] via Rayon default pool;")
        print("   ptok 1T(w)/8T(C) -> caller-supplied C uint32_t[]; † = 0 newline splits -> single-piece seam/cache path)")
        whdr = (
            f"{'Workload':35} | {'tik(buf)':>8} | {'spl(wrm)':>8} | {'giga(lst)':>9} | "
            f"{'ptok 1TPy':>9} | {'ptok 8TPy':>9} | {'giga(u32)':>10} | {'ptok 1T(w)':>10} | {'ptok 8T(C)':>10}"
        )
        print(whdr)
        print("-" * len(whdr))
        for r in warm_mt_rows:
            print(r)
        print()

        print(f"=== 3C. {enc_name} Exact Byte Decode Throughput (MiB/s) ===")
        dhdr = (
            f"{'Workload':35} | {'tiktoken':>8} | {'quicktok':>8} | {'splintr':>8} | "
            f"{'giga(u32)':>10} | {'ptok Py':>8} | {'ptok 1T(C)':>10}"
        )
        print(dhdr)
        print("-" * len(dhdr))
        for r in dec_rows:
            print(r)
        print()

        lib.ptok_encoder_free(par_enc_ptr)
        lib.ptok_encoder_free(enc_ptr)
        lib.ptok_vocab_free(vocab_ptr)

    # Section 4: Hugging Face `tokenizer.json` BPE and SentencePiece-style Unigram throughput
    print("=== 4. Hugging Face tokenizer.json BPE & Unigram Throughput (MiB/s) ===")
    phdr = (
        f"{'HF Model / Workload':42} | {'HF(cold)':>8} | {'HF(warm)':>8} | "
        f"{'ptok Py':>8} | {'ptok 1T(C)':>10} | {'ptok 8T(C)':>10}"
    )
    print(phdr)
    print("-" * len(phdr))

    hf_models_dict = dict(build_hf_test_models())
    hf_bench_targets = [
        ("Qwen2 ByteLevel BPE", "hf_qwen2_bpe"),
        ("Metaspace + <0xXX> BPE", "hf_metaspace_bytefallback_bpe"),
        ("Unigram Viterbi + <0xXX>", "hf_unigram_bytefallback"),
    ]
    prose_1m = corpora[0][1]
    ja_1m = corpora[2][1]

    for mlabel, mkey in hf_bench_targets:
        jstr = hf_models_dict[mkey]
        jpath = VOCAB_DIR / f"{mkey}.json"
        ppath = VOCAB_DIR / f"{mkey}.ptok"
        jpath.write_text(jstr, encoding="utf-8")
        subprocess.run([str(CLI), "compile-hf", str(jpath), str(ppath)], check=True)

        hf_t = HFTokenizer.from_str(jstr)
        pt_t = _pulsetok_pyext.Encoder(str(ppath), True)
        v_ptr = ctypes.c_void_p()
        e_ptr = ctypes.c_void_p()
        assert lib.ptok_vocab_mmap_image_file(str(ppath).encode(), True, ctypes.byref(v_ptr)) == 0
        assert lib.ptok_encoder_create(v_ptr, ctypes.byref(e_ptr)) == 0

        for wshort, text in [("Prose 1MiB", prose_1m), ("JA+Emoji 1MiB", ja_1m)]:
            raw_b = text.encode("utf-8")
            nb = len(raw_b)
            ocap = nb * 3 + 64
            t_arr = (ctypes.c_uint32 * ocap)()
            o_len = ctypes.c_size_t()

            exp_hf = hf_t.encode(text, add_special_tokens=False).ids
            assert pt_t.encode_ordinary_cold(text) == exp_hf, f"{mkey} cold mismatch"
            assert pt_t.encode_ordinary(text) == exp_hf, f"{mkey} warm mismatch"
            assert pt_t.encode_ordinary_parallel(text, 8) == exp_hf, f"{mkey} parallel mismatch"
            assert (
                lib.ptok_encode_ordinary_reuse(e_ptr, raw_b, nb, t_arr, ocap, ctypes.byref(o_len)) == 0
                and list(t_arr[: o_len.value]) == exp_hf
            ), f"{mkey} C 1T mismatch"
            assert (
                lib.ptok_encode_ordinary_parallel(v_ptr, raw_b, nb, 8, t_arr, ocap, ctypes.byref(o_len)) == 0
                and list(t_arr[: o_len.value]) == exp_hf
            ), f"{mkey} C 8T mismatch"
            d_arr = (ctypes.c_uint8 * (nb + 64))()
            d_len = ctypes.c_size_t()
            lib.ptok_decode_text.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.ptok_decode_text.restype = ctypes.c_int
            assert (
                lib.ptok_decode_text(v_ptr, t_arr, len(exp_hf), d_arr, nb + 64, ctypes.byref(d_len)) == 0
                and bytes(d_arr[: d_len.value]) == raw_b
            ), f"{mkey} C decode_text round-trip mismatch"

            def hf_cold_call():
                if hasattr(hf_t.model, "_clear_cache"):
                    hf_t.model._clear_cache()
                return hf_t.encode(text, add_special_tokens=False).ids

            hf_cold = median_mbs(nb, 4, hf_cold_call)
            hf_warm = median_mbs(nb, 6, lambda: hf_t.encode(text, add_special_tokens=False).ids)
            pt_py = median_mbs(nb, 8, lambda: pt_t.encode_ordinary(text))
            pt_1t = median_mbs(
                nb,
                10,
                lambda: lib.ptok_encode_ordinary_reuse(e_ptr, raw_b, nb, t_arr, ocap, ctypes.byref(o_len)),
            )
            pt_8t = median_mbs(
                nb,
                10,
                lambda: lib.ptok_encode_ordinary_parallel_reuse(e_ptr, raw_b, nb, 8, t_arr, ocap, ctypes.byref(o_len)),
            )
            row_name = f"{mlabel} / {wshort}"
            print(f"{row_name:42} | {hf_cold:8.1f} | {hf_warm:8.1f} | {pt_py:8.1f} | {pt_1t:10.1f} | {pt_8t:10.1f}")
            report["phase2_phase3_hf_workloads"].append(  # type: ignore[attr-defined]
                {
                    "model": mlabel,
                    "workload": wshort,
                    "bytes": nb,
                    "tokens": len(exp_hf),
                    "hf_cold_py_mbs": round(hf_cold, 2),
                    "hf_warm_py_mbs": round(hf_warm, 2),
                    "pulsetok_py_warm_mbs": round(pt_py, 2),
                    "pulsetok_c_1t_warm_mbs": round(pt_1t, 2),
                    "pulsetok_c_8t_parallel_mbs": round(pt_8t, 2),
                }
            )
        lib.ptok_encoder_free(e_ptr)
        lib.ptok_vocab_free(v_ptr)
    print()

    # Section 5: published BERT WordPiece and CLIP BPE `tokenizer.json` files
    print("=== 5. BERT WordPiece & CLIP BPE (published tokenizer.json) Throughput (MiB/s) ===")
    print("  (pulsetok columns clear the encoder caches before every call; * = token IDs differ from HuggingFace;")
    print("   ! = timed with a single run; n/a = the engine is not installed or cannot load the file)")
    rival_cols = [
        ("kitoken_py", "kitoken"),
        ("blingfire_buf", "BlingFire"),
        ("tf_text_fast_bert", "tf-text"),
        ("tokie_list", "tokie(lst)"),
        ("tokie_u32", "tokie(u32)"),
    ]
    hub_hdr = (
        f"{'HF Model / Workload':40} | {'HF':>6} | "
        + " | ".join(f"{label:>10}" for _, label in rival_cols)
        + f" | {'ptok Py':>8} | {'ptok u32':>8} | {'C 1T':>8} | {'C 8T':>8}"
    )
    print(hub_hdr)
    print("-" * len(hub_hdr))
    lib.ptok_decode_text.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_decode_text.restype = ctypes.c_int
    # The code corpus spells out BERT's special tokens, which the ordinary-text entry points of the engines treat
    # differently, so the brackets are removed for this section.
    code_plain = BERT_SPECIAL_LITERAL.sub(r"\1", corpora[1][1])

    for mkey, (mlabel, murl, msha) in HF_HUB_MODELS.items():
        jstr = fetch_hub_tokenizer_json(mkey)
        jpath = VOCAB_DIR / f"hub_{mkey}.pulsetok.json"
        ppath = VOCAB_DIR / f"hub_{mkey}.ptok"
        jpath.write_text(pulsetok_loadable_spec(mkey, jstr), encoding="utf-8")
        subprocess.run([str(CLI), "compile-hf", str(jpath), str(ppath)], check=True)

        hf_t = HFTokenizer.from_str(jstr)
        hf_t.no_truncation()
        hf_t.no_padding()
        pt_t = _pulsetok_pyext.Encoder(str(ppath), True)
        v_ptr = ctypes.c_void_p()
        e_ptr = ctypes.c_void_p()
        assert lib.ptok_vocab_mmap_image_file(str(ppath).encode(), True, ctypes.byref(v_ptr)) == 0
        assert lib.ptok_encoder_create(v_ptr, ctypes.byref(e_ptr)) == 0
        rivals = build_section5_rivals(mkey, VOCAB_DIR / f"hub_{mkey}.tokenizer.json")

        workloads = [("Prose 1MiB", prose_1m), ("JA+Emoji 1MiB", ja_1m)]
        if mkey.startswith("bert-"):
            workloads.append(("Source Code", code_plain))
        for wshort, text in workloads:
            raw_b = text.encode("utf-8")
            nb = len(raw_b)
            ocap = nb * 3 + 64
            t_arr = (ctypes.c_uint32 * ocap)()
            o_len = ctypes.c_size_t()

            exp_hf = hf_t.encode(text, add_special_tokens=False).ids
            assert pt_t.encode_ordinary_cold(text) == exp_hf, f"{mkey} cold mismatch"
            assert pt_t.encode_ordinary(text) == exp_hf, f"{mkey} warm mismatch"
            assert pt_t.encode_ordinary_parallel(text, 8) == exp_hf, f"{mkey} parallel mismatch"
            assert (
                array.array("I", pt_t.encode_to_u32_bytes(text, 0, None, None, 0)).tolist() == exp_hf
            ), f"{mkey} u32 bytes mismatch"
            assert (
                lib.ptok_encode_ordinary_reuse(e_ptr, raw_b, nb, t_arr, ocap, ctypes.byref(o_len)) == 0
                and list(t_arr[: o_len.value]) == exp_hf
            ), f"{mkey} C 1T mismatch"
            assert (
                lib.ptok_encode_ordinary_parallel(v_ptr, raw_b, nb, 8, t_arr, ocap, ctypes.byref(o_len)) == 0
                and list(t_arr[: o_len.value]) == exp_hf
            ), f"{mkey} C 8T mismatch"
            # These models lower-case or replace text, so compare the decoded text with HuggingFace.
            d_cap = nb * 4 + 64
            d_arr = (ctypes.c_uint8 * d_cap)()
            d_len = ctypes.c_size_t()
            assert (
                lib.ptok_decode_text(v_ptr, t_arr, len(exp_hf), d_arr, d_cap, ctypes.byref(d_len)) == 0
                and bytes(d_arr[: d_len.value]).decode("utf-8") == hf_t.decode(exp_hf, skip_special_tokens=False)
            ), f"{mkey} C decode_text mismatch"

            def hub_hf_cold_call():
                if hasattr(hf_t.model, "_clear_cache"):
                    hf_t.model._clear_cache()
                return hf_t.encode(text, add_special_tokens=False).ids

            hf_cold = median_mbs(nb, 4, hub_hf_cold_call)
            hf_warm = median_mbs(nb, 6, lambda: hf_t.encode(text, add_special_tokens=False).ids)

            rival_results: dict[str, tuple[float, bool, bool]] = {}
            for rkey, _rlabel, make_call, to_ids in rivals:
                exact = to_ids(make_call(text)()) == exp_hf  # type: ignore[operator]
                mbs, single_run = rival_mbs(nb, text, make_call)
                rival_results[rkey] = (mbs, exact, single_run)

            pt_py_cold = median_mbs(nb, 8, lambda: pt_t.encode_ordinary_cold(text))
            pt_py = median_mbs(nb, 8, lambda: pt_t.encode_ordinary(text))

            # `encode_ordinary_cold("")` clears the caches that the raw-buffer call then starts from.
            def hub_py_u32_cold() -> bytes:
                pt_t.encode_ordinary_cold("")
                return pt_t.encode_to_u32_bytes(text, 0, None, None, 0)

            pt_py_u32_cold = median_mbs(nb, 8, hub_py_u32_cold)

            # Cold calls clear the encoder caches first, so a repeated input is tokenized again every time.
            def hub_c_1t_cold() -> int:
                lib.ptok_encoder_clear_cache(e_ptr)
                return lib.ptok_encode_ordinary_reuse(e_ptr, raw_b, nb, t_arr, ocap, ctypes.byref(o_len))

            def hub_c_8t_cold() -> int:
                lib.ptok_encoder_clear_cache(e_ptr)
                return lib.ptok_encode_ordinary_parallel_reuse(e_ptr, raw_b, nb, 8, t_arr, ocap, ctypes.byref(o_len))

            pt_1t_cold = median_mbs(nb, 10, hub_c_1t_cold)
            pt_1t = median_mbs(
                nb,
                10,
                lambda: lib.ptok_encode_ordinary_reuse(e_ptr, raw_b, nb, t_arr, ocap, ctypes.byref(o_len)),
            )
            pt_8t_cold = median_mbs(nb, 10, hub_c_8t_cold)
            assert list(t_arr[: o_len.value]) == exp_hf, f"{mkey} C 8T cold mismatch"

            def rival_cell(rkey: str) -> str:
                if rkey not in rival_results:
                    return f"{'n/a':>10}"
                mbs, exact, single_run = rival_results[rkey]
                return f"{mbs:8.1f}{' ' if exact else '*'}{'!' if single_run else ' '}"

            row_name = f"{mlabel} / {wshort}"
            print(
                f"{row_name:40} | {hf_warm:6.1f} | "
                + " | ".join(rival_cell(rkey) for rkey, _ in rival_cols)
                + f" | {pt_py_cold:8.1f} | {pt_py_u32_cold:8.1f} | {pt_1t_cold:8.1f} | {pt_8t_cold:8.1f}"
            )
            row: dict[str, object] = {
                "model": mlabel,
                "tokenizer_json_url": murl,
                "tokenizer_json_sha256": msha,
                "workload": wshort,
                "bytes": nb,
                "tokens": len(exp_hf),
                "hf_cold_py_mbs": round(hf_cold, 2),
                "hf_warm_py_mbs": round(hf_warm, 2),
                "pulsetok_py_cold_mbs": round(pt_py_cold, 2),
                "pulsetok_py_warm_mbs": round(pt_py, 2),
                "pulsetok_py_u32_cold_mbs": round(pt_py_u32_cold, 2),
                "pulsetok_c_1t_cold_mbs": round(pt_1t_cold, 2),
                "pulsetok_c_1t_warm_mbs": round(pt_1t, 2),
                "pulsetok_c_8t_parallel_cold_mbs": round(pt_8t_cold, 2),
            }
            for rkey, _ in rival_cols:
                mbs_exact = rival_results.get(rkey)
                row[f"{rkey}_mbs"] = round(mbs_exact[0], 2) if mbs_exact is not None else None
                row[f"{rkey}_exact"] = mbs_exact[1] if mbs_exact is not None else None
                row[f"{rkey}_single_run"] = mbs_exact[2] if mbs_exact is not None else None
            report["hf_wordpiece_clip_workloads"].append(row)  # type: ignore[attr-defined]
        lib.ptok_encoder_free(e_ptr)
        lib.ptok_vocab_free(v_ptr)
    print()

    n_engines = 8 if HAS_TOKENDAGGER else 7
    out_json = BUILD_DIR / "bench_results.json"
    # 6. Non-repeating documents, short texts, and chat prompts (tools/bench_real_text.py)
    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pulsetok_pkg  # type: ignore[import-not-found]

    # The package must use the extension this run built, not an older copy inside `python/pulsetok`.
    # `run-bench.sh` copies the new build there when a copy exists, so compare the bytes, not the paths.
    ext_file = pathlib.Path(pulsetok_pkg._cext.__file__).resolve()
    built_file = pathlib.Path(_pulsetok_pyext.__file__).resolve()
    assert ext_file == built_file or filecmp.cmp(ext_file, built_file, shallow=False), (
        f"pulsetok imported a stale extension: {ext_file}"
    )

    from tools.bench_real_text import run_section

    report["real_text_workloads"] = run_section(pulsetok_pkg, fetch_hub_tokenizer_json)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full {n_engines}-engine benchmark JSON to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
