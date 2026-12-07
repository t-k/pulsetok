#!/usr/bin/env python3
"""Multi-engine head-to-head BPE benchmark:
Compares pulsetok (formally verified C11) against OpenAI tiktoken (Rust), GitHub rs-bpe (Rust),
splintr-rs (Rust), Quicktok (C++), TokenDagger (C++17 + PCRE2 JIT), and HuggingFace tokenizers (Rust).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import time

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
DYLIB = BUILD_DIR / "libpulsetok.dylib"
VOCAB_DIR = BUILD_DIR / "vocab"

sys.path.insert(0, str(BUILD_DIR))
import _pulsetok_pyext  # type: ignore[import-not-found]

TD_DIR = BUILD_DIR / "tokendagger_ext" / "tokendagger-0.1.1"
HAS_TOKENDAGGER = False
if TD_DIR.exists():
    sys.path.insert(0, str(TD_DIR))
    try:
        import tokendagger  # type: ignore[import-not-found]

        HAS_TOKENDAGGER = getattr(tokendagger, "core", None) is not None
    except Exception:
        HAS_TOKENDAGGER = False

TIKTOKEN_URLS = {
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
}


class PtokEncodeOpts(ctypes.Structure):
    _fields_ = [
        ("special_mode", ctypes.c_int),
        ("allowed_mask", ctypes.c_uint64),
        ("disallowed_mask", ctypes.c_uint64),
        ("use_custom_disallowed_mask", ctypes.c_bool),
    ]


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
        "In 2026, we've verified 19 C-with-PAL kernels, 204 F*/Pulse mutants, and 20,080 TLA+ states.\n"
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


def module_native_bytes(mod: object) -> int:
    f = getattr(mod, "__file__", None)
    if not f:
        return 0
    p = pathlib.Path(f)
    if p.name == "__init__.py":
        return sum(s.stat().st_size for s in p.parent.rglob("*.so"))
    return p.stat().st_size


def main() -> int:
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = pathlib.Path(tempfile.gettempdir()) / "data-gym-cache"
    lib = load_pulsetok_ctypes()

    ptok_pyext_so = pathlib.Path(_pulsetok_pyext.__file__)
    sizes = {
        "pulsetok_c11_dylib": DYLIB.stat().st_size,
        "pulsetok_cpython_so": ptok_pyext_so.stat().st_size,
        "quicktok_cpp_so": module_native_bytes(quicktok),
        "tiktoken_rust_so": module_native_bytes(tiktoken._tiktoken),
        "hf_tokenizers_rust_so": module_native_bytes(tokenizers),
        "splintr_rs_rust_so": module_native_bytes(splintr),
        "rs_bpe_rust_so": module_native_bytes(rs_bpe),
    }
    if HAS_TOKENDAGGER:
        sizes["tokendagger_cpp_so"] = module_native_bytes(tokendagger)  # type: ignore[name-defined]

    print("=== 1. Native Compiled Binary Size Comparison (macOS ARM64) ===")
    for k, sz in sorted(sizes.items(), key=lambda kv: kv[1]):
        ratio = sz / sizes["pulsetok_c11_dylib"]
        print(f"  {k:24s}: {sz:11,d} bytes ({sz / 1024:8.1f} KiB)  [{ratio:5.1f}x vs libpulsetok.dylib]")
    print()

    corpora = build_corpora()
    report: dict[str, object] = {"binary_sizes_bytes": sizes, "init_latency_ms": {}, "workloads": []}

    for enc_name, url in TIKTOKEN_URLS.items():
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

        prof_c = ctypes.c_int()
        specs_c = ctypes.c_void_p()
        nspecs_c = ctypes.c_size_t()
        assert lib.ptok_preset_lookup(
            enc_name.encode(), ctypes.byref(prof_c), ctypes.byref(specs_c), ctypes.byref(nspecs_c)
        ) == 0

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
            "pulsetok_parse_build_ms": round(ptok_raw_ms, 3),
            "pulsetok_mmap_audited_ms": round(ptok_mmap_audit_ms, 3),
            "pulsetok_mmap_trusted_ms": round(ptok_mmap_fast_ms, 4),
        }

        print(f"=== 2. {enc_name} Warm-Cache Init Latency ===")
        print(f"  tiktoken (.tiktoken parse + CoreBPE):      {tiktoken_init_ms:8.2f} ms")
        print(f"  pulsetok (.tiktoken parse + table build):  {ptok_raw_ms:8.2f} ms ({tiktoken_init_ms / ptok_raw_ms:.2f}x)")
        print(f"  pulsetok (.ptok mmap + bijective audit):   {ptok_mmap_audit_ms:8.3f} ms ({tiktoken_init_ms / ptok_mmap_audit_ms:.1f}x)")
        print(f"  pulsetok (trusted .ptok mmap, zero-copy):  {ptok_mmap_fast_ms:8.4f} ms ({tiktoken_init_ms / ptok_mmap_fast_ms:.0f}x)\n")

        # Instantiate all 7 engines
        hf_tok = build_hf_from_tiktoken(enc)
        t_rs = getattr(rs_bpe.bpe.openai, enc_name)()
        t_sp = splintr.Tokenizer.from_pretrained(enc_name)
        t_qt = quicktok.get_encoding(enc_name)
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
        assert lib.ptok_encoder_create(vocab_ptr, ctypes.byref(enc_ptr)) == 0

        print(f"=== 3. {enc_name} Multi-Engine Single-Thread Throughput (MiB/s) ===")
        hdr = (
            f"{'Workload':35} | {'HF':>5} | {'tiktoken':>8} | {'TDagger':>7} | {'rs-bpe':>7} | "
            f"{'splintr':>7} | {'quicktok':>8} | {'ptok Py':>8} | {'ptok Buf(C)':>11}"
        )
        print(hdr)
        print("-" * len(hdr))

        core = enc._core_bpe
        empty_special: set[str] = set()

        for label, text, iters in corpora:
            raw_bytes = text.encode("utf-8")
            n_bytes = len(raw_bytes)
            out_cap = n_bytes + 16
            tok_arr = (ctypes.c_uint32 * out_cap)()
            dec_arr = (ctypes.c_uint8 * out_cap)()
            out_len = ctypes.c_size_t()

            exp_ids = enc.encode_ordinary(text)
            n_toks = len(exp_ids)

            # Verify exact token-for-token equivalence on all tiktoken-exact engines!
            assert t_rs.encode(text) == exp_ids, f"rs-bpe mismatch on {label}"
            assert t_sp.encode_ordinary(text) == exp_ids, f"splintr mismatch on {label}"
            assert t_qt.encode_ordinary(text) == exp_ids, f"quicktok mismatch on {label}"
            assert t_pt.encode_ordinary_cold(text) == exp_ids, f"pulsetok cold mismatch on {label}"
            assert t_pt.encode_ordinary(text) == exp_ids, f"pulsetok warm mismatch on {label}"
            assert t_pt.decode_bytes(exp_ids) == raw_bytes, f"pulsetok py decode mismatch on {label}"
            if t_td is not None:
                assert t_td.encode_ordinary(text) == exp_ids, f"tokendagger mismatch on {label}"

            lib.ptok_encoder_clear_cache(enc_ptr)
            assert (
                lib.ptok_encode_ordinary_reuse(enc_ptr, raw_bytes, n_bytes, tok_arr, out_cap, ctypes.byref(out_len)) == 0
                and list(tok_arr[: out_len.value]) == exp_ids
            )
            assert (
                lib.ptok_decode_bytes(vocab_ptr, tok_arr, n_toks, dec_arr, out_cap, ctypes.byref(out_len)) == 0
                and out_len.value == n_bytes
            )

            hf_ids = hf_tok.encode(text, add_special_tokens=False).ids
            hf_exact = hf_ids == exp_ids

            # Measure Python str -> list[int] across all engines (clearing BPE word caches per call!)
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

            pt_py_cold_mbs = median_mbs(n_bytes, iters, lambda: t_pt.encode_ordinary_cold(text))
            pt_py_warm_mbs = median_mbs(n_bytes, iters, lambda: t_pt.encode_ordinary(text))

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

            # Decode throughput (Python list[int] -> bytes & C buffer -> bytes)
            tik_dec_mbs = median_mbs(n_bytes, iters, lambda: core.decode_bytes(exp_ids))
            qt_dec_mbs = median_mbs(n_bytes, iters, lambda: t_qt.decode_bytes(exp_ids))
            sp_dec_mbs = median_mbs(n_bytes, iters, lambda: t_sp.decode_bytes(exp_ids))
            pt_py_dec_mbs = median_mbs(n_bytes, iters, lambda: t_pt.decode_bytes(exp_ids))
            pt_buf_dec_mbs = median_mbs(
                n_bytes,
                iters,
                lambda: lib.ptok_decode_bytes(vocab_ptr, tok_arr, n_toks, dec_arr, out_cap, ctypes.byref(out_len)),
            )

            td_cell = f"{td_py_mbs:7.1f}" if td_py_mbs is not None else f"{'N/A':>7}"
            print(
                f"{label:35} | {hf_mbs:5.1f} | {tik_py_mbs:8.1f} | {td_cell} | {rs_py_mbs:7.1f} | "
                f"{sp_cold_mbs:7.1f} | {qt_py_mbs:8.1f} | {pt_py_cold_mbs:8.1f} | {pt_buf_cold_mbs:11.1f}"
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
                    "pulsetok_py_cold_mbs": round(pt_py_cold_mbs, 2),
                    "pulsetok_py_warm_mbs": round(pt_py_warm_mbs, 2),
                    "pulsetok_c_buf_cold_mbs": round(pt_buf_cold_mbs, 2),
                    "pulsetok_c_buf_warm_mbs": round(pt_buf_warm_mbs, 2),
                    "decode_tiktoken_py_mbs": round(tik_dec_mbs, 2),
                    "decode_quicktok_py_mbs": round(qt_dec_mbs, 2),
                    "decode_splintr_py_mbs": round(sp_dec_mbs, 2),
                    "decode_pulsetok_py_mbs": round(pt_py_dec_mbs, 2),
                    "decode_pulsetok_c_buf_mbs": round(pt_buf_dec_mbs, 2),
                }
            )
        print()
        lib.ptok_encoder_free(enc_ptr)
        lib.ptok_vocab_free(vocab_ptr)

    n_engines = 7 if HAS_TOKENDAGGER else 6
    out_json = BUILD_DIR / "bench_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full {n_engines}-engine benchmark JSON to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
