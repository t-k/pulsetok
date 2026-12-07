#!/usr/bin/env python3
"""Head-to-head benchmark comparing pulsetok (verified C11) vs tiktoken 0.14.0 (Rust CoreBPE)."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile
import time
import tiktoken

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLI = ROOT / "build" / "ptok_cli"
DYLIB = ROOT / "build" / "libpulsetok.dylib"
VOCAB_DIR = ROOT / "build" / "vocab"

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

    lib.ptok_encode_reuse.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(PtokEncodeOpts),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_encode_reuse.restype = ctypes.c_int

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


def build_corpora() -> list[tuple[str, str, int]]:
    # 1. English technical prose (~1 MiB)
    prose_unit = (
        "Formal verification locks down the mathematical specification of a system—such as "
        "lossless round-trip tokenization, UTF-8 boundary soundness, and OOM rollback atomicity—"
        "so engineers and AI agents aren't afraid to aggressively optimize SIMD kernels! "
        "In 2026, we've verified 19 C-with-PAL kernels, 204 F*/Pulse mutants, and 20,080 TLA+ states.\n"
    )
    prose = prose_unit * (1048576 // len(prose_unit.encode("utf-8")))

    # 2. Real source code (~1 MiB from repository C/F*/Python/TLA+ sources, sanitized of literal EOT)
    code_chunks: list[str] = []
    for p in sorted(ROOT.rglob("*")):
        if p.suffix in {".c", ".h", ".fst", ".py", ".tla"} and "ptok_ucat_table.h" not in p.name:
            code_chunks.append(p.read_text(encoding="utf-8").replace("<|", "< |"))
    code_base = "\n".join(code_chunks)
    code = code_base * max(1, (1048576 // len(code_base.encode("utf-8"))))

    # 3. Multilingual Japanese + English + Emoji (~1 MiB)
    ja_unit = (
        "仕様さえ維持していれば最適化が圧倒的に楽になる。Pure F*とPulseでコア仕様を機械証明し、"
        "C-with-PALとCBMCでポインタ境界・OOM耐性を保証し、ARM64 NEONの16バイトSIMDスキャナを"
        "Z3 QF_BVで全2^128入力ビット完全一致証明したC11トークナイザ実装🚀🇯🇵✨ (2026-12-07)\n"
    )
    ja_mix = ja_unit * (1048576 // len(ja_unit.encode("utf-8")))

    # 4. Adversarial 64 KiB single piece without whitespace (O(N log N) heap vs O(N^2) linear scan)
    adv_piece = "a" * 65536

    return [
        ("English Prose (1 MiB)", prose, 25),
        ("Source Code C/F*/Py (1 MiB)", code, 25),
        ("Japanese + ASCII + Emoji (1 MiB)", ja_mix, 25),
        ("Adversarial Long Piece (64 KiB)", adv_piece, 10),
    ]


def median_mbs(n_bytes: int, iters: int, fn, rounds: int = 5) -> tuple[float, float]:
    fn()  # warmup
    times: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    best_med = times[len(times) // 2]
    mbs = (n_bytes * iters / (1024.0 * 1024.0)) / best_med
    ms_per_call = (best_med / iters) * 1000.0
    return mbs, ms_per_call


def main() -> int:
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = pathlib.Path(tempfile.gettempdir()) / "data-gym-cache"
    lib = load_pulsetok_ctypes()

    tiktoken_so = pathlib.Path(tiktoken._tiktoken.__file__)
    print("=== Binary Size Comparison ===")
    print(f"  pulsetok C11 shared library (`libpulsetok.dylib`): {DYLIB.stat().st_size:,} bytes ({DYLIB.stat().st_size / 1024:.1f} KiB)")
    print(f"  tiktoken Rust extension (`{tiktoken_so.name}`):     {tiktoken_so.stat().st_size:,} bytes ({tiktoken_so.stat().st_size / 1024:.1f} KiB)")
    print(f"  Size ratio: {tiktoken_so.stat().st_size / DYLIB.stat().st_size:.1f}x smaller!\n")

    corpora = build_corpora()
    results_summary: list[dict[str, object]] = []

    for enc_name, url in TIKTOKEN_URLS.items():
        enc = tiktoken.get_encoding(enc_name)
        raw_tiktoken = cache_dir / hashlib.sha1(url.encode("utf-8")).hexdigest()
        ptok_path = VOCAB_DIR / f"{enc_name}.ptok"
        subprocess.run([str(CLI), "compile", enc_name, str(raw_tiktoken), str(ptok_path)], check=True)

        # Measure warm-page-cache load latency across 3 explicit modes:
        # (1) tiktoken `.tiktoken` text parse + CoreBPE build
        # (2) pulsetok `.tiktoken` text parse + table build (`ptok_vocab_load_tiktoken_file`)
        # (3) pulsetok precompiled `.ptok` zero-copy `mmap` (with & without `verify_crc=true` audit)
        from tiktoken.load import load_tiktoken_bpe

        _ = load_tiktoken_bpe(url)  # warm OS file cache first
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
        raw_load_times: list[float] = []
        for _ in range(5):
            t_raw0 = time.perf_counter()
            assert lib.ptok_vocab_load_tiktoken_file(
                str(raw_tiktoken).encode(), prof_c.value, specs_c, nspecs_c.value, ctypes.byref(vocab_ptr)
            ) == 0
            raw_load_times.append((time.perf_counter() - t_raw0) * 1000.0)
            lib.ptok_vocab_free(vocab_ptr)
        raw_load_times.sort()
        ptok_raw_load_ms = raw_load_times[2]

        mmap_times: list[float] = []
        for _ in range(25):
            t_m0 = time.perf_counter()
            assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), False, ctypes.byref(vocab_ptr)) == 0
            mmap_times.append((time.perf_counter() - t_m0) * 1000.0)
            lib.ptok_vocab_free(vocab_ptr)
        mmap_times.sort()
        ptok_mmap_ms = mmap_times[12]

        mmap_crc_times: list[float] = []
        for _ in range(9):
            t_c0 = time.perf_counter()
            assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), True, ctypes.byref(vocab_ptr)) == 0
            mmap_crc_times.append((time.perf_counter() - t_c0) * 1000.0)
            lib.ptok_vocab_free(vocab_ptr)
        mmap_crc_times.sort()
        ptok_mmap_crc_ms = mmap_crc_times[4]

        print(f"=== {enc_name} Warm-Cache Vocabulary Init Latency ===")
        print(f"  tiktoken (.tiktoken parse + CoreBPE build): {tiktoken_init_ms:8.2f} ms")
        print(f"  pulsetok (.tiktoken parse + image build):   {ptok_raw_load_ms:8.2f} ms ({tiktoken_init_ms / ptok_raw_load_ms:.2f}x)")
        print(f"  pulsetok (precompiled .ptok mmap + audit):  {ptok_mmap_crc_ms:8.3f} ms ({tiktoken_init_ms / ptok_mmap_crc_ms:.1f}x faster)")
        print(f"  pulsetok (trusted .ptok mmap, no audit):    {ptok_mmap_ms:8.3f} ms ({tiktoken_init_ms / ptok_mmap_ms:.1f}x faster)\n")

        assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), True, ctypes.byref(vocab_ptr)) == 0
        enc_ptr = ctypes.c_void_p()
        assert lib.ptok_encoder_create(vocab_ptr, ctypes.byref(enc_ptr)) == 0

        print(f"=== {enc_name} Throughput (Buffer Reuse View & End-to-End Python Object View) ===")
        print(
            f"{'Workload':32} | {'tiktoken Buf':>12} | {'pulsetok Buf':>12} | {'Buf x':>6} | "
            f"{'tiktoken Py':>11} | {'pulsetok Py':>11} | {'Py x':>6}"
        )
        print("-" * 108)

        core = enc._core_bpe
        empty_special: set[str] = set()
        safe_opts = PtokEncodeOpts(0, 0, 0, False)

        for label, text, iters in corpora:
            raw_bytes = text.encode("utf-8")
            n_bytes = len(raw_bytes)
            out_cap = n_bytes + 16
            tok_arr = (ctypes.c_uint32 * out_cap)()
            dec_arr = (ctypes.c_uint8 * out_cap)()
            out_len = ctypes.c_size_t()
            err_off = ctypes.c_size_t()

            # Verify 100% exact token-ID match BEFORE benchmarking!
            assert lib.ptok_encode_ordinary_reuse(
                enc_ptr, raw_bytes, n_bytes, tok_arr, out_cap, ctypes.byref(out_len)
            ) == 0
            got_ids = list(tok_arr[: out_len.value])
            exp_ids = enc.encode_ordinary(text)
            assert got_ids == exp_ids, f"Token mismatch on {label} ({enc_name})!"

            # Compare zero-Python-list Rust buffer API (`encode_to_tiktoken_buffer`) AND `encode_ordinary`
            # Note: `encode_to_tiktoken_buffer` is tiktoken's fastest zero-copy u32 buffer API (used by encode_to_numpy)!
            tik_buf_mbs, tik_buf_ms = median_mbs(
                n_bytes, iters, lambda: core.encode_to_tiktoken_buffer(text, empty_special)
            )
            tik_ord_mbs, _ = median_mbs(n_bytes, iters, lambda: core.encode_ordinary(text))

            ptok_ord_mbs, ptok_ord_ms = median_mbs(
                n_bytes,
                iters,
                lambda: lib.ptok_encode_ordinary_reuse(
                    enc_ptr, raw_bytes, n_bytes, tok_arr, out_cap, ctypes.byref(out_len)
                ),
            )
            ptok_safe_mbs, _ = median_mbs(
                n_bytes,
                iters,
                lambda: lib.ptok_encode_reuse(
                    enc_ptr,
                    raw_bytes,
                    n_bytes,
                    ctypes.byref(safe_opts),
                    tok_arr,
                    out_cap,
                    ctypes.byref(out_len),
                    ctypes.byref(err_off),
                ),
            )

            n_toks = len(exp_ids)
            assert lib.ptok_encode_reuse(
                enc_ptr, raw_bytes, n_bytes, ctypes.byref(safe_opts), tok_arr, out_cap, ctypes.byref(out_len), ctypes.byref(err_off)
            ) == 0 and out_len.value == n_toks
            assert lib.ptok_decode_bytes(
                vocab_ptr, tok_arr, n_toks, dec_arr, out_cap, ctypes.byref(out_len)
            ) == 0 and out_len.value == n_bytes

            tik_dec_mbs, _ = median_mbs(n_bytes, iters, lambda: core.decode_bytes(exp_ids))
            ptok_dec_mbs, _ = median_mbs(
                n_bytes,
                iters,
                lambda: lib.ptok_decode_bytes(
                    vocab_ptr, tok_arr, n_toks, dec_arr, out_cap, ctypes.byref(out_len)
                ),
            )

            # End-to-end Python caller view: UTF-8 encode + fresh output allocation + Python list[int] / bytes return
            def pulsetok_py_encode() -> list[int]:
                b = text.encode("utf-8")
                cap = len(b) + 1
                arr = (ctypes.c_uint32 * cap)()
                ol = ctypes.c_size_t()
                lib.ptok_encode_ordinary_reuse(enc_ptr, b, len(b), arr, cap, ctypes.byref(ol))
                return arr[: ol.value]

            def pulsetok_py_decode() -> bytes:
                n_t = len(exp_ids)
                in_arr = (ctypes.c_uint32 * n_t)(*exp_ids)
                out_b = ctypes.create_string_buffer(n_bytes)
                ol = ctypes.c_size_t()
                lib.ptok_decode_bytes(vocab_ptr, in_arr, n_t, out_b, n_bytes, ctypes.byref(ol))
                return out_b.raw[: ol.value]

            ptok_py_enc_mbs, _ = median_mbs(n_bytes, iters, pulsetok_py_encode)
            ptok_py_dec_mbs, _ = median_mbs(n_bytes, iters, pulsetok_py_decode)

            buf_speedup = ptok_ord_mbs / tik_buf_mbs
            py_speedup = ptok_py_enc_mbs / tik_ord_mbs
            dec_buf_speedup = ptok_dec_mbs / tik_dec_mbs
            dec_py_speedup = ptok_py_dec_mbs / tik_dec_mbs
            print(
                f"{label:32} | {tik_buf_mbs:12.1f} | {ptok_ord_mbs:12.1f} | {buf_speedup:5.2f}x | "
                f"{tik_ord_mbs:11.1f} | {ptok_py_enc_mbs:11.1f} | {py_speedup:5.2f}x"
            )
            results_summary.append(
                {
                    "encoding": enc_name,
                    "workload": label,
                    "bytes": n_bytes,
                    "tokens": n_toks,
                    "tiktoken_buffer_mbs": round(tik_buf_mbs, 2),
                    "pulsetok_reused_buffer_mbs": round(ptok_ord_mbs, 2),
                    "buffer_encode_speedup": round(buf_speedup, 2),
                    "tiktoken_pylist_mbs": round(tik_ord_mbs, 2),
                    "pulsetok_ctypes_pylist_mbs": round(ptok_py_enc_mbs, 2),
                    "pylist_encode_speedup": round(py_speedup, 2),
                    "pulsetok_safe_reused_buffer_mbs": round(ptok_safe_mbs, 2),
                    "tiktoken_py_decode_mbs": round(tik_dec_mbs, 2),
                    "pulsetok_reused_buffer_decode_mbs": round(ptok_dec_mbs, 2),
                    "pulsetok_ctypes_py_decode_mbs": round(ptok_py_dec_mbs, 2),
                    "buffer_decode_speedup": round(dec_buf_speedup, 2),
                    "py_decode_speedup": round(dec_py_speedup, 2),
                }
            )
        print()
        lib.ptok_encoder_free(enc_ptr)
        lib.ptok_vocab_free(vocab_ptr)

    out_json = ROOT / "build" / "bench_results.json"
    out_json.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"Saved detailed benchmark JSON to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
