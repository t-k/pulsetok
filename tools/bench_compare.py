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

        # Measure cold load latency: tiktoken CoreBPE construction vs pulsetok zero-copy mmap
        from tiktoken.load import load_tiktoken_bpe

        t0 = time.perf_counter()
        ranks = load_tiktoken_bpe(url)
        _ = tiktoken._tiktoken.CoreBPE(ranks, enc._special_tokens, enc._pat_str)
        tiktoken_init_ms = (time.perf_counter() - t0) * 1000.0

        vocab_ptr = ctypes.c_void_p()
        t_m0 = time.perf_counter()
        for _ in range(50):
            assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), False, ctypes.byref(vocab_ptr)) == 0
            lib.ptok_vocab_free(vocab_ptr)
        ptok_mmap_ms = ((time.perf_counter() - t_m0) / 50.0) * 1000.0

        t_c0 = time.perf_counter()
        for _ in range(20):
            assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), True, ctypes.byref(vocab_ptr)) == 0
            lib.ptok_vocab_free(vocab_ptr)
        ptok_mmap_crc_ms = ((time.perf_counter() - t_c0) / 20.0) * 1000.0

        print(f"=== {enc_name} Cold Vocabulary Init Latency ===")
        print(f"  tiktoken (load + CoreBPE build): {tiktoken_init_ms:8.2f} ms")
        print(f"  pulsetok (zero-copy mmap + CRC): {ptok_mmap_crc_ms:8.3f} ms ({tiktoken_init_ms / ptok_mmap_crc_ms:.1f}x faster)")
        print(f"  pulsetok (zero-copy mmap):       {ptok_mmap_ms:8.3f} ms ({tiktoken_init_ms / ptok_mmap_ms:.1f}x faster)\n")

        assert lib.ptok_vocab_mmap_image_file(str(ptok_path).encode(), True, ctypes.byref(vocab_ptr)) == 0
        enc_ptr = ctypes.c_void_p()
        assert lib.ptok_encoder_create(vocab_ptr, ctypes.byref(enc_ptr)) == 0

        print(f"=== {enc_name} Throughput (Apples-to-Apples In-Process Buffer API) ===")
        print(f"{'Workload':34} | {'tiktoken (MiB/s)':>16} | {'pulsetok (MiB/s)':>16} | {'Speedup':>9} | {'Decode Speedup':>14}")
        print("-" * 100)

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

            best_tik_enc = max(tik_buf_mbs, tik_ord_mbs)
            speedup = ptok_ord_mbs / best_tik_enc
            dec_speedup = ptok_dec_mbs / tik_dec_mbs
            print(
                f"{label:34} | {best_tik_enc:16.1f} | {ptok_ord_mbs:16.1f} | {speedup:8.2f}x | {dec_speedup:13.2f}x"
            )
            results_summary.append(
                {
                    "encoding": enc_name,
                    "workload": label,
                    "bytes": n_bytes,
                    "tokens": n_toks,
                    "tiktoken_best_encode_mbs": round(best_tik_enc, 2),
                    "tiktoken_ordinary_pylist_mbs": round(tik_ord_mbs, 2),
                    "pulsetok_encode_ordinary_mbs": round(ptok_ord_mbs, 2),
                    "pulsetok_encode_safe_mbs": round(ptok_safe_mbs, 2),
                    "encode_speedup": round(speedup, 2),
                    "tiktoken_decode_mbs": round(tik_dec_mbs, 2),
                    "pulsetok_decode_mbs": round(ptok_dec_mbs, 2),
                    "decode_speedup": round(dec_speedup, 2),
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
