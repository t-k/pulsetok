#!/usr/bin/env python3
"""Differential testing oracle comparing pulsetok C11 against official tiktoken 0.14.0 (Rust CoreBPE)."""

from __future__ import annotations

import csv
import hashlib
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import regex
import tiktoken

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLI = ROOT / "build" / "ptok_cli"
VOCAB_DIR = ROOT / "build" / "vocab"

TIKTOKEN_URLS = {
    "r50k_base": "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
}


def ensure_vocab_images() -> dict[str, tuple[tiktoken.Encoding, pathlib.Path]]:
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = pathlib.Path(tempfile.gettempdir()) / "data-gym-cache"
    out: dict[str, tuple[tiktoken.Encoding, pathlib.Path]] = {}
    for name, url in TIKTOKEN_URLS.items():
        enc = tiktoken.get_encoding(name)
        key = hashlib.sha1(url.encode("utf-8")).hexdigest()
        raw_path = cache_dir / key
        if not raw_path.is_file():
            raise RuntimeError(f"Expected cached tiktoken file at {raw_path}")
        ptok_path = VOCAB_DIR / f"{name}.ptok"
        if not ptok_path.is_file():
            subprocess.run([str(CLI), "compile", name, str(raw_path), str(ptok_path)], check=True)
        out[name] = (enc, ptok_path)
    return out


def synthesize_pretok_pict_string(row: dict[str, str]) -> str:
    pref_map = {
        "none": "",
        "single_space": " ",
        "punct_bang": "!",
        "apostrophe": "'",
        "combining_mark": "\u0301",
    }
    core_map = {
        "ascii_lower": "start",
        "camel_case": "HelloWorld",
        "acronym_camel": "HTMLParser",
        "cjk_and_mark": "A漢\u0301B",
        "digits_1_3": "42",
        "digits_5": "12345",
        "punct_run": "!?#",
        "ws_spaces": "   ",
        "ws_mixed_crlf": "  \r\n  ",
    }
    suf_map = {
        "eof": "",
        "contraction_lower": "'ve",
        "contraction_upper": "'LL",
        "crlf_tail": "\r\n",
        "slash_crlf_tail": "//\r\n",
        "ws_before_word": "   next",
        "ws_at_eof": "   ",
    }
    s = pref_map[row["prefix_kind"]] + core_map[row["core_kind"]] + suf_map[row["suffix_kind"]]
    align = row["simd_alignment"]
    if align == "exact_16":
        s = ("a" * 16) + " " + s
    elif align == "cross_16_33":
        s = (" " * 19) + ("b" * 33) + " " + s
    return s


def build_corpus(enc_name: str, enc: tiktoken.Encoding) -> list[tuple[str, bytes]]:
    cases: list[tuple[str, bytes]] = []

    # 1. PICT pretok_scanner.tsv rows (for matching profile)
    prof_map = {"r50k": "r50k_base", "cl100k": "cl100k_base", "o200k": "o200k_base"}
    with (ROOT / "verification" / "pict" / "pretok_scanner.tsv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if prof_map[row["profile"]] == enc_name:
                b = synthesize_pretok_pict_string(row).encode("utf-8")
                cases.append(("pretok", b))
                cases.append(("ordinary", b))

    # 2. PICT bpe_special_codec.tsv rows
    eot = "<|endoftext|>"
    specs = list(enc._special_tokens.keys())
    sec_spec = specs[1] if len(specs) > 1 else eot
    with (ROOT / "verification" / "pict" / "bpe_special_codec.tsv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            shape = row["piece_shape"]
            if shape == "empty":
                base = b""
            elif shape == "single_byte":
                base = b"x"
            elif shape == "whole_vocab_hit":
                base = b"hello"
            elif shape == "small_merge_le64":
                base = b"tokenization_verification_test"
            elif shape == "heap_merge_gt64":
                base = b"a" * 150 + b"bcdefg" * 15
            elif shape == "unmergeable_bytes":
                base = b"\x00\x01\x02\x7f"
            else:
                # Invalid raw UTF-8 lossless roundtrip check (C side checked in diff-batch)
                continue

            plc = row["special_placement"]
            if plc == "exact_only":
                txt = eot
            elif plc == "prefix_mid_suffix":
                txt = f"{eot}{base.decode('utf-8')}{sec_spec}tail{eot}"
            elif plc == "adjacent_specials":
                txt = f"{eot}{sec_spec}{eot}"
            elif plc == "partial_lookalike":
                txt = f"<|endoftext|{base.decode('utf-8')}|endoftext|>"
            else:
                txt = base.decode("utf-8")

            smode = row["special_mode"]
            if smode == "ordinary_ignore":
                cases.append(("ordinary", txt.encode("utf-8")))
            elif smode == "disallow_all":
                cases.append(("disallow_all", txt.encode("utf-8")))
            elif smode == "allow_all":
                cases.append(("allow_all", txt.encode("utf-8")))
            elif smode == "allow_subset":
                cases.append(("allow_mask:1", txt.encode("utf-8")))

    # 3. Hand-crafted boundary & regression corpus
    curated = [
        "",
        "\x00",
        "a\x00b\x00c",
        "hello world",
        "HelloWorld",
        "HTMLParser",
        "XMLHttpRequest",
        "A漢B",
        "A\u0301B",
        "漢B",
        "\u0301",
        "\u0301a",
        "!\u0301B",
        "'s", "'S", "'ſ", "'ſa", "a'ſ", "A'ſB", "'d", "'D", "'m", "'M", "'t", "'T",
        "'ll", "'LL", "'lL", "'ve", "'VE", "'re", "'RE",
        "'start", "!'s", " 's", "don't", "DON'T", "we're", "I'm",
        "1", "12", "123", "1234", "1234567890", "１２３４５", "²³⁴⁵",
        " ", "  ", "   ", "   x", "  \n", "  \n  ", "  \n  x", " \r\n ",
        "!\n", "!\r\n", "!/\r\n", " //\r\n", "\t\v\f\u0085\u00a0\u1680\u2000\u3000x",
        "日本語のトークナイザ検証テスト！🚀👨‍👩‍👧‍👦🇯🇵🇺🇸",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "a" * 63, "a" * 64, "a" * 65, "a" * 128, "a" * 129, "a" * 500,
        "ab" * 90, "abc" * 70, " " * 200 + "end",
    ]
    for s in curated:
        b = s.encode("utf-8")
        cases.append(("pretok", b))
        cases.append(("ordinary", b))
        cases.append(("single_piece", b))

    # 4. Adversarial random generator (1,500 strings per encoding -> 4,500 random strings total!)
    rng = random.Random(20261207)
    alpha = [
        "a", "b", "z", "A", "B", "Z", "漢", "あ", "한", "\u0301", "🚀",
        "0", "9", "１", " ", "  ", "\t", "\r", "\n", "\u3000", "'", "'s", "'LL", "/", "!", "<|", "|>",
    ]
    for _ in range(1500):
        ln = rng.randint(0, 45)
        s = "".join(rng.choice(alpha) for _ in range(ln))
        b = s.encode("utf-8")
        cases.append(("pretok", b))
        cases.append(("ordinary", b))

    return cases


def verify_encoding(enc_name: str, enc: tiktoken.Encoding, ptok_path: pathlib.Path) -> int:
    pat = regex.compile(enc._pat_str)
    cases = build_corpus(enc_name, enc)
    stdin_lines = [f"{mode}\t{b.hex()}\n" for mode, b in cases]

    # Also append raw invalid UTF-8 inputs to verify C-side lossless roundtrip invariant in diff-batch
    raw_invalid = [b"\xff", b"\xff\xfehello", b"\xed\xa0\x80", b"\xc0\xaf", b"\xf4\x90\x80\x80", b"ok\x80ok"]
    for rb in raw_invalid:
        stdin_lines.append(f"ordinary\t{rb.hex()}\n")

    proc = subprocess.run(
        [str(CLI), "diff-batch", str(ptok_path)],
        input="".join(stdin_lines),
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = proc.stdout.splitlines()
    assert len(out_lines) == len(stdin_lines), f"Line count mismatch: {len(out_lines)} vs {len(stdin_lines)}"

    preset_first_spec = next(iter(enc._special_tokens.keys()))
    for idx, (mode, b) in enumerate(cases):
        line = out_lines[idx]
        text = b.decode("utf-8")
        if mode == "pretok":
            tag, body = line.split("\t", 1)
            assert tag == "PRETOK"
            got_lens = [int(x) for x in body.split(",") if x]
            exp_lens = [len(p.encode("utf-8")) for p in regex.findall(pat, text)]
            if got_lens != exp_lens:
                raise AssertionError(
                    f"[{enc_name}] pretok mismatch on {text!r}: got={got_lens}, exp={exp_lens}"
                )
            continue

        if mode == "ordinary":
            exp = enc.encode_ordinary(text)
            expect_err = False
        elif mode == "single_piece":
            exp = enc._core_bpe.encode_single_piece(b) if b else []
            expect_err = False
        elif mode == "disallow_all":
            try:
                exp = enc.encode(text, allowed_special=set(), disallowed_special="all")
                expect_err = False
            except ValueError:
                exp = []
                expect_err = True
        elif mode == "allow_all":
            exp = enc.encode(text, allowed_special="all")
            expect_err = False
        elif mode == "allow_mask:1":
            try:
                exp = enc.encode(text, allowed_special={preset_first_spec}, disallowed_special="all")
                expect_err = False
            except ValueError:
                exp = []
                expect_err = True
        else:
            raise ValueError(mode)

        parts = line.split("\t")
        if expect_err:
            if parts[0] != "ERR" or int(parts[1]) != 4:
                raise AssertionError(f"[{enc_name}] expected DISALLOWED_SPECIAL on {text!r}, got {line}")
        else:
            if parts[0] != "OK":
                raise AssertionError(f"[{enc_name}] unexpected error {line} on {text!r}")
            got = [int(x) for x in parts[1].split(",") if x]
            if got != exp:
                raise AssertionError(
                    f"[{enc_name}] mode={mode} mismatch on {text!r}:\n  got={got}\n  exp={exp}"
                )

    for r_idx in range(len(cases), len(stdin_lines)):
        assert out_lines[r_idx].startswith("OK\t"), f"Raw invalid UTF-8 roundtrip failed: {out_lines[r_idx]}"

    return len(stdin_lines)


def _gpt2_bytes_to_unicode() -> dict[int, str]:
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
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_hf_test_models() -> list[tuple[str, str]]:
    """Construct representative Phase 2 (HF BPE) and Phase 3 (HF Unigram) tokenizer.json specs."""
    import json

    b2u = _gpt2_bytes_to_unicode()

    def bl_str(raw: bytes) -> str:
        return "".join(b2u[x] for x in raw)

    # 1. Qwen2-style ByteLevel + IndividualDigits BPE with non-monotonic `rank != merged_id`
    qwen_vocab: dict[str, int] = {}
    # Assign shuffled non-monotonic IDs to all 256 base bytes!
    rng_v = random.Random(42)
    base_ids = list(range(100, 356))
    rng_v.shuffle(base_ids)
    for b_val in range(256):
        qwen_vocab[bl_str(bytes([b_val]))] = base_ids[b_val]

    merges_raw = [
        (b" ", b"h", 15),
        (b"e", b"l", 9),
        (b"el", b"l", 500),
        (b"ell", b"o", 7),
        (b" h", b"ello", 42),
        (b"a", b"b", 3),
        (b"ab", b"c", 800),
        (b"\xe6\x97", b"\xa5", 12),
        (b"\xe6\x97", b"\x9c", 901),
    ]
    # Ensure intermediate prefixes exist
    qwen_vocab[bl_str(b"\xe6\x97")] = 600
    merges_qwen = [([bl_str(b"\xe6"), bl_str(b"\x97")])]
    for lb, rb, mid in merges_raw:
        qwen_vocab[bl_str(lb + rb)] = mid
        merges_qwen.append([bl_str(lb), bl_str(rb)])
    # Also add an unmerged vocab word (`ignore_merges=True` test variant vs `False`)
    qwen_vocab[bl_str(b"unmerged")] = 777

    qwen_spec = {
        "version": "1.0",
        "added_tokens": [
            {"id": 999, "content": "<|im_start|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1000, "content": "<|im_end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": qwen_vocab,
            "merges": merges_qwen,
        },
    }

    # 2. Llama-3-style ByteLevel + CL100K regex + `ignore_merges=True` + 260 special tokens
    llama3_spec = json.loads(json.dumps(qwen_spec))
    llama3_spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    llama3_spec["model"]["ignore_merges"] = True
    llama3_spec["added_tokens"] = [
        {
            "id": 2000 + i,
            "content": f"<|reserved_special_{i}|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i in range(260)
    ]

    # 3. Llama-2 / Mistral-style Metaspace (`prepend_scheme="always", split=True`) + `<0xXX>` byte_fallback BPE
    meta_vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for b_val in range(256):
        meta_vocab[f"<0x{b_val:02X}>"] = 3 + b_val
    nxt = 300
    for ch in ["\u2581", "a", "b", "c", "h", "e", "l", "o", "w", "r", "d", "1", "2", "!", "\n", "漢", "あ"]:
        meta_vocab[ch] = nxt
        nxt += 1
    meta_merges = []
    for l_s, r_s in [
        ("\u2581", "h"), ("\u2581h", "e"), ("l", "l"), ("\u2581he", "ll"), ("\u2581hell", "o"),
        ("\u2581", "w"), ("\u2581w", "o"), ("r", "l"), ("\u2581wo", "rl"), ("\u2581worl", "d"),
        ("\u2581", "a"), ("\u2581a", "b"), ("a", "b"), ("ab", "c"), ("漢", "あ"),
    ]:
        meta_vocab[l_s + r_s] = nxt
        nxt += 3  # Leave unassigned ID gaps intentionally!
        meta_merges.append(f"{l_s} {r_s}")

    meta_bpe_spec = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
        "post_processor": None,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "ByteFallback"},
                {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
            ],
        },
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "fuse_unk": False,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": meta_vocab,
            "merges": meta_merges,
        },
    }

    # 4. Phase 3 SentencePiece / HF Unigram (`byte_fallback=True` and `byte_fallback=False` `fuse_unk`)
    uni_list: list[list[object]] = [["<unk>", 0.0]]
    for b_val in range(256):
        uni_list.append([f"<0x{b_val:02X}>", -9.0])
    for piece_s, sc in [
        ("\u2581", -1.2), ("a", -2.5), ("b", -2.5), ("c", -2.5),
        ("ab", -2.0), ("bc", -2.0), ("abc", -2.8),  # note "a"+"bc" (-4.5) == "ab"+"c" (-4.5) tie test!
        ("\u2581a", -1.9), ("\u2581ab", -1.7), ("\u2581hello", -1.5),
        ("he", -2.2), ("llo", -2.1), ("world", -1.8), ("\u2581world", -1.4),
        ("漢", -3.0), ("あ", -2.9), ("漢あ", -2.4), ("!", -2.6), ("\n", -2.0),
    ]:
        uni_list.append([piece_s, sc])

    uni_bf_spec = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
        "post_processor": None,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "ByteFallback"},
                {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
            ],
        },
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": True,
            "vocab": uni_list,
        },
    }

    uni_nobf_list = [row for row in uni_list if not (isinstance(row[0], str) and row[0].startswith("<0x"))]
    uni_nobf_spec = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": False},
        "post_processor": None,
        "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": False},
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": False,
            "vocab": uni_nobf_list,
        },
    }

    return [
        ("hf_qwen2_bpe", json.dumps(qwen_spec)),
        ("hf_llama3_ignore_merges_260sp", json.dumps(llama3_spec)),
        ("hf_metaspace_bytefallback_bpe", json.dumps(meta_bpe_spec)),
        ("hf_unigram_bytefallback", json.dumps(uni_bf_spec)),
        ("hf_unigram_fuse_unk", json.dumps(uni_nobf_spec)),
    ]


def verify_hf_models() -> int:
    from tokenizers import Tokenizer

    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261208)
    alpha = [
        "a", "b", "c", "h", "e", "l", "o", "w", "r", "d",
        "unmerged", "hello", "world", "abc",
        "1", "2", "9", " ", "  ", "\n", "\r\n", "!", "'s", "'VE",
        "漢", "あ", "🚀", "😀", "<0x61>",
    ]
    base_strings = [
        "", "a", "ab", "abc", "ababab", "hello world", "  hello   world  ",
        "unmerged", " unmerged", "12345", "Hello's 'LL\nNextLine alpha\n",
        "漢あ🚀😀!", "<0x61>", "a" * 80, "ab" * 50,
        ("hello world 12345\nNextLine alpha beta\n" * 2400),  # >80 KiB multi-thread parallel trigger!
    ]
    for _ in range(400):
        ln = rng.randint(0, 30)
        base_strings.append("".join(rng.choice(alpha) for _ in range(ln)))

    total_checked = 0
    for name, jstr in build_hf_test_models():
        hf_tok = Tokenizer.from_str(jstr)
        json_path = VOCAB_DIR / f"{name}.json"
        ptok_path = VOCAB_DIR / f"{name}.ptok"
        json_path.write_text(jstr, encoding="utf-8")
        subprocess.run([str(CLI), "compile-hf", str(json_path), str(ptok_path)], check=True)

        stdin_lines: list[str] = []
        modes_and_texts: list[tuple[str, str]] = []
        for s in base_strings:
            b = s.encode("utf-8")
            stdin_lines.append(f"ordinary\t{b.hex()}\n")
            modes_and_texts.append(("ordinary", s))
            if len(b) >= 65536 or len(modes_and_texts) % 17 == 0:
                stdin_lines.append(f"parallel\t{b.hex()}\n")
                modes_and_texts.append(("parallel", s))

        proc = subprocess.run(
            [str(CLI), "diff-batch", str(ptok_path)],
            input="".join(stdin_lines),
            text=True,
            capture_output=True,
            check=True,
        )
        out_lines = proc.stdout.splitlines()
        assert len(out_lines) == len(modes_and_texts)
        for line, (mode, s) in zip(out_lines, modes_and_texts):
            assert line.startswith("OK\t"), f"[{name}] {mode} failed: {line}"
            body = line.split("\t", 1)[1]
            got = [int(x) for x in body.split(",") if x]
            # Disable added_tokens matching on HF side when testing `ordinary` / `parallel`!
            # Wait: `Tokenizer.encode(..., add_special_tokens=False)` STILL splits on `added_tokens` in HF;
            # our random `alpha` contains no `<unk>`/`<s>`/`<|im_start|>` specials, so they match 1-to-1!
            exp = hf_tok.encode(s, add_special_tokens=False).ids
            if got != exp:
                raise AssertionError(
                    f"[{name}] mode={mode} mismatch on {s[:80]!r}:\n  got={got[:30]}\n  exp={exp[:30]}"
                )
        print(f"[diff-oracle] {name}: {len(modes_and_texts)} HF differential checks passed (0 divergences)")
        total_checked += len(modes_and_texts)
    return total_checked


def verify_real_unassigned_gaps(ptok_map: dict[str, tuple[tiktoken.Encoding, pathlib.Path]]) -> None:
    import ctypes

    lib = ctypes.CDLL(str(ROOT / "build" / "libpulsetok.dylib"))
    lib.ptok_vocab_mmap_image_file.argtypes = [ctypes.c_char_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)]
    lib.ptok_vocab_mmap_image_file.restype = ctypes.c_int
    lib.ptok_decode_single_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ptok_decode_single_token.restype = ctypes.c_int
    lib.ptok_vocab_free.argtypes = [ctypes.c_void_p]

    gap_checks = {
        "cl100k_base": ([100255, 100257, 100276], [100256, 100261, 100275, 100277]),
        "o200k_base": ([199997, 199999, 200018], [199998, 200000, 200017, 200019]),
    }
    for name, (valid_ids, invalid_ids) in gap_checks.items():
        _, path = ptok_map[name]
        v = ctypes.c_void_p()
        assert lib.ptok_vocab_mmap_image_file(str(path).encode(), True, ctypes.byref(v)) == 0
        out_p = ctypes.c_void_p()
        out_l = ctypes.c_size_t()
        for tid in valid_ids:
            assert lib.ptok_decode_single_token(v, tid, ctypes.byref(out_p), ctypes.byref(out_l)) == 0
        for tid in invalid_ids:
            assert lib.ptok_decode_single_token(v, tid, ctypes.byref(out_p), ctypes.byref(out_l)) == 5
        lib.ptok_vocab_free(v)


def main() -> int:
    ptok_map = ensure_vocab_images()
    total = 0
    for name, (enc, ptok_path) in ptok_map.items():
        cnt = verify_encoding(name, enc, ptok_path)
        print(f"[diff-oracle] {name}: {cnt} differential checks passed (0 divergences)")
        total += cnt
    verify_real_unassigned_gaps(ptok_map)
    hf_cnt = verify_hf_models()
    total += hf_cnt
    print(f"[diff-oracle] ALL {total} checks (tiktoken + HF BPE + HF Unigram + parallel) + gap checks passed (0 divergences).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
