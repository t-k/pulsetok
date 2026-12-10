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
# PTOK_ORACLE_BUILD_DIR points the oracle at the build output of another tree, for tools that run it from a copy
# without `build/` (tmtpy snapshots leave `build/` out).
BUILD_DIR = pathlib.Path(os.environ.get("PTOK_ORACLE_BUILD_DIR") or ROOT / "build")
CLI = BUILD_DIR / "ptok_cli"
VOCAB_DIR = BUILD_DIR / "vocab"

TIKTOKEN_URLS = {
    "r50k_base": "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
}


def ensure_vocab_images() -> dict[str, tuple[tiktoken.Encoding, pathlib.Path]]:
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    cache_dirs = [
        pathlib.Path(os.environ[k])
        for k in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR")
        if os.environ.get(k)
    ]
    cache_dirs.append(pathlib.Path(tempfile.gettempdir()) / "data-gym-cache")
    out: dict[str, tuple[tiktoken.Encoding, pathlib.Path]] = {}
    for name, url in TIKTOKEN_URLS.items():
        enc = tiktoken.get_encoding(name)
        key = hashlib.sha1(url.encode("utf-8")).hexdigest()
        raw_path = next((d / key for d in cache_dirs if (d / key).is_file()), None)
        if raw_path is None:
            raise RuntimeError(f"Expected cached tiktoken file for {name} (key={key})")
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


def _fill_vocab_gaps(vocab: dict[str, int], size: int) -> None:
    """Give every unused ID below `size` a placeholder entry.

    HuggingFace `tokenizers` assigns an added token that is not in the model vocabulary the next ID after the
    number of vocabulary entries, whatever ID the file states, so a vocabulary with gaps must be filled up to the
    first added-token ID for the stated IDs to hold. The placeholders are never produced by encoding.
    """
    used = set(vocab.values())
    for i in range(size):
        if i not in used:
            vocab[f"<fill_{i}>"] = i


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
    _fill_vocab_gaps(qwen_vocab, 999)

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
    _fill_vocab_gaps(llama3_spec["model"]["vocab"], 2000)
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
        *build_hf_edge_models(bl_str),
    ]


def build_hf_edge_models(bl_str) -> list[tuple[str, str]]:
    import json

    base_bl_vocab = {bl_str(bytes([b_val])): b_val for b_val in range(256)}

    # 6. Standalone ByteLevel(use_regex=False, add_prefix_space=False) (`"a b" -> [aĠb]`)
    bl_raw_vocab = dict(base_bl_vocab)
    bl_raw_vocab[bl_str(b"a ")] = 300
    bl_raw_vocab[bl_str(b"a b")] = 301
    bl_raw_vocab[bl_str(b" a")] = 302
    bl_raw_spec = {
        "version": "1.0",
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "vocab": bl_raw_vocab,
            "merges": [[bl_str(b"a"), bl_str(b" ")], [bl_str(b"a "), bl_str(b"b")], [bl_str(b" "), bl_str(b"a")]],
        },
    }

    # 7. Standalone ByteLevel(use_regex=True, add_prefix_space=True) (`"a" -> [Ġa]`, `" a" -> [Ġa]`)
    bl_aps_spec = {
        "version": "1.0",
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "vocab": bl_raw_vocab,
            "merges": [[bl_str(b" "), bl_str(b"a")], [bl_str(b"a"), bl_str(b" ")], [bl_str(b"a "), bl_str(b"b")]],
        },
    }

    # 8. Partial `<0xXX>` byte_fallback BPE & Unigram (`<0xC3>` & `<0x78>` present, `<0xA9>` absent)
    part_bpe_spec = {
        "version": "1.0",
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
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
            "byte_fallback": True,
            "vocab": {"<unk>": 0, "<0xC3>": 1, "<0x78>": 2, "\u2581": 3, "a": 4, "b": 5, "\u2581a": 6},
            "merges": [["\u2581", "a"]],
        },
    }
    part_uni_spec = {
        "version": "1.0",
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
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
            "vocab": [["<unk>", -100.0], ["<0xC3>", -5.0], ["<0x78>", -5.0], ["\u2581", -1.0], ["a", 20.0], ["ab", -50.0]],
        },
    }

    # 9. ByteLevel Unigram + SentencePiece `Sequence([Prepend("▁"), Replace(" ", "▁")])` BPE
    bl_uni_list = [["<unk>", 0.0]] + [[bl_str(bytes([b_val])), -2.0] for b_val in range(256)]
    bl_uni_list.append([bl_str(b"ab"), -1.0])
    bl_uni_spec = {
        "version": "1.0",
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": False, "vocab": bl_uni_list},
    }
    norm_sp_spec = {
        "version": "1.0",
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "\u2581"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            ],
        },
        "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": False},
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "byte_fallback": False,
            "vocab": {"<unk>": 0, "\u2581": 1, "a": 2, "b": 3, "\u2581\u2581": 4, "\u2581a": 5, "\u2581b": 6},
            "merges": [["\u2581", "\u2581"], ["\u2581", "a"], ["\u2581", "b"]],
        },
    }

    return [
        ("hf_bytelevel_raw_no_prefix", json.dumps(bl_raw_spec)),
        ("hf_bytelevel_add_prefix_space", json.dumps(bl_aps_spec)),
        ("hf_partial_bf_bpe", json.dumps(part_bpe_spec)),
        ("hf_partial_bf_low_unk_unigram", json.dumps(part_uni_spec)),
        ("hf_bytelevel_unigram", json.dumps(bl_uni_spec)),
        ("hf_norm_prepend_replace_bpe", json.dumps(norm_sp_spec)),
        (
            "hf_sparse_bytelevel_no_unk_bpe",
            json.dumps(
                {
                    "version": "1.0",
                    "pre_tokenizer": {
                        "type": "ByteLevel",
                        "add_prefix_space": False,
                        "trim_offsets": True,
                        "use_regex": False,
                    },
                    "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
                    "model": {"type": "BPE", "unk_token": None, "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
                }
            ),
        ),
        (
            "hf_unigram_trie_unk_fusion",
            json.dumps(
                {
                    "version": "1.0",
                    "model": {
                        "type": "Unigram",
                        "unk_id": 0,
                        "byte_fallback": True,
                        "vocab": [["x", -1.0], ["xx", -5.0], ["<0x78>", -6.0], ["<0x79>", -5.0], ["a", -1.0], ["b", -1.0]],
                    },
                }
            ),
        ),
        (
            "hf_llama3_trailing_nl_space",
            json.dumps(
                {
                    "version": "1.0",
                    "pre_tokenizer": {
                        "type": "Sequence",
                        "pretokenizers": [
                            {
                                "type": "Split",
                                "pattern": {
                                    "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                                },
                                "behavior": "Isolated",
                                "invert": False,
                            },
                            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
                        ],
                    },
                    "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
                    "model": {
                        "type": "BPE",
                        "vocab": {**base_bl_vocab, bl_str(b"\n "): 300},
                        "merges": [[bl_str(b"\n"), bl_str(b" ")]],
                    },
                }
            ),
        ),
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
        " a", "  a", "a b", " a b", "é", "aéa", "aéxa", "\na", "\n\na", "\n ", "  \n  ", "xx", "xy", "bb",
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

    import shutil

    shlib_name = "libpulsetok.dylib" if sys.platform == "darwin" else "libpulsetok.so"
    lib = ctypes.CDLL(str(BUILD_DIR / shlib_name))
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


def verify_r50k_parallel_boundaries_and_pyext_threads(
    ptok_map: dict[str, tuple[tiktoken.Encoding, pathlib.Path]],
) -> None:
    import subprocess
    import sys
    import threading

    # 1. R50K >64 KiB parallel split lookahead regressions (`"\n\nB"`, `"\n\n漢"`, `" \nB"`, `"\r\nB"`)
    r50_enc, r50_ptok = ptok_map["r50k_base"]
    import ctypes

    import shutil

    shlib_name = "libpulsetok.dylib" if sys.platform == "darwin" else "libpulsetok.so"
    lib = ctypes.CDLL(str(BUILD_DIR / shlib_name))
    lib.ptok_vocab_mmap_image_file.argtypes = [ctypes.c_char_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)]
    lib.ptok_vocab_mmap_image_file.restype = ctypes.c_int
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
    lib.ptok_vocab_free.argtypes = [ctypes.c_void_p]

    v = ctypes.c_void_p()
    assert lib.ptok_vocab_mmap_image_file(str(r50_ptok).encode(), True, ctypes.byref(v)) == 0
    for mid in ["\n\nB", "\n\n漢", " \nB", "\r\nB", "\t\nB"]:
        txt = ("a" * 32766) + mid + ("B" * 20000) + "\nNextChunk" + ("B" * 20000)
        raw = txt.encode("utf-8")
        exp = r50_enc.encode_ordinary(txt)
        arr = (ctypes.c_uint32 * (len(raw) + 16))()
        olen = ctypes.c_size_t()
        for nth in (1, 2, 4, 8):
            assert lib.ptok_encode_ordinary_parallel(v, raw, len(raw), nth, arr, len(raw) + 16, ctypes.byref(olen)) == 0
            got = list(arr[: olen.value])
            assert got == exp, f"r50k parallel ({nth}T) mismatch on mid={mid!r}"
    lib.ptok_vocab_free(v)

    # 2. Build fresh `_pulsetok_pyext` and stress-test 8 Python threads sharing ONE `Encoder` instance
    py_inc = subprocess.check_output(
        [sys.executable, "-c", "import sysconfig; print(sysconfig.get_path('include'))"], text=True
    ).strip()
    so_ext = subprocess.check_output(
        [sys.executable, "-c", "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"], text=True
    ).strip()
    build_dir = BUILD_DIR
    so_path = build_dir / f"_pulsetok_pyext{so_ext}"
    srcs = [
        "native/generated/PtokWire.c",
        "native/src/ptok_utf8_ucat.c",
        "native/src/ptok_pretok.c",
        "native/src/ptok_unorm.c",
        "native/src/ptok_vocab.c",
        "native/src/ptok_unigram.c",
        "native/src/ptok_hf_json.c",
        "native/src/ptok_bpe.c",
        "tools/pulsetok_pyext.c",
    ]
    cc_bin = "/usr/bin/clang" if sys.platform == "darwin" else (shutil.which("clang") or shutil.which("cc") or "cc")
    link_flags = (
        ["-bundle", "-undefined", "dynamic_lookup"]
        if sys.platform == "darwin"
        else ["-shared", "-fPIC", "-pthread"]
    )
    subprocess.run(
        [
            cc_bin,
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            *link_flags,
            f"-I{py_inc}",
            "-Inative/runtime",
            "-Inative/include",
            "-Inative/generated",
            "-Inative/src",
            *[str(ROOT / s) for s in srcs],
            "-o",
            str(so_path),
        ],
        check=True,
    )
    # The package imports an extension inside its own directory first (a local build or `make bench` puts
    # one there). Replace it with the fresh build, so the package-level checks below test this tree.
    in_package = ROOT / "python" / "pulsetok" / f"_pulsetok_pyext{so_ext}"
    if in_package.exists():
        shutil.copyfile(so_path, in_package)
    sys.path.insert(0, str(build_dir))
    import _pulsetok_pyext  # type: ignore[import-not-found]

    cl_enc, cl_ptok = ptok_map["cl100k_base"]
    shared_py_enc = _pulsetok_pyext.Encoder(str(cl_ptok), True)
    long_id, = cl_enc.encode_ordinary(" " * 64)
    for length in (63, 64, 131_064, 131_065):
        ids = [long_id] * length
        assert shared_py_enc.decode_bytes(ids) == b" " * (64 * length)
    payloads = [
        "short text 123",
        ("Hello world 12345!\nNextLine alpha beta\n" * 2200),
        ("日本語の並列Python拡張スレッド安全性テスト🚀\nLineBreak alpha\n" * 1700),
        ("def f(x):\n    return x * 2 + 1\n" * 3500),
        ("alphabetagammadeltaepsilonzetaetatheta" * 1800),
    ]
    expected = [cl_enc.encode_ordinary(p) for p in payloads]
    expected_bytes = [p.encode("utf-8") for p in payloads]
    errors: list[BaseException] = []

    def py_worker(tid: int) -> None:
        try:
            for it in range(12):
                idx = (tid + it) % len(payloads)
                if (it % 4) == 0:
                    shared_py_enc.clear_cache()
                got = shared_py_enc.encode_ordinary_parallel(payloads[idx], 4)
                if got != expected[idx]:
                    raise AssertionError(f"thread {tid} iter {it} mismatch")
                if (it % 3) == 1:
                    got_1t = shared_py_enc.encode_ordinary(payloads[idx])
                    if got_1t != expected[idx]:
                        raise AssertionError(f"thread {tid} 1T mismatch")
                    dec_b = shared_py_enc.decode_bytes(got_1t)
                    if dec_b != expected_bytes[idx]:
                        raise AssertionError(f"thread {tid} decode_bytes mismatch")
                ntoks = shared_py_enc.encode_to_buffer_parallel(payloads[idx], 4)
                if ntoks != len(expected[idx]):
                    raise AssertionError(f"thread {tid} buffer token count mismatch: {ntoks} != {len(expected[idx])}")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=py_worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    # Re-initialization after all in-flight parallel calls have finished must succeed cleanly
    shared_py_enc.__init__(str(cl_ptok), True)
    assert shared_py_enc.encode_ordinary_parallel(payloads[0], 2) == expected[0]

    # CPython GC callback synchronous re-entrancy test (`PyList_New` / allocation re-entering same `Encoder`):
    # verifies outer `tok_buf` is never clobbered or use-after-free'd even if a GC hook grows `tok_buf`
    # and attempts `__init__` while an outer `encode_ordinary` / `decode_bytes` call is active!
    import gc

    reentrant_hits = 0
    in_active_c_call = False
    cb_errors: list[BaseException] = []
    big_reentrant_str = "alpha beta gamma delta 12345 " * 5000
    exp_big_reentrant = cl_enc.encode_ordinary(big_reentrant_str)

    def run_reentrant_probe() -> None:
        nonlocal reentrant_hits
        reentrant_hits += 1
        inner_ids = shared_py_enc.encode_ordinary(big_reentrant_str)
        assert inner_ids == exp_big_reentrant
        inner_cold = shared_py_enc.encode_ordinary_cold(big_reentrant_str)
        assert inner_cold == exp_big_reentrant
        inner_par = shared_py_enc.encode_ordinary_parallel(big_reentrant_str, 4)
        assert inner_par == exp_big_reentrant
        assert shared_py_enc.decode_bytes(inner_ids) == big_reentrant_str.encode("utf-8")
        shared_py_enc.clear_cache()
        try:
            shared_py_enc.__init__(str(cl_ptok), True)
            raise AssertionError("re-entrant __init__ during active call must raise RuntimeError")
        except RuntimeError:
            pass

    def gc_reenter_cb(phase: str, _info: object) -> None:
        if phase == "start" and in_active_c_call and reentrant_hits < 6:
            try:
                run_reentrant_probe()
            except BaseException as exc:  # noqa: BLE001
                cb_errors.append(exc)

    class ReentrantTokenId:
        def __init__(self, tok_id: int, trigger: bool) -> None:
            self._tok_id = tok_id
            self._trigger = trigger

        def __index__(self) -> int:
            if self._trigger:
                run_reentrant_probe()
                gc.collect()
            return self._tok_id

    fresh_reent_enc = _pulsetok_pyext.Encoder(str(cl_ptok), True)
    shared_py_enc = fresh_reent_enc
    gc.callbacks.append(gc_reenter_cb)
    try:
        outer_str = "short outer payload with container triggers " * 40
        exp_outer = cl_enc.encode_ordinary(outer_str)
        for _ in range(3):
            got_outer = shared_py_enc.encode_ordinary(outer_str)
            assert got_outer == exp_outer
            wrapped_ids = [
                ReentrantTokenId(t, idx == len(got_outer) // 2)
                for idx, t in enumerate(got_outer)
            ]
            in_active_c_call = True
            try:
                assert shared_py_enc.decode_bytes(wrapped_ids) == outer_str.encode("utf-8")
            finally:
                in_active_c_call = False
    finally:
        gc.callbacks.remove(gc_reenter_cb)
    if cb_errors:
        raise cb_errors[0]
    assert reentrant_hits >= 6, f"expected >= 6 re-entrancy hits, got {reentrant_hits}"

    # Multi-threaded mid-flight `os.fork()` safety tests:
    # (a) Thread A parked inside `decode_bytes([BlockingToken()])` (GIL released while active call is open):
    #     forked child must prune vanished Thread A so `__init__` and `encode_ordinary_parallel` succeed,
    #     while parent must still reject `__init__` until Thread A finishes!
    if hasattr(os, "fork"):
        import warnings

        fork_enc = _pulsetok_pyext.Encoder(str(cl_ptok), True)
        hello_ids = fork_enc.encode_ordinary("hello")
        entered_ev = threading.Event()
        release_ev = threading.Event()
        dec_err: list[BaseException] = []

        class BlockingToken:
            def __index__(self) -> int:
                entered_ev.set()
                release_ev.wait(5.0)
                return hello_ids[0]

        def blocked_decoder() -> None:
            try:
                assert fork_enc.decode_bytes([BlockingToken()]) == b"hello"
            except BaseException as exc:  # noqa: BLE001
                dec_err.append(exc)

        bth = threading.Thread(target=blocked_decoder)
        bth.start()
        assert entered_ev.wait(5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            try:
                fork_enc.__init__(str(cl_ptok), True)
                if fork_enc.encode_ordinary_parallel(big_reentrant_str, 4) != exp_big_reentrant:
                    os._exit(21)
                os._exit(0)
            except BaseException:  # noqa: BLE001
                os._exit(22)
        _, wstat = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(wstat) == 0
        # Parent still has `bth` live inside `decode_bytes`, so `__init__` MUST raise RuntimeError!
        try:
            fork_enc.__init__(str(cl_ptok), True)
            raise AssertionError("parent __init__ must still fail while decode thread is active")
        except RuntimeError:
            pass
        release_ev.set()
        bth.join()
        if dec_err:
            raise dec_err[0]
        fork_enc.__init__(str(cl_ptok), True)

        # (b) Thread A continuously executing `encode_ordinary_parallel(..., 4)` (GIL released in C worker pool)
        #     while main thread forks mid-flight: child must recover `par_enc`, re-encode, and `__init__` cleanly!
        par_started = threading.Event()
        par_stop = threading.Event()
        par_errs: list[BaseException] = []

        def parallel_spinner() -> None:
            try:
                while not par_stop.is_set():
                    par_started.set()
                    if fork_enc.encode_ordinary_parallel(big_reentrant_str, 4) != exp_big_reentrant:
                        raise AssertionError("parallel spinner mismatch")
            except BaseException as exc:  # noqa: BLE001
                par_errs.append(exc)

        pth = threading.Thread(target=parallel_spinner)
        pth.start()
        assert par_started.wait(5.0)
        try:
            for _ in range(3):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    cpid = os.fork()
                if cpid == 0:
                    try:
                        if fork_enc.encode_ordinary_parallel(big_reentrant_str, 4) != exp_big_reentrant:
                            os._exit(31)
                        fork_enc.__init__(str(cl_ptok), True)
                        if fork_enc.encode_ordinary_parallel(big_reentrant_str, 4) != exp_big_reentrant:
                            os._exit(32)
                        os._exit(0)
                    except BaseException:  # noqa: BLE001
                        os._exit(33)
                _, cwstat = os.waitpid(cpid, 0)
                assert os.waitstatus_to_exitcode(cwstat) == 0
        finally:
            par_stop.set()
            pth.join()
        if par_errs:
            raise par_errs[0]
        fork_enc.__init__(str(cl_ptok), True)

        # (c) Surviving-thread re-entrant `os.fork()` inside `__index__()`:
        #     the calling thread's own `decode_bytes` C frame DOES survive in the child, so `__init__`
        #     inside `__index__` MUST still raise `RuntimeError` in the child, and once `decode_bytes`
        #     returns in the child, `__init__` in the child MUST succeed!
        surv_child_pid = 0

        class SurvivingForkToken:
            def __index__(self) -> int:
                nonlocal surv_child_pid
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    surv_child_pid = os.fork()
                if surv_child_pid == 0:
                    try:
                        fork_enc.__init__(str(cl_ptok), True)
                        os._exit(41)  # must NOT allow re-init while surviving frame is live!
                    except RuntimeError:
                        pass
                return hello_ids[0]

        dec_res = fork_enc.decode_bytes([SurvivingForkToken()])
        if surv_child_pid == 0:
            try:
                if dec_res != b"hello":
                    os._exit(42)
                fork_enc.__init__(str(cl_ptok), True)
                if fork_enc.encode_ordinary("hello") != hello_ids:
                    os._exit(43)
                os._exit(0)
            except BaseException:  # noqa: BLE001
                os._exit(44)
        assert dec_res == b"hello"
        _, swstat = os.waitpid(surv_child_pid, 0)
        assert os.waitstatus_to_exitcode(swstat) == 0
        fork_enc.__init__(str(cl_ptok), True)

    print("[diff-oracle] r50k parallel boundary, GC/fork re-entrancy & 8-thread shared Python Encoder stress checks passed.")


def verify_phase4_hf_and_dropin_oracle() -> int:
    from tokenizers import AddedToken, Regex, Tokenizer as HFTokenizer, decoders, models, normalizers, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    checks = 0
    corpus = [
        "",
        "   ",
        "Hello, WORLD! Don't you think it's 12345?",
        "  CAFÉ   naïve   résumé   İSTANBUL  ",
        "e\u0301 \u00e9 a\u0308\u0304 \u1100\u1161\u11a8 \uac01 \uff21\uff22\uff23 \u2160",
        "中文BERT形態素解析テスト🚀とEnglish混在！",
        "control\x00\x07\t\r\nchars\ufffdand [RAW_TAG] plus [NORM_TAG] / [norm_tag]!",
        "play playing played plays unplayable supercalifragilisticexpialidocious",
        "a ' b , c . d ? e ! do n't I 'm you 're we 've it 's",
    ]

    # 1. BERT WordPiece (uncased + strip_accents=None, cased + strip_accents=False, cleanup=True & False)
    for lowercase, strip_accents, cleanup in [
        (True, None, True),
        (False, False, True),
        (True, True, False),
    ]:
        wp_vocab = {
            "[UNK]": 0,
            "[CLS]": 1,
            "[SEP]": 2,
            "hello": 3,
            "Hello": 4,
            ",": 5,
            "!": 6,
            "?": 7,
            ".": 8,
            "'": 9,
            "world": 10,
            "##s": 11,
            "play": 12,
            "##ing": 13,
            "##ed": 14,
            "un": 15,
            "##play": 16,
            "##able": 17,
            "cafe": 18,
            "café": 19,
            "naive": 20,
            "resume": 21,
            "istanbul": 22,
            "中": 23,
            "文": 24,
            "do": 25,
            "n": 26,
            "##t": 27,
            "a": 28,
            "b": 29,
            "c": 30,
            "d": 31,
            "e": 32,
        }
        hf = HFTokenizer(models.WordPiece(wp_vocab, unk_token="[UNK]", max_input_chars_per_word=18))
        hf.add_special_tokens(["[UNK]", "[CLS]", "[SEP]"])
        hf.add_tokens(
            [
                AddedToken("[RAW_TAG]", special=False, normalized=False),
                AddedToken("[NORM_TAG]", special=False, normalized=True),
            ]
        )
        hf.normalizer = normalizers.BertNormalizer(
            clean_text=True,
            handle_chinese_chars=True,
            strip_accents=strip_accents,
            lowercase=lowercase,
        )
        hf.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        hf.decoder = decoders.WordPiece(prefix="##", cleanup=cleanup)

        pt_tok = pt.Tokenizer.from_str(hf.to_str())
        for s in corpus:
            exp_ids = hf.encode(s, add_special_tokens=False).ids
            got_ids = pt_tok.encode(s)
            assert got_ids == exp_ids, f"WordPiece encode mismatch ({lowercase},{strip_accents}): {s!r} -> {got_ids} != {exp_ids}"
            exp_dec = hf.decode(exp_ids, skip_special_tokens=False)
            got_dec = pt_tok.decode(got_ids, skip_special_tokens=False)
            assert got_dec == exp_dec, f"WordPiece decode mismatch ({cleanup}): {got_dec!r} != {exp_dec!r}"
            checks += 2

    # 2. OpenAI CLIP (Sequence([NFC, Replace(\s+, " "), Strip, Lowercase]) + CLIP Split + ByteLevel + end_of_word_suffix="</w>")
    bl = ByteLevel(add_prefix_space=False, use_regex=True)
    clip_vocab: dict[str, int] = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    nxt_id = 2
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789.,!?'\"-[]_/":
        clip_vocab[ch] = nxt_id
        nxt_id += 1
        clip_vocab[ch + "</w>"] = nxt_id
        nxt_id += 1
    for raw_b in ["é".encode("utf-8"), "中".encode("utf-8"), "🚀".encode("utf-8")]:
        bstr = bl.pre_tokenize_str(raw_b.decode("utf-8"))[0][0]
        for ch in bstr:
            if ch not in clip_vocab:
                clip_vocab[ch] = nxt_id
                nxt_id += 1
            if (ch + "</w>") not in clip_vocab:
                clip_vocab[ch + "</w>"] = nxt_id
                nxt_id += 1
    clip_merges = [("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o</w>"), ("c", "a"), ("ca", "f")]
    for l_s, r_s in clip_merges:
        if l_s + r_s not in clip_vocab:
            clip_vocab[l_s + r_s] = nxt_id
            nxt_id += 1
    hf_clip = HFTokenizer(
        models.BPE(clip_vocab, clip_merges, unk_token="<|endoftext|>", end_of_word_suffix="</w>")
    )
    hf_clip.add_special_tokens(["<|startoftext|>", "<|endoftext|>"])
    hf_clip.normalizer = normalizers.Sequence(
        [
            normalizers.NFC(),
            normalizers.Replace(Regex(r"\s+"), " "),
            normalizers.Strip(left=True, right=True),
            normalizers.Lowercase(),
        ]
    )
    hf_clip.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(
                    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
                ),
                behavior="removed",
                invert=True,
            ),
            ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    hf_clip.decoder = decoders.ByteLevel()
    pt_clip = pt.Tokenizer.from_str(hf_clip.to_str())
    for s in corpus:
        exp_ids = hf_clip.encode(s, add_special_tokens=False).ids
        got_ids = pt_clip.encode(s)
        assert got_ids == exp_ids, f"CLIP encode mismatch on {s!r}: {got_ids} != {exp_ids}"
        assert pt_clip.decode(got_ids) == hf_clip.decode(exp_ids, skip_special_tokens=False)
        checks += 2

    # 3. Unicode Normalizers (NFC, NFD, NFKC, NFKD) + Whitespace / [WhitespaceSplit, Punctuation] + BPE+## & BPEDecoder
    for norm_obj in [
        normalizers.NFC(),
        normalizers.NFD(),
        normalizers.NFKC(),
        normalizers.NFKD(),
        normalizers.Sequence([normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase()]),
    ]:
        u_vocab = {"<unk>": 0}
        uid = 1
        for sample_s in corpus:
            ns = norm_obj.normalize_str(sample_s)
            for ch in ns:
                if not ch.isspace() and ch not in u_vocab:
                    u_vocab[ch] = uid
                    uid += 1
                if not ch.isspace() and ("##" + ch) not in u_vocab:
                    u_vocab["##" + ch] = uid
                    uid += 1
        u_merges = []
        if "p" in u_vocab and "##l" in u_vocab:
            u_vocab["pl"] = uid
            uid += 1
            u_merges.append(("p", "##l"))
        for pre_tok in [
            pre_tokenizers.Whitespace(),
            pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()]),
        ]:
            hf_u = HFTokenizer(
                models.BPE(u_vocab, u_merges, unk_token="<unk>", continuing_subword_prefix="##")
            )
            hf_u.normalizer = norm_obj
            hf_u.pre_tokenizer = pre_tok
            hf_u.decoder = decoders.WordPiece(prefix="##", cleanup=False)
            pt_u = pt.Tokenizer.from_str(hf_u.to_str())
            for s in corpus:
                exp_ids = hf_u.encode(s, add_special_tokens=False).ids
                got_ids = pt_u.encode(s)
                assert got_ids == exp_ids, f"Normalizer/Whitespace mismatch on {s!r}: {got_ids} != {exp_ids}"
                assert pt_u.decode(got_ids) == hf_u.decode(exp_ids, skip_special_tokens=False)
                checks += 2

    # 4. Drop-in `import pulsetok as tiktoken` parity across all 7 official encodings
    assert pt.list_encoding_names() == tiktoken.list_encoding_names()
    for ename in tiktoken.list_encoding_names():
        pe = pt.get_encoding(ename)
        te = tiktoken.get_encoding(ename)
        assert pe.n_vocab == te.n_vocab and pe.max_token_value == te.max_token_value
        assert pe.special_tokens_set == te.special_tokens_set
        for s in corpus[1:]:
            assert pe.encode(s) == te.encode(s)
            assert pe.encode_ordinary(s) == te.encode_ordinary(s)
            ids = pe.encode(s)
            assert pe.decode(ids) == te.decode(ids)
            assert pe.decode_with_offsets(ids) == te.decode_with_offsets(ids)
            checks += 4
        assert pe.encode_batch(corpus, num_threads=4) == te.encode_batch(corpus, num_threads=4)
        checks += 1

    # 5. Round-1 Review Regression Suite:
    #    - Concurrent list mutation during GIL-free `encode_batch`
    #    - Re-entrant `__index__()` list mutation & `Encoder.__init__` guard in `decode_tokens_bytes`
    #    - HF `post_processor` (`BertProcessing`, `TemplateProcessing`) + `.as_hf()` + `.ptok` reload
    #    - HF ByteLevel `id_to_token` / `token_to_id` / `decode` with `AddedToken("Ġx")` & `"🚀"`
    #    - Lone surrogate + `disallowed_special={"\ufffd"}` ordering matching `tiktoken` 0.14.0
    #    - Custom `Encoding` exact `pat_str` & `explicit_n_vocab` validation
    #    - Cross-origin `_SafeHFRedirectHandler` `Authorization` stripping & HF Hub revision checks
    import threading
    from tokenizers import processors

    cl_pe = pt.get_encoding("cl100k_base")
    mut_list = ["hello world " * 200 for _ in range(32)]
    exp_mut = cl_pe.encode_batch(list(mut_list), num_threads=4)
    stop_mut = threading.Event()

    def _mutator() -> None:
        while not stop_mut.is_set():
            mut_list[:] = ["x"]
            mut_list.clear()
            mut_list.extend(["hello world " * 200 for _ in range(32)])

    mth = threading.Thread(target=_mutator, daemon=True)
    mth.start()
    try:
        for _ in range(25):
            snap = ["hello world " * 200 for _ in range(32)]
            mut_list[:] = snap
            got_b = cl_pe.encode_batch(list(snap), num_threads=4)
            assert got_b == exp_mut
            # Also pass a live list being concurrently cleared by another thread
            live = ["hello world " * 200 for _ in range(32)]

            def _clear_live(lst: list[str] = live) -> None:
                lst.clear()
                lst.extend(["z" * 17 for _ in range(5)])

            cth = threading.Thread(target=_clear_live)
            cth.start()
            _ = cl_pe.encode_batch(live, num_threads=4)
            cth.join()
            checks += 1
    finally:
        stop_mut.set()
        mth.join()

    # Re-entrant `__index__()` mutating input list & attempting `__init__` in `decode_tokens_bytes`
    reent_tokens: list[Any] = []

    class MutatingIdx:
        def __index__(self) -> int:
            reent_tokens.clear()
            try:
                cl_pe._core.__init__("/nonexistent.ptok", True, True)
                raise AssertionError("Expected RuntimeError on active re-entrant __init__")
            except RuntimeError:
                pass
            return 15339  # "hello" in cl100k_base

    reent_tokens[:] = [MutatingIdx(), 1917]
    assert cl_pe.decode_tokens_bytes(reent_tokens) == [b"hello", b" world"]
    checks += 1

    # HF `post_processor` (`BertProcessing` & `TemplateProcessing`) + `.ptok` roundtrip
    hf_pp = HFTokenizer(
        models.WordPiece(
            vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4, "##s": 5},
            unk_token="[UNK]",
        )
    )
    hf_pp.normalizer = normalizers.Lowercase()
    hf_pp.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    hf_pp.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    hf_pp.add_special_tokens(
        [AddedToken("[UNK]", special=True), AddedToken("[CLS]", special=True), AddedToken("[SEP]", special=True)]
    )
    hf_pp.post_processor = processors.BertProcessing(("[SEP]", 2), ("[CLS]", 1))
    with tempfile.TemporaryDirectory() as td:
        jpath = pathlib.Path(td) / "bert_pp.json"
        jpath.write_text(hf_pp.to_str(), encoding="utf-8")
        for tok_inst in (
            pt.Tokenizer.from_str(hf_pp.to_str()),
            pt.Tokenizer.from_file(jpath, cache_ptok=True),
            pt.Tokenizer.from_file(jpath, cache_ptok=True),  # second call hits cached `.ptok`!
        ):
            for sample in ("", "Hello worlds"):
                for add_sp in (False, True):
                    assert tok_inst.encode(sample, add_special_tokens=add_sp) == hf_pp.encode(
                        sample, add_special_tokens=add_sp
                    ).ids
                    assert tok_inst.as_hf().encode(sample, add_special_tokens=add_sp).ids == hf_pp.encode(
                        sample, add_special_tokens=add_sp
                    ).ids
                    checks += 2
            # `.as_hf().encode(sample)` default must be `add_special_tokens=True` matching HF!
            assert tok_inst.as_hf().encode("Hello worlds").ids == [1, 3, 4, 5, 2]
            assert tok_inst.encode_batch(["", "Hello worlds"], add_special_tokens=True) == [
                [1, 2],
                [1, 3, 4, 5, 2],
            ]
            checks += 2

    # HF ByteLevel `id_to_token`, `token_to_id`, and `decode` with `AddedToken("Ġx")` and `"🚀"`
    hf_bl_tok = HFTokenizer(
        models.BPE(vocab={"a": 0, "Ġ": 1, "Ġa</w>": 2}, merges=[], end_of_word_suffix="</w>")
    )
    hf_bl_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf_bl_tok.decoder = decoders.ByteLevel()
    hf_bl_tok.add_special_tokens([AddedToken("Ġx", special=True), AddedToken("🚀", special=True)])
    pt_bl_tok = pt.Tokenizer.from_str(hf_bl_tok.to_str())
    for tid in range(5):
        assert pt_bl_tok.id_to_token(tid) == hf_bl_tok.id_to_token(tid)
        assert pt_bl_tok.decode([tid]) == hf_bl_tok.decode([tid], skip_special_tokens=False)
        checks += 2
    for tstr in ("a", "Ġ", "Ġa</w>", " a</w>", "Ġx", " x", "🚀"):
        assert pt_bl_tok.token_to_id(tstr) == hf_bl_tok.token_to_id(tstr)
        checks += 1

    # Lone surrogate + `disallowed_special={"\ufffd"}` ordering matching `tiktoken` 0.14.0
    base_ranks = {bytes([i]): i for i in range(256)}
    te_surr = tiktoken.Encoding(
        "surr_test",
        pat_str=te._pat_str,
        mergeable_ranks=base_ranks,
        special_tokens={"\ufffd": 256},
    )
    pe_surr = pt.Encoding(
        "surr_test",
        pat_str=pe._pat_str,
        mergeable_ranks=base_ranks,
        special_tokens={"\ufffd": 256},
        explicit_n_vocab=257,
    )
    assert pe_surr.encode("a\ud800b") == te_surr.encode("a\ud800b")
    assert pe_surr.encode_batch(["a\ud800b", "xy"]) == te_surr.encode_batch(["a\ud800b", "xy"])
    for bad_s in ("a\ufffdb", "a\ud800\ufffdb"):
        try:
            pe_surr.encode(bad_s)
            raise AssertionError(f"Expected ValueError on {bad_s!r}")
        except ValueError:
            pass
    try:
        pt.Encoding("bad_pat", pat_str=r"\p{L}+", mergeable_ranks=base_ranks, special_tokens={})
        raise AssertionError("Expected ValueError on partial custom pat_str")
    except ValueError:
        pass
    try:
        pt.Encoding(
            "bad_nvocab",
            pat_str=pe._pat_str,
            mergeable_ranks=base_ranks,
            special_tokens={},
            explicit_n_vocab=999,
        )
        raise AssertionError("Expected ValueError on mismatched explicit_n_vocab")
    except ValueError:
        pass
    checks += 6

    # Cross-origin redirect `Authorization` header stripping & HF Hub revision traversal rejection
    import urllib.request as _ureq

    rh = pt._SafeHFRedirectHandler()
    orig_req = _ureq.Request(
        "https://huggingface.co/org/model/resolve/main/tokenizer.json",
        headers={"Authorization": "Bearer secret_hf_tok", "User-Agent": "pulsetok"},
    )
    cross_req = rh.redirect_request(
        orig_req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob/123?sig=abc"
    )
    assert cross_req is not None
    assert not any(k.lower() == "authorization" for k in cross_req.headers)
    assert not any(k.lower() == "authorization" for k in cross_req.unredirected_hdrs)
    same_req = rh.redirect_request(
        orig_req, None, 302, "Found", {}, "https://huggingface.co/org/model2/resolve/main/tokenizer.json"
    )
    assert same_req is not None and same_req.get_header("Authorization") == "Bearer secret_hf_tok"
    for bad_id, bad_rev in (("../etc", "main"), ("org/repo", "../snapshots/other"), ("org/repo", "a\\b")):
        try:
            pt.Tokenizer.from_pretrained(bad_id, revision=bad_rev)
            raise AssertionError("Expected ValueError on invalid HF repo/revision")
        except ValueError:
            pass
    checks += 5

    # 6. Round-2 Review Regression Suite:
    #    - Direct `Tokenizer.from_file("foo.ptok")` + warm `.ptok` cache hit proof (no silent rebuild)
    #    - Disallowed special `"bc"` NOT masked by longer non-special `AddedToken("abc", normalized=False)`
    #    - Shared `model.vocab` ∩ `added_tokens` IDs (`"##s"` in WordPiece & `"ca"` in BPE merges)
    #    - Normalized `AddedToken("HELLO", normalized=True)` `token_to_id` vs `id_to_token` across `.ptok`
    #    - All-or-nothing ByteLevel `AddedToken("Ġ🚀")` decode/id_to_token/token_to_id parity
    #    - `0o777` / symlinked cache dir rejection & `from_pretrained` mutable-revision online revalidation
    import email.message
    import io
    import urllib.error as _uerr

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        priv_cache = td_p / "priv_cache"
        priv_cache.mkdir(mode=0o700)
        old_env_cache = os.environ.get("PULSETOK_CACHE_DIR")
        os.environ["PULSETOK_CACHE_DIR"] = str(priv_cache)
        try:
            # (a) Direct `.ptok` load & warm cache hit proof (monkeypatching `from_hf_json_str` & `from_tiktoken_mem`)
            jfile = td_p / "warm_test.json"
            jfile.write_text(hf_pp.to_str(), encoding="utf-8")
            t_cold = pt.Tokenizer.from_file(jfile, cache_ptok=True)
            direct_ptok = td_p / "direct_saved.ptok"
            direct_ptok.write_bytes(t_cold._core.to_ptok_bytes())
            t_direct = pt.Tokenizer.from_file(direct_ptok)
            assert t_direct.encode("Hello worlds", add_special_tokens=True) == [1, 3, 4, 5, 2]

            orig_cext = pt._cext

            class _WarmOnlyEncoderProxy:
                def __new__(cls, *args: Any, **kwargs: Any) -> Any:
                    return orig_cext.Encoder(*args, **kwargs)

                @staticmethod
                def from_hf_json_str(_s: str) -> Any:
                    raise AssertionError("Warm .ptok cache unexpectedly fell back to from_hf_json_str!")

                @staticmethod
                def from_tiktoken_mem(*_a: Any) -> Any:
                    raise AssertionError("Warm tiktoken .ptok cache unexpectedly fell back to from_tiktoken_mem!")

            import types

            with pt._CACHE_LOCK:
                pt._ENCODING_CACHE.pop("gpt2", None)
            _ = pt.get_encoding("gpt2")  # populate `.ptok` cache in `priv_cache`
            with pt._CACHE_LOCK:
                pt._ENCODING_CACHE.pop("gpt2", None)

            pt._cext = types.SimpleNamespace(Encoder=_WarmOnlyEncoderProxy)  # type: ignore[assignment]
            try:
                t_warm = pt.Tokenizer.from_file(jfile, cache_ptok=True)
                assert t_warm.encode("Hello worlds", add_special_tokens=True) == [1, 3, 4, 5, 2]
                g2_warm = pt.get_encoding("gpt2")
                assert g2_warm.encode("hello world") == tiktoken.get_encoding("gpt2").encode("hello world")
            finally:
                pt._cext = orig_cext  # type: ignore[assignment]
            checks += 3
        finally:
            if old_env_cache is None:
                os.environ.pop("PULSETOK_CACHE_DIR", None)
            else:
                os.environ["PULSETOK_CACHE_DIR"] = old_env_cache

        # (b) Disallowed special `"bc"` inside longer non-special `AddedToken("abc", normalized=False)`
        hf_ov = HFTokenizer(models.BPE(vocab={"a": 0, "b": 1, "c": 2}, merges=[]))
        hf_ov.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_ov.add_tokens([AddedToken("abc", special=False, normalized=False)])
        hf_ov.add_special_tokens([AddedToken("bc", special=True, normalized=False)])
        pt_ov = pt.Tokenizer.from_str(hf_ov.to_str())
        ov_enc = pt_ov.as_tiktoken()
        assert pt_ov.encode("abc") == [3]
        assert ov_enc.encode("abc", allowed_special="all") == [3]
        assert ov_enc.encode("abc", disallowed_special=()) == [3]
        for fn in (
            lambda: ov_enc.encode("abc"),
            lambda: ov_enc.encode("abc", allowed_special=set(), disallowed_special={"bc"}),
            lambda: ov_enc.encode_batch(["a", "abc"]),
            lambda: ov_enc.count("abc"),
            lambda: ov_enc.count_batch(["a", "abc"]),
        ):
            try:
                fn()
                raise AssertionError("Expected ValueError for disallowed 'bc' inside 'abc'")
            except ValueError as exc:
                assert "'bc'" in str(exc)
        checks += 8

        # (c) Shared `model.vocab` ∩ `added_tokens` IDs in WordPiece (`"##s"`) and BPE merges (`"ca"`)
        hf_swp = HFTokenizer(
            models.WordPiece(vocab={"[UNK]": 0, "cat": 1, "##s": 2}, unk_token="[UNK]")
        )
        hf_swp.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_swp.decoder = decoders.WordPiece(prefix="##", cleanup=False)
        hf_swp.add_tokens([AddedToken("##s", special=False)])
        hf_swp_r = HFTokenizer.from_str(hf_swp.to_str())
        pt_swp = pt.Tokenizer.from_str(hf_swp.to_str())
        assert pt_swp.encode("cats") == hf_swp_r.encode("cats", add_special_tokens=False).ids == [1, 2]
        assert pt_swp.get_vocab_size(False) == hf_swp_r.get_vocab_size(False) == 3
        assert pt_swp.get_vocab_size(True) == hf_swp_r.get_vocab_size(True) == 3
        assert pt_swp.token_to_id("##s") == hf_swp_r.token_to_id("##s") == 2
        assert pt_swp.id_to_token(2) == hf_swp_r.id_to_token(2) == "##s"

        hf_sbpe = HFTokenizer(
            models.BPE(vocab={"c": 0, "a": 1, "b": 2, "ca": 3}, merges=[("c", "a")])
        )
        hf_sbpe.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_sbpe.add_tokens([AddedToken("ca", special=False)])
        hf_sbpe_r = HFTokenizer.from_str(hf_sbpe.to_str())
        pt_sbpe = pt.Tokenizer.from_str(hf_sbpe.to_str())
        assert pt_sbpe.encode("cab") == hf_sbpe_r.encode("cab", add_special_tokens=False).ids == [3, 2]
        assert pt_sbpe.get_vocab_size(False) == hf_sbpe_r.get_vocab_size(False) == 4
        assert pt_sbpe.get_vocab_size(True) == hf_sbpe_r.get_vocab_size(True) == 4
        checks += 8

        # (d) Normalized `AddedToken("HELLO", special=False, normalized=True)` + ByteLevel `AddedToken("Ġ🚀")`
        hf_nkey = HFTokenizer(
            models.WordPiece(vocab={"[UNK]": 0, "world": 1}, unk_token="[UNK]")
        )
        hf_nkey.normalizer = normalizers.Lowercase()
        hf_nkey.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_nkey.add_tokens([AddedToken("HELLO", special=False, normalized=True)])
        hf_nkey_r = HFTokenizer.from_str(hf_nkey.to_str())
        nkey_ptok = td_p / "nkey.ptok"
        nkey_ptok.write_bytes(pt.Tokenizer.from_str(hf_nkey.to_str())._core.to_ptok_bytes())
        for pt_nk in (pt.Tokenizer.from_str(hf_nkey.to_str()), pt.Tokenizer.from_file(nkey_ptok)):
            assert pt_nk.id_to_token(2) == hf_nkey_r.id_to_token(2) == "hello"
            assert pt_nk.token_to_id("HELLO") == hf_nkey_r.token_to_id("HELLO") == 2
            assert pt_nk.token_to_id("hello") == hf_nkey_r.token_to_id("hello") is None
            assert pt_nk.decode([2]) == hf_nkey_r.decode([2], skip_special_tokens=False) == "hello"
            checks += 4

        hf_aon = HFTokenizer(models.BPE(vocab={"a": 0, "Ġ": 1}, merges=[]))
        hf_aon.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        hf_aon.decoder = decoders.ByteLevel()
        hf_aon.add_special_tokens([AddedToken("Ġx", special=True), AddedToken("Ġ🚀", special=True)])
        hf_aon_r = HFTokenizer.from_str(hf_aon.to_str())
        pt_aon = pt.Tokenizer.from_str(hf_aon.to_str())
        for tid in range(4):
            assert pt_aon.id_to_token(tid) == hf_aon_r.id_to_token(tid)
            assert pt_aon.decode([tid]) == hf_aon_r.decode([tid], skip_special_tokens=False)
            checks += 2
        for probe in ("a", "Ġ", "Ġx", " x", "Ġ🚀", " 🚀"):
            assert pt_aon.token_to_id(probe) == hf_aon_r.token_to_id(probe)
            checks += 1

        # (e) `0o777` & symlinked cache dir rejection + `from_pretrained` mutable-revision online revalidation
        if hasattr(os, "geteuid"):
            bad_777 = td_p / "world_writable"
            bad_777.mkdir()
            os.chmod(bad_777, 0o777)
            try:
                pt.Tokenizer.from_pretrained("org/model", cache_dir=bad_777, local_files_only=True)
                raise AssertionError("Expected PermissionError on 0o777 cache_dir")
            except PermissionError:
                pass

            sym_target = td_p / "sym_target"
            sym_target.mkdir(mode=0o700)
            sym_cache = td_p / "sym_cache"
            os.symlink(sym_target, sym_cache)
            try:
                pt.Tokenizer.from_pretrained("org/model", cache_dir=sym_cache, local_files_only=True)
                raise AssertionError("Expected PermissionError on symlinked cache_dir")
            except PermissionError:
                pass
            checks += 2

        # Mocked HTTP revalidation: stale local HF_HUB_CACHE `refs/main` must NOT mask online `"main"` update!
        fake_hf_hub = td_p / "fake_hf_hub"
        stale_sha = "1" * 40
        stale_snap = fake_hf_hub / "models--org--demo" / "snapshots" / stale_sha
        stale_refs = fake_hf_hub / "models--org--demo" / "refs"
        stale_snap.mkdir(parents=True)
        stale_refs.mkdir(parents=True)
        v1_tok = HFTokenizer(models.WordPiece(vocab={"[UNK]": 0, "old": 1}, unk_token="[UNK]"))
        v1_tok.pre_tokenizer = pre_tokenizers.Whitespace()
        v2_tok = HFTokenizer(models.WordPiece(vocab={"[UNK]": 0, "old": 1, "fresh": 2}, unk_token="[UNK]"))
        v2_tok.pre_tokenizer = pre_tokenizers.Whitespace()
        (stale_snap / "tokenizer.json").write_text(v1_tok.to_str(), encoding="utf-8")
        (stale_refs / "main").write_text(stale_sha + "\n", encoding="utf-8")

        hub_priv = td_p / "hub_priv"
        hub_priv.mkdir(mode=0o700)
        seen_if_none_match: list[str | None] = []
        http_calls = 0

        class _FakeResp:
            def __init__(self, body: bytes, etag: str) -> None:
                self._body = body
                self.headers = email.message.Message()
                self.headers["ETag"] = etag

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

        class _FakeOpener:
            def open(self, req: _ureq.Request, timeout: int = 30) -> _FakeResp:
                nonlocal http_calls
                _ = timeout
                http_calls += 1
                inm = req.get_header("If-none-match")
                seen_if_none_match.append(inm)
                if inm == '"etag-v2"':
                    raise _uerr.HTTPError(req.full_url, 304, "Not Modified", email.message.Message(), io.BytesIO(b""))
                return _FakeResp(v2_tok.to_str().encode("utf-8"), '"etag-v2"')

        old_hf_cache = os.environ.get("HF_HUB_CACHE")
        old_build_opener = _ureq.build_opener
        os.environ["HF_HUB_CACHE"] = str(fake_hf_hub)
        seen_urls: list[str] = []
        next_bad_body: bytes | None = None
        next_oversize_cl: str | None = None

        class _FakeOpenerR3:
            def open(self, req: _ureq.Request, timeout: int = 30) -> _FakeResp:
                nonlocal http_calls
                _ = timeout
                http_calls += 1
                seen_urls.append(req.full_url)
                inm = req.get_header("If-none-match")
                seen_if_none_match.append(inm)
                if next_oversize_cl is not None:
                    r = _FakeResp(b"{}", '"etag-big"')
                    r.headers["Content-Length"] = next_oversize_cl
                    return r
                if next_bad_body is not None:
                    return _FakeResp(next_bad_body, '"etag-corrupt"')
                if inm == '"etag-v2"':
                    raise _uerr.HTTPError(req.full_url, 304, "Not Modified", email.message.Message(), io.BytesIO(b""))
                return _FakeResp(v2_tok.to_str().encode("utf-8"), '"etag-v2"')

        _ureq.build_opener = lambda *_h: _FakeOpenerR3()  # type: ignore[assignment]
        try:
            # Offline before online fetch -> falls back to local HF_HUB_CACHE (`v1_tok`)
            t_off1 = pt.Tokenizer.from_pretrained("org/demo", cache_dir=hub_priv, local_files_only=True)
            assert t_off1.token_to_id("fresh") is None and http_calls == 0

            # Online mutable `revision="main"` -> fetches `v2_tok` despite stale local `refs/main`!
            t_on1 = pt.Tokenizer.from_pretrained("org/demo", cache_dir=hub_priv)
            assert t_on1.token_to_id("fresh") == 2 and http_calls == 1 and seen_if_none_match == [None]

            # Second online call -> sends `If-None-Match: "etag-v2"`, gets 304, serves `v2_tok`!
            t_on2 = pt.Tokenizer.from_pretrained("org/demo", cache_dir=hub_priv)
            assert t_on2.token_to_id("fresh") == 2 and http_calls == 2 and seen_if_none_match[-1] == '"etag-v2"'

            # Invalid HTTP 200 body MUST NOT overwrite the good cached `.meta` reference!
            next_bad_body = b"<html>502 Bad Gateway disguised as 200</html>"
            try:
                pt.Tokenizer.from_pretrained("org/demo", cache_dir=hub_priv)
                raise AssertionError("Expected ValueError on corrupt HTTP 200 tokenizer.json")
            except ValueError:
                pass
            finally:
                next_bad_body = None

            # Oversized Content-Length (> 256 MiB) MUST raise ValueError before writing cache!
            next_oversize_cl = str(300 * 1024 * 1024)
            try:
                pt.Tokenizer.from_pretrained("org/demo", cache_dir=hub_priv)
                raise AssertionError("Expected ValueError on >256 MiB Content-Length")
            except ValueError:
                pass
            finally:
                next_oversize_cl = None

            # Subsequent 304 and offline `local_files_only=True` still return last valid `v2_tok`!
            t_on3 = pt.Tokenizer.from_pretrained("org/demo", cache_dir=hub_priv)
            assert t_on3.token_to_id("fresh") == 2 and seen_if_none_match[-1] == '"etag-v2"'
            t_off2 = pt.Tokenizer.from_pretrained("org/demo", cache_dir=hub_priv, local_files_only=True)
            assert t_off2.token_to_id("fresh") == 2

            # Revision containing `/` (`feature/tokenizer`) MUST encode as single URL segment `feature%2Ftokenizer`
            t_slash = pt.Tokenizer.from_pretrained("org/demo", revision="feature/tokenizer", cache_dir=hub_priv)
            assert t_slash.token_to_id("fresh") == 2
            assert seen_urls[-1] == "https://huggingface.co/org/demo/resolve/feature%2Ftokenizer/tokenizer.json"

            # Immutable 40-hex commit SHA -> hits local `snapshots/<sha>` with ZERO extra HTTP calls!
            calls_before_imm = http_calls
            t_imm = pt.Tokenizer.from_pretrained("org/demo", revision=stale_sha, cache_dir=hub_priv)
            assert t_imm.token_to_id("old") == 1 and t_imm.token_to_id("fresh") is None and http_calls == calls_before_imm
            checks += 8
        finally:
            _ureq.build_opener = old_build_opener  # type: ignore[assignment]
            if old_hf_cache is None:
                os.environ.pop("HF_HUB_CACHE", None)
            else:
                os.environ["HF_HUB_CACHE"] = old_hf_cache

        # (f) Round-3 additions:
        #     - Non-sticky `0o777` parent directory with `0o700` leaf child rejected on POSIX
        #     - Windows SDDL & `FILE_ATTRIBUTE_REPARSE_POINT` unit verification
        #     - Shared `<0x41>` ByteFallback ID in BPE & Unigram + 2-stage AddedTokens + `token_to_id(b"[CLS]")`
        if hasattr(os, "geteuid"):
            untrusted_parent = td_p / "writable_nonsticky_parent"
            untrusted_parent.mkdir(mode=0o700)
            priv_leaf = untrusted_parent / "priv_leaf"
            priv_leaf.mkdir(mode=0o700)
            os.chmod(untrusted_parent, 0o777)  # non-sticky writable parent allows rename/swap!
            try:
                pt.Tokenizer.from_pretrained("org/model", cache_dir=priv_leaf, local_files_only=True)
                raise AssertionError("Expected PermissionError for 0o700 cache dir inside non-sticky 0o777 parent")
            except PermissionError:
                pass
            checks += 1

        my_sid = "S-1-5-21-1111-2222-3333-1001"
        ti_sid = "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"
        # Standard Windows `C:\` root SDDL (TrustedInstaller owner; Authenticated Users has `LC` on root + `OICIIO` inherit-only)
        win_c_root = f"O:{ti_sid}D:PAI(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;BU)(A;OICIIO;SDGXGWGR;;;AU)(A;;LC;;;AU)"
        win_local_app = f"O:{my_sid}D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{my_sid})"
        win_shared_users_mod = f"O:{my_sid}D:PAI(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;BU)(A;OICI;FA;;;{my_sid})"
        win_everyone_full = "O:WDD:PAI(A;OICI;FA;;;WD)"
        win_foreign_owner = "O:S-1-5-21-9999-1002D:PAI(A;OICI;FA;;;SY)"
        assert pt._verify_windows_sddl(win_c_root, my_sid, is_target=False) is True
        assert pt._verify_windows_sddl(win_c_root, my_sid, is_target=True) is False  # `LC` (`AD`) forbidden on target!
        assert pt._verify_windows_sddl(win_local_app, my_sid, is_target=True) is True
        assert pt._verify_windows_sddl(win_local_app, my_sid, is_target=False) is True
        assert pt._verify_windows_sddl(win_shared_users_mod, my_sid, is_target=True) is False
        assert pt._verify_windows_sddl(win_shared_users_mod, my_sid, is_target=False) is False
        assert pt._verify_windows_sddl(win_everyone_full, my_sid, is_target=False) is False
        assert pt._verify_windows_sddl(win_foreign_owner, my_sid, is_target=True) is False
        assert pt._verify_windows_sddl("O:SYD:NO_ACCESS_CONTROL", my_sid, is_target=True) is False

        class _FakeReparseStat:
            st_mode = 0o040700
            st_file_attributes = 0x410  # FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT

        assert pt._is_windows_reparse_point(_FakeReparseStat(), td_p) is True  # type: ignore[arg-type]
        checks += 10

        # Shared `<0x41>` ByteFallback ID in BPE & Unigram + 2-stage AddedToken + `token_to_id(bytes)`
        hf_bfs = HFTokenizer(
            models.BPE(
                vocab={"<unk>": 0, "<0x41>": 1, "b": 2},
                merges=[],
                unk_token="<unk>",
                byte_fallback=True,
            )
        )
        hf_bfs.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_bfs.decoder = decoders.ByteFallback()
        hf_bfs.add_tokens([AddedToken("<0x41>", special=False)])
        hf_bfs_r = HFTokenizer.from_str(hf_bfs.to_str())
        pt_bfs = pt.Tokenizer.from_str(hf_bfs.to_str())
        assert pt_bfs.encode("A b") == hf_bfs_r.encode("A b", add_special_tokens=False).ids == [1, 2]
        assert pt_bfs.decode([1, 2]) == hf_bfs_r.decode([1, 2], skip_special_tokens=False)
        assert pt_bfs.token_to_id(b"<0x41>") == 1

        hf_ubfs = HFTokenizer(
            models.Unigram([("<unk>", 0.0), ("<0x41>", -1.0), ("b", -1.0)], unk_id=0, byte_fallback=True)
        )
        hf_ubfs.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_ubfs.decoder = decoders.ByteFallback()
        hf_ubfs.add_tokens([AddedToken("<0x41>", special=False)])
        hf_ubfs_r = HFTokenizer.from_str(hf_ubfs.to_str())
        pt_ubfs = pt.Tokenizer.from_str(hf_ubfs.to_str())
        assert pt_ubfs.encode("A") == hf_ubfs_r.encode("A", add_special_tokens=False).ids == [1]
        assert pt_ubfs.decode([1]) == hf_ubfs_r.decode([1], skip_special_tokens=False) == "A"

        hf_2st = HFTokenizer(models.WordPiece(vocab={"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
        hf_2st.normalizer = normalizers.Lowercase()
        hf_2st.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_2st.add_tokens(
            [
                AddedToken("HELLO", special=False, normalized=True),
                AddedToken("hello", special=False, normalized=False),
            ]
        )
        hf_2st.add_special_tokens([AddedToken("[CLS]", special=True)])
        hf_2st_r = HFTokenizer.from_str(hf_2st.to_str())
        pt_2st = pt.Tokenizer.from_str(hf_2st.to_str())
        assert pt_2st.encode("HELLO hello") == hf_2st_r.encode("HELLO hello", add_special_tokens=False).ids == [2, 3]
        assert pt_2st.token_to_id("HELLO") == 2 and pt_2st.token_to_id("hello") == 3
        assert pt_2st.token_to_id(b"[CLS]") == 4 and pt_2st.token_to_id("[CLS]") == 4
        checks += 8

        # (g) Round-4 regressions:
        #     - AddedToken-only `<0xC3>` + `<0xA9>` ByteFallback UTF-8 run + `Lowercase` + `.ptok` reload
        #     - `symlink/..` lexical path rejection + macOS extended `chmod +a` ACL rejection
        #     - Contended `_acquire_hf_key_lock` fail-closed `TimeoutError`
        #     - Oversized (>64 KiB) HTTP 302 redirect body rejection
        hf_bfm = HFTokenizer(
            models.BPE(
                vocab={"<unk>": 0, "a": 1, "<0xC3>": 2},
                merges=[],
                unk_token="<unk>",
                byte_fallback=True,
            )
        )
        hf_bfm.normalizer = normalizers.Lowercase()
        hf_bfm.pre_tokenizer = pre_tokenizers.Whitespace()
        hf_bfm.decoder = decoders.ByteFallback()
        hf_bfm.add_tokens(
            [
                AddedToken("<0xC3>", special=False, normalized=True),
                AddedToken("<0xA9>", special=False, normalized=True),
            ]
        )
        hf_bfm_r = HFTokenizer.from_str(hf_bfm.to_str())
        bfm_ptok = td_p / "bfm_r4.ptok"
        bfm_ptok.write_bytes(pt.Tokenizer.from_str(hf_bfm.to_str())._core.to_ptok_bytes())
        for pt_bfm in (pt.Tokenizer.from_str(hf_bfm.to_str()), pt.Tokenizer.from_file(bfm_ptok)):
            assert pt_bfm.decode([2, 3]) == hf_bfm_r.decode([2, 3], skip_special_tokens=False) == "é"
            assert pt_bfm.decode([3]) == hf_bfm_r.decode([3], skip_special_tokens=False) == "\ufffd"
            checks += 2

        if hasattr(os, "geteuid"):
            # `symlink/..` uncollapsed traversal rejection
            real_sub = td_p / "real_a" / "real_b"
            real_sub.mkdir(parents=True, mode=0o700)
            os.chmod(td_p / "real_a", 0o700)
            user_sym = td_p / "user_sym"
            os.symlink(real_sub, user_sym)
            sneaky = pathlib.Path(f"{user_sym}/../priv_after_sym")
            assert pt._resolve_private_cache_dir(sneaky) is None
            checks += 1

            # macOS extended ACL (`chmod +a "everyone allow add_file,delete_child"`) rejection on `0o700` dir
            if sys.platform == "darwin":
                acl_dir = td_p / "macos_acl_dir"
                acl_dir.mkdir(mode=0o700)
                rc_acl = subprocess.run(
                    ["/bin/chmod", "+a", "everyone allow add_file,delete_child", str(acl_dir)],
                    capture_output=True,
                )
                if rc_acl.returncode == 0:
                    try:
                        assert pt._resolve_private_cache_dir(acl_dir) is None
                        checks += 1
                    finally:
                        subprocess.run(["/bin/chmod", "-N", str(acl_dir)], capture_output=True)

            # Cross-process exclusive lock contention -> fail-closed `TimeoutError` (never proceeds unlocked!)
            import fcntl

            contended_lock = td_p / "contended.lock"
            ext_fd = os.open(str(contended_lock), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with pt._acquire_hf_key_lock(contended_lock, "r4_contended_test", timeout_sec=0.12):
                        raise AssertionError("Expected TimeoutError when external process holds flock")
                except TimeoutError:
                    pass
                checks += 1
            finally:
                fcntl.flock(ext_fd, fcntl.LOCK_UN)
                os.close(ext_fd)

        # Oversized (> 64 KiB) HTTP 302 redirect body rejected by `_SafeHFRedirectHandler`
        redir_hdrs = email.message.Message()
        redir_hdrs["Location"] = "https://huggingface.co/org/demo/resolve/main/tokenizer.json"
        big_fp = io.BytesIO(b"X" * 100000)
        try:
            rh.http_error_302(orig_req, big_fp, 302, "Found", redir_hdrs)
            raise AssertionError("Expected URLError on >64 KiB redirect body")
        except _uerr.URLError:
            pass
        checks += 1

    print(f"[diff-oracle] Phase 4 HF (WordPiece/CLIP/NFC-NFKD/AddedToken) & drop-in tiktoken: {checks} checks passed (0 divergences)")
    return checks


def verify_hf_model_inference() -> int:
    """Check model-kind inference for `model` objects with and without `type` against HuggingFace `tokenizers`.

    Rows come from `verification/pict/hf_model_inference.tsv`. A file must never load as a model kind other than
    the one HuggingFace picks. Without `type`, a map vocabulary loads exactly when HuggingFace picks a supported kind.
    """
    import json

    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    kind_names = {"BPE": "BPE", "WordPiece": "WordPiece", "Unigram": "Unigram"}
    samples = ["abc ab zz", "ab", "c abab", ""]
    dict_vocab = {"[UNK]": 0, "ab": 1, "##c": 2, "a": 3, "b": 4, "c": 5, "##b": 6}
    list_vocab = [["[UNK]", 0.0], ["ab", -1.0], ["a", -2.0], ["b", -2.0], ["c", -2.5], ["\u2581", -1.5]]
    checks = 0
    with (ROOT / "verification" / "pict" / "hf_model_inference.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, "hf_model_inference.tsv is empty"
    for row in rows:
        items: list[tuple[str, object]] = []
        if row["model_type"] != "absent":
            items.append(("type", row["model_type"]))
        if row["unk_token"] != "absent":
            items.append(("unk_token", None if row["unk_token"] == "null" else "[UNK]"))
        if row["cont_prefix"] != "absent":
            items.append(("continuing_subword_prefix", None if row["cont_prefix"] == "null" else "##"))
        if row["max_chars"] == "present":
            items.append(("max_input_chars_per_word", 100))
        items.append(("vocab", dict_vocab if row["vocab_shape"] == "dict" else list_vocab))
        if row["vocab_shape"] == "list":
            items.append(("unk_id", 0))
        if row["merges"] != "absent":
            # With a continuing-subword prefix the right-hand side of a merge carries the prefix.
            right = "##b" if row["cont_prefix"] == "string" else "b"
            items.append(("merges", [] if row["merges"] == "empty" else [["a", right]]))
        if row["key_order"] == "reversed":
            items.reverse()
        spec = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": None,
            "decoder": None,
            "model": dict(items),
        }
        js = json.dumps(spec)
        try:
            hf = HFTokenizer.from_str(js)
            hf_kind: str | None = type(hf.model).__name__
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # HuggingFace reports some malformed models as a Rust panic
            hf, hf_kind = None, None
        try:
            ours = pt.Tokenizer.from_str(js)
            our_kind: str | None = {1: "BPE", 2: "Unigram", 3: "WordPiece"}[ours._enc._core.model_kind()]
        except ValueError:
            ours, our_kind = None, None
        if our_kind is not None and hf_kind is not None:
            assert our_kind == hf_kind, f"model kind {our_kind} != HuggingFace {hf_kind} for {row}"
        if row["model_type"] == "absent" and row["vocab_shape"] == "dict":
            assert our_kind == kind_names.get(hf_kind or ""), (
                f"untyped model: pulsetok {our_kind} vs HuggingFace {hf_kind} for {row}"
            )
        if ours is not None and hf is not None:
            for s in samples:
                assert ours.encode(s) == hf.encode(s, add_special_tokens=False).ids, f"token mismatch on {s!r} for {row}"
                checks += 1
        checks += 1
    print(f"[diff-oracle] HF model-kind inference (PICT {len(rows)} rows): {checks} checks passed (0 divergences)")
    return checks


def verify_bert_chunked_path() -> int:
    """Check the chunk-by-chunk BERT encoder and its raw-text cache against HuggingFace `tokenizers`.

    Rows come from `verification/pict/bert_chunked_path.tsv`. Each row fixes a normalizer, what the chunks contain,
    how long they are, what separates them, the cache state, and the entry point.
    """
    import json

    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    def bert_normalizer(clean: bool, chinese: bool, strip: bool | None, lower: bool) -> dict[str, object]:
        return {
            "type": "BertNormalizer",
            "clean_text": clean,
            "handle_chinese_chars": chinese,
            "strip_accents": strip,
            "lowercase": lower,
        }

    normalizers: dict[str, dict[str, object]] = {
        "uncased": bert_normalizer(True, True, None, True),
        "cased": bert_normalizer(True, True, False, False),
        "lower_only": bert_normalizer(False, False, False, True),
        "strip_only": bert_normalizer(True, False, True, False),
        # Steps outside BertNormalizer order: pulsetok must not split such text into chunks.
        "sequence_out_of_order": {
            "type": "Sequence",
            "normalizers": [{"type": "NFD"}, {"type": "Lowercase"}, {"type": "StripAccents"}],
        },
    }
    contents = {
        "ascii_lower": "unaffablethequickbrownzz",
        "ascii_mixed_case": "UnAffAbleTheQuickZZ",
        "digits": "9019283746",
        "latin_accent": "éÉàİßé",
        "cjk": "中文豈",
        "hangul": "한글",
        "emoji": "\U0001f680✨",
        "control_char": "a\x01b\x7fc\x0bd",
    }
    byte_ranges = {
        "one_char": (1, 4),
        "le8": (2, 8),
        "9to16": (9, 16),
        "17to32": (17, 32),
        "33to128": (33, 128),
        "gt128": (129, 160),
    }
    separators = {"space": " ", "punct": ",", "newline_tab": "\n\t", "none": ""}

    words = ["un", "##aff", "##able", "the", "quick", "##ick", "brown", "ab", "##cd", "A", "##B", "Un", "##Aff"]
    words += [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["##" + chr(c) for c in range(ord("a"), ord("z") + 1)]
    words += [str(d) for d in range(10)] + ["##" + str(d) for d in range(10)] + ["90", "##19"]
    words += ["é", "##é", "É", "à", "ß", "##ß", "##̇", "##́", "é"]
    words += ["中", "文", "豈", "한", "##글", "\U0001f680", ",", "!", "."]
    vocab = {"[UNK]": 0}
    for w in words:
        vocab.setdefault(w, len(vocab))

    def make_chunk(unit: str, lo: int, hi: int, shift: int) -> str:
        """Cycle through `unit`, starting `shift` characters in, until the chunk is `lo`..`hi` bytes long."""
        if lo == 1:
            return unit[shift % len(unit)]
        out = ""
        i = shift
        while len(out.encode("utf-8")) < lo:
            nxt = unit[i % len(unit)]
            if len((out + nxt).encode("utf-8")) > hi:
                break
            out += nxt
            i += 1
        return out

    checks = 0
    with (ROOT / "verification" / "pict" / "bert_chunked_path.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, "bert_chunked_path.tsv is empty"
    for row in rows:
        spec = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [{
                "id": 0, "content": "[UNK]", "single_word": False, "lstrip": False, "rstrip": False,
                "normalized": False, "special": True,
            }],
            "normalizer": normalizers[row["normalizer"]],
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "post_processor": None,
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": False},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": vocab,
            },
        }
        js = json.dumps(spec)
        hf = HFTokenizer.from_str(js)
        ours = pt.Tokenizer.from_str(js)
        core = ours._core
        lo, hi = byte_ranges[row["chunk_bytes"]]
        unit = contents[row["content"]]
        sep = separators[row["separator"]]
        line = sep.join(make_chunk(unit, lo, hi, shift) for shift in range(4)) + " "
        # The parallel entry point only splits inputs of at least 64 KiB.
        text = line * (70000 // len(line.encode("utf-8")) + 1) if row["api"] == "parallel" else line * 3
        want = hf.encode(text, add_special_tokens=False).ids

        if row["cache"] != "cold":
            assert core.encode_ordinary(text) == want, f"first encode mismatch for {row}"
            checks += 1
        if row["cache"] == "after_clear":
            core.encode_ordinary_cold("a b")
        if row["api"] == "list":
            got = core.encode_ordinary(text)
        elif row["api"] == "count":
            got = want if core.encode_to_buffer(text) == len(want) else None
        elif row["api"] == "special_aware":
            got = ours.encode(text)
        else:
            got = core.encode_ordinary_parallel(text, 4)
        assert got == want, f"token mismatch for {row}"
        assert core.encode_ordinary(text) == want, f"encode after {row['api']} mismatch for {row}"
        checks += 2
    print(f"[diff-oracle] BERT chunked path (PICT {len(rows)} rows): {checks} checks passed (0 divergences)")
    return checks


def verify_span_prefix_rules() -> int:
    """Check prefix rules at special and added-token boundaries against HuggingFace `tokenizers`.

    Rows come from `verification/pict/span_prefix.tsv`. HuggingFace applies a `Prepend` normalizer to every
    segment that a special or non-normalized added token splits off, ByteLevel `add_prefix_space` and Metaspace
    `always` to every pre-tokenizer split, and Metaspace `first` only at offset 0 of the input.
    """
    import json

    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    def added(i: int, content: str, special: bool, normalized: bool) -> dict[str, object]:
        return {"id": i, "content": content, "single_word": False, "lstrip": False, "rstrip": False,
                "normalized": normalized, "special": special}

    meta_vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2, "XQ": 3, "ZQ": 4}
    for piece in ["▁", "a", "b", "c", "\n", "▁a", "▁b", "▁▁", "ab", "▁ab", "bc"]:
        meta_vocab.setdefault(piece, len(meta_vocab))
    meta_merges = ["▁ a", "▁ b", "▁ ▁", "a b", "▁ ab", "b c"]
    bl_vocab = {chr(c): c - 33 for c in range(33, 127)}
    for extra in ["Ġ", "Ċ", "Ġa", "Ġb", "ab", "Ġab"]:
        bl_vocab.setdefault(extra, len(bl_vocab))
    bl_vocab.update({"<s>": 1000, "</s>": 1001, "XQ": 1002, "ZQ": 1003})
    bl_merges = ["Ġ a", "Ġ b", "a b", "Ġ ab"]

    def spec_for(rule: str) -> dict[str, object]:
        if rule.startswith("bytelevel"):
            model = {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                     "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                     "vocab": bl_vocab, "merges": bl_merges}
            pre = {"type": "ByteLevel", "add_prefix_space": rule == "bytelevel_prefix", "trim_offsets": True,
                   "use_regex": True}
            normalizer = None
            decoder = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}
            ids = (1000, 1001, 1002, 1003)
        else:
            model = {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                     "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": False,
                     "vocab": meta_vocab, "merges": meta_merges}
            decoder = None
            if rule == "prepend_normalizer":
                normalizer = {"type": "Sequence", "normalizers": [
                    {"type": "Prepend", "prepend": "▁"},
                    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]}
                pre = None
            else:
                normalizer = None
                pre = {"type": "Metaspace", "replacement": "▁", "split": False,
                       "prepend_scheme": rule.split("_", 1)[1]}
            ids = (1, 2, 3, 4)
        return {"version": "1.0", "truncation": None, "padding": None,
                "added_tokens": [added(ids[0], "<s>", True, False), added(ids[1], "</s>", True, False),
                                 added(ids[2], "XQ", False, False), added(ids[3], "ZQ", False, True)],
                "normalizer": normalizer, "pre_tokenizer": pre, "post_processor": None, "decoder": decoder,
                "model": model}

    marks = {"special": "<s>", "nonspecial_raw": "XQ", "nonspecial_normalized": "ZQ", "two_specials": "</s><s>",
             "none": ""}
    tails = {"letter": "ab", "space": " ab", "two_spaces": "  ab", "newline": "\nab", "nothing": ""}
    checks = 0
    with (ROOT / "verification" / "pict" / "span_prefix.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, "span_prefix.tsv is empty"
    for row in rows:
        js = json.dumps(spec_for(row["prefix_rule"]))
        hf = HFTokenizer.from_str(js)
        ours = pt.Tokenizer.from_str(js)
        mark, tail = marks[row["boundary"]], tails[row["after_boundary"]]
        text = {"start": mark + tail + " b", "middle": "a b" + mark + tail, "end": "ab " + tail + mark}[row["position"]]
        if row["api"] == "parallel":
            # Long enough to be split across threads; every thread after the first starts inside a split.
            text = (text + " ab\n") * 20000
        want = hf.encode(text, add_special_tokens=False).ids
        if row["api"] == "encode_batch":
            got = ours.encode_batch([text, text], num_threads=2)
            assert got == [want, want], f"encode_batch mismatch for {row}: {got[0][:20]} vs {want[:20]}"
        elif row["api"] == "parallel":
            got = ours._enc._core.encode_ordinary_parallel(text, 4) if row["boundary"] == "none" else ours.encode(text)
            assert got == want, f"parallel mismatch for {row}"
        else:
            got = ours.encode(text)
            assert got == want, f"mismatch for {row}: {text!r} -> {got} vs HuggingFace {want}"
        checks += 1
    print(f"[diff-oracle] prefix rules at token boundaries (PICT {len(rows)} rows): {checks} checks passed (0 divergences)")
    return checks


def verify_id_token_mapping() -> int:
    """Check `id_to_token` and `token_to_id` for every ID of every test model against HuggingFace `tokenizers`."""
    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    checks = 0
    for name, js in build_hf_test_models():
        try:
            ours = pt.Tokenizer.from_str(js)
        except ValueError:
            continue
        hf = HFTokenizer.from_str(js)
        for i in range(hf.get_vocab_size(with_added_tokens=True)):
            want = hf.id_to_token(i)
            assert ours.id_to_token(i) == want, f"{name}: id_to_token({i}) = {ours.id_to_token(i)!r}, HuggingFace {want!r}"
            if want is not None:
                assert ours.token_to_id(want) == hf.token_to_id(want), f"{name}: token_to_id({want!r})"
            checks += 1
    print(f"[diff-oracle] id_to_token / token_to_id over every ID of the HF test models: {checks} checks passed (0 divergences)")
    return checks


def verify_decoder_edge_configs() -> int:
    """Decode with no decoder, with an empty WordPiece prefix, and reject one-sided ByteLevel, as HuggingFace does."""
    import json

    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    def spec(model: dict[str, object], decoder: object, pre: object = None, added: list[object] | None = None) -> str:
        return json.dumps({"version": "1.0", "truncation": None, "padding": None, "added_tokens": added or [],
                           "normalizer": None, "pre_tokenizer": pre, "post_processor": None, "decoder": decoder,
                           "model": model})

    unk = {"id": 0, "content": "[UNK]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
           "special": True}
    models = [
        ("bpe-null", spec({"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                           "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                           "vocab": {"a": 0, "b": 1, "ab": 2, "<0x41>": 3}, "merges": ["a b"]}, None)),
        ("unigram-null", spec({"type": "Unigram", "unk_id": 0, "byte_fallback": False,
                               "vocab": [["<unk>", 0.0], ["▁a", -1.0], ["b", -1.5], ["▁", -2.0]]}, None,
                              {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True})),
        ("wordpiece-null", spec({"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                                 "max_input_chars_per_word": 100, "vocab": {"[UNK]": 0, "a": 1, "##b": 2, "b": 3}},
                                None, {"type": "BertPreTokenizer"}, [unk])),
        ("wordpiece-empty-prefix", spec({"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "",
                                         "max_input_chars_per_word": 100, "vocab": {"[UNK]": 0, "a": 1, "b": 2}},
                                        {"type": "WordPiece", "prefix": "", "cleanup": False},
                                        {"type": "BertPreTokenizer"}, [unk])),
    ]
    rng = random.Random(20261209)
    checks = 0
    for name, js in models:
        hf = HFTokenizer.from_str(js)
        ours = pt.Tokenizer.from_str(js)
        n_ids = hf.get_vocab_size(with_added_tokens=True)
        seqs = [[], [0], [1, 2], [2, 1, 0]] + [[rng.randrange(n_ids) for _ in range(rng.randint(1, 6))] for _ in range(200)]
        for ids in seqs:
            want = hf.decode(ids, skip_special_tokens=False)
            got = ours.decode(ids, skip_special_tokens=False)
            assert got == want, f"{name}: decode({ids}) = {got!r}, HuggingFace {want!r}"
            checks += 1
    bl_model = {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                "vocab": {"a": 0, "b": 1, "Ġ": 2}, "merges": []}
    for decoder, pre in [({"type": "ByteLevel"}, None), (None, {"type": "ByteLevel", "add_prefix_space": False})]:
        try:
            pt.Tokenizer.from_str(spec(bl_model, decoder, pre))
        except ValueError:
            checks += 1
        else:
            raise AssertionError(f"one-sided ByteLevel was accepted: decoder={decoder} pre={pre}")
    print(f"[diff-oracle] decoder edge configurations: {checks} checks passed (0 divergences)")
    return checks


def verify_hf_adapter_defaults() -> int:
    """`as_hf()` must behave like `tokenizers.Tokenizer` when called with default arguments."""
    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    checks = 0
    for name, js in build_hf_test_models():
        try:
            adapter = pt.Tokenizer.from_str(js).as_hf()
        except ValueError:
            continue
        hf = HFTokenizer.from_str(js)
        for text in ["hello world", "a b c", "<|im_start|>hi<|im_end|>", "<s>x</s>", "[CLS] a [SEP]"]:
            try:
                want = hf.encode(text).ids
            except Exception:
                continue
            try:
                got = adapter.encode(text).ids
            except ValueError:
                continue  # an unsupported post_processor is refused rather than guessed
            assert got == want, f"{name}: as_hf().encode({text!r})"
            assert adapter.decode(got) == hf.decode(want), f"{name}: as_hf().decode default for {text!r}"
            assert adapter.decode_batch([got, got]) == hf.decode_batch([want, want]), f"{name}: decode_batch default"
            checks += 3
    print(f"[diff-oracle] as_hf() default arguments: {checks} checks passed (0 divergences)")
    return checks


def _review_specs() -> dict[str, str]:
    """Small `tokenizer.json` models for the review of 0e08e64 (docs.local/reviews/2026-12-10-review-0e08e64.md)."""
    import json

    def spec(model: dict[str, object], *, normalizer: object = None, pre: object = None, post: object = None,
             decoder: object = None, added: list[object] | None = None) -> str:
        return json.dumps({"version": "1.0", "truncation": None, "padding": None, "added_tokens": added or [],
                           "normalizer": normalizer, "pre_tokenizer": pre, "post_processor": post,
                           "decoder": decoder, "model": model})

    def special(tid: int, content: str) -> dict[str, object]:
        return {"id": tid, "content": content, "single_word": False, "lstrip": False, "rstrip": False,
                "normalized": False, "special": True}

    wp = {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
          "max_input_chars_per_word": 100,
          "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4, "##s": 5}}
    bpe_meta = {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                "vocab": {"a": 0, "▁": 1, "▁a": 2}, "merges": ["▁ a"]}
    meta_first = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": True}
    wp_bl = {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
             "max_input_chars_per_word": 100, "vocab": {"[UNK]": 0, "Ã": 1, "##©": 2}}
    bl = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    return {
        "bert-pair": spec(wp, pre={"type": "Whitespace"},
                          post={"type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1]},
                          decoder={"type": "WordPiece", "prefix": "##", "cleanup": True},
                          added=[special(0, "[UNK]"), special(1, "[CLS]"), special(2, "[SEP]")]),
        "strip-metaspace-first": spec(bpe_meta, normalizer={"type": "Strip", "strip_left": True, "strip_right": True},
                                      pre=meta_first, decoder=meta_first),
        "rstrip-metaspace-first": spec(bpe_meta, normalizer={"type": "Strip", "strip_left": False, "strip_right": True},
                                       pre=meta_first, decoder=meta_first),
        "bytelevel-wordpiece": spec(wp_bl, pre=bl, decoder=bl, added=[special(0, "[UNK]")]),
    }


def verify_hf_adapter_signature() -> int:
    """`as_hf()` takes HuggingFace's positional order: `encode(sequence, pair, is_pretokenized, add_special_tokens)`
    and `encode_batch(input, is_pretokenized, add_special_tokens)`. A pair or pre-tokenized input is refused with
    `NotImplementedError` instead of being read as `add_special_tokens`."""
    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    js = _review_specs()["bert-pair"]
    hf = HFTokenizer.from_str(js)
    adapter = pt.Tokenizer.from_str(js).as_hf()
    checks = 0
    assert adapter.encode("hello", None).ids == hf.encode("hello", None).ids == [1, 3, 2]
    assert adapter.encode("hello", None, False).ids == hf.encode("hello", None, False).ids
    assert adapter.encode("hello", None, False, False).ids == hf.encode("hello", None, False, False).ids == [3]
    assert adapter.encode("hello", add_special_tokens=False).ids == [3]
    assert [e.ids for e in adapter.encode_batch(["hello", "world"], False)] == \
        [e.ids for e in hf.encode_batch(["hello", "world"], False)]
    assert [e.ids for e in adapter.encode_batch(["hello"], False, False)] == [[3]]
    assert [e.ids for e in adapter.encode_batch(["hello", "world"])] == \
        [e.ids for e in hf.encode_batch(["hello", "world"])]
    checks += 7
    refused = [
        (lambda: adapter.encode("hello", "world"), "sequence pairs"),
        (lambda: adapter.encode("hello", pair="world"), "sequence pairs"),
        (lambda: adapter.encode("hello", ""), "sequence pairs"),
        (lambda: adapter.encode(["hello"], is_pretokenized=True), "is_pretokenized"),
        (lambda: adapter.encode("hello", None, True), "is_pretokenized"),
        (lambda: adapter.encode_batch([("hello", "world")]), "sequence pairs"),
        (lambda: adapter.encode_batch([["hello", "world"]]), "sequence pairs"),
        (lambda: adapter.encode_batch(["hello"], True), "is_pretokenized"),
    ]
    for call, reason in refused:
        try:
            call()
        except NotImplementedError as e:
            # The message names what is unsupported, so a caller can tell a pair from pre-tokenized input.
            assert reason in str(e), str(e)
            checks += 1
        else:
            raise AssertionError("as_hf() accepted a pair or pre-tokenized input")
    for bad in (b"hello", 3, None):
        try:
            adapter.encode(bad)  # type: ignore[arg-type]
        except TypeError:
            checks += 1
        else:
            raise AssertionError(f"as_hf().encode accepted {bad!r}")
    print(f"[diff-oracle] as_hf() positional arguments and pair refusal: {checks} checks passed (0 divergences)")
    return checks


def verify_hf_decode_with_offsets_refused() -> int:
    """A HuggingFace decoder can change the text (WordPiece joins words with spaces and drops `##`), so the
    `as_tiktoken()` view refuses `decode_with_offsets` rather than returning a string that `decode` disagrees with."""
    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    checks = 0
    for name, js in [("bert-pair", _review_specs()["bert-pair"]), *build_hf_test_models()]:
        try:
            enc = pt.Tokenizer.from_str(js).as_tiktoken()
        except ValueError:
            continue
        for ids in ([3, 4], [3, 5], [], [0]):
            try:
                enc.decode_with_offsets(ids)
            except NotImplementedError as e:
                assert "decode_with_offsets" in str(e), str(e)
                checks += 1
            else:
                raise AssertionError(f"{name}: decode_with_offsets({ids}) was not refused")
    enc = pt.Tokenizer.from_str(_review_specs()["bert-pair"]).as_tiktoken()
    assert enc.decode([3, 4]) == "hello world" and enc.decode([3, 5]) == "hellos"
    checks += 2
    print(f"[diff-oracle] decode_with_offsets refused for HF decoders: {checks} checks passed (0 divergences)")
    return checks


def verify_hf_component_combinations() -> int:
    """Strip + Metaspace(prepend_scheme="first") and ByteLevel + WordPiece, against HuggingFace `tokenizers`:
    same IDs on every short input over a small alphabet, or a `ValueError` at load time."""
    import itertools

    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    alphabets = {
        "strip-metaspace-first": " a\t",
        "rstrip-metaspace-first": " a\t",
        "bytelevel-wordpiece": "é aÃ©",
    }
    specs = _review_specs()
    checks = 0
    for name, alphabet in alphabets.items():
        hf = HFTokenizer.from_str(specs[name])
        ours = pt.Tokenizer.from_str(specs[name])
        for n in range(0, 5):
            for chars in itertools.product(alphabet, repeat=n):
                text = "".join(chars)
                want = hf.encode(text, add_special_tokens=False).ids
                got = ours.encode(text)
                assert got == want, f"{name}: encode({text!r}) = {got}, HuggingFace {want}"
                checks += 1
    print(f"[diff-oracle] HF component combinations (Strip + Metaspace first, ByteLevel + WordPiece): {checks} checks passed (0 divergences)")
    return checks


def verify_metaspace_origin() -> int:
    """Metaspace `prepend_scheme` after normalizers that may delete the first character, against HuggingFace.

    Rows come from `verification/pict/metaspace_origin.tsv`. HuggingFace prepends for `first` only when the
    normalized text still starts at offset 0 of the input, so a leading character that Strip, StripAccents, or
    BertNormalizer's clean_text deletes turns the prefix off. A model pulsetok refuses at load time is allowed,
    but the default rows must load.
    """
    import json

    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    normalizers: dict[str, object] = {
        "none": None,
        "strip_left": {"type": "Strip", "strip_left": True, "strip_right": False},
        "strip_both": {"type": "Strip", "strip_left": True, "strip_right": True},
        "strip_right": {"type": "Strip", "strip_left": False, "strip_right": True},
        "nfkd_strip_left": {"type": "Sequence", "normalizers": [
            {"type": "NFKD"}, {"type": "Strip", "strip_left": True, "strip_right": False}]},
        "nfd_strip_accents": {"type": "Sequence", "normalizers": [{"type": "NFD"}, {"type": "StripAccents"}]},
        "bert_clean": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": False,
                       "strip_accents": False, "lowercase": False},
        "bert_lower": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
                       "strip_accents": None, "lowercase": True},
        "ws_collapse": {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "},
        "lowercase": {"type": "Lowercase"},
    }
    leads = {"letter": "A", "space": " ", "two_spaces": "  ", "tab": "\t", "nbsp": " ", "control": "\x01",
             "combining": "́", "diaeresis": "¨", "meta": "▁", "special": "[S]"}
    rests = {"letter": "a", "space_letter": " a", "nothing": ""}
    chars = ["a", "A", "▁", "\t", " ", "\x01", "́", "̈", "¨", " "]
    vocab = {"<unk>": 0, "[S]": 1}
    for ch in chars:
        vocab[ch] = len(vocab)
    vocab["▁a"] = len(vocab)
    vocab["▁A"] = len(vocab)
    model = {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
             "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
             "vocab": vocab, "merges": ["▁ a", "▁ A"]}
    added = [{"id": tid, "content": c, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": True} for c, tid in (("<unk>", 0), ("[S]", 1))]
    with (ROOT / "verification" / "pict" / "metaspace_origin.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    checks = 0
    refused = 0
    for row in rows:
        meta = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": row["prepend_scheme"],
                "split": row["split"] == "true"}
        js = json.dumps({"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
                         "normalizer": normalizers[row["normalizer"]], "pre_tokenizer": meta,
                         "post_processor": None, "decoder": meta, "model": model})
        try:
            ours = pt.Tokenizer.from_str(js)
        except ValueError:
            assert row["normalizer"] not in ("none", "strip_both", "strip_left"), f"refused {row}"
            refused += 1
            continue
        hf = HFTokenizer.from_str(js)
        lead = leads[row["lead"]]
        texts = [lead + rests[row["rest"]], lead + rests[row["rest"]] + lead, "a" + lead + rests[row["rest"]]]
        for text in texts:
            want = hf.encode(text, add_special_tokens=False).ids
            if row["api"] == "encode":
                got = ours.encode(text)
            else:
                got = ours.encode_batch([text, text], num_threads=2)[1]
            assert got == want, f"{row}: encode({text!r}) = {got}, HuggingFace {want}"
            checks += 1
    print(f"[diff-oracle] Metaspace prefix after normalizers ({len(rows)} PICT rows, {refused} refused at load): {checks} checks passed (0 divergences)")
    return checks


def verify_bytelevel_wordpiece() -> int:
    """WordPiece over ByteLevel characters, against HuggingFace. Rows come from
    `verification/pict/bytelevel_wordpiece.tsv`. The model sees one character per input byte, so a multi-byte
    UTF-8 character splits into `##` pieces and `max_input_chars_per_word` counts bytes."""
    import json

    from tokenizers import Tokenizer as HFTokenizer

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    b2u = _gpt2_bytes_to_unicode()
    texts = {
        "ascii": ["hello world", "hi", "abcdefgh"],
        "two_byte": ["é", "café üñ", "ééé"],
        "three_byte": ["あ", "日本語", "aあb"],
        "four_byte": ["\U0001f600", "x\U0001f600y", "\U0001f600\U0001f601"],
        "mixed": ["hé あ\U0001f600!", "caféあ", " é x"],
    }
    with (ROOT / "verification" / "pict" / "bytelevel_wordpiece.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    checks = 0
    for row in rows:
        vocab = {"[UNK]": 0}
        if row["coverage"] == "full":
            for b in range(256):
                vocab.setdefault(b2u[b], len(vocab))
                vocab.setdefault("##" + b2u[b], len(vocab))
        else:
            for ch in "abcdehilorwx":
                vocab.setdefault(ch, len(vocab))
                vocab.setdefault("##" + ch, len(vocab))
        for word in ("hello", "world", "caf", "Ġx"):
            vocab.setdefault(word, len(vocab))
        for ch in "éあ\U0001f600":
            enc = "".join(b2u[b] for b in ch.encode())
            vocab.setdefault(enc[0], len(vocab))
            vocab.setdefault("##" + enc[1:], len(vocab))
        bl = {"type": "ByteLevel", "add_prefix_space": row["add_prefix_space"] == "true", "trim_offsets": True,
              "use_regex": row["use_regex"] == "true"}
        js = json.dumps({"version": "1.0", "truncation": None, "padding": None,
                         "added_tokens": [{"id": 0, "content": "[UNK]", "single_word": False, "lstrip": False,
                                           "rstrip": False, "normalized": False, "special": True}],
                         "normalizer": None, "pre_tokenizer": bl, "post_processor": None, "decoder": bl,
                         "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                                   "max_input_chars_per_word": 3 if row["max_chars"] == "small" else 100,
                                   "vocab": vocab}})
        hf = HFTokenizer.from_str(js)
        ours = pt.Tokenizer.from_str(js)
        for text in texts[row["script"]]:
            want = hf.encode(text, add_special_tokens=False).ids
            if row["api"] == "encode":
                got = ours.encode(text)
            else:
                got = ours.encode_batch([text, text], num_threads=2)[0]
            assert got == want, f"{row}: encode({text!r}) = {got}, HuggingFace {want}"
            assert ours.decode(got, skip_special_tokens=False) == hf.decode(want, skip_special_tokens=False), f"{row}: decode({want})"
            checks += 2
    print(f"[diff-oracle] WordPiece over ByteLevel ({len(rows)} PICT rows): {checks} checks passed (0 divergences)")
    return checks


def _bpe_last_merge(ranks: dict[bytes, int], token: bytes) -> tuple[bytes, bytes] | None:
    parts = [bytes([c]) for c in token]
    last = None
    while len(parts) > 1:
        best = None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            return None
        i = best[1]
        last = (parts[i], parts[i + 1])
        parts[i:i + 2] = [parts[i] + parts[i + 1]]
    return last


def verify_custom_bpe_rank_orders() -> int:
    """Custom `mergeable_ranks` over 2..3 letters with random extra tokens and random rank orders, including
    tokens ranked below the parts of their last merge (the review's `abba` 257 below `abb` 259). Letters alone
    take the ASCII path, and a trailing or surrounding `é` takes the backtracking path; both must equal tiktoken."""
    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    ranks = {bytes([i]): i for i in range(256)}
    ranks.update({b"bb": 256, b"abba": 257, b"ab": 258, b"abb": 259})
    kw = dict(pat_str=pt._CL100K_PAT_STR, mergeable_ranks=ranks, special_tokens={})
    assert pt.Encoding("review", **kw).encode_ordinary("abbabé") == \
        tiktoken.Encoding("review", **kw).encode_ordinary("abbabé") == [259, 258, 195, 169]
    checks = 1
    rng = random.Random(20261210)
    inverted_vocabs = 0
    for _ in range(300):
        alpha = "abc"[: rng.randint(2, 3)]
        extra: set[bytes] = set()
        want_n = rng.randint(3, 10)
        while len(extra) < want_n:
            extra.add("".join(rng.choice(alpha) for _ in range(rng.randint(2, 5))).encode())
        toks = sorted(extra)
        rng.shuffle(toks)
        if rng.random() < 0.5:
            toks.sort(key=len)
        ranks = {bytes([i]): i for i in range(256)}
        for k, t in enumerate(toks):
            ranks[t] = 256 + k
        inverted_vocabs += any(
            (m := _bpe_last_merge(ranks, t)) is not None and max(ranks[m[0]], ranks[m[1]]) > r
            for t, r in ranks.items() if len(t) > 1
        )
        kw = dict(pat_str=pt._CL100K_PAT_STR, mergeable_ranks=ranks, special_tokens={})
        ref = tiktoken.Encoding("rank-order", **kw)
        got = pt.Encoding("rank-order", **kw)
        for _ in range(30):
            s = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 12)))
            for text in (s, s + "é", "é" + s + "é", s + "é" + s):
                assert got.encode_ordinary(text) == ref.encode_ordinary(text), f"{ranks} {text!r}"
                checks += 1
    assert inverted_vocabs >= 20, inverted_vocabs
    print(f"[diff-oracle] custom BPE rank orders ({inverted_vocabs} of 300 vocabularies rank a token below a part): {checks} checks passed (0 divergences)")
    return checks


def verify_pickle_and_special_overlap() -> int:
    """Pickle and deepcopy keep behavior; custom special tokens that overlap at a prefix are refused."""
    import copy
    import pickle

    import tiktoken

    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    checks = 0
    texts = ["hello <x> world", "日本語 test 123", "", "<x><y>", "a  b\n\nc"]
    kw = dict(name="custom", pat_str=pt._CL100K_PAT_STR, mergeable_ranks={bytes([i]): i for i in range(256)},
              special_tokens={"<x>": 256, "<y>": 257, "x>": 258})
    encodings = [pt.Encoding(**kw), pt.get_encoding("cl100k_base")]
    reference = [tiktoken.Encoding(**kw), tiktoken.get_encoding("cl100k_base")]
    for enc, ref in zip(encodings, reference):
        for clone in (pickle.loads(pickle.dumps(enc)), copy.deepcopy(enc)):
            for t in texts:
                want = ref.encode(t, allowed_special="all")
                assert clone.encode(t, allowed_special="all") == want, f"{enc.name}: clone encode {t!r}"
                assert clone.decode(want) == ref.decode(want)
                checks += 2
            assert clone.n_vocab == enc.n_vocab and clone.special_tokens_set == enc.special_tokens_set
    for name, js in build_hf_test_models():
        try:
            tok = pt.Tokenizer.from_str(js)
        except ValueError:
            continue
        clone = pickle.loads(pickle.dumps(tok))
        for t in texts:
            ids = tok.encode(t)
            assert clone.encode(t) == ids and clone.decode(ids) == tok.decode(ids), f"{name}: pickled Tokenizer"
            checks += 1
    for specials in ({"a": 256, "ab": 257}, {"<|x|>": 256, "<|x|>y": 257, "z": 258}):
        bad = dict(kw, special_tokens=specials)
        try:
            pt.Encoding(**bad)
        except ValueError:
            checks += 1
        else:
            raise AssertionError(f"prefix-overlapping special tokens were accepted: {specials}")
    print(f"[diff-oracle] pickle/deepcopy round trips and overlapping special tokens: {checks} checks passed (0 divergences)")
    return checks


_NONSPACE_ALPHABETS: dict[str, list[str]] = {
    "ascii": [chr(c) for c in range(0x21, 0x7F)],
    "cyrillic": [chr(c) for c in range(0x0410, 0x0450)],
    "kana_kanji": [chr(c) for c in range(0x3041, 0x3097)] + [chr(c) for c in range(0x30A1, 0x30FB)]
    + [chr(c) for c in range(0x4E00, 0x4E00 + 3000)] + list("、。「」・ー！？"),
    "hangul": [chr(c) for c in range(0xAC00, 0xAC00 + 2000)],
    "thai": [chr(c) for c in range(0x0E01, 0x0E3B)] + [chr(c) for c in range(0x0E40, 0x0E4F)],
    "emoji": [chr(c) for c in range(0x1F300, 0x1F650)] + ["‍", "️"],
}
_NONSPACE_ALPHABETS["mixed"] = [c for k in ("ascii", "cyrillic", "kana_kanji", "hangul", "thai", "emoji")
                                for c in _NONSPACE_ALPHABETS[k]]
_NONSPACE_LENGTHS = {"short_3_16": (3, 16), "medium_17_64": (17, 64), "long_65_128": (65, 128),
                     "xlong_129_4000": (129, 4000)}


def _nonspace_text(rng: random.Random, script: str, length: str, repetition: str) -> str:
    """Text without spaces in one PICT cell: `script` characters, UTF-8 length in the `length` range."""
    lo, hi = _NONSPACE_LENGTHS[length]
    target = rng.randint(lo, hi)
    if script == "combining":
        base = _NONSPACE_ALPHABETS["mixed"]

        def draw() -> str:
            return rng.choice(base) + "".join(chr(rng.randint(0x0300, 0x036F)) for _ in range(rng.randint(1, 3)))
    else:
        alphabet = _NONSPACE_ALPHABETS[script]

        def draw() -> str:
            return rng.choice(alphabet)
    unit = ""
    if repetition == "one_char_repeated":
        unit = draw()
    elif repetition == "word_repeated":
        unit = "".join(draw() for _ in range(rng.randint(2, 6)))
    out: list[str] = []
    size = 0
    while size < target:
        c = unit if unit else draw()
        out.append(c)
        size += len(c.encode("utf-8"))
    text = "".join(out)
    while len(text.encode("utf-8")) > hi and len(text) > 1:
        text = text[:-1]
    return text


def verify_nonspace_bpe(ptok_map: dict[str, tuple[tiktoken.Encoding, pathlib.Path]]) -> int:
    """Check byte-level BPE on text without spaces (the backtracking encoder's pieces) against tiktoken.

    Rows come from `verification/pict/nonspace_bpe.tsv`; each row is 24 generated texts. Each encoding also
    encodes and counts a 300 KiB text through the long-input paths, and `ptok_cli bt-check` checks the
    backtracking tables against brute force over a corpus made of that encoding's own tokens.
    """
    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    with (ROOT / "verification" / "pict" / "nonspace_bpe.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, "nonspace_bpe.tsv is empty"
    encs = {name: (tiktoken.get_encoding(name), pt.get_encoding(name))
            for name in sorted({r["encoding"] for r in rows})}
    checks = 0
    for i, row in enumerate(rows):
        ref, ours = encs[row["encoding"]]
        rng = random.Random(0x5EED0000 + i)
        texts = [_nonspace_text(rng, row["script"], row["length"], row["repetition"]) for _ in range(24)]
        want = [ref.encode_ordinary(t) for t in texts]
        api = row["api"]
        if api == "encode":
            got = [ours.encode(t) for t in texts]
        elif api == "encode_ordinary":
            got = [ours.encode_ordinary(t) for t in texts]
        elif api == "encode_batch_threads":
            got = ours.encode_ordinary_batch(texts, num_threads=4)
        elif api == "count":
            got_counts = [ours.count(t) for t in texts]
            assert got_counts == [len(w) for w in want], f"count mismatch for {row}"
            checks += len(texts)
            continue
        else:
            raise AssertionError(f"unknown api {api}")
        for t, g, w in zip(texts, got, want):
            assert g == w, f"mismatch for {row}: {t[:40]!r} -> {g[:12]} vs tiktoken {w[:12]}"
        checks += len(texts)
    long_rng = random.Random(0x10AD)
    long_text = "".join(_nonspace_text(long_rng, "kana_kanji", "xlong_129_4000", "none") + "\n"
                        for _ in range(160))[: 300 * 1024 // 3]
    for name, (ref, ours) in encs.items():
        want = ref.encode_ordinary(long_text)
        assert ours.encode_ordinary(long_text) == want, f"{name}: long no-space text differs"
        assert ours.count_ordinary(long_text) == len(want), f"{name}: long no-space count differs"
        checks += 2

    # bt-check corpus: decoded random token runs (token-shaped bytes, including partial UTF-8) and no-space
    # text of every script.
    for name, (enc, ptok_path) in ptok_map.items():
        rng = random.Random(0xB7C0 + len(name))
        n_vocab = enc.n_vocab
        parts: list[bytes] = []
        for _ in range(4000):
            run = []
            for _ in range(rng.randint(1, 12)):
                tid = rng.randrange(n_vocab)
                try:
                    run.append(enc.decode_single_token_bytes(tid))
                except KeyError:
                    continue
            parts.append(b"".join(run))
        for script in list(_NONSPACE_ALPHABETS) + ["combining"]:
            for _ in range(30):
                parts.append(_nonspace_text(rng, script, "xlong_129_4000", "none").encode("utf-8"))
        corpus_path = VOCAB_DIR / f"bt_corpus_{name}.bin"
        corpus_path.write_bytes(b"\n".join(parts))
        res = subprocess.run([str(CLI), "bt-check", str(ptok_path), str(corpus_path), "7"],
                             capture_output=True, text=True)
        assert res.returncode == 0, f"bt-check failed for {name}:\n{res.stdout}{res.stderr}"
        print(f"[diff-oracle] {res.stdout.strip()}")
        checks += 1
    print(f"[diff-oracle] text without spaces (PICT {len(rows)} rows x 24 texts, long text, bt-check): {checks} "
          "checks passed (0 divergences)")
    return checks


def _piece_cache_texts(rng: random.Random, text: str, length: str, repetition: str) -> list[str]:
    """Texts for one row of `piece_cache.tsv`: 24 short texts, or 2 texts long enough for the parallel path."""
    def one(n_chars: int) -> str:
        parts: list[str] = []
        size = 0
        while size < n_chars:
            if text == "ascii_words":
                w = "".join(rng.choice("abcdefghij") for _ in range(rng.randint(1, 12)))
                parts.append(w + rng.choice([" ", " ", ", ", ".\n"]))
            elif text == "code":
                parts.append(rng.choice(["def f(x):\n    return x + 1\n", "for (i = 0; i < n; i++) {\n",
                                         "  let y = foo(bar, 42);\n", "}\n", "# comment line\n"]))
            else:
                script = {"kana_kanji": "kana_kanji", "mixed": "mixed", "emoji": "emoji"}[text]
                parts.append(_nonspace_text(rng, script, rng.choice(["short_3_16", "medium_17_64",
                                                                      "long_65_128"]), "none"))
                parts.append(rng.choice(["。", "、", "\n", " "]))
            size += len(parts[-1])
        s = "".join(parts)
        if repetition == "repeated_in_call":
            s = (s + "\n") * 3
        return s
    if length == "long_parallel":
        return [one(140_000) for _ in range(2)]
    return [one(rng.randint(20, 1200)) for _ in range(24)]


def verify_piece_cache_sizes(ptok_map: dict[str, tuple[tiktoken.Encoding, pathlib.Path]]) -> int:
    """The piece cache at every size gives the tokens of tiktoken (rows of `verification/pict/piece_cache.tsv`).

    Each row uses its own encoder, so the sizes do not leak into the shared `get_encoding` instances. Rows
    with repetition encode the texts three times (`clear_between` empties the cache before the last two),
    so later rounds hit records, including records that a small cache has overwritten.
    """
    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    sizes = {"off_0": 0, "raised_1": 1, "min_4096": 4096, "odd_5003": 5003, "small_65536": 65536,
             "default": None, "large_64m": 64 << 20}
    with (ROOT / "verification" / "pict" / "piece_cache.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, "piece_cache.tsv is empty"
    images = {name: pt.get_encoding(name)._core.to_ptok_bytes() for name in sorted({r["encoding"] for r in rows})}
    checks = 0
    for i, row in enumerate(rows):
        ref = ptok_map[row["encoding"]][0]
        ours = pt.Encoding(row["encoding"], _core=pt._cext.Encoder.from_ptok_bytes(images[row["encoding"]]))
        assert ours.cache_bytes == 4 << 20, f"default cache size {ours.cache_bytes}"
        want_size = sizes[row["cache_size"]]
        if want_size is not None:
            ours.set_cache_bytes(want_size)
            got = ours.cache_bytes
            if want_size == 0:
                assert got == 0, f"cache off reports {got}"
            else:
                floor = max(want_size, 4096)
                assert floor - 4 < got <= floor, f"cache size {want_size} -> {got}"
            checks += 1
        rng = random.Random(0xCAC4E000 + i)
        texts = _piece_cache_texts(rng, row["text"], row["length"], row["repetition"])
        want = [ref.encode_ordinary(t) for t in texts]
        rounds = 1 if row["repetition"] in ("once", "repeated_in_call") else 3
        for r in range(rounds):
            if row["repetition"] == "clear_between" and r > 0:
                ours._core.clear_cache()
            api = row["api"]
            if api == "encode":
                got_ids = [ours.encode(t) for t in texts]
            elif api == "encode_ordinary":
                got_ids = [ours.encode_ordinary(t) for t in texts]
            elif api == "encode_batch_threads":
                got_ids = ours.encode_ordinary_batch(texts, num_threads=4)
            elif api == "count":
                counts = [ours.count(t) for t in texts]
                assert counts == [len(w) for w in want], f"count mismatch for {row} round {r}"
                checks += len(texts)
                continue
            else:
                raise AssertionError(f"unknown api {api}")
            for t, g, w in zip(texts, got_ids, want):
                assert g == w, f"mismatch for {row} round {r}: {t[:40]!r} -> {g[:12]} vs tiktoken {w[:12]}"
            checks += len(texts)
    # Argument checks, on a private encoder.
    enc = pt.Encoding("cl100k_base", _core=pt._cext.Encoder.from_ptok_bytes(images.get("cl100k_base")
                                                                            or pt.get_encoding("cl100k_base")._core.to_ptok_bytes()))
    for bad, exc in ((1 << 30) + 1, ValueError), (-1, OverflowError), (1.5, TypeError), ("4096", TypeError):
        try:
            enc.set_cache_bytes(bad)  # type: ignore[arg-type]
        except exc:
            checks += 1
        else:
            raise AssertionError(f"set_cache_bytes({bad!r}) did not raise {exc.__name__}")
    assert enc.cache_bytes == 4 << 20, "a refused size changed the cache"
    enc.set_cache_bytes(1 << 30)
    assert enc.cache_bytes == 1 << 30
    enc.set_cache_bytes(0)
    assert enc.cache_bytes == 0 and enc.encode_ordinary("cache off 日本語") == ptok_map["cl100k_base"][0].encode_ordinary("cache off 日本語")
    checks += 2
    # `Tokenizer` passes the size to its encoding.
    for name, js in build_hf_test_models():
        try:
            tok = pt.Tokenizer.from_str(js)
        except ValueError:
            continue
        texts = ["hello world", "日本語のテキスト", "a  b\n\nc"]
        ids = [tok.encode(t) for t in texts]
        tok.set_cache_bytes(4096)
        assert tok.cache_bytes == 4096, f"{name}: Tokenizer.cache_bytes {tok.cache_bytes}"
        assert [tok.encode(t) for t in texts] == ids and [tok.encode(t) for t in texts] == ids, f"{name}: resized"
        checks += 1
    print(f"[diff-oracle] piece cache sizes (PICT {len(rows)} rows): {checks} checks passed (0 divergences)")
    return checks


def verify_ascii_pretok(ptok_map: dict[str, tuple[tiktoken.Encoding, pathlib.Path]]) -> int:
    """The ASCII paths of the cl100k and o200k pre-tokenizers give the tokens of tiktoken (rows of
    `verification/pict/ascii_pretok.tsv`), alone, inside a line of code, and repeated."""
    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as pt  # type: ignore[import-not-found]

    leads = {"none": "", "space": " ", "tab": "\t", "paren": "(", "apostrophe": "'", "newline": "\n"}
    units = {"lower": "abcdefghij", "upper": "ABCDEFGHIJ", "camel": "aBcDeF", "digits": "0123456789",
             "symbols": "=+-*/<>!?;", "spaces": " ", "crlf": "\r\n"}
    terminators = {"eof": "", "ascii_space": " ", "ascii_symbol": ";", "ascii_letter": "x", "ascii_digit": "7",
                   "crlf": "\r\n", "contraction": "'ll", "nonascii_lower": "é", "nonascii_upper": "É",
                   "nonascii_mark": "́", "nonascii_digit": "٣", "nonascii_symbol": "€",
                   "nbsp": " ", "ideographic_space": "　", "invalid_byte": "\udcff"}
    with (ROOT / "verification" / "pict" / "ascii_pretok.tsv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, "ascii_pretok.tsv is empty"
    checks = 0
    for row in rows:
        ref = ptok_map[row["encoding"]][0]
        ours = pt.get_encoding(row["encoding"])
        unit = units[row["run_kind"]]
        run = (unit * 20)[: int(row["run_len"])]
        core = leads[row["lead"]] + run + terminators[row["terminator"]]
        for text in (core, "x = " + core + " y\n", (core + "\n") * 40):
            # A lone surrogate stands in for an invalid byte: both libraries replace it before encoding (the C
            # tests and the CBMC harness cover raw invalid bytes).
            got = ours.encode_ordinary(text)
            want = ref.encode_ordinary(text)
            assert got == want, f"ascii pretok row {row}: {text!r} -> {got} != {want}"
            checks += 1
    print(f"  ASCII pre-tokenizer PICT rows: {checks} checks match tiktoken")
    return checks


def main() -> int:
    ptok_map = ensure_vocab_images()
    total = 0
    for name, (enc, ptok_path) in ptok_map.items():
        cnt = verify_encoding(name, enc, ptok_path)
        print(f"[diff-oracle] {name}: {cnt} differential checks passed (0 divergences)")
        total += cnt
    verify_real_unassigned_gaps(ptok_map)
    verify_r50k_parallel_boundaries_and_pyext_threads(ptok_map)
    hf_cnt = verify_hf_models()
    total += hf_cnt
    p4_cnt = verify_phase4_hf_and_dropin_oracle()
    total += p4_cnt
    total += verify_hf_model_inference()
    total += verify_bert_chunked_path()
    total += verify_span_prefix_rules()
    total += verify_id_token_mapping()
    total += verify_decoder_edge_configs()
    total += verify_hf_adapter_defaults()
    total += verify_hf_adapter_signature()
    total += verify_hf_decode_with_offsets_refused()
    total += verify_hf_component_combinations()
    total += verify_metaspace_origin()
    total += verify_bytelevel_wordpiece()
    total += verify_custom_bpe_rank_orders()
    total += verify_pickle_and_special_overlap()
    total += verify_nonspace_bpe(ptok_map)
    total += verify_piece_cache_sizes(ptok_map)
    total += verify_ascii_pretok(ptok_map)
    print(f"[diff-oracle] ALL {total} checks (tiktoken + HF BPE/Unigram/WordPiece/Normalizers + drop-in package) + gap checks passed (0 divergences).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
