#!/usr/bin/env python3
"""Generate and exhaustively verify Unicode normalization (NFD/NFC/NFKD/NFKC), Lowercase,
StripAccents, BertNormalizer, BertPreTokenizer, and Whitespace tables matching HuggingFace
tokenizers 0.23.3 across all 1,112,064 Unicode scalar values."""

from __future__ import annotations

import pathlib
import sys
import unicodedata as ud
from tokenizers import normalizers, pre_tokenizers

OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "native" / "src" / "ptok_unorm_table.h"

SBASE, LBASE, VBASE, TBASE = 0xAC00, 0x1100, 0x1161, 0x11A7
LCOUNT, VCOUNT, TCOUNT = 19, 21, 28
NCOUNT = VCOUNT * TCOUNT
SCOUNT = LCOUNT * NCOUNT


def to_ranges(s: set[int]) -> list[tuple[int, int]]:
    xs = sorted(s)
    if not xs:
        return []
    rs: list[tuple[int, int]] = []
    a = b = xs[0]
    for x in xs[1:]:
        if x == b + 1:
            b = x
        else:
            rs.append((a, b))
            a = b = x
    rs.append((a, b))
    return rs


def fmt_u32_arr(name: str, vals: list[int], cols: int = 10) -> str:
    lines = [f"static const uint32_t {name}[{len(vals)}U] = {{"]
    for i in range(0, len(vals), cols):
        chunk = ", ".join(f"0x{v:X}U" for v in vals[i : i + cols])
        lines.append(f"  {chunk},")
    lines.append("};")
    return "\n".join(lines)


def fmt_u64_arr(name: str, vals: list[int], cols: int = 6) -> str:
    lines = [f"static const uint64_t {name}[{len(vals)}U] = {{"]
    for i in range(0, len(vals), cols):
        chunk = ", ".join(f"0x{v:016X}ULL" for v in vals[i : i + cols])
        lines.append(f"  {chunk},")
    lines.append("};")
    return "\n".join(lines)


def fmt_ranges(name: str, rs: list[tuple[int, int]], cols: int = 4) -> str:
    lines = [f"static const ptok_cp_range_t {name}[{len(rs)}U] = {{"]
    for i in range(0, len(rs), cols):
        chunk = ", ".join(f"{{0x{a:X}U, 0x{b:X}U}}" for a, b in rs[i : i + cols])
        lines.append(f"  {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main() -> int:
    hf_nfd = normalizers.NFD()
    hf_nfkd = normalizers.NFKD()
    hf_nfc = normalizers.NFC()
    hf_nfkc = normalizers.NFKC()
    hf_lc = normalizers.Lowercase()
    hf_sa = normalizers.StripAccents()
    hf_bn = normalizers.BertNormalizer(
        clean_text=True, handle_chinese_chars=False, strip_accents=False, lowercase=False
    )
    hf_bp = pre_tokenizers.BertPreTokenizer()
    hf_ws = pre_tokenizers.Whitespace()

    nfd_map: dict[int, list[int]] = {}
    nfkd_map: dict[int, list[int]] = {}
    ccc_map: dict[int, int] = {}
    lower_map: dict[int, int] = {}
    mn_set: set[int] = set()
    bert_rem: set[int] = {0}
    bert_clean_spc: set[int] = {0x20}
    rust_ws: set[int] = set()
    bert_punct: set[int] = set()
    ws_word: set[int] = set()

    for cp in range(0, 0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)

        # 1. Decompositions (non-Hangul)
        if cp > 0 and not (0xAC00 <= cp <= 0xD7A3):
            d1 = hf_nfd.normalize_str(ch)
            if d1 != ch:
                nfd_map[cp] = [ord(x) for x in d1]
            d2 = hf_nfkd.normalize_str(ch)
            if d2 != d1:
                nfkd_map[cp] = [ord(x) for x in d2]

        # 2. Exact Canonical Combining Class (`ccc`) in tokenizers' unic-normalizer
        if cp > 0 and cp not in nfd_map and not (0xAC00 <= cp <= 0xD7A3):
            reord_240 = hf_nfd.normalize_str("\u0345" + ch) == (ch + "\u0345")
            is_240 = (cp == 0x0345) or (hf_nfd.normalize_str(ch + "\u0334") == ("\u0334" + ch))
            if reord_240 or is_240:
                c_val = ud.combining(ch)
                assert c_val > 0, f"Unexpected 0 ccc on reordering U+{cp:04X}"
                ccc_map[cp] = c_val

        # 3. Lowercase (`U+0130` 'İ' -> "i\u0307" handled inline in C)
        lo = hf_lc.normalize_str(ch)
        if lo != ch:
            if cp == 0x0130:
                assert [ord(x) for x in lo] == [0x0069, 0x0307]
            else:
                assert len(lo) == 1, f"Unexpected multi-char lowercase at U+{cp:04X}: {lo!r}"
                if cp >= 0x80:  # ASCII A-Z handled inline in C
                    lower_map[cp] = ord(lo)

        # 4. StripAccents (Mn)
        if cp > 0 and hf_sa.normalize_str(ch) == "":
            mn_set.add(cp)

        # 5. BertNormalizer clean_text
        if cp > 0:
            bo = hf_bn.normalize_str(ch)
            if bo == "":
                bert_rem.add(cp)
            elif bo == " " and cp != 0x20:
                bert_clean_spc.add(cp)

        # 6. BertPreTokenizer & Whitespace
        g_bp = hf_bp.pre_tokenize_str(f"a{ch}b")
        if len(g_bp) == 2 and g_bp[0][0] == "a" and g_bp[1][0] == "b":
            rust_ws.add(cp)
        elif len(g_bp) == 3 and g_bp[1][0] == ch:
            bert_punct.add(cp)

        g_ws = hf_ws.pre_tokenize_str(f"a{ch}b")
        if len(g_ws) == 1:
            ws_word.add(cp)

    # 7. Primary composites `(L, R) -> C`
    comp: dict[tuple[int, int], int] = {}
    for cp in sorted(nfd_map.keys(), key=lambda k: len(nfd_map[k])):
        d = nfd_map[cp]
        if len(d) == 2:
            if hf_nfc.normalize_str(chr(d[0]) + chr(d[1])) == chr(cp):
                comp[(d[0], d[1])] = cp
        elif len(d) > 2:
            pre = hf_nfc.normalize_str("".join(chr(x) for x in d[:-1]))
            if len(pre) == 1 and hf_nfc.normalize_str(pre + chr(d[-1])) == chr(cp):
                comp[(ord(pre), d[-1])] = cp

    # Exhaustive self-verification across all 1,112,064 scalars
    def compose_seq(cps: list[int]) -> list[int]:
        if not cps:
            return []
        out = [cps[0]]
        c0 = ccc_map.get(cps[0], 0)
        starter_idx = 0 if c0 == 0 else -1
        last_ccc = c0
        for ch_cp in cps[1:]:
            ccc = ccc_map.get(ch_cp, 0)
            composed = None
            if starter_idx >= 0 and (last_ccc < ccc or last_ccc == 0):
                st = out[starter_idx]
                l_idx = st - LBASE
                if 0 <= l_idx < LCOUNT and 0 <= (ch_cp - VBASE) < VCOUNT and ccc == 0:
                    composed = SBASE + (l_idx * VCOUNT + (ch_cp - VBASE)) * TCOUNT
                else:
                    s_idx = st - SBASE
                    if 0 <= s_idx < SCOUNT and (s_idx % TCOUNT) == 0 and 0 < (ch_cp - TBASE) < TCOUNT and ccc == 0:
                        composed = st + (ch_cp - TBASE)
                    else:
                        composed = comp.get((st, ch_cp))
            if composed is not None:
                out[starter_idx] = composed
            else:
                if ccc == 0:
                    starter_idx = len(out)
                    last_ccc = 0
                else:
                    last_ccc = ccc
                out.append(ch_cp)
        return out

    for cp in range(1, 0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        if 0xAC00 <= cp <= 0xD7A3:
            s_idx = cp - SBASE
            l = LBASE + s_idx // NCOUNT
            v = VBASE + (s_idx % NCOUNT) // TCOUNT
            t = TBASE + (s_idx % TCOUNT)
            d1 = [l, v] if t == TBASE else [l, v, t]
            d2 = d1
        else:
            d1 = nfd_map.get(cp, [cp])
            d2 = nfkd_map.get(cp, d1)
        assert "".join(chr(x) for x in d1) == hf_nfd.normalize_str(ch)
        assert "".join(chr(x) for x in compose_seq(d1)) == hf_nfc.normalize_str(ch)
        assert "".join(chr(x) for x in d2) == hf_nfkd.normalize_str(ch)
        assert "".join(chr(x) for x in compose_seq(d2)) == hf_nfkc.normalize_str(ch)

    # Pack longer decompositions first so equal sequences and prefixes can share storage.
    decompositions = {tuple(seq) for table in (nfd_map, nfkd_map) for seq in table.values()}
    decomp_pool: list[int] = []
    offsets: dict[tuple[int, ...], int] = {}
    for seq in sorted(decompositions, key=lambda seq: (-len(seq), seq)):
        assert 1 <= len(seq) <= 32
        if seq in offsets:
            continue
        off = len(decomp_pool)
        decomp_pool.extend(seq)
        for length in range(1, len(seq) + 1):
            offsets.setdefault(seq[:length], off)
    assert len(decomp_pool) < (1 << 24)
    for seq in decompositions:
        off = offsets[seq]
        assert tuple(decomp_pool[off : off + len(seq)]) == seq

    # The runtime reads the same (offset << 8) | length metadata.
    nfd_keys = sorted(nfd_map)
    nfd_meta = [(offsets[tuple(nfd_map[k])] << 8) | len(nfd_map[k]) for k in nfd_keys]
    nfkd_keys = sorted(nfkd_map)
    nfkd_meta = [(offsets[tuple(nfkd_map[k])] << 8) | len(nfkd_map[k]) for k in nfkd_keys]

    ccc_keys = sorted(ccc_map.keys())
    ccc_vals = [ccc_map[k] for k in ccc_keys]

    comp_items = sorted((((l << 32) | r), c) for (l, r), c in comp.items())
    comp_keys = [k for k, _ in comp_items]
    comp_vals = [v for _, v in comp_items]

    lower_keys = sorted(lower_map.keys())
    lower_vals = [lower_map[k] for k in lower_keys]

    out = "\n\n".join(
        [
            "/* Auto-generated by tools/gen_unorm_table.py from HuggingFace tokenizers 0.23.3.\n"
            " * Exhaustively verified across all 1,112,064 Unicode scalar values.\n"
            " * DO NOT EDIT MANUALLY. */",
            "#ifndef PTOK_UNORM_TABLE_H\n#define PTOK_UNORM_TABLE_H\n\n#include <stdint.h>\n\n"
            "typedef struct ptok_cp_range {\n  uint32_t lo;\n  uint32_t hi;\n} ptok_cp_range_t;",
            f"#define PTOK_NFD_COUNT {len(nfd_keys)}U\n"
            f"#define PTOK_NFKD_COUNT {len(nfkd_keys)}U\n"
            f"#define PTOK_CCC_COUNT {len(ccc_keys)}U\n"
            f"#define PTOK_COMP_COUNT {len(comp_keys)}U\n"
            f"#define PTOK_LOWER_COUNT {len(lower_keys)}U",
            fmt_u32_arr("k_ptok_decomp_pool", decomp_pool),
            fmt_u32_arr("k_ptok_nfd_keys", nfd_keys),
            fmt_u32_arr("k_ptok_nfd_meta", nfd_meta),
            fmt_u32_arr("k_ptok_nfkd_keys", nfkd_keys),
            fmt_u32_arr("k_ptok_nfkd_meta", nfkd_meta),
            fmt_u32_arr("k_ptok_ccc_keys", ccc_keys),
            f"static const uint8_t k_ptok_ccc_vals[{len(ccc_vals)}U] = {{\n  "
            + ", ".join(f"{v}U" for v in ccc_vals)
            + "\n};",
            fmt_u64_arr("k_ptok_comp_keys", comp_keys),
            fmt_u32_arr("k_ptok_comp_vals", comp_vals),
            fmt_u32_arr("k_ptok_lower_keys", lower_keys),
            fmt_u32_arr("k_ptok_lower_vals", lower_vals),
            fmt_ranges("k_ptok_mn_ranges", to_ranges(mn_set)),
            fmt_ranges("k_ptok_bert_rem_ranges", to_ranges(bert_rem)),
            fmt_u32_arr("k_ptok_bert_clean_spc_cps", sorted(bert_clean_spc)),
            fmt_u32_arr("k_ptok_rust_ws_cps", sorted(rust_ws)),
            fmt_ranges("k_ptok_bert_punct_ranges", to_ranges(bert_punct)),
            fmt_ranges("k_ptok_ws_word_ranges", to_ranges(ws_word)),
            "#endif /* PTOK_UNORM_TABLE_H */\n",
        ]
    )

    if "--check" in sys.argv:
        cur = OUT_PATH.read_text(encoding="utf-8")
        if cur != out:
            print("ERROR: native/src/ptok_unorm_table.h is out of date!", file=sys.stderr)
            return 1
        print(
            "[verify-unorm] OK: all 1,112,064 Unicode scalars verified against tokenizers 0.23.3 "
            f"(NFD={len(nfd_keys)}, NFKD={len(nfkd_keys)}, comp={len(comp_keys)}, lower={len(lower_keys)})."
        )
        return 0

    OUT_PATH.write_text(out, encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(out):,d} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
