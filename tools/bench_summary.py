#!/usr/bin/env python3
"""Render the benchmark JSON as GitHub Actions job summary tables."""

import argparse
import json
import math
from pathlib import Path


COLD_LIST = {
    "tiktoken": "tiktoken_py_mbs",
    "TokenDagger": "tokendagger_py_mbs",
    "rs-bpe": "rs_bpe_py_mbs",
    "splintr": "splintr_py_cold_mbs",
    "Quicktok": "quicktok_py_mbs",
    "HF tokenizers": "hf_tokenizers_py_mbs",
}
WARM_LIST = {
    "splintr (list)": "splintr_py_warm_mbs",
    "Gigatoken (list)": "gigatoken_warm_list_mbs",
}
WARM_BUFFER = {
    "tiktoken (buffer)": "tiktoken_buf_mbs",
    "splintr (raw)": "splintr_raw_warm_mbs",
    "Gigatoken (uint32 array)": "gigatoken_warm_u32_mbs",
}
DECODE_LIST = {
    "tiktoken": "decode_tiktoken_py_mbs",
    "Quicktok": "decode_quicktok_py_mbs",
    "splintr": "decode_splintr_py_mbs",
}
GROUPS = (
    ("Cold encode · Python list", {"1T": "pulsetok_py_cold_mbs"}, COLD_LIST),
    ("Cold encode · C buffer", {"1T": "pulsetok_c_buf_cold_mbs"}, COLD_LIST),
    ("Warm encode · Python list", {"1T": "pulsetok_py_warm_mbs", "8T": "pulsetok_py_parallel_8t_mbs"}, WARM_LIST),
    ("Warm encode · C buffer", {"1T": "pulsetok_c_buf_warm_mbs", "8T": "pulsetok_c_buf_parallel_8t_mbs"}, WARM_BUFFER),
    ("Decode · Python list input", {"1T": "decode_pulsetok_py_mbs"}, DECODE_LIST),
    ("Decode · C buffer input", {"1T": "decode_pulsetok_c_buf_mbs"}, {"Gigatoken (uint32 array)": "decode_gigatoken_u32_mbs"}),
)
TABLE = """| Encoding or model | Input | pulsetok (MiB/s) | Fastest rival | Rival (MiB/s) | pulsetok / rival |
| --- | --- | ---: | --- | ---: | ---: |"""


def best_rate(row, candidates):
    rates = [(label, row.get(key)) for label, key in candidates.items()]
    return max(((label, rate) for label, rate in rates if rate is not None and math.isfinite(rate) and rate > 0),
               key=lambda entry: entry[1], default=None)


def comparison(row, encoding_key, pulsetok, rivals):
    ours = best_rate(row, pulsetok)
    rival = best_rate(row, rivals)
    if ours is None:
        raise ValueError(f"No pulsetok throughput in {row['workload']!r} for {tuple(pulsetok.values())}")
    label, speed = ours
    relative = "— | — | —"
    if rival is not None:
        name, rate = rival
        relative = f"{name} | {rate:,.2f} | {speed / rate:.2f}× ({(speed / rate - 1) * 100:+.1f}%)"
    return f"| {row[encoding_key]} | {row['workload']} | {speed:,.2f} ({label}) | {relative} |"


def render(report):
    lines = [
        "# Tokenizer benchmark",
        "",
        "Higher throughput is better. The percentage is relative to the fastest measured rival in the same table. "
        "For rows with multiple pulsetok modes, the table shows the fastest mode; 8T is an eight-worker request.",
    ]

    for title, pulsetok, rivals in GROUPS:
        lines.extend(("", f"## {title}", ""))
        if title == "Cold encode · C buffer":
            lines.extend(("Rival timings are for Python APIs that return lists.", ""))
        lines.append(TABLE)
        for row in report["workloads"]:
            comparable = rivals
            if not row["hf_tokenizers_tiktoken_exact"]:
                comparable = {label: key for label, key in rivals.items() if label != "HF tokenizers"}
            lines.append(comparison(row, "encoding", pulsetok, comparable))

    lines.extend(("", "## Hugging Face model encode", "", TABLE))
    for row in report["phase2_phase3_hf_workloads"]:
        lines.append(comparison(row, "model",
                                {"Python": "pulsetok_py_warm_mbs", "C 1T": "pulsetok_c_1t_warm_mbs",
                                 "C 8T": "pulsetok_c_8t_parallel_mbs"},
                                {"HF tokenizers (warm)": "hf_warm_py_mbs"}))

    hub_rows = report.get("hf_wordpiece_clip_workloads", [])
    hub_note = (
        "pulsetok clears its caches before every call. The other engines are called as published; an engine that "
        "is not installed or cannot load the file is left out."
    )
    if hub_rows:
        lines.extend(("", "## Published BERT and CLIP tokenizer.json encode · Python list of IDs", "", hub_note, "", TABLE))
    for row in hub_rows:
        lines.append(comparison(row, "model",
                                {"Python list": "pulsetok_py_cold_mbs"},
                                {"HF tokenizers (warm)": "hf_warm_py_mbs", "kitoken": "kitoken_py_mbs",
                                 "tokie (.tolist())": "tokie_list_mbs"}))
    if hub_rows:
        lines.extend(("", "## Published BERT and CLIP tokenizer.json encode · single-thread ID buffer", "", hub_note, "", TABLE))
    for row in hub_rows:
        lines.append(comparison(row, "model",
                                {"Python u32 bytes": "pulsetok_py_u32_cold_mbs", "C 1T": "pulsetok_c_1t_cold_mbs"},
                                {"tokie (ndarray)": "tokie_u32_mbs", "tf-text FastBertTokenizer": "tf_text_fast_bert_mbs",
                                 "BlingFire": "blingfire_buf_mbs"}))

    real_rows = report.get("real_text_workloads") or []
    if real_rows:
        lines.extend((
            "", "## Real documents, short texts and chat prompts · single-thread Python list", "",
            "Non-repeating text. pulsetok and splintr clear their caches before each whole-document call. "
            "Short texts and chat prompts are encoded one call per text with caches kept. "
            "`*` marks an engine whose IDs differ from the first engine in the row.", "",
            "| Tokenizer | Workload | KiB | Texts | pulsetok | Fastest rival | pulsetok / rival |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ))
        for row in real_rows:
            engines = row["engines"]
            ours = engines.get("pulsetok", {})
            rivals = [(name, v) for name, v in engines.items() if name != "pulsetok" and v.get("exact")]
            best = max(rivals, key=lambda kv: kv[1]["mbs"], default=None)
            ours_cell = f"{ours.get('mbs', 0):.1f}{'' if ours.get('exact', True) else '*'}"
            if best is None:
                rival_cell, ratio = "n/a", "n/a"
            else:
                rival_cell = f"{best[0]} {best[1]['mbs']:.1f}"
                ratio = f"{ours.get('mbs', 0) / best[1]['mbs']:.2f}x" if best[1]["mbs"] else "n/a"
            lines.append(f"| {row['tokenizer']} | {row['workload']} | {row['bytes'] / 1024:.0f} | {row['texts']} | "
                         f"{ours_cell} | {rival_cell} | {ratio} |")

    lines.extend((
        "", "## Parallel encode · cache diagnostic", "",
        "pulsetok clears its result cache before every call. Gigatoken uses its minimum cache budget and repeats the input on the same encoder. The ratio describes these two cache settings.", "",
        TABLE.replace("Fastest rival", "Reference"),
    ))
    for row in report["workloads"]:
        lines.append(comparison(row, "encoding", {"8T": "pulsetok_c_buf_parallel_cold_8t_mbs"},
                                {"Gigatoken (min. budget)": "gigatoken_min_budget_u32_mbs"}))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(render(json.loads(args.report.read_text(encoding="utf-8"))), end="")
