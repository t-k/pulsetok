"""Section 6 of `make bench`: real documents, many short texts, and chat prompts with special tokens.

The inputs in sections 3 to 5 repeat a short passage up to about 1 MiB, so a tokenizer's cache stays warm within a
call. This section uses text that does not repeat: a Japanese novel, English technical documentation, and source
code, each pinned by URL and SHA-256. Every engine's token IDs are checked against the reference engine on every
input before timing.

- Whole document: one call per document. `pulsetok` and splintr clear their caches before every call.
- Short texts: the documents split at blank lines, one call per text, caches kept between calls as an application
  would.
- Chat prompts: multi-turn prompts in each model's chat template, encoded with special tokens recognized.
"""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import random
import re
import sys
import time
import urllib.request
import zipfile
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "build" / "corpus"

_CPYTHON = "https://raw.githubusercontent.com/python/cpython/v3.12.0/"

# (url, sha256) pairs; the documents are concatenations of these files.
DOCUMENTS: dict[str, list[tuple[str, str]]] = {
    "Japanese novel": [
        (
            "https://www.aozora.gr.jp/cards/000148/files/789_ruby_5639.zip",
            "6545750b89ee2c57f215a65079eeab56ee7c997373b7b86e5b00ae74fe69208f",
        ),
    ],
    "English documentation": [
        (_CPYTHON + "Doc/tutorial/introduction.rst", "2a2bba97766cd2d161513975b3ba1123978647cebab19ad5d5e1a3e4491bc787"),
        (_CPYTHON + "Doc/tutorial/controlflow.rst", "23844cf6d42e67063c7ef9354a2529da7c0b02266e46d9d3823d5f6c0f1b7809"),
        (_CPYTHON + "Doc/tutorial/datastructures.rst", "eddd812992aa24ed1c213b8fb1ab6ff43197352c4b8df6d1586438fd8e1cfa52"),
        (_CPYTHON + "Doc/tutorial/classes.rst", "6c4a8fd872dbb07ff76f3d09bb73dfa2edf9634abd4b0d68206606d4c230b997"),
        (_CPYTHON + "Doc/tutorial/errors.rst", "0c09ca192cd9a88c2d60362f78a51915d8957dd4e8bbc5947dc48d036e96166a"),
        (_CPYTHON + "Doc/tutorial/inputoutput.rst", "2fb6533d10638f2e16a0d8a0fd3743fa5281450992b44936b9f72d756cd4f194"),
    ],
    "Source code": [
        (_CPYTHON + "Lib/typing.py", "652cc3084eb22100e1152e99a071bcf73d46b0443f9c81652ce0ec6181212975"),
        (_CPYTHON + "Lib/argparse.py", "97e4748d9dd71994c979ddd3245bc84a209cf18e683a6c5a663886224f01d752"),
        (_CPYTHON + "Objects/dictobject.c", "9e999b617faebb58674c32d5d068e16f48e437724a4cdd8f157b3cc6c8f79b8a"),
    ],
}

# Chat models: published `tokenizer.json` pinned by revision and SHA-256, and the chat template used to build the
# prompts (a plain-Python rendering of each model's template for system/user/assistant turns).
CHAT_MODELS: dict[str, dict[str, str]] = {
    "Qwen2.5-0.5B-Instruct": {
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/"
        "7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json",
        "sha256": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "template": "qwen",
    },
    "TinyLlama-1.1B-Chat-v1.0": {
        "url": "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/"
        "fe8a4ea1ffedaf415f4da2f062534de366a451e6/tokenizer.json",
        "sha256": "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e",
        "template": "zephyr",
    },
}


def _fetch(url: str, want_sha: str) -> bytes:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    path = CORPUS_DIR / hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    if path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == want_sha:
            return data
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = resp.read(64 * 1024 * 1024)
    got = hashlib.sha256(data).hexdigest()
    if got != want_sha:
        raise RuntimeError(f"{url}: SHA-256 {got} does not match the pinned {want_sha}")
    path.write_bytes(data)
    return data


def _aozora_text(zip_bytes: bytes) -> str:
    """Plain text of an Aozora Bunko ruby zip: header, footer, ruby, and editor notes removed."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        raw = zf.read(zf.namelist()[0]).decode("cp932")
    text = raw.replace("\r\n", "\n")
    parts = text.split("-------------------------------------------------------\n")
    if len(parts) >= 3:
        text = parts[2]
    text = text.split("\n底本：")[0]
    text = re.sub(r"《[^》]*》", "", text)
    text = re.sub(r"［＃[^］]*］", "", text)
    return text.replace("｜", "").strip() + "\n"


def load_documents() -> dict[str, str]:
    docs: dict[str, str] = {}
    for name, sources in DOCUMENTS.items():
        chunks = []
        for url, sha in sources:
            data = _fetch(url, sha)
            chunks.append(_aozora_text(data) if url.endswith(".zip") else data.decode("utf-8"))
        docs[name] = "\n".join(chunks)
    return docs


def short_texts(doc: str) -> list[str]:
    """Paragraphs (text between blank lines), as an application would send them one by one."""
    return [p for p in re.split(r"\n\s*\n", doc) if p.strip()]


def chat_prompts(template: str, paragraphs: list[str], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    prompts = []
    for _ in range(n):
        turns = rng.randint(1, 3)
        if template == "qwen":
            out = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            for _ in range(turns):
                out += f"<|im_start|>user\n{rng.choice(paragraphs)[:600]}<|im_end|>\n"
                out += f"<|im_start|>assistant\n{rng.choice(paragraphs)[:600]}<|im_end|>\n"
            out += "<|im_start|>assistant\n"
        else:  # zephyr-style template used by TinyLlama chat
            out = "<|system|>\nYou are a helpful assistant.</s>\n"
            for _ in range(turns):
                out += f"<|user|>\n{rng.choice(paragraphs)[:600]}</s>\n"
                out += f"<|assistant|>\n{rng.choice(paragraphs)[:600]}</s>\n"
            out += "<|assistant|>\n"
        prompts.append(out)
    return prompts


def _time_mbs(n_bytes: int, fn: Callable[[], object], min_seconds: float = 0.6, rounds: int = 3) -> float:
    """Median throughput of `fn` over `rounds` timed runs, each repeated until it lasts `min_seconds`."""
    fn()
    t0 = time.perf_counter()
    fn()
    once = max(time.perf_counter() - t0, 1e-6)
    reps = max(1, int(min_seconds / once))
    results = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        results.append(n_bytes * reps / (1024.0 * 1024.0) / (time.perf_counter() - t0))
    results.sort()
    return results[len(results) // 2]


def _engines_tiktoken(enc_name: str, pulsetok: Any) -> list[tuple[str, Callable[[str], list[int]], Callable[[], None]]]:
    """(name, encode, clear_cache) for each engine able to load a tiktoken encoding; the first is the reference."""
    import tiktoken

    engines: list[tuple[str, Callable[[str], list[int]], Callable[[], None]]] = []
    tk = tiktoken.get_encoding(enc_name)
    engines.append(("tiktoken", tk.encode_ordinary, lambda: None))
    try:
        import splintr

        sp = splintr.Tokenizer.from_pretrained(enc_name)
        engines.append(("splintr", sp.encode_ordinary, sp.clear_cache))
    except Exception:  # noqa: BLE001 - an engine that cannot load is reported as n/a
        pass
    try:
        import quicktok

        qt = quicktok.get_encoding(enc_name)
        engines.append(("quicktok", qt.encode_ordinary, lambda: None))
    except Exception:  # noqa: BLE001
        pass
    pt = pulsetok.get_encoding(enc_name)
    engines.append(("pulsetok", pt.encode_ordinary, pt._core.clear_cache))
    return engines


def _engines_hf(json_text: str, pulsetok: Any, with_tokie: bool) -> list[tuple[str, Callable[[str], list[int]], Callable[[], None]]]:
    from tokenizers import Tokenizer as HFTokenizer

    hf = HFTokenizer.from_str(json_text)
    engines: list[tuple[str, Callable[[str], list[int]], Callable[[], None]]] = [
        ("HF tokenizers", lambda t: hf.encode(t, add_special_tokens=False).ids, lambda: None),
    ]
    if with_tokie:
        try:
            import tokie

            path = CORPUS_DIR / f"tokie_{hashlib.sha256(json_text.encode()).hexdigest()[:16]}.json"
            path.write_text(json_text, encoding="utf-8")
            tk = tokie.Tokenizer.from_json(str(path))
            engines.append(("tokie", lambda t: tk.encode(t).tolist(), lambda: None))
        except Exception:  # noqa: BLE001 - an engine that cannot load is reported as n/a
            pass
    pt = pulsetok.Tokenizer.from_str(json_text)
    engines.append(("pulsetok", pt.encode, pt._core.clear_cache))
    return engines


def _measure(engines, texts: list[str], mode: str) -> dict[str, Any]:
    """Throughput of each engine over `texts`. `mode` says what each engine's cache holds:
    - "cold": cleared before every text (a document seen for the first time);
    - "first_pass": cleared once, then every text once in order (unseen texts arriving at a service);
    - "warm": kept, and the same texts encoded again on every repetition (the cache already holds them)."""
    ref_name, ref_encode, _ = engines[0]
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    results: dict[str, Any] = {"bytes": n_bytes, "texts": len(texts), "reference": ref_name, "engines": {}}
    want = [ref_encode(t) for t in texts]
    for name, encode, clear in engines:
        exact = all(encode(t) == w for t, w in zip(texts, want))
        if mode == "cold":
            def run(encode=encode, clear=clear) -> None:
                for t in texts:
                    clear()
                    encode(t)
        elif mode == "first_pass":
            def run(encode=encode, clear=clear) -> None:
                clear()
                for t in texts:
                    encode(t)
        elif mode == "warm":
            def run(encode=encode) -> None:
                for t in texts:
                    encode(t)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        results["engines"][name] = {"mbs": round(_time_mbs(n_bytes, run), 2), "exact": exact}
    return results


def run_section(pulsetok: Any, fetch_hub_json: Callable[[str], str], bert_key: str = "bert-base-uncased") -> list[dict[str, Any]]:
    docs = load_documents()
    rows: list[dict[str, Any]] = []
    print("=== 6. Real Documents, Short Texts & Chat Prompts (MiB/s, single thread, Python list[int]) ===")
    print("  (non-repeating text; every engine's IDs are checked against the first engine listed; * = IDs differ)")

    def report(tokenizer: str, workload: str, res: dict[str, Any]) -> None:
        row = {"tokenizer": tokenizer, "workload": workload, **res}
        rows.append(row)
        cells = "  ".join(
            f"{n} {v['mbs']:.1f}{'' if v['exact'] else '*'}" for n, v in res["engines"].items()
        )
        print(f"  {tokenizer:24} {workload:38} {res['bytes'] / 1024:8.0f} KiB {res['texts']:6d} texts | {cells}")

    for enc_name in ("cl100k_base", "o200k_base"):
        engines = _engines_tiktoken(enc_name, pulsetok)
        for doc_name, doc in docs.items():
            report(enc_name, f"{doc_name} (whole document)", _measure(engines, [doc], "cold"))
            report(enc_name, f"{doc_name} (short texts, first pass)", _measure(engines, short_texts(doc), "first_pass"))
            report(enc_name, f"{doc_name} (short texts)", _measure(engines, short_texts(doc), "warm"))

    bert_engines = _engines_hf(fetch_hub_json(bert_key), pulsetok, with_tokie=True)
    for doc_name, doc in docs.items():
        report(bert_key, f"{doc_name} (whole document)", _measure(bert_engines, [doc], "cold"))
        report(bert_key, f"{doc_name} (short texts, first pass)", _measure(bert_engines, short_texts(doc), "first_pass"))
        report(bert_key, f"{doc_name} (short texts)", _measure(bert_engines, short_texts(doc), "warm"))

    paragraphs = [p for doc in docs.values() for p in short_texts(doc)]
    for model, info in CHAT_MODELS.items():
        json_text = _fetch(info["url"], info["sha256"]).decode("utf-8")
        engines = _engines_hf(json_text, pulsetok, with_tokie=False)
        prompts = chat_prompts(info["template"], paragraphs, 2000, seed=20261209)
        report(model, "Chat prompts with special tokens", _measure(engines, prompts, "warm"))
    print()
    return rows


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "python"))
    import pulsetok as _pt  # type: ignore[import-not-found]

    from tools.bench_compare import fetch_hub_tokenizer_json

    print(json.dumps(run_section(_pt, fetch_hub_tokenizer_json), indent=1)[:2000])
