#!/usr/bin/env python3
"""Benchmark paired Transformers batches with character offsets and attention masks."""

from argparse import ArgumentParser
from functools import partial
from itertools import cycle, islice
from pathlib import Path
from statistics import median

from bench_real_text import ROOT, _time_mbs
from pulsetok import hf
from transformers import AutoTokenizer


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Directory from scripts/fetch-hf-test-models.py")
    args = parser.parse_args()
    source = (ROOT / "native/src/ptok_bpe.c").read_text(encoding="utf-8")
    texts = [line for line in source.splitlines() if line.strip()][:256]
    translations = ["English question?", "空白と絵文字🙂", "e\u0301lectricité et thé", "مرحبا بالعالم"]
    pairs = list(islice(cycle(translations), len(texts)))
    size = sum(len(text.encode()) for text in (*texts, *pairs))
    options = dict(
        padding=True, truncation=True, max_length=128,
        return_attention_mask=True, return_offsets_mapping=True,
    )

    print("| Model | AutoTokenizer (MiB/s) | pulsetok.hf (MiB/s) |")
    print("| --- | ---: | ---: |")
    for model in ("t5", "xlmr", "gemma2", "roberta"):
        path = args.model_dir / model
        reference = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
        tokenizer = hf.from_pretrained(path, local_files_only=True)
        auto_batch = partial(reference, texts, pairs, **options)
        pulse_batch = partial(tokenizer, texts, pairs, **options)
        assert dict(pulse_batch()) == dict(auto_batch()), model
        batches = (auto_batch, pulse_batch)
        rates = ([], [])
        for trial in range(7):
            for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
                rates[index].append(_time_mbs(size, batches[index], min_seconds=0.35, rounds=1))
        print(f"| {model} | {median(rates[0]):.2f} | {median(rates[1]):.2f} |")


if __name__ == "__main__":
    main()
