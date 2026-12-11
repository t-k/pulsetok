"""Exercise the installed release wheel and its optional HF training API."""

from argparse import ArgumentParser
import json
from tempfile import TemporaryDirectory

import pulsetok


def check_native():
    enc = pulsetok.Encoding(
        "w", pat_str=pulsetok._CL100K_PAT_STR, mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|e|>": 256}, explicit_n_vocab=257,
    )
    assert enc.encode("hi<|e|>", allowed_special="all")[-1] == 256
    wordpiece = {
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "a": 1, "##b": 2}},
        "pre_tokenizer": {"type": "Whitespace"},
    }
    assert pulsetok.Tokenizer.from_str(json.dumps(wordpiece)).encode("ab") == [1, 2]

    gemma = {
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {
            "type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False,
        },
        "model": {
            "type": "BPE", "vocab": {"a": 0, "b": 1, "▁": 2, "▁b": 3, "a▁b": 4},
            "merges": [["▁", "b"], ["a", "▁b"]],
        },
    }
    assert pulsetok.Tokenizer.from_str(json.dumps(gemma)).encode("a b") == [4]


def check_hf():
    from tokenizers import Tokenizer, models
    from transformers import DataCollatorWithPadding, PreTrainedTokenizerFast

    from pulsetok import hf

    backend = Tokenizer(models.BPE(vocab={"é": 0, "<pad>": 1}, merges=[]))
    with TemporaryDirectory() as local_dir:
        PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>").save_pretrained(local_dir)
        tok = hf.from_pretrained(local_dir, local_files_only=True)
        batch = tok(["é", "éé"], padding=True, return_offsets_mapping=True)
        assert batch["offset_mapping"] == [[(0, 1), (0, 0)], [(0, 1), (1, 2)]]
        assert batch["attention_mask"] == [[1, 0], [1, 1]]
        collate = DataCollatorWithPadding(tok, return_tensors="np")
        assert collate([tok("é"), tok("éé")])["input_ids"].tolist() == [[0, 1], [0, 0]]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--hf", action="store_true")
    args = parser.parse_args()
    check_native()
    if args.hf:
        check_hf()
