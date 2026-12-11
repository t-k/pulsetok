#!/usr/bin/env python3
"""Fetch the pinned tokenizer files used by the Hugging Face integration tests."""

from argparse import ArgumentParser
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory


MODELS = {
    "t5": ("google-t5/t5-small", "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"),
    "xlmr": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    "gemma2": ("unsloth/gemma-2-2b", "25319945f7fd83b8b903e12081777b7eef2ba993"),
    "roberta": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"),
}


def download(url: str, destination: Path):
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        run([
            "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
            "--max-time", "60", "--output", str(temporary), url,
        ], check=True)
        temporary.replace(destination)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for name, (repo, revision) in MODELS.items():
        model_dir = args.directory / name
        model_dir.mkdir(parents=True, exist_ok=True)
        files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        if name == "gemma2":
            files.append("special_tokens_map.json")
        for file in files:
            download(
                f"https://huggingface.co/{repo}/resolve/{revision}/{file}",
                model_dir / file,
            )


if __name__ == "__main__":
    main()
