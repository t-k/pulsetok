#!/usr/bin/env python3
"""Fetch the pinned tokenizer files used by the Hugging Face integration tests."""

from argparse import ArgumentParser
from hashlib import sha256
import json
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
    run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
        "--max-time", "60", "--output", str(destination), url,
    ], check=True)


def fetch(directory: Path) -> Path:
    base_files = ("config.json", "tokenizer.json", "tokenizer_config.json")
    models = [
        (name, repo, revision, base_files + (("special_tokens_map.json",) if name == "gemma2" else ()))
        for name, (repo, revision) in sorted(MODELS.items())
    ]
    fingerprint = sha256(json.dumps(models).encode("utf-8")).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"bundle-{fingerprint}"

    def is_complete():
        return all((destination / name / file).is_file() for name, _, _, files in models for file in files)

    if destination.exists():
        if not is_complete():
            raise FileExistsError(f"Incomplete tokenizer fixture bundle: {destination}")
        return destination

    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary) / "bundle"
        for name, repo, revision, files in models:
            model_dir = staging / name
            model_dir.mkdir(parents=True)
            for file in files:
                download(f"https://huggingface.co/{repo}/resolve/{revision}/{file}", model_dir / file)
        try:
            staging.rename(destination)
        except OSError:
            # Another process may have published the same immutable bundle.
            if not is_complete():
                raise
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(fetch(parser.parse_args().directory.absolute()))


if __name__ == "__main__":
    main()
