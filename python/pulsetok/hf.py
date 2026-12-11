"""Load a Hugging Face Tokenizer with its original alignment and post-processing."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

try:
    from tokenizers import Tokenizer as _Tokenizer
except ModuleNotFoundError as exc:
    if exc.name != "tokenizers":
        raise
    raise ImportError("Install pulsetok[hf] on Python 3.10+ to use pulsetok.hf") from exc


def from_file(path: str | PathLike[str]) -> _Tokenizer:
    """Load a local `tokenizer.json` with the Hugging Face Rust backend."""
    return _Tokenizer.from_file(str(path))


def from_pretrained(
    identifier: str | PathLike[str],
    *,
    revision: str = "main",
    auth_token: str | bool | None = None,
    cache_dir: str | PathLike[str] | None = None,
    local_files_only: bool = False,
) -> _Tokenizer:
    """Load a local JSON file, a local model directory, or a tokenizer from the Hub.

    The returned Tokenizer exposes offsets, attention masks, sequence pairs,
    padding, and truncation through the Hugging Face `tokenizers` API.
    """
    path = Path(identifier)
    if path.is_dir():
        return from_file(path / "tokenizer.json")
    if not isinstance(identifier, str) or path.is_file():
        return from_file(path)

    from huggingface_hub import hf_hub_download

    return from_file(hf_hub_download(
        repo_id=identifier,
        filename="tokenizer.json",
        revision=revision,
        token=auth_token,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    ))
