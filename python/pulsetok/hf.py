"""Load Hugging Face tokenizers for training or direct encoding."""

from __future__ import annotations

from os import PathLike, fspath
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
else:
    PreTrainedTokenizerBase = Any

try:
    from tokenizers import Tokenizer as _Tokenizer
except ModuleNotFoundError as exc:
    if exc.name != "tokenizers":
        raise
    raise ImportError("Install pulsetok[hf] on Python 3.10+ to use pulsetok.hf") from exc


def from_file(path: str | PathLike[str]) -> _Tokenizer:
    """Load a local `tokenizer.json` with the Hugging Face Rust backend."""
    return _Tokenizer.from_file(fspath(path))


def from_pretrained(
    identifier: str | PathLike[str],
    *,
    revision: str = "main",
    auth_token: str | bool | None = None,
    cache_dir: str | PathLike[str] | None = None,
    local_files_only: bool = False,
) -> PreTrainedTokenizerBase:
    """Load a fast Transformers tokenizer and its model-specific settings.

    Pass a Hub repository or a directory containing the pretrained tokenizer
    files. The result can be called on training batches and used with the
    Transformers data collators.
    """
    path = Path(identifier)
    if path.is_file():
        raise ValueError(
            "Pass a model directory or Hub repository to hf.from_pretrained. "
            "Use hf.from_file for standalone JSON."
        )
    if not isinstance(identifier, str):
        if not path.is_dir():
            raise FileNotFoundError(f"Local tokenizer model directory not found: {path}")
        identifier = path.absolute()

    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        if exc.name != "transformers":
            raise
        raise ImportError("Install pulsetok[hf] to load a Transformers tokenizer") from exc

    tokenizer = AutoTokenizer.from_pretrained(
        identifier,
        use_fast=True,
        trust_remote_code=False,
        revision=revision,
        token=auth_token,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    if not tokenizer.is_fast:
        raise ValueError(f"{identifier!s} does not provide a fast tokenizer with character offsets")
    return tokenizer


def backend_from_pretrained(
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
