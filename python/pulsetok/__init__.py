"""pulsetok: Formally verified zero-dependency C11 LLM tokenizer.

Drop-in replacement for `tiktoken` (`import pulsetok as tiktoken`) and fast C11 loader
for HuggingFace `tokenizer.json` (ByteLevel BPE, Metaspace/SentencePiece BPE, Unigram,
and BERT/MiniLM/BGE WordPiece).
"""

from __future__ import annotations

import base64
import hashlib
import os
import pathlib
import re
import sys
import tempfile
import threading
import urllib.parse
import urllib.request
from typing import AbstractSet, Any, Collection, Literal, Mapping, Sequence

try:
    from . import _pulsetok_pyext as _cext  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - repo-checkout fallback when `build/` is on sys.path
    try:
        import _pulsetok_pyext as _cext  # type: ignore[no-redef]
    except ImportError:
        _repo_build = pathlib.Path(__file__).resolve().parents[2] / "build"
        if _repo_build.is_dir():
            sys.path.insert(0, str(_repo_build))
            import _pulsetok_pyext as _cext  # type: ignore[no-redef]
        else:
            raise

__version__ = "0.2.0"

_SPECIAL_DISALLOW_ALL = 0
_SPECIAL_ALLOW_ALL = 1
_SPECIAL_ALLOW_MASK = 2
_SPECIAL_IGNORE_ALL = 3
_BITSET_BYTES = 256  # 2,048 bits (32 * uint64_t little-endian)

# Official OpenAI `.tiktoken` URLs & SHA-256 digests (matching `tiktoken_ext.openai_public`)
_TIKTOKEN_BLOBS: dict[str, tuple[str, str]] = {
    "gpt2": (
        "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
        "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
    ),
    "r50k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
        "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
    ),
    "p50k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
        "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
    ),
    "p50k_edit": (
        "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
        "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
    ),
    "cl100k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    ),
    "o200k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    ),
    "o200k_harmony": (
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    ),
}

MODEL_PREFIX_TO_ENCODING: dict[str, str] = {
    "o1-": "o200k_base",
    "o3-": "o200k_base",
    "o4-mini-": "o200k_base",
    "gpt-5": "o200k_base",
    "gpt-4.5-": "o200k_base",
    "gpt-4.1-": "o200k_base",
    "chatgpt-4o-": "o200k_base",
    "gpt-4o-": "o200k_base",
    "gpt-4-": "cl100k_base",
    "gpt-3.5-turbo-": "cl100k_base",
    "gpt-35-turbo-": "cl100k_base",
    "gpt-oss-": "o200k_harmony",
    "ft:gpt-4o": "o200k_base",
    "ft:gpt-4": "cl100k_base",
    "ft:gpt-3.5-turbo": "cl100k_base",
    "ft:davinci-002": "cl100k_base",
    "ft:babbage-002": "cl100k_base",
}

MODEL_TO_ENCODING: dict[str, str] = {
    "o1": "o200k_base",
    "o3": "o200k_base",
    "o4-mini": "o200k_base",
    "gpt-5": "o200k_base",
    "gpt-4.5": "o200k_base",
    "gpt-4.1": "o200k_base",
    "gpt-4.1-mini": "o200k_base",
    "gpt-4.1-nano": "o200k_base",
    "gpt-4o": "o200k_base",
    "gpt-4o-mini": "o200k_base",
    "gpt-4": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
    "gpt-3.5": "cl100k_base",
    "gpt-35-turbo": "cl100k_base",
    "davinci-002": "cl100k_base",
    "babbage-002": "cl100k_base",
    "text-embedding-ada-002": "cl100k_base",
    "text-embedding-3-small": "cl100k_base",
    "text-embedding-3-large": "cl100k_base",
    "text-davinci-003": "p50k_base",
    "text-davinci-002": "p50k_base",
    "text-davinci-001": "r50k_base",
    "text-curie-001": "r50k_base",
    "text-babbage-001": "r50k_base",
    "text-ada-001": "r50k_base",
    "davinci": "r50k_base",
    "curie": "r50k_base",
    "babbage": "r50k_base",
    "ada": "r50k_base",
    "code-davinci-002": "p50k_base",
    "code-davinci-001": "p50k_base",
    "code-cushman-002": "p50k_base",
    "code-cushman-001": "p50k_base",
    "davinci-codex": "p50k_base",
    "cushman-codex": "p50k_base",
    "text-davinci-edit-001": "p50k_edit",
    "code-davinci-edit-001": "p50k_edit",
    "text-similarity-davinci-001": "r50k_base",
    "text-similarity-curie-001": "r50k_base",
    "text-similarity-babbage-001": "r50k_base",
    "text-similarity-ada-001": "r50k_base",
    "text-search-davinci-doc-001": "r50k_base",
    "text-search-curie-doc-001": "r50k_base",
    "text-search-babbage-doc-001": "r50k_base",
    "text-search-ada-doc-001": "r50k_base",
    "code-search-babbage-code-001": "r50k_base",
    "code-search-ada-code-001": "r50k_base",
    "gpt2": "gpt2",
    "gpt-2": "gpt2",
}

_ENCODING_CACHE: dict[str, "Encoding"] = {}
_CACHE_LOCK = threading.Lock()


def _get_cache_dir() -> pathlib.Path:
    env_dir = os.environ.get("PULSETOK_CACHE_DIR")
    if env_dir:
        p = pathlib.Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    candidates: list[pathlib.Path] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(pathlib.Path(local_app) / "pulsetok" / "Cache")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        candidates.append(pathlib.Path(xdg_cache) / "pulsetok")
    try:
        candidates.append(pathlib.Path.home() / ".cache" / "pulsetok")
    except RuntimeError:
        pass
    candidates.append(pathlib.Path(tempfile.gettempdir()) / "pulsetok-cache")

    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / f".probe_{os.getpid()}"
            probe.write_bytes(b"")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return pathlib.Path(tempfile.gettempdir())


def _find_or_fetch_tiktoken_bytes(url: str, expected_sha256: str, cache_dir: pathlib.Path) -> bytes:
    url_sha1 = hashlib.sha1(url.encode("utf-8")).hexdigest()
    search_dirs: list[pathlib.Path] = []
    for env_key in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
        val = os.environ.get(env_key)
        if val:
            search_dirs.append(pathlib.Path(val))
    search_dirs.append(cache_dir / "tiktoken_blobs")
    search_dirs.append(pathlib.Path(tempfile.gettempdir()) / "data-gym-cache")
    # Also check repo `build/vocab` when running offline inside isolated verification sandboxes
    repo_vocab = pathlib.Path(__file__).resolve().parents[2] / "build" / "vocab"
    if repo_vocab.is_dir():
        search_dirs.append(repo_vocab)

    for d in search_dirs:
        cand = d / url_sha1
        if cand.is_file():
            data = cand.read_bytes()
            if hashlib.sha256(data).hexdigest() == expected_sha256:
                return data

    req = urllib.request.Request(url, headers={"User-Agent": f"pulsetok/{__version__}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual_sha256}"
        )

    blob_dir = cache_dir / "tiktoken_blobs"
    try:
        blob_dir.mkdir(parents=True, exist_ok=True)
        tmp = blob_dir / f".tmp_{url_sha1}_{os.getpid()}_{threading.get_ident()}"
        tmp.write_bytes(data)
        os.replace(tmp, blob_dir / url_sha1)
    except OSError:
        pass
    return data


def _classify_pat_str_to_preset(pat_str: str) -> str:
    if "Lu" in pat_str and "Ll" in pat_str:
        return "o200k_base"
    if "{1,3}" in pat_str:
        return "cl100k_base"
    if r"\p{L}" in pat_str:
        return "r50k_base"
    raise ValueError(
        f"Unsupported custom pat_str {pat_str!r}; pulsetok supports r50k/gpt2, cl100k, and o200k patterns."
    )


def _pack_bitset_bytes(indices: Collection[int]) -> bytes:
    buf = bytearray(_BITSET_BYTES)
    for idx in indices:
        if 0 <= idx < 2048:
            buf[idx >> 3] |= 1 << (idx & 7)
    return bytes(buf)


def _clean_surrogates(text: str) -> str:
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _raise_disallowed_token_msg(matched: str) -> None:
    raise ValueError(
        f"Encountered text corresponding to disallowed special token {matched!r}.\n"
        "If you want this text to be encoded as a special token, "
        f"pass it to `allowed_special`, e.g. `allowed_special={{{matched!r}, ...}}`.\n"
        "If you want this text to be encoded as ordinary text, disable the check for this token "
        f"by passing `disallowed_special=(enc.special_tokens_set - {{{matched!r}}})`.\n"
        "To disable this check for all special tokens, pass `disallowed_special=()`.\n"
    )


class Encoding:
    """Drop-in `tiktoken.Encoding` replacement backed by `pulsetok` C11."""

    def __init__(
        self,
        name: str,
        *,
        pat_str: str = "",
        mergeable_ranks: Mapping[bytes, int] | None = None,
        special_tokens: Mapping[str, int] | None = None,
        explicit_n_vocab: int | None = None,
        _core: Any = None,
        _use_text_decoder: bool = False,
    ) -> None:
        self.name = name
        self._use_text_decoder = _use_text_decoder
        if _core is not None:
            self._core = _core
        else:
            if mergeable_ranks is None:
                raise TypeError(
                    "Encoding() requires `mergeable_ranks` (or call `pulsetok.get_encoding(name)`)."
                )
            preset = _classify_pat_str_to_preset(pat_str)
            lines = [
                base64.b64encode(tok_bytes) + b" " + str(rank).encode("ascii")
                for tok_bytes, rank in mergeable_ranks.items()
            ]
            raw_tiktoken = b"\n".join(lines) + b"\n"
            spec_pairs = list((special_tokens or {}).items())
            self._core = _cext.Encoder.from_tiktoken_mem(preset, raw_tiktoken, spec_pairs)

        self.max_token_value: int = int(self._core.max_token_value())
        if explicit_n_vocab is not None:
            self.n_vocab: int = int(explicit_n_vocab)
        else:
            self.n_vocab = self.max_token_value + 1

        self._pat_str = pat_str
        self._special_tokens: dict[str, int] = {}
        self._special_str_to_indices: dict[str, list[int]] = {}
        self._special_token_ids: set[int] = set()
        for idx, (raw_bytes, tid, is_spec) in enumerate(self._core.special_tokens_list()):
            if not is_spec:
                continue
            s = raw_bytes.decode("utf-8", errors="surrogatepass")
            self._special_tokens[s] = int(tid)
            self._special_str_to_indices.setdefault(s, []).append(idx)
            self._special_token_ids.add(int(tid))

        self.special_tokens_set: set[str] = set(self._special_tokens.keys())
        self._cached_token_byte_values: list[bytes] | None = None

    @property
    def _mergeable_ranks(self) -> dict[bytes, int]:
        return {b: self._core.encode_single_token(b) for b in self.token_byte_values()}

    @property
    def eot_token(self) -> int:
        if "<|endoftext|>" in self._special_tokens:
            return self._special_tokens["<|endoftext|>"]
        for cand in ("</s>", "<eos>", "<|eot_id|>", "[SEP]"):
            if cand in self._special_tokens:
                return self._special_tokens[cand]
        raise KeyError(f"Encoding {self.name!r} does not define an <|endoftext|> token")

    def is_special_token(self, token: int) -> bool:
        return token in self._special_token_ids

    def _resolve_special_policy(
        self,
        allowed_special: Literal["all"] | AbstractSet[str],
        disallowed_special: Literal["all"] | Collection[str],
    ) -> tuple[int, bytes | None, bytes | None, bool, AbstractSet[str], re.Pattern[str] | None]:
        if isinstance(allowed_special, str) and allowed_special != "all":
            raise ValueError("`allowed_special` must be 'all' or a set of special token strings")
        if isinstance(disallowed_special, str) and disallowed_special != "all":
            raise ValueError("`disallowed_special` must be 'all' or a collection of strings")

        if allowed_special == "all" and (disallowed_special == "all" or not disallowed_special):
            return (_SPECIAL_ALLOW_ALL, None, None, False, frozenset(), None)

        if not allowed_special:
            if disallowed_special == "all":
                return (_SPECIAL_DISALLOW_ALL, None, None, False, self.special_tokens_set, None)
            if not disallowed_special:
                return (_SPECIAL_IGNORE_ALL, None, None, False, frozenset(), None)

        allowed_set = self.special_tokens_set if allowed_special == "all" else set(allowed_special)
        extra_rx: re.Pattern[str] | None = None
        if disallowed_special == "all":
            disallowed_set: set[str] = self.special_tokens_set - allowed_set
            use_custom_dis = False
            dis_bytes = None
        else:
            disallowed_set = set(disallowed_special)
            extra = [s for s in disallowed_set if s not in self.special_tokens_set and s]
            if extra:
                extra.sort(key=len, reverse=True)
                extra_rx = re.compile("|".join(re.escape(s) for s in extra))
            use_custom_dis = True
            dis_indices: list[int] = []
            for tok in disallowed_set:
                dis_indices.extend(self._special_str_to_indices.get(tok, ()))
            dis_bytes = _pack_bitset_bytes(dis_indices)

        allow_indices: list[int] = []
        for tok in allowed_set:
            allow_indices.extend(self._special_str_to_indices.get(tok, ()))
        allow_bytes = _pack_bitset_bytes(allow_indices)
        return (_SPECIAL_ALLOW_MASK, allow_bytes, dis_bytes, use_custom_dis, disallowed_set, extra_rx)

    def _raise_disallowed_special(
        self, text: str, err_byte_offset: int, disallowed_set: AbstractSet[str]
    ) -> None:
        tail = text.encode("utf-8")[err_byte_offset:]
        matched = "<special>"
        best_len = -1
        for cand in disallowed_set:
            cb = cand.encode("utf-8")
            if len(cb) > best_len and tail.startswith(cb):
                matched = cand
                best_len = len(cb)
        _raise_disallowed_token_msg(matched)

    def encode_ordinary(self, text: str) -> list[int]:
        try:
            if len(text) >= 131072:
                return self._core.encode_ordinary_parallel(text, 0)
            return self._core.encode_ordinary(text)
        except UnicodeEncodeError:
            text = _clean_surrogates(text)
            if len(text) >= 131072:
                return self._core.encode_ordinary_parallel(text, 0)
            return self._core.encode_ordinary(text)

    def encode(
        self,
        text: str,
        *,
        allowed_special: Literal["all"] | AbstractSet[str] = set(),
        disallowed_special: Literal["all"] | Collection[str] = "all",
    ) -> list[int]:
        mode, allow_b, dis_b, custom_dis, dis_set, extra_rx = self._resolve_special_policy(
            allowed_special, disallowed_special
        )
        if extra_rx is not None:
            m = extra_rx.search(text)
            if m is not None:
                _raise_disallowed_token_msg(m.group(0))
        if mode == _SPECIAL_IGNORE_ALL:
            return self.encode_ordinary(text)
        try:
            res = self._core.encode_bitset(text, mode, allow_b, dis_b, custom_dis)
        except UnicodeEncodeError:
            text = _clean_surrogates(text)
            res = self._core.encode_bitset(text, mode, allow_b, dis_b, custom_dis)
        if type(res) is tuple:
            self._raise_disallowed_special(text, res[0], dis_set)
        return res

    def encode_to_numpy(
        self,
        text: str,
        *,
        allowed_special: Literal["all"] | AbstractSet[str] = set(),
        disallowed_special: Literal["all"] | Collection[str] = "all",
    ) -> Any:
        import numpy as np

        mode, allow_b, dis_b, custom_dis, dis_set, extra_rx = self._resolve_special_policy(
            allowed_special, disallowed_special
        )
        if extra_rx is not None:
            m = extra_rx.search(text)
            if m is not None:
                _raise_disallowed_token_msg(m.group(0))
        try:
            raw = self._core.encode_to_u32_bytes(text, mode, allow_b, dis_b, custom_dis)
        except UnicodeEncodeError:
            text = _clean_surrogates(text)
            raw = self._core.encode_to_u32_bytes(text, mode, allow_b, dis_b, custom_dis)
        if type(raw) is tuple:
            self._raise_disallowed_special(text, raw[0], dis_set)
        return np.frombuffer(raw, dtype=np.uint32).copy()

    def encode_ordinary_batch(self, text: Sequence[str], *, num_threads: int = 8) -> list[list[int]]:
        try:
            return self._core.encode_batch_c(
                text, num_threads, _SPECIAL_IGNORE_ALL, None, None, False, False
            )
        except UnicodeEncodeError:
            cleaned = [_clean_surrogates(t) for t in text]
            return self._core.encode_batch_c(
                cleaned, num_threads, _SPECIAL_IGNORE_ALL, None, None, False, False
            )

    def encode_batch(
        self,
        text: Sequence[str],
        *,
        num_threads: int = 8,
        allowed_special: Literal["all"] | AbstractSet[str] = set(),
        disallowed_special: Literal["all"] | Collection[str] = "all",
    ) -> list[list[int]]:
        mode, allow_b, dis_b, custom_dis, dis_set, extra_rx = self._resolve_special_policy(
            allowed_special, disallowed_special
        )
        if extra_rx is not None:
            for doc in text:
                m = extra_rx.search(doc)
                if m is not None:
                    _raise_disallowed_token_msg(m.group(0))
        try:
            res = self._core.encode_batch_c(
                text, num_threads, mode, allow_b, dis_b, custom_dis, False
            )
        except UnicodeEncodeError:
            text = [_clean_surrogates(t) for t in text]
            res = self._core.encode_batch_c(
                text, num_threads, mode, allow_b, dis_b, custom_dis, False
            )
        if type(res) is tuple:
            doc_idx, err_off = res
            self._raise_disallowed_special(text[doc_idx], err_off, dis_set)
        return res

    def count(
        self,
        text: str,
        *,
        allowed_special: Literal["all"] | AbstractSet[str] = set(),
        disallowed_special: Literal["all"] | Collection[str] = "all",
    ) -> int:
        mode, allow_b, dis_b, custom_dis, dis_set, extra_rx = self._resolve_special_policy(
            allowed_special, disallowed_special
        )
        if extra_rx is not None:
            m = extra_rx.search(text)
            if m is not None:
                _raise_disallowed_token_msg(m.group(0))
        if mode == _SPECIAL_IGNORE_ALL:
            return self.count_ordinary(text)
        try:
            res = self._core.count_bitset(text, mode, allow_b, dis_b, custom_dis)
        except UnicodeEncodeError:
            text = _clean_surrogates(text)
            res = self._core.count_bitset(text, mode, allow_b, dis_b, custom_dis)
        if type(res) is tuple:
            self._raise_disallowed_special(text, res[0], dis_set)
        return int(res)

    def count_ordinary(self, text: str) -> int:
        try:
            if len(text) >= 131072:
                return int(self._core.encode_to_buffer_parallel(text, 0))
            return int(self._core.encode_to_buffer(text))
        except UnicodeEncodeError:
            text = _clean_surrogates(text)
            if len(text) >= 131072:
                return int(self._core.encode_to_buffer_parallel(text, 0))
            return int(self._core.encode_to_buffer(text))

    def count_batch(
        self,
        text: Sequence[str],
        *,
        num_threads: int = 8,
        allowed_special: Literal["all"] | AbstractSet[str] = set(),
        disallowed_special: Literal["all"] | Collection[str] = "all",
    ) -> list[int]:
        mode, allow_b, dis_b, custom_dis, dis_set, extra_rx = self._resolve_special_policy(
            allowed_special, disallowed_special
        )
        if extra_rx is not None:
            for doc in text:
                m = extra_rx.search(doc)
                if m is not None:
                    _raise_disallowed_token_msg(m.group(0))
        try:
            res = self._core.encode_batch_c(
                text, num_threads, mode, allow_b, dis_b, custom_dis, True
            )
        except UnicodeEncodeError:
            text = [_clean_surrogates(t) for t in text]
            res = self._core.encode_batch_c(
                text, num_threads, mode, allow_b, dis_b, custom_dis, True
            )
        if type(res) is tuple:
            doc_idx, err_off = res
            self._raise_disallowed_special(text[doc_idx], err_off, dis_set)
        return res

    def encode_single_token(self, text_or_bytes: str | bytes) -> int:
        return int(self._core.encode_single_token(text_or_bytes))

    def decode_bytes(self, tokens: Sequence[int]) -> bytes:
        if self._use_text_decoder:
            return self._core.decode_text_bytes(tokens)
        return self._core.decode_bytes(tokens)

    def decode(self, tokens: Sequence[int], errors: str = "replace") -> str:
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_bytes_batch(
        self, batch: Sequence[Sequence[int]], *, num_threads: int = 8
    ) -> list[bytes]:
        _ = num_threads
        return [self.decode_bytes(seq) for seq in batch]

    def decode_batch(
        self, batch: Sequence[Sequence[int]], *, errors: str = "replace", num_threads: int = 8
    ) -> list[str]:
        _ = num_threads
        return [self.decode(seq, errors=errors) for seq in batch]

    def decode_single_token_bytes(self, token: int) -> bytes:
        return self._core.decode_single_token_bytes(token)

    def decode_tokens_bytes(self, tokens: Sequence[int]) -> list[bytes]:
        return self._core.decode_tokens_bytes(tokens)

    def decode_with_offsets(self, tokens: Sequence[int]) -> tuple[str, list[int]]:
        token_bytes = self.decode_tokens_bytes(tokens)
        text_len = 0
        offsets: list[int] = []
        for token in token_bytes:
            first_is_cont = bool(token) and (0x80 <= token[0] < 0xC0)
            offsets.append(max(0, text_len - int(first_is_cont)))
            text_len += sum(1 for c in token if not (0x80 <= c < 0xC0))
        text = b"".join(token_bytes).decode("utf-8", errors="strict")
        return text, offsets

    def token_byte_values(self) -> list[bytes]:
        if self._cached_token_byte_values is None:
            vals = self._core.token_byte_values()
            vals.sort()
            self._cached_token_byte_values = vals
        return list(self._cached_token_byte_values)

    def __repr__(self) -> str:
        return f"<Encoding {self.name!r}>"


def list_encoding_names() -> list[str]:
    return list(_TIKTOKEN_BLOBS.keys())


def get_encoding(encoding_name: str) -> Encoding:
    with _CACHE_LOCK:
        cached = _ENCODING_CACHE.get(encoding_name)
        if cached is not None:
            return cached

    if encoding_name not in _TIKTOKEN_BLOBS:
        raise ValueError(
            f"Unknown encoding {encoding_name!r}. Supported encodings: {list_encoding_names()}"
        )

    url, expected_sha256 = _TIKTOKEN_BLOBS[encoding_name]
    cache_dir = _get_cache_dir()
    ptok_cache_path = cache_dir / f"{encoding_name}.v3_{expected_sha256[:12]}.ptok"

    core = None
    if ptok_cache_path.is_file():
        try:
            core = _cext.Encoder(str(ptok_cache_path), True, False)
        except ValueError:
            core = None

    if core is None:
        # Also check repo `build/vocab/{encoding_name}.ptok` for offline tests
        repo_ptok = pathlib.Path(__file__).resolve().parents[2] / "build" / "vocab" / f"{encoding_name}.ptok"
        if repo_ptok.is_file():
            try:
                core = _cext.Encoder(str(repo_ptok), True, False)
            except ValueError:
                core = None

    if core is None:
        raw_bytes = _find_or_fetch_tiktoken_bytes(url, expected_sha256, cache_dir)
        core = _cext.Encoder.from_tiktoken_mem(encoding_name, raw_bytes)
        try:
            tmp_ptok = cache_dir / f".tmp_{encoding_name}_{os.getpid()}_{threading.get_ident()}.ptok"
            core.save_ptok(str(tmp_ptok))
            os.replace(tmp_ptok, ptok_cache_path)
            core = _cext.Encoder(str(ptok_cache_path), True, False)
        except OSError:
            pass

    enc = Encoding(encoding_name, _core=core)
    with _CACHE_LOCK:
        existing = _ENCODING_CACHE.get(encoding_name)
        if existing is not None:
            return existing
        _ENCODING_CACHE[encoding_name] = enc
    return enc


def encoding_name_for_model(model_name: str) -> str:
    if model_name in MODEL_TO_ENCODING:
        return MODEL_TO_ENCODING[model_name]
    for prefix, enc_name in MODEL_PREFIX_TO_ENCODING.items():
        if model_name.startswith(prefix):
            return enc_name
    raise KeyError(
        f"Could not automatically map {model_name!r} to a tokeniser. "
        "Please use `pulsetok.get_encoding` to explicitly get the tokeniser you expect."
    )


def encoding_for_model(model_name: str) -> Encoding:
    return get_encoding(encoding_name_for_model(model_name))


class HFEncoding:
    """Lightweight `tokenizers.Encoding`-compatible result object."""

    __slots__ = ("ids", "_enc")

    def __init__(self, ids: list[int], enc: Encoding) -> None:
        self.ids = ids
        self._enc = enc

    @property
    def tokens(self) -> list[str]:
        return [
            b.decode("utf-8", errors="replace") for b in self._enc.decode_tokens_bytes(self.ids)
        ]

    def __len__(self) -> int:
        return len(self.ids)

    def __repr__(self) -> str:
        return f"HFEncoding(num_tokens={len(self.ids)})"


class HFTokenizerAdapter:
    """Adapter exposing HuggingFace `tokenizers.Tokenizer`-style `.encode(...) -> HFEncoding`."""

    def __init__(self, tok: "Tokenizer") -> None:
        self._tok = tok

    def encode(self, sequence: str, add_special_tokens: bool = False) -> HFEncoding:
        ids = self._tok.encode(sequence, add_special_tokens=add_special_tokens)
        return HFEncoding(ids, self._tok._enc)

    def encode_batch(
        self, input: Sequence[str], add_special_tokens: bool = False
    ) -> list[HFEncoding]:
        batch_ids = self._tok.encode_batch(input, add_special_tokens=add_special_tokens)
        return [HFEncoding(ids, self._tok._enc) for ids in batch_ids]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = False
    ) -> list[str]:
        return self._tok.decode_batch(sequences, skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def id_to_token(self, id: int) -> str | None:
        return self._tok.id_to_token(id)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self._tok.get_vocab_size(with_added_tokens=with_added_tokens)


class Tokenizer:
    """Fast C11 HuggingFace `tokenizer.json` loader (supporting BPE, Unigram, and WordPiece)."""

    def __init__(self, _core: Any, *, name: str = "hf_tokenizer") -> None:
        self._core = _core
        self._enc = Encoding(name, _core=_core, _use_text_decoder=True)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], *, cache_ptok: bool = True) -> "Tokenizer":
        p = pathlib.Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        if p.suffix == ".ptok":
            return cls(_cext.Encoder(str(p), True, False), name=p.stem)

        raw = p.read_bytes()
        if cache_ptok:
            digest = hashlib.sha256(raw).hexdigest()[:20]
            cache_dir = _get_cache_dir()
            ptok_path = cache_dir / f"hf_{digest}.v3.ptok"
            if ptok_path.is_file():
                try:
                    return cls(_cext.Encoder(str(ptok_path), True, False), name=p.stem)
                except ValueError:
                    pass
            core = _cext.Encoder.from_hf_json_str(raw.decode("utf-8"))
            try:
                tmp = cache_dir / f".tmp_hf_{digest}_{os.getpid()}_{threading.get_ident()}.ptok"
                core.save_ptok(str(tmp))
                os.replace(tmp, ptok_path)
                core = _cext.Encoder(str(ptok_path), True, False)
            except OSError:
                pass
            return cls(core, name=p.stem)

        return cls(_cext.Encoder.from_hf_json_str(raw.decode("utf-8")), name=p.stem)

    @classmethod
    def from_str(cls, json_str: str) -> "Tokenizer":
        return cls(_cext.Encoder.from_hf_json_str(json_str))

    @classmethod
    def from_buffer(cls, buffer: bytes | bytearray | memoryview) -> "Tokenizer":
        return cls(_cext.Encoder.from_hf_json_str(bytes(buffer).decode("utf-8")))

    @classmethod
    def from_pretrained(
        cls,
        identifier: str,
        *,
        revision: str = "main",
        auth_token: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> "Tokenizer":
        local_candidate = pathlib.Path(identifier)
        if local_candidate.is_file():
            return cls.from_file(local_candidate)
        if local_candidate.is_dir() and (local_candidate / "tokenizer.json").is_file():
            return cls.from_file(local_candidate / "tokenizer.json")

        # Check local HuggingFace Hub cache first for zero-network offline loads
        hf_hub_dirs: list[pathlib.Path] = []
        for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            if os.environ.get(env_key):
                hf_hub_dirs.append(pathlib.Path(os.environ[env_key]))
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            hf_hub_dirs.append(pathlib.Path(hf_home) / "hub")
        try:
            hf_hub_dirs.append(pathlib.Path.home() / ".cache" / "huggingface" / "hub")
        except RuntimeError:
            pass

        model_dir_name = "models--" + identifier.replace("/", "--")
        for hub_dir in hf_hub_dirs:
            mroot = hub_dir / model_dir_name
            ref_file = mroot / "refs" / revision
            if ref_file.is_file():
                commit = ref_file.read_text(encoding="utf-8").strip()
                snap_tok = mroot / "snapshots" / commit / "tokenizer.json"
                if snap_tok.is_file():
                    return cls.from_file(snap_tok)
            snaps = mroot / "snapshots"
            if snaps.is_dir():
                for child in sorted(snaps.iterdir(), reverse=True):
                    if (child / "tokenizer.json").is_file():
                        return cls.from_file(child / "tokenizer.json")

        cdir = pathlib.Path(cache_dir) if cache_dir is not None else (_get_cache_dir() / "hf_hub")
        safe_key = hashlib.sha256(f"{identifier}@{revision}".encode("utf-8")).hexdigest()[:20]
        cached_json = cdir / f"{safe_key}_tokenizer.json"
        if not cached_json.is_file():
            quoted_id = "/".join(urllib.parse.quote(part, safe="") for part in identifier.split("/"))
            quoted_rev = urllib.parse.quote(revision, safe="")
            url = f"https://huggingface.co/{quoted_id}/resolve/{quoted_rev}/tokenizer.json"
            headers = {"User-Agent": f"pulsetok/{__version__}"}
            tok = (
                auth_token
                or os.environ.get("HF_TOKEN")
                or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            )
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            cdir.mkdir(parents=True, exist_ok=True)
            tmp = cdir / f".tmp_{safe_key}_{os.getpid()}.json"
            tmp.write_bytes(data)
            os.replace(tmp, cached_json)

        inst = cls.from_file(cached_json)
        inst._enc.name = identifier
        return inst

    def as_tiktoken(self) -> Encoding:
        return self._enc

    def as_hf(self) -> HFTokenizerAdapter:
        return HFTokenizerAdapter(self)

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        allowed_special: Literal["all"] | AbstractSet[str] = "all",
    ) -> list[int]:
        _ = add_special_tokens
        return self._enc.encode(text, allowed_special=allowed_special, disallowed_special=())

    def encode_ordinary(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        num_threads: int = 8,
        add_special_tokens: bool = False,
        allowed_special: Literal["all"] | AbstractSet[str] = "all",
    ) -> list[list[int]]:
        _ = add_special_tokens
        return self._enc.encode_batch(
            texts, num_threads=num_threads, allowed_special=allowed_special, disallowed_special=()
        )

    def count(self, text: str) -> int:
        return self._enc.count(text, allowed_special="all", disallowed_special=())

    def count_batch(self, texts: Sequence[str], *, num_threads: int = 8) -> list[int]:
        return self._enc.count_batch(
            texts, num_threads=num_threads, allowed_special="all", disallowed_special=()
        )

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        if skip_special_tokens and self._enc._special_token_ids:
            spec_ids = self._enc._special_token_ids
            ids = [t for t in ids if t not in spec_ids]
        return self._enc.decode(ids)

    def decode_batch(
        self, sequences: Sequence[Sequence[int]], *, skip_special_tokens: bool = False
    ) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]

    def token_to_id(self, token: str | bytes) -> int | None:
        try:
            return self._enc.encode_single_token(token)
        except KeyError:
            return None

    def id_to_token(self, token_id: int) -> str | None:
        try:
            return self._enc.decode_single_token_bytes(token_id).decode("utf-8", errors="replace")
        except KeyError:
            return None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        if with_added_tokens:
            return int(self._core.mergeable_count()) + len(self._core.special_tokens_list())
        return int(self._core.mergeable_count())


from . import model as model  # noqa: E402
from . import registry as registry  # noqa: E402

__all__ = [
    "Encoding",
    "HFEncoding",
    "HFTokenizerAdapter",
    "MODEL_PREFIX_TO_ENCODING",
    "MODEL_TO_ENCODING",
    "Tokenizer",
    "__version__",
    "encoding_for_model",
    "encoding_name_for_model",
    "get_encoding",
    "list_encoding_names",
    "model",
    "registry",
]
