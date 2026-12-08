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
import stat
import sys
import tempfile
import threading
import urllib.error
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
_ZERO_BITSET_BYTES = bytes(_BITSET_BYTES)

_R50K_PAT_STR = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""
)
_CL100K_PAT_STR = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)
_O200K_PAT_STR = "|".join(
    [
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)

_PRESET_PAT_STR: dict[str, str] = {
    "gpt2": _R50K_PAT_STR,
    "r50k_base": _R50K_PAT_STR,
    "p50k_base": _R50K_PAT_STR,
    "p50k_edit": _R50K_PAT_STR,
    "cl100k_base": _CL100K_PAT_STR,
    "o200k_base": _O200K_PAT_STR,
    "o200k_harmony": _O200K_PAT_STR,
}

_KNOWN_PAT_STR_TO_PRESET: dict[str, str] = {
    _R50K_PAT_STR: "r50k_base",
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""": "r50k_base",
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""": "r50k_base",
    _CL100K_PAT_STR: "cl100k_base",
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+$|\s*[\r\n]+|\s+(?!\S)|\s+""": "cl100k_base",
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+$|\s*[\r\n]+|\s+(?!\S)|\s+""": "cl100k_base",
    _O200K_PAT_STR: "o200k_base",
}


def _build_gpt2_byte_unicode_tables() -> tuple[list[str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2c = [""] * 256
    c2b: dict[str, int] = {}
    for b, c in zip(bs, cs):
        ch = chr(c)
        b2c[b] = ch
        c2b[ch] = b
    return b2c, c2b


_GPT2_BYTE_TO_CHAR, _GPT2_CHAR_TO_BYTE = _build_gpt2_byte_unicode_tables()


def _reset_locks_after_fork() -> None:
    global _CACHE_LOCK
    _CACHE_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_locks_after_fork)


def _atomic_write_bytes(target: pathlib.Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".ptok_tmp_")
    try:
        mv = memoryview(data)
        off = 0
        while off < len(mv):
            off += os.write(fd, mv[off:])
        os.close(fd)
        fd = -1
        os.replace(tmp_name, target)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_save_ptok(core: Any, target: pathlib.Path) -> None:
    _atomic_write_bytes(target, core.to_ptok_bytes())


def _verify_private_cache_dir(cand: pathlib.Path, *, strict_private: bool = False) -> bool:
    try:
        if cand.is_symlink():
            return False
        cand.mkdir(parents=True, exist_ok=True, mode=0o700)
        st = os.lstat(cand)
        if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
            return False
        if hasattr(os, "geteuid"):
            if st.st_uid != os.geteuid():
                return False
            bad_mask = 0o077 if strict_private else 0o022
            if (st.st_mode & bad_mask) != 0:
                return False
        fd, tmp_name = tempfile.mkstemp(dir=str(cand), prefix=".probe_")
        os.close(fd)
        os.unlink(tmp_name)
        return True
    except OSError:
        return False


def _get_cache_dir() -> pathlib.Path:
    env_dir = os.environ.get("PULSETOK_CACHE_DIR")
    if env_dir:
        p = pathlib.Path(env_dir)
        if _verify_private_cache_dir(p, strict_private=False):
            return p
        raise PermissionError(f"Invalid, group/world-writable, or unowned PULSETOK_CACHE_DIR: {p}")

    candidates: list[tuple[pathlib.Path, bool]] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append((pathlib.Path(local_app) / "pulsetok" / "Cache", False))
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        candidates.append((pathlib.Path(xdg_cache) / "pulsetok", False))
    try:
        candidates.append((pathlib.Path.home() / ".cache" / "pulsetok", False))
    except RuntimeError:
        pass
    uid_suffix = str(os.geteuid()) if hasattr(os, "geteuid") else str(os.getpid())
    candidates.append((pathlib.Path(tempfile.gettempdir()) / f"pulsetok-cache-{uid_suffix}", True))

    for cand, strict_private in candidates:
        if _verify_private_cache_dir(cand, strict_private=strict_private):
            return cand
    return pathlib.Path(tempfile.mkdtemp(prefix="pulsetok-cache-"))


def _find_or_fetch_tiktoken_bytes(url: str, expected_sha256: str, cache_dir: pathlib.Path) -> bytes:
    url_sha1 = hashlib.sha1(url.encode("utf-8")).hexdigest()
    blobs_dir = cache_dir / "tiktoken_blobs"
    blobs_dir_ok = _verify_private_cache_dir(blobs_dir, strict_private=False)
    search_dirs: list[pathlib.Path] = []
    for env_key in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
        val = os.environ.get(env_key)
        if val:
            search_dirs.append(pathlib.Path(val))
    if blobs_dir_ok:
        search_dirs.append(blobs_dir)
    search_dirs.append(pathlib.Path(tempfile.gettempdir()) / "data-gym-cache")
    # Also check repo `build/vocab` when running offline inside isolated verification sandboxes
    repo_vocab = pathlib.Path(__file__).resolve().parents[2] / "build" / "vocab"
    if repo_vocab.is_dir():
        search_dirs.append(repo_vocab)

    for d in search_dirs:
        cand = d / url_sha1
        try:
            if cand.is_file():
                data = cand.read_bytes()
                if hashlib.sha256(data).hexdigest() == expected_sha256:
                    return data
        except OSError:
            continue

    req = urllib.request.Request(url, headers={"User-Agent": f"pulsetok/{__version__}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual_sha256}"
        )

    if blobs_dir_ok:
        try:
            _atomic_write_bytes(blobs_dir / url_sha1, data)
        except OSError:
            pass
    return data


def _classify_pat_str_to_preset(pat_str: str) -> str:
    preset = _KNOWN_PAT_STR_TO_PRESET.get(pat_str)
    if preset is not None:
        return preset
    raise ValueError(
        f"Unsupported custom pat_str {pat_str!r}; pulsetok only accepts exact official "
        "r50k/gpt2/p50k, cl100k_base, or o200k_base regex patterns."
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
            exp_nv = int(explicit_n_vocab)
            if _core is None and mergeable_ranks is not None:
                n_total = len(mergeable_ranks) + len(special_tokens or {})
                if n_total != exp_nv:
                    raise ValueError(
                        f"explicit_n_vocab ({exp_nv}) != len(mergeable_ranks) + len(special_tokens) ({n_total})"
                    )
                if self.max_token_value != exp_nv - 1:
                    raise ValueError(
                        f"max_token_value ({self.max_token_value}) != explicit_n_vocab - 1 ({exp_nv - 1})"
                    )
            self.n_vocab: int = exp_nv
        else:
            self.n_vocab = self.max_token_value + 1

        self._pat_str = pat_str or _PRESET_PAT_STR.get(name, "")
        self._special_tokens: dict[str, int] = {}
        self._special_str_to_indices: dict[str, list[int]] = {}
        self._special_token_ids: set[int] = set()
        for idx, (raw_bytes, tid, is_spec, _raw_key_bytes) in enumerate(
            self._core.special_tokens_list()
        ):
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

    def _check_disallowed_on_raw_str(self, raw_text: str, disallowed_set: AbstractSet[str]) -> None:
        if not disallowed_set:
            return
        best_pos: int | None = None
        best_match = ""
        for cand in disallowed_set:
            if not cand:
                continue
            idx = raw_text.find(cand)
            if idx >= 0 and (
                best_pos is None
                or idx < best_pos
                or (idx == best_pos and len(cand) > len(best_match))
            ):
                best_pos = idx
                best_match = cand
        if best_pos is not None:
            _raise_disallowed_token_msg(best_match)

    @staticmethod
    def _post_surrogate_policy(
        mode: int, allow_b: bytes | None
    ) -> tuple[int, bytes | None, bytes | None, bool]:
        if mode == _SPECIAL_DISALLOW_ALL:
            return (_SPECIAL_IGNORE_ALL, None, None, False)
        if mode == _SPECIAL_ALLOW_MASK:
            return (_SPECIAL_ALLOW_MASK, allow_b, _ZERO_BITSET_BYTES, True)
        return (mode, allow_b, None, False)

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
            self._check_disallowed_on_raw_str(text, dis_set)
            cleaned = _clean_surrogates(text)
            cmode, callow, cdis, ccustom = self._post_surrogate_policy(mode, allow_b)
            res = self._core.encode_bitset(cleaned, cmode, callow, cdis, ccustom)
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
            self._check_disallowed_on_raw_str(text, dis_set)
            cleaned = _clean_surrogates(text)
            cmode, callow, cdis, ccustom = self._post_surrogate_policy(mode, allow_b)
            raw = self._core.encode_to_u32_bytes(cleaned, cmode, callow, cdis, ccustom)
        if type(raw) is tuple:
            self._raise_disallowed_special(text, raw[0], dis_set)
        return np.frombuffer(raw, dtype=np.uint32).copy()

    def encode_ordinary_batch(self, text: Sequence[str], *, num_threads: int = 8) -> list[list[int]]:
        docs = tuple(text)
        try:
            return self._core.encode_batch_c(
                docs, num_threads, _SPECIAL_IGNORE_ALL, None, None, False, False
            )
        except UnicodeEncodeError:
            cleaned = tuple(_clean_surrogates(t) for t in docs)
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
        docs = tuple(text)
        mode, allow_b, dis_b, custom_dis, dis_set, extra_rx = self._resolve_special_policy(
            allowed_special, disallowed_special
        )
        if extra_rx is not None:
            for doc in docs:
                m = extra_rx.search(doc)
                if m is not None:
                    _raise_disallowed_token_msg(m.group(0))
        try:
            res = self._core.encode_batch_c(
                docs, num_threads, mode, allow_b, dis_b, custom_dis, False
            )
        except UnicodeEncodeError:
            for doc in docs:
                self._check_disallowed_on_raw_str(doc, dis_set)
            cleaned = tuple(_clean_surrogates(t) for t in docs)
            cmode, callow, cdis, ccustom = self._post_surrogate_policy(mode, allow_b)
            res = self._core.encode_batch_c(
                cleaned, num_threads, cmode, callow, cdis, ccustom, False
            )
        if type(res) is tuple:
            doc_idx, err_off = res
            self._raise_disallowed_special(docs[doc_idx], err_off, dis_set)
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
            self._check_disallowed_on_raw_str(text, dis_set)
            cleaned = _clean_surrogates(text)
            cmode, callow, cdis, ccustom = self._post_surrogate_policy(mode, allow_b)
            res = self._core.count_bitset(cleaned, cmode, callow, cdis, ccustom)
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
        docs = tuple(text)
        mode, allow_b, dis_b, custom_dis, dis_set, extra_rx = self._resolve_special_policy(
            allowed_special, disallowed_special
        )
        if extra_rx is not None:
            for doc in docs:
                m = extra_rx.search(doc)
                if m is not None:
                    _raise_disallowed_token_msg(m.group(0))
        try:
            res = self._core.encode_batch_c(
                docs, num_threads, mode, allow_b, dis_b, custom_dis, True
            )
        except UnicodeEncodeError:
            for doc in docs:
                self._check_disallowed_on_raw_str(doc, dis_set)
            cleaned = tuple(_clean_surrogates(t) for t in docs)
            cmode, callow, cdis, ccustom = self._post_surrogate_policy(mode, allow_b)
            res = self._core.encode_batch_c(
                cleaned, num_threads, cmode, callow, cdis, ccustom, True
            )
        if type(res) is tuple:
            doc_idx, err_off = res
            self._raise_disallowed_special(docs[doc_idx], err_off, dis_set)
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
    ptok_cache_path = cache_dir / f"{encoding_name}.v3r3_{expected_sha256[:32]}.ptok"

    core = None
    try:
        if ptok_cache_path.is_file() and not ptok_cache_path.is_symlink():
            core = _cext.Encoder(str(ptok_cache_path), True, False)
    except (OSError, ValueError):
        core = None

    if core is None:
        raw_bytes = _find_or_fetch_tiktoken_bytes(url, expected_sha256, cache_dir)
        core = _cext.Encoder.from_tiktoken_mem(encoding_name, raw_bytes)
        try:
            _atomic_save_ptok(core, ptok_cache_path)
            core = _cext.Encoder(str(ptok_cache_path), True, False)
        except (OSError, ValueError):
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


class _SafeHFRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strips `Authorization` header on cross-origin redirects and rejects non-HTTPS redirects."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        orig = urllib.parse.urlsplit(req.full_url)
        dest = urllib.parse.urlsplit(newurl)
        if dest.scheme.lower() != "https":
            raise urllib.error.URLError(f"Refusing non-HTTPS redirect to {newurl!r}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if (dest.scheme.lower(), dest.netloc.lower()) != (orig.scheme.lower(), orig.netloc.lower()):
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for k in list(hdr_dict.keys()):
                    if k.lower() == "authorization":
                        del hdr_dict[k]
        return new_req


_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_hf_repo_and_revision(identifier: str, revision: str) -> None:
    if not identifier or "\\" in identifier or identifier.startswith("/") or identifier.endswith("/"):
        raise ValueError(f"Invalid HuggingFace repository identifier: {identifier!r}")
    parts = identifier.split("/")
    if len(parts) > 2 or any(not p or p in (".", "..") for p in parts):
        raise ValueError(f"Invalid HuggingFace repository identifier: {identifier!r}")
    if not revision or "\\" in revision or revision.startswith("/") or revision.endswith("/"):
        raise ValueError(f"Invalid HuggingFace revision: {revision!r}")
    rev_parts = revision.split("/")
    if any(not p or p in (".", "..") for p in rev_parts):
        raise ValueError(f"Invalid HuggingFace revision: {revision!r}")


class HFEncoding:
    """Lightweight `tokenizers.Encoding`-compatible result object."""

    __slots__ = ("ids", "_tok")

    def __init__(self, ids: list[int], tok: "Tokenizer") -> None:
        self.ids = ids
        self._tok = tok

    @property
    def tokens(self) -> list[str]:
        out: list[str] = []
        for tid in self.ids:
            s = self._tok.id_to_token(tid)
            out.append(s if s is not None else "")
        return out

    def __len__(self) -> int:
        return len(self.ids)

    def __repr__(self) -> str:
        return f"HFEncoding(num_tokens={len(self.ids)})"


class HFTokenizerAdapter:
    """Adapter exposing HuggingFace `tokenizers.Tokenizer`-style `.encode(...) -> HFEncoding`."""

    def __init__(self, tok: "Tokenizer") -> None:
        self._tok = tok

    def encode(self, sequence: str, add_special_tokens: bool = True) -> HFEncoding:
        ids = self._tok.encode(sequence, add_special_tokens=add_special_tokens)
        return HFEncoding(ids, self._tok)

    def encode_batch(
        self, input: Sequence[str], add_special_tokens: bool = True
    ) -> list[HFEncoding]:
        batch_ids = self._tok.encode_batch(input, add_special_tokens=add_special_tokens)
        return [HFEncoding(ids, self._tok) for ids in batch_ids]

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
        self._is_byte_level: bool = bool(_core.is_byte_level())
        unsup, pre_ids, suf_ids = _core.post_processor_info()
        self._post_unsupported: bool = bool(unsup)
        self._post_prefix_ids: list[int] = [int(x) for x in pre_ids]
        self._post_suffix_ids: list[int] = [int(x) for x in suf_ids]
        self._added_id_to_str: dict[int, str] = {}
        self._added_key_to_id: dict[str, int] = {}
        for match_bytes, tid, _is_spec, raw_key_bytes in _core.special_tokens_list():
            match_s = match_bytes.decode("utf-8", errors="surrogatepass")
            key_s = raw_key_bytes.decode("utf-8", errors="surrogatepass")
            itid = int(tid)
            self._added_key_to_id[key_s] = itid
            if itid not in self._added_id_to_str:
                self._added_id_to_str[itid] = match_s

    def _apply_post_processor(self, ids: list[int]) -> list[int]:
        if self._post_unsupported:
            raise ValueError(
                "Unsupported HuggingFace post_processor for add_special_tokens=True"
            )
        if not self._post_prefix_ids and not self._post_suffix_ids:
            return ids
        return [*self._post_prefix_ids, *ids, *self._post_suffix_ids]

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], *, cache_ptok: bool = True) -> "Tokenizer":
        p = pathlib.Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        if p.suffix == ".ptok":
            return cls(_cext.Encoder(str(p), True, False), name=p.stem)

        raw = p.read_bytes()
        if cache_ptok:
            digest = hashlib.sha256(raw).hexdigest()[:32]
            cache_dir = _get_cache_dir()
            ptok_path = cache_dir / f"hf_{digest}.v3r3.ptok"
            try:
                if ptok_path.is_file() and not ptok_path.is_symlink():
                    return cls(_cext.Encoder(str(ptok_path), True, False), name=p.stem)
            except (OSError, ValueError):
                pass
            core = _cext.Encoder.from_hf_json_str(raw.decode("utf-8"))
            try:
                _atomic_save_ptok(core, ptok_path)
                core = _cext.Encoder(str(ptok_path), True, False)
            except (OSError, ValueError):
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
        local_files_only: bool = False,
    ) -> "Tokenizer":
        local_candidate = pathlib.Path(identifier)
        if local_candidate.is_file():
            return cls.from_file(local_candidate)
        if local_candidate.is_dir() and (local_candidate / "tokenizer.json").is_file():
            return cls.from_file(local_candidate / "tokenizer.json")

        _validate_hf_repo_and_revision(identifier, revision)
        is_immutable_commit = bool(_COMMIT_SHA_RE.match(revision))

        if cache_dir is not None:
            cdir = pathlib.Path(cache_dir)
        else:
            cdir = _get_cache_dir() / "hf_hub"
        blobs_dir = cdir / "blobs"
        refs_dir = cdir / "refs"
        for sub in (cdir, blobs_dir, refs_dir):
            if not _verify_private_cache_dir(sub, strict_private=False):
                raise PermissionError(f"Invalid, group/world-writable, or unowned cache_dir: {sub}")

        safe_key = hashlib.sha256(f"{identifier}@{revision}".encode("utf-8")).hexdigest()[:32]
        meta_path = refs_dir / f"{safe_key}.meta"

        def _read_cached_meta() -> tuple[pathlib.Path | None, str]:
            try:
                if not meta_path.is_file() or meta_path.is_symlink():
                    return (None, "")
                lines = meta_path.read_text(encoding="utf-8").splitlines()
                if not lines or not _SHA256_HEX_RE.match(lines[0]):
                    return (None, "")
                bsha = lines[0]
                etag_val = lines[1].strip() if len(lines) > 1 else ""
                bpath = blobs_dir / f"{bsha}.json"
                if not bpath.is_file() or bpath.is_symlink():
                    return (None, "")
                if hashlib.sha256(bpath.read_bytes()).hexdigest() != bsha:
                    return (None, "")
                return (bpath, etag_val)
            except OSError:
                return (None, "")

        def _find_local_hf_hub_snapshot() -> pathlib.Path | None:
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
                if is_immutable_commit:
                    snap_tok = mroot / "snapshots" / revision / "tokenizer.json"
                    if snap_tok.is_file():
                        return snap_tok
                else:
                    refs_root = mroot / "refs"
                    ref_file = refs_root / revision
                    try:
                        if (
                            refs_root.is_dir()
                            and ref_file.is_file()
                            and refs_root.resolve() in ref_file.resolve().parents
                        ):
                            commit = ref_file.read_text(encoding="utf-8").strip()
                            if _COMMIT_SHA_RE.match(commit):
                                snap_tok = mroot / "snapshots" / commit / "tokenizer.json"
                                if snap_tok.is_file():
                                    return snap_tok
                    except OSError:
                        pass
            return None

        def _load_named(tok_path: pathlib.Path) -> "Tokenizer":
            inst = cls.from_file(tok_path)
            inst._enc.name = identifier
            return inst

        offline_only = (
            bool(local_files_only)
            or os.environ.get("HF_HUB_OFFLINE") == "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        )
        cached_blob, prev_etag = _read_cached_meta()

        if is_immutable_commit:
            if cached_blob is not None:
                return _load_named(cached_blob)
            local_snap = _find_local_hf_hub_snapshot()
            if local_snap is not None:
                return _load_named(local_snap)
            if offline_only:
                raise FileNotFoundError(
                    f"Tokenizer {identifier!r}@{revision!r} not found in local cache (local_files_only=True)"
                )
        elif offline_only:
            if cached_blob is not None:
                return _load_named(cached_blob)
            local_snap = _find_local_hf_hub_snapshot()
            if local_snap is not None:
                return _load_named(local_snap)
            raise FileNotFoundError(
                f"Tokenizer {identifier!r}@{revision!r} not found in local cache (local_files_only=True)"
            )

        quoted_id = "/".join(urllib.parse.quote(part, safe="") for part in identifier.split("/"))
        quoted_rev = "/".join(urllib.parse.quote(part, safe="") for part in revision.split("/"))
        url = f"https://huggingface.co/{quoted_id}/resolve/{quoted_rev}/tokenizer.json"
        headers: dict[str, str] = {"User-Agent": f"pulsetok/{__version__}"}
        tok = (
            auth_token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        if not is_immutable_commit and cached_blob is not None and prev_etag:
            headers["If-None-Match"] = prev_etag

        opener = urllib.request.build_opener(_SafeHFRedirectHandler())
        req = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(req, timeout=30) as resp:
                data = resp.read()
                new_etag = (
                    resp.headers.get("ETag") or resp.headers.get("X-Repo-Commit") or ""
                ).replace("\r", "").replace("\n", "")
            blob_sha = hashlib.sha256(data).hexdigest()
            blob_path = blobs_dir / f"{blob_sha}.json"
            _atomic_write_bytes(blob_path, data)
            _atomic_write_bytes(meta_path, f"{blob_sha}\n{new_etag}\n".encode("utf-8"))
            return _load_named(blob_path)
        except urllib.error.HTTPError as exc:
            if exc.code == 304 and cached_blob is not None:
                return _load_named(cached_blob)
            raise
        except urllib.error.URLError:
            if cached_blob is not None:
                return _load_named(cached_blob)
            local_snap = _find_local_hf_hub_snapshot()
            if local_snap is not None:
                return _load_named(local_snap)
            raise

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
        if add_special_tokens and self._post_unsupported:
            raise ValueError(
                "Unsupported HuggingFace post_processor for add_special_tokens=True"
            )
        ids = self._enc.encode(text, allowed_special=allowed_special, disallowed_special=())
        if add_special_tokens:
            return self._apply_post_processor(ids)
        return ids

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
        if add_special_tokens and self._post_unsupported:
            raise ValueError(
                "Unsupported HuggingFace post_processor for add_special_tokens=True"
            )
        batch = self._enc.encode_batch(
            texts, num_threads=num_threads, allowed_special=allowed_special, disallowed_special=()
        )
        if add_special_tokens and (self._post_prefix_ids or self._post_suffix_ids):
            pre = self._post_prefix_ids
            suf = self._post_suffix_ids
            return [[*pre, *row, *suf] for row in batch]
        return batch

    def count(self, text: str, *, add_special_tokens: bool = False) -> int:
        if add_special_tokens and self._post_unsupported:
            raise ValueError(
                "Unsupported HuggingFace post_processor for add_special_tokens=True"
            )
        base = self._enc.count(text, allowed_special="all", disallowed_special=())
        if add_special_tokens:
            base += len(self._post_prefix_ids) + len(self._post_suffix_ids)
        return base

    def count_batch(
        self, texts: Sequence[str], *, num_threads: int = 8, add_special_tokens: bool = False
    ) -> list[int]:
        if add_special_tokens and self._post_unsupported:
            raise ValueError(
                "Unsupported HuggingFace post_processor for add_special_tokens=True"
            )
        counts = self._enc.count_batch(
            texts, num_threads=num_threads, allowed_special="all", disallowed_special=()
        )
        if add_special_tokens and (self._post_prefix_ids or self._post_suffix_ids):
            extra = len(self._post_prefix_ids) + len(self._post_suffix_ids)
            return [c + extra for c in counts]
        return counts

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
        if isinstance(token, str):
            added_hit = self._added_key_to_id.get(token)
            if added_hit is not None:
                return added_hit
            if self._is_byte_level:
                try:
                    raw = bytes(_GPT2_CHAR_TO_BYTE[ch] for ch in token)
                except KeyError:
                    return None
                res = self._core.lookup_mergeable_token(raw)
                return None if res is None else int(res)
            res = self._core.lookup_mergeable_token(token)
            return None if res is None else int(res)
        if isinstance(token, (bytes, bytearray, memoryview)):
            res = self._core.lookup_mergeable_token(bytes(token))
            return None if res is None else int(res)
        raise TypeError("token_to_id expects str or bytes")

    def id_to_token(self, token_id: int) -> str | None:
        added_str = self._added_id_to_str.get(int(token_id))
        if added_str is not None:
            return added_str
        try:
            raw = self._enc.decode_single_token_bytes(token_id)
        except KeyError:
            return None
        if self._is_byte_level:
            return "".join(_GPT2_BYTE_TO_CHAR[b] for b in raw)
        return raw.decode("utf-8", errors="replace")

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        if with_added_tokens:
            return int(self._core.assigned_count())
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
