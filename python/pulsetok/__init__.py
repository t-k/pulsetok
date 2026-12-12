"""pulsetok: Formally verified zero-dependency C11 LLM tokenizer.

Drop-in replacement for `tiktoken` (`import pulsetok as tiktoken`) and fast C11 loader
for HuggingFace `tokenizer.json` (ByteLevel BPE, Metaspace/SentencePiece BPE, Unigram,
and BERT/MiniLM/BGE WordPiece).
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import pathlib
import re
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from typing import AbstractSet, Any, Collection, Iterator, Literal, Mapping, Sequence
from operator import index as _index

from ._layout import Layout as _Layout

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

__version__ = "0.5.0"
# Part of every cached `.ptok` file name. Raise it whenever loading the same source can give a different
# image or be rejected, so that images written by an earlier version are not reused.
_PTOK_CACHE_TAG = "v3r6"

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
_HF_KEY_LOCKS: dict[str, threading.Lock] = {}
_HF_KEY_LOCKS_GUARD = threading.Lock()
_ZERO_BITSET_BYTES = bytes(_BITSET_BYTES)
_MAX_HF_JSON_BYTES = 256 * 1024 * 1024  # 256 MiB (matches native PTOK_MAX_INPUT_BYTES)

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
    global _CACHE_LOCK, _HF_KEY_LOCKS, _HF_KEY_LOCKS_GUARD
    _CACHE_LOCK = threading.Lock()
    _HF_KEY_LOCKS = {}
    _HF_KEY_LOCKS_GUARD = threading.Lock()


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


# Exact Microsoft `sddl.h` 2-letter file/standard/generic access mask table
_SDDL_RIGHT_BITS: dict[str, int] = {
    "CC": 0x00000001,  # FILE_READ_DATA / FILE_LIST_DIRECTORY
    "DC": 0x00000002,  # FILE_WRITE_DATA / FILE_ADD_FILE
    "LC": 0x00000004,  # FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    "SW": 0x00000008,  # FILE_READ_EA
    "RP": 0x00000010,  # FILE_WRITE_EA
    "WP": 0x00000020,  # FILE_EXECUTE / FILE_TRAVERSE
    "DT": 0x00000040,  # FILE_DELETE_CHILD
    "LO": 0x00000080,  # FILE_READ_ATTRIBUTES
    "CR": 0x00000100,  # FILE_WRITE_ATTRIBUTES
    "SD": 0x00010000,  # DELETE
    "RC": 0x00020000,  # READ_CONTROL
    "WD": 0x00040000,  # WRITE_DAC
    "WO": 0x00080000,  # WRITE_OWNER
    "SY": 0x00100000,  # SYNCHRONIZE
    "GA": 0x10000000,  # GENERIC_ALL
    "GX": 0x20000000,  # GENERIC_EXECUTE
    "GW": 0x40000000,  # GENERIC_WRITE
    "GR": 0x80000000,  # GENERIC_READ
    "FA": 0x001F01FF,  # FILE_ALL_ACCESS
    "FR": 0x00120089,  # FILE_GENERIC_READ
    "FW": 0x00120116,  # FILE_GENERIC_WRITE
    "FX": 0x001200A0,  # FILE_GENERIC_EXECUTE
    "KA": 0x000F003F,
    "KR": 0x00020019,
    "KW": 0x00020006,
    "KX": 0x00020019,
}
_WIN_TARGET_FORBIDDEN_MASK = (
    0x0002
    | 0x0004
    | 0x0010
    | 0x0040
    | 0x0100
    | 0x00010000
    | 0x00040000
    | 0x00080000
    | 0x10000000
    | 0x40000000
)
_WIN_ANCESTOR_HIJACK_MASK = (
    0x0040 | 0x00010000 | 0x00040000 | 0x00080000 | 0x10000000 | 0x40000000
)
_WIN_SYSTEM_TRUSTED_SIDS = frozenset(
    {
        "BA",  # Built-in Administrators
        "SY",  # LocalSystem
        "TI",  # TrustedInstaller
        "S-1-5-18",
        "S-1-5-32-544",
        "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
    }
)
_SDDL_OWNER_DACL_RE = re.compile(r"^O:(.*?)(?:G:.*?)?D:([^()]*)(.*?)(?:S:.*)?$", re.DOTALL)
_SDDL_ACE_RE = re.compile(r"\(([^()]*)\)")


def _decode_sddl_rights_mask(rights: str) -> int | None:
    s = rights.strip()
    if not s:
        return 0
    if s.lower().startswith("0x"):
        try:
            return int(s, 16)
        except ValueError:
            return None
    if len(s) % 2 != 0:
        return None
    mask = 0
    for i in range(0, len(s), 2):
        tok = s[i : i + 2].upper()
        bit = _SDDL_RIGHT_BITS.get(tok)
        if bit is None:
            return None
        mask |= bit
    return mask


def _verify_windows_sddl(sddl: str, user_sid: str, *, is_target: bool) -> bool:
    """Validate Windows SDDL owner and DACL (`is_target=True` for cache dir, `False` for ancestors)."""
    if not user_sid:
        return False
    m = _SDDL_OWNER_DACL_RE.match(sddl.strip())
    if m is None:
        return False
    owner_sid, dacl_flags, aces_blob = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
    trusted_sids = _WIN_SYSTEM_TRUSTED_SIDS | {user_sid.upper()}
    if owner_sid.upper() not in trusted_sids:
        return False
    if dacl_flags.upper() == "NO_ACCESS_CONTROL" or not aces_blob:
        return False

    pos = 0
    saw_ace = False
    while pos < len(aces_blob):
        am = _SDDL_ACE_RE.match(aces_blob, pos)
        if am is None:
            return False
        pos = am.end()
        fields = am.group(1).split(";")
        if len(fields) != 6:
            return False
        ace_type, ace_flags, rights_str, _obj_guid, _inh_guid, trustee = (
            f.strip() for f in fields
        )
        saw_ace = True
        if ace_type.upper() not in ("A", "OA"):
            continue
        trustee_up = trustee.upper()
        if trustee_up in trusted_sids:
            continue
        flag_tokens = {
            ace_flags[i : i + 2].upper()
            for i in range(0, len(ace_flags) - (len(ace_flags) % 2), 2)
        }
        # Creator Owner (`CO`) with `IO` (inherit-only) does not grant third parties access to existing dir
        if trustee_up == "CO" and "IO" in flag_tokens:
            continue
        if not is_target and "IO" in flag_tokens:
            continue
        rmask = _decode_sddl_rights_mask(rights_str)
        if rmask is None:
            return False
        bad_bits = _WIN_TARGET_FORBIDDEN_MASK if is_target else _WIN_ANCESTOR_HIJACK_MASK
        if (rmask & bad_bits) != 0:
            return False
    return saw_ace


def _is_windows_reparse_point(st: os.stat_result, p: pathlib.Path) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    if (file_attrs & reparse_flag) != 0:
        return True
    is_junc = getattr(p, "is_junction", None)
    if callable(is_junc):
        try:
            if is_junc():
                return True
        except OSError:
            return True
    return False


def _get_windows_current_user_sid() -> str | None:  # pragma: no cover - Windows runtime only
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    TOKEN_QUERY = 0x0008
    TokenUser = 1

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)):
        return None
    try:
        needed = wintypes.DWORD(0)
        advapi32.GetTokenInformation(token, TokenUser, None, 0, ctypes.byref(needed))
        if needed.value == 0:
            return None
        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(
            token, TokenUser, buf, needed.value, ctypes.byref(needed)
        ):
            return None
        sid_attr = ctypes.cast(buf, ctypes.POINTER(SID_AND_ATTRIBUTES)).contents
        str_ptr = ctypes.c_void_p()
        if not advapi32.ConvertSidToStringSidW(sid_attr.Sid, ctypes.byref(str_ptr)) or not str_ptr.value:
            return None
        try:
            return ctypes.wstring_at(str_ptr.value)
        finally:
            kernel32.LocalFree(str_ptr)
    finally:
        kernel32.CloseHandle(token)


def _get_windows_path_sddl(p: pathlib.Path) -> str | None:  # pragma: no cover - Windows runtime only
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    SE_FILE_OBJECT = 1
    SEC_INFO = 0x00000001 | 0x00000004  # OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
    SDDL_REVISION_1 = 1

    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL

    psd = ctypes.c_void_p()
    rc = advapi32.GetNamedSecurityInfoW(
        str(p), SE_FILE_OBJECT, SEC_INFO, None, None, None, None, ctypes.byref(psd)
    )
    if rc != 0 or not psd.value:
        return None
    try:
        sddl_ptr = ctypes.c_void_p()
        if (
            not advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(
                psd, SDDL_REVISION_1, SEC_INFO, ctypes.byref(sddl_ptr), None
            )
            or not sddl_ptr.value
        ):
            return None
        try:
            return ctypes.wstring_at(sddl_ptr.value)
        finally:
            kernel32.LocalFree(sddl_ptr)
    finally:
        kernel32.LocalFree(psd)


def _harden_windows_new_dir_dacl(p: pathlib.Path, user_sid: str) -> None:  # pragma: no cover
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.BOOL),
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD

    sddl = f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{user_sid})"
    psd = ctypes.c_void_p()
    if (
        not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, 1, ctypes.byref(psd), None
        )
        or not psd.value
    ):
        return
    try:
        dacl_present = wintypes.BOOL()
        p_dacl = ctypes.c_void_p()
        dacl_defaulted = wintypes.BOOL()
        if advapi32.GetSecurityDescriptorDacl(
            psd, ctypes.byref(dacl_present), ctypes.byref(p_dacl), ctypes.byref(dacl_defaulted)
        ):
            PROTECTED_DACL_SEC_INFO = 0x80000004  # DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION
            advapi32.SetNamedSecurityInfoW(
                str(p), 1, PROTECTED_DACL_SEC_INFO, None, None, p_dacl, None
            )
    finally:
        kernel32.LocalFree(psd)


_MACOS_LIBC: Any = None
_MACOS_ACL_WRITE_PERMS = frozenset(
    {
        "write",
        "add_file",
        "add_subdirectory",
        "append",
        "delete",
        "delete_child",
        "writeattr",
        "writeextattr",
        "writesecurity",
        "chown",
    }
)


def _get_macos_libc() -> Any:
    global _MACOS_LIBC
    if _MACOS_LIBC is None:
        import ctypes

        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.acl_get_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int]
        libc.acl_get_link_np.restype = ctypes.c_void_p
        libc.acl_to_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ssize_t)]
        libc.acl_to_text.restype = ctypes.c_void_p
        libc.acl_free.argtypes = [ctypes.c_void_p]
        libc.acl_free.restype = ctypes.c_int
        _MACOS_LIBC = libc
    return _MACOS_LIBC


def _macos_acl_text_has_foreign_write(acl_text: str, euid: int) -> bool:
    for raw_line in acl_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("!#acl"):
            continue
        fields = line.split(":")
        if len(fields) < 6:
            return True
        kind, _guid, _name, id_str, action, perms_str = (
            fields[0],
            fields[1],
            fields[2],
            fields[3],
            fields[4],
            fields[5],
        )
        if action != "allow":
            continue
        perms = {p.strip() for p in perms_str.split(",") if p.strip()}
        if not (perms & _MACOS_ACL_WRITE_PERMS):
            continue
        if kind == "user":
            try:
                if int(id_str) in (euid, 0):
                    continue
            except ValueError:
                return True
        return True
    return False


def _has_unsafe_posix_acl(p: pathlib.Path, euid: int) -> bool:
    if sys.platform == "darwin":
        import ctypes

        try:
            libc = _get_macos_libc()
            acl_p = libc.acl_get_link_np(os.fsencode(p), 0x00000100)  # ACL_TYPE_EXTENDED
            if not acl_p:
                return False
            try:
                tlen = ctypes.c_ssize_t(0)
                txt_p = libc.acl_to_text(acl_p, ctypes.byref(tlen))
                if not txt_p:
                    return True
                try:
                    acl_txt = ctypes.string_at(txt_p, tlen.value).decode("utf-8", "replace")
                finally:
                    libc.acl_free(txt_p)
            finally:
                libc.acl_free(acl_p)
            return _macos_acl_text_has_foreign_write(acl_txt, euid)
        except Exception:
            return True
    listxattr = getattr(os, "listxattr", None)
    if callable(listxattr):
        try:
            xattrs = listxattr(p, follow_symlinks=False)
            if "system.posix_acl_access" in xattrs or "system.posix_acl_default" in xattrs:
                return True
        except OSError:
            pass
    return False


def _is_trusted_cache_file(p: pathlib.Path) -> bool:
    try:
        st = os.lstat(p)
        if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
            return False
        if sys.platform == "win32":
            if _is_windows_reparse_point(st, p):
                return False
        elif hasattr(os, "geteuid"):
            euid = os.geteuid()
            if st.st_uid != euid or (st.st_mode & 0o022) != 0:
                return False
            if _has_unsafe_posix_acl(p, euid):
                return False
        return True
    except OSError:
        return False


def _verify_posix_raw_lexical_walk(raw_path: pathlib.Path, euid: int) -> bool:
    """Walk the uncollapsed lexical components (before `abspath` collapses `..`) so `symlink/..` cannot bypass checks."""
    base = raw_path if raw_path.is_absolute() else (pathlib.Path(os.getcwd()) / raw_path)
    raw_str = os.fspath(base)
    tokens = [tok for tok in raw_str.split(os.sep) if tok and tok != "."]
    cur = os.sep
    saw_symlink = False
    for idx, tok in enumerate(tokens):
        is_last = idx == len(tokens) - 1
        if tok == "..":
            if saw_symlink:
                return False
        cur = os.path.join(cur, tok)
        if not os.path.lexists(cur):
            break
        lst = os.lstat(cur)
        if stat.S_ISLNK(lst.st_mode):
            if is_last or lst.st_uid != 0:
                return False
            saw_symlink = True
    return True


def _verify_posix_ancestor_chain(
    raw_cand: pathlib.Path, cand_abs: pathlib.Path, *, strict_private: bool
) -> pathlib.Path | None:
    euid = os.geteuid()
    if not _verify_posix_raw_lexical_walk(raw_cand, euid):
        return None
    # 1. Inspect every lexical component top-down without following non-root symlinks
    parts = cand_abs.parts
    for idx in range(1, len(parts) + 1):
        cur = pathlib.Path(*parts[:idx])
        is_leaf = idx == len(parts)
        if not cur.exists() and not cur.is_symlink():
            break
        lst = os.lstat(cur)
        if stat.S_ISLNK(lst.st_mode):
            if is_leaf or lst.st_uid != 0:
                return None
            continue
        if not stat.S_ISDIR(lst.st_mode):
            return None
        if _has_unsafe_posix_acl(cur, euid):
            return None
        if is_leaf:
            if lst.st_uid != euid:
                return None
            bad_mask = 0o077 if strict_private else 0o022
            if (lst.st_mode & bad_mask) != 0:
                return None
        else:
            if lst.st_uid not in (euid, 0):
                return None
            if (lst.st_mode & 0o022) != 0 and (lst.st_mode & stat.S_ISVTX) == 0:
                return None

    # 2. Verify canonical resolved path top-down from `/` to `real_cand` and return `real_cand`
    if cand_abs.exists() or cand_abs.is_symlink():
        leaf_lst = os.lstat(cand_abs)
        if stat.S_ISLNK(leaf_lst.st_mode) or not stat.S_ISDIR(leaf_lst.st_mode):
            return None
        real_cand = cand_abs.resolve(strict=True)
        if not os.path.samestat(leaf_lst, os.lstat(real_cand)):
            return None
        rparts = real_cand.parts
        for idx in range(1, len(rparts) + 1):
            rcur = pathlib.Path(*rparts[:idx])
            rlst = os.lstat(rcur)
            if stat.S_ISLNK(rlst.st_mode) or not stat.S_ISDIR(rlst.st_mode):
                return None
            if _has_unsafe_posix_acl(rcur, euid):
                return None
            if idx == len(rparts):
                if rlst.st_uid != euid:
                    return None
                bad_mask = 0o077 if strict_private else 0o022
                if (rlst.st_mode & bad_mask) != 0:
                    return None
            else:
                if rlst.st_uid not in (euid, 0):
                    return None
                if (rlst.st_mode & 0o022) != 0 and (rlst.st_mode & stat.S_ISVTX) == 0:
                    return None
        return real_cand
    return cand_abs


def _resolve_private_cache_dir(
    cand: pathlib.Path, *, strict_private: bool = False
) -> pathlib.Path | None:
    try:
        if cand.is_symlink():
            return None
        cand_abs = pathlib.Path(os.path.abspath(cand))
        if cand_abs.is_symlink():
            return None

        resolved_dir = cand_abs
        if sys.platform == "win32":  # pragma: no cover - Windows runtime path
            raw_s = str(cand_abs)
            if raw_s.startswith("\\\\") and not (
                len(raw_s) >= 7 and raw_s.startswith("\\\\?\\") and raw_s[5:7] == ":\\"
            ):
                return None
            user_sid = _get_windows_current_user_sid()
            if not user_sid:
                return None
            parts = cand_abs.parts
            if not parts:
                return None
            for idx in range(1, len(parts) + 1):
                acur = pathlib.Path(*parts[:idx])
                if not acur.exists() and not acur.is_symlink():
                    break
                ast = os.lstat(acur)
                if not stat.S_ISDIR(ast.st_mode) or _is_windows_reparse_point(ast, acur):
                    return None
                sddl = _get_windows_path_sddl(acur)
                if sddl is None or not _verify_windows_sddl(
                    sddl, user_sid, is_target=(idx == len(parts))
                ):
                    return None
            existed = cand_abs.exists()
            cand_abs.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not existed:
                _harden_windows_new_dir_dacl(cand_abs, user_sid)
            for idx in range(1, len(parts) + 1):
                acur = pathlib.Path(*parts[:idx])
                ast = os.lstat(acur)
                if not stat.S_ISDIR(ast.st_mode) or _is_windows_reparse_point(ast, acur):
                    return None
                sddl = _get_windows_path_sddl(acur)
                if sddl is None or not _verify_windows_sddl(
                    sddl, user_sid, is_target=(idx == len(parts))
                ):
                    return None
            resolved_dir = cand_abs.resolve(strict=True)
        elif hasattr(os, "geteuid"):
            if _verify_posix_ancestor_chain(cand, cand_abs, strict_private=strict_private) is None:
                return None
            cand_abs.mkdir(parents=True, exist_ok=True, mode=0o700)
            checked = _verify_posix_ancestor_chain(cand, cand_abs, strict_private=strict_private)
            if checked is None:
                return None
            resolved_dir = checked
        else:
            cand_abs.mkdir(parents=True, exist_ok=True, mode=0o700)
            st = os.lstat(cand_abs)
            if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
                return None
            resolved_dir = cand_abs.resolve(strict=True)

        fd, tmp_name = tempfile.mkstemp(dir=str(resolved_dir), prefix=".probe_")
        os.close(fd)
        os.unlink(tmp_name)
        return resolved_dir
    except OSError:
        return None


def _verify_private_cache_dir(cand: pathlib.Path, *, strict_private: bool = False) -> bool:
    return _resolve_private_cache_dir(cand, strict_private=strict_private) is not None


def _get_cache_dir() -> pathlib.Path:
    env_dir = os.environ.get("PULSETOK_CACHE_DIR")
    if env_dir:
        p = pathlib.Path(env_dir)
        resolved = _resolve_private_cache_dir(p, strict_private=False)
        if resolved is not None:
            return resolved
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
        resolved = _resolve_private_cache_dir(cand, strict_private=strict_private)
        if resolved is not None:
            return resolved
    fallback = pathlib.Path(tempfile.mkdtemp(prefix="pulsetok-cache-"))
    resolved_fb = _resolve_private_cache_dir(fallback, strict_private=True)
    if resolved_fb is not None:
        return resolved_fb
    raise PermissionError("Unable to establish a private trusted cache directory")


def _find_or_fetch_tiktoken_bytes(url: str, expected_sha256: str, cache_dir: pathlib.Path) -> bytes:
    url_sha1 = hashlib.sha1(url.encode("utf-8")).hexdigest()
    configured = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get("DATA_GYM_CACHE_DIR"))
    if configured is not None:
        # An explicitly empty setting disables the raw vocabulary cache.
        destination = pathlib.Path(configured) if configured else None
        search_dirs = [destination] if destination is not None else []
    else:
        blobs_dir = cache_dir / "tiktoken_blobs"
        destination = blobs_dir if _verify_private_cache_dir(blobs_dir) else None
        search_dirs = [destination] if destination is not None else []
        search_dirs.append(pathlib.Path(tempfile.gettempdir()) / "data-gym-cache")
        # Offline verification sandboxes also provide the original vocabulary files.
        search_dirs.append(pathlib.Path(__file__).resolve().parents[2] / "build" / "vocab")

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

    if destination is not None:
        try:
            _atomic_write_bytes(destination / url_sha1, data)
        except OSError:
            if configured is not None:
                raise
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


def _reject_prefix_overlapping_specials(special_tokens: Mapping[str, int]) -> None:
    """Refuse special tokens where one is a prefix of another.

    tiktoken 0.14.0 matches special tokens with a regex alternation built from a hash map, so when two special
    tokens can match at the same position the one it picks depends on the hash order. pulsetok always picks the
    longest, so such a set cannot be given the same IDs and is rejected rather than encoded differently.
    """
    names = sorted(special_tokens)
    for shorter, longer in zip(names, names[1:]):
        if shorter and longer.startswith(shorter):
            raise ValueError(
                f"special token {shorter!r} is a prefix of special token {longer!r}; tiktoken's choice between "
                "them depends on hash order, so pulsetok does not accept this set"
            )


class Encoding:
    """Drop-in `tiktoken.Encoding` replacement backed by `pulsetok` C11."""

    # Pickling (also used by `copy.deepcopy` and process pools). A standard encoding is stored by name and
    # reloaded with `get_encoding`; any other encoding stores its compiled `.ptok` image.
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        core = state.pop("_core")
        state["_cached_token_byte_values"] = None
        with _CACHE_LOCK:
            is_standard = _ENCODING_CACHE.get(self.name) is self
        if is_standard:
            state["_standard_name"] = self.name
        else:
            state["_core_image"] = core.to_ptok_bytes()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        standard_name = state.pop("_standard_name", None)
        image = state.pop("_core_image", None)
        self.__dict__.update(state)
        if standard_name is not None:
            self._core = get_encoding(standard_name)._core
        elif image is not None:
            self._core = _cext.Encoder.from_ptok_bytes(image)
        else:
            raise ValueError("pickled pulsetok.Encoding has no core")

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
            _reject_prefix_overlapping_specials(special_tokens or {})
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

    def set_cache_bytes(self, n_bytes: int) -> None:
        """Resize the piece cache to about `n_bytes` and empty it (the default is 4 MiB).

        The cache remembers the tokens of pieces (words, or runs of text without spaces) of up to 128
        bytes, so text that repeats pieces encodes faster; its memory grows with use up to the size set.
        A larger cache helps when many distinct pieces recur, for example many short documents in a
        language written without spaces. Sizes below 4 KiB are raised to 4 KiB, 0 turns the cache off,
        and sizes above 1 GiB raise `ValueError`. The size also applies to the encoders used for long
        texts (which are encoded in parallel) and by the batch methods. It is not pickled. `get_encoding` returns a shared instance, so the size
        set on it applies to every user of that encoding in the process.
        """
        self._core.set_cache_bytes(_index(n_bytes))

    @property
    def cache_bytes(self) -> int:
        """The size of the piece cache in bytes, as allocated (0 when it is off)."""
        return int(self._core.cache_bytes())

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
        if self._use_text_decoder:
            # A HuggingFace decoder can change the text (WordPiece joins words with spaces and drops "##",
            # Metaspace turns "\u2581" into spaces), so offsets into the raw token bytes would not match `decode`.
            raise NotImplementedError(
                "decode_with_offsets is not supported for an Encoding from a HuggingFace tokenizer.json"
            )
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
    ptok_cache_path = cache_dir / f"{encoding_name}.{_PTOK_CACHE_TAG}_{expected_sha256[:32]}.ptok"

    core = None
    try:
        if _is_trusted_cache_file(ptok_cache_path):
            core = _cext.Encoder(str(ptok_cache_path), True, False)
    except (OSError, ValueError):
        core = None

    # An existing compiled image must not prevent populating an explicitly
    # requested portable raw vocabulary cache.
    if core is not None and ("TIKTOKEN_CACHE_DIR" in os.environ or "DATA_GYM_CACHE_DIR" in os.environ):
        _find_or_fetch_tiktoken_bytes(url, expected_sha256, cache_dir)
    if core is None:
        raw_bytes = _find_or_fetch_tiktoken_bytes(url, expected_sha256, cache_dir)
        core = _cext.Encoder.from_tiktoken_mem(encoding_name, raw_bytes)
        try:
            _atomic_save_ptok(core, ptok_cache_path)
            if _is_trusted_cache_file(ptok_cache_path):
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


_MAX_REDIRECT_BODY_BYTES = 65536


class _SafeHFRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strips `Authorization` on cross-origin redirects, rejects non-HTTPS, and bounds 3xx bodies."""

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        if fp is not None:
            cl_hdr = headers.get("Content-Length") if hasattr(headers, "get") else None
            if cl_hdr:
                try:
                    if int(cl_hdr) > _MAX_REDIRECT_BODY_BYTES:
                        try:
                            fp.close()
                        except Exception:
                            pass
                        raise urllib.error.URLError(
                            f"Redirect response Content-Length ({cl_hdr}) exceeds {_MAX_REDIRECT_BODY_BYTES} bytes"
                        )
                except ValueError:
                    pass
            drained = 0
            while True:
                chunk = fp.read(16384)
                if not chunk:
                    break
                drained += len(chunk)
                if drained > _MAX_REDIRECT_BODY_BYTES:
                    try:
                        fp.close()
                    except Exception:
                        pass
                    raise urllib.error.URLError(
                        f"Redirect response body exceeds {_MAX_REDIRECT_BODY_BYTES} byte limit"
                    )
            try:
                fp.close()
            except Exception:
                pass
            fp = io.BytesIO(b"")
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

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


@contextmanager
def _acquire_hf_key_lock(
    lock_path: pathlib.Path, lock_key: str, *, timeout_sec: float = 120.0
) -> Iterator[None]:
    with _HF_KEY_LOCKS_GUARD:
        tlock = _HF_KEY_LOCKS.setdefault(lock_key, threading.Lock())
    with tlock:
        open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        lock_fd = os.open(str(lock_path), open_flags, 0o600)
        locked = False
        try:
            if sys.platform == "win32":  # pragma: no cover
                import msvcrt

                deadline = time.monotonic() + timeout_sec
                while True:
                    try:
                        os.lseek(lock_fd, 0, os.SEEK_SET)
                        msvcrt.locking(lock_fd, msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out acquiring cache lock {lock_path} after {timeout_sec}s"
                            )
                        time.sleep(0.05)
            else:
                import fcntl

                deadline = time.monotonic() + timeout_sec
                while True:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out acquiring cache lock {lock_path} after {timeout_sec}s"
                            )
                        time.sleep(0.05)
            yield
        finally:
            if locked:
                try:
                    if sys.platform == "win32":  # pragma: no cover
                        import msvcrt

                        os.lseek(lock_fd, 0, os.SEEK_SET)
                        msvcrt.locking(lock_fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


def _read_bounded_http_body(resp: Any, max_bytes: int = _MAX_HF_JSON_BYTES) -> bytes:
    cl_hdr = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
    if cl_hdr:
        try:
            if int(cl_hdr) > max_bytes:
                raise ValueError(
                    f"HuggingFace tokenizer.json Content-Length ({cl_hdr}) exceeds {max_bytes} bytes"
                )
        except ValueError as exc:
            if "exceeds" in str(exc):
                raise
    chunks: list[bytes] = []
    total = 0
    while True:
        no_size_arg = False
        try:
            piece = resp.read(1048576)
        except TypeError:
            piece = resp.read()
            no_size_arg = True
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise ValueError(f"HuggingFace tokenizer.json exceeds {max_bytes} byte limit")
        chunks.append(piece)
        if no_size_arg:
            break
    return b"".join(chunks)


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

    __slots__ = ("ids", "_tok", "_padding", "overflowing")

    def __init__(self, ids: list[int], tok: "Tokenizer", padding: int = 0) -> None:
        self.overflowing: list[HFEncoding] = []
        self._padding = padding
        self.ids = ids
        self._tok = tok

    @property
    def attention_mask(self) -> list[int]:
        real = [1] * (len(self.ids) - self._padding)
        zeros = [0] * self._padding
        layout = self._tok._layout
        return zeros + real if layout is not None and layout.pad_left else real + zeros

    @property
    def tokens(self) -> list[str]:
        if not self._padding:
            return [self._tok.id_to_token(tid) or "" for tid in self.ids]
        layout = self._tok._layout
        assert layout is not None
        ids = self.ids[self._padding:] if layout.pad_left else self.ids[:-self._padding]
        real = [self._tok.id_to_token(tid) or "" for tid in ids]
        pad = [layout.pad_token] * self._padding
        return pad + real if layout.pad_left else real + pad

    def __len__(self) -> int:
        return len(self.ids)

    def __repr__(self) -> str:
        return f"HFEncoding(num_tokens={len(self.ids)})"


def _check_hf_input(sequence: object, pair: object, is_pretokenized: object) -> None:
    if is_pretokenized:
        raise NotImplementedError("as_hf() does not support is_pretokenized=True")
    if pair is not None or isinstance(sequence, (tuple, list)):
        raise NotImplementedError("as_hf() does not support sequence pairs")


class HFTokenizerAdapter:
    """Adapter exposing HuggingFace `tokenizers.Tokenizer`-style `.encode(...) -> HFEncoding`."""

    def __init__(self, tok: "Tokenizer") -> None:
        self._tok = tok

    # The positional order follows `tokenizers.Tokenizer.encode(sequence, pair, is_pretokenized, add_special_tokens)`
    # and `encode_batch(input, is_pretokenized, add_special_tokens)`. Pairs and pre-tokenized input are not
    # supported; they are refused rather than read as another argument, which would drop the second sequence.
    def encode(
        self,
        sequence: str,
        pair: str | None = None,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> HFEncoding:
        _check_hf_input(sequence, pair, is_pretokenized)
        ids = self._tok._enc.encode(
            self._tok._prepare(sequence), allowed_special="all", disallowed_special=()
        )
        return self._tok._format_hf([ids], add_special_tokens)[0]

    def encode_batch(
        self,
        input: Sequence[str],
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> list[HFEncoding]:
        texts = list(input)
        for item in texts:
            _check_hf_input(item, None, is_pretokenized)
        batch_ids = self._tok._enc.encode_batch(
            self._tok._prepare_batch(texts), allowed_special="all", disallowed_special=()
        )
        return self._tok._format_hf(batch_ids, add_special_tokens)

    # The defaults follow `tokenizers.Tokenizer` (0.23.3), which skips special tokens unless asked not to.
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = True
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

    _layout: _Layout | None = None

    def _prepare(self, text: str) -> str:
        if self._layout is not None and self._layout.prefix and text:
            return self._layout.prefix + text
        return text

    def _prepare_batch(self, texts: Sequence[str]) -> Sequence[str]:
        if self._layout is not None and self._layout.prefix:
            return [self._prepare(text) for text in texts]
        return texts

    def _finish(self, rows: list[list[int]], special: bool, owners: list[int] | None = None) -> list[int]:
        """Keep the main rows first so only they determine BatchLongest padding."""
        layout = self._layout
        if special and self._post_unsupported:
            raise ValueError("Unsupported HuggingFace post_processor for add_special_tokens=True")
        size = len(rows)
        if layout is not None:
            extra = len(self._post_prefix_ids) + len(self._post_suffix_ids) if special else 0
            for i in range(size):
                windows = layout.windows(rows[i], extra)
                rows[i] = next(windows)
                if owners is not None:
                    for window in windows:
                        rows.append(window)
                        owners.append(i)
        if special:
            for i, row in enumerate(rows):
                rows[i] = self._apply_post_processor(row)
        return layout.pad(rows, size) if layout is not None else [0] * size

    def _format_hf(self, rows: list[list[int]], special: bool) -> list[HFEncoding]:
        size = len(rows)
        owners: list[int] = []
        counts = self._finish(rows, special, owners)
        results = [HFEncoding(row, self, count) for row, count in zip(rows, counts)]
        for i, owner in enumerate(owners, start=size):
            results[owner].overflowing.append(results[i])
        return results[:size]

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        enc = state.pop("_enc")
        state.pop("_core")
        state["_enc_name"] = enc.name
        state["_core_image"] = self._core.to_ptok_bytes()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        image = state.pop("_core_image")
        enc_name = state.pop("_enc_name")
        self.__dict__.update(state)
        self._core = _cext.Encoder.from_ptok_bytes(image)
        self._enc = Encoding(enc_name, _core=self._core, _use_text_decoder=True)

    def __init__(self, _core: Any, *, name: str = "hf_tokenizer", layout: _Layout | None = None) -> None:
        self._layout = layout
        self._core = _core
        self._enc = Encoding(name, _core=_core, _use_text_decoder=True)
        self._is_byte_level: bool = bool(_core.is_byte_level())
        unsup, pre_ids, suf_ids = _core.post_processor_info()
        self._post_unsupported: bool = bool(unsup)
        self._post_prefix_ids: list[int] = [int(x) for x in pre_ids]
        self._post_suffix_ids: list[int] = [int(x) for x in suf_ids]
        self._added_id_to_str: dict[int, str] = {}
        self._added_key_to_id: dict[str, int] = {}
        self._added_raw_bytes_to_id: dict[bytes, int] = {}
        for match_bytes, tid, _is_spec, raw_key_bytes in _core.special_tokens_list():
            match_s = match_bytes.decode("utf-8", errors="surrogatepass")
            key_s = raw_key_bytes.decode("utf-8", errors="surrogatepass")
            itid = int(tid)
            self._added_key_to_id[key_s] = itid
            self._added_raw_bytes_to_id[bytes(raw_key_bytes)] = itid
            if itid not in self._added_id_to_str:
                self._added_id_to_str[itid] = match_s

    def set_cache_bytes(self, n_bytes: int) -> None:
        """Resize the piece cache to about `n_bytes` and empty it; see `Encoding.set_cache_bytes`."""
        self._enc.set_cache_bytes(n_bytes)

    @property
    def cache_bytes(self) -> int:
        """The size of the piece cache in bytes, as allocated (0 when it is off)."""
        return self._enc.cache_bytes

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
        source, layout = _Layout.read(raw.decode("utf-8"))
        if cache_ptok:
            digest = hashlib.sha256(raw).hexdigest()[:32]
            cache_dir = _get_cache_dir()
            ptok_path = cache_dir / f"hf_{digest}.{_PTOK_CACHE_TAG}.ptok"
            try:
                if _is_trusted_cache_file(ptok_path):
                    return cls(_cext.Encoder(str(ptok_path), True, False), name=p.stem, layout=layout)
            except (OSError, ValueError):
                pass
            core = _cext.Encoder.from_hf_json_str(source)
            try:
                _atomic_save_ptok(core, ptok_path)
                if _is_trusted_cache_file(ptok_path):
                    core = _cext.Encoder(str(ptok_path), True, False)
            except (OSError, ValueError):
                pass
            return cls(core, name=p.stem, layout=layout)

        return cls(_cext.Encoder.from_hf_json_str(source), name=p.stem, layout=layout)

    @classmethod
    def from_str(cls, json_str: str) -> "Tokenizer":
        source, layout = _Layout.read(json_str)
        return cls(_cext.Encoder.from_hf_json_str(source), layout=layout)

    @classmethod
    def from_buffer(cls, buffer: bytes | bytearray | memoryview) -> "Tokenizer":
        return cls.from_str(bytes(buffer).decode("utf-8"))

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
            raw_cdir = pathlib.Path(cache_dir)
        else:
            raw_cdir = _get_cache_dir() / "hf_hub"
        cdir_res = _resolve_private_cache_dir(raw_cdir, strict_private=False)
        if cdir_res is None:
            raise PermissionError(
                f"Invalid, group/world-writable, or unowned cache_dir: {raw_cdir}"
            )
        cdir = cdir_res
        blobs_res = _resolve_private_cache_dir(cdir / "blobs", strict_private=False)
        refs_res = _resolve_private_cache_dir(cdir / "refs", strict_private=False)
        if blobs_res is None or refs_res is None:
            raise PermissionError(
                f"Invalid, group/world-writable, or unowned cache subdir under: {cdir}"
            )
        blobs_dir = blobs_res
        refs_dir = refs_res

        safe_key = hashlib.sha256(f"{identifier}@{revision}".encode("utf-8")).hexdigest()[:32]
        meta_path = refs_dir / f"{safe_key}.meta"
        lock_path = refs_dir / f"{safe_key}.lock"

        def _read_cached_meta() -> tuple[pathlib.Path | None, str]:
            try:
                if not _is_trusted_cache_file(meta_path):
                    return (None, "")
                lines = meta_path.read_text(encoding="utf-8").splitlines()
                if not lines or not _SHA256_HEX_RE.match(lines[0]):
                    return (None, "")
                bsha = lines[0]
                etag_val = lines[1].strip() if len(lines) > 1 else ""
                bpath = blobs_dir / f"{bsha}.json"
                if not _is_trusted_cache_file(bpath):
                    return (None, "")
                if hashlib.sha256(bpath.read_bytes()).hexdigest() != bsha:
                    return (None, "")
                return (bpath, etag_val)
            except (OSError, UnicodeDecodeError):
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
                    except (OSError, UnicodeDecodeError):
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
        # Encode `revision` (including branch names containing `/`, e.g. `feature/tokenizer`) as a single segment
        quoted_rev = urllib.parse.quote(revision, safe="")
        url = f"https://huggingface.co/{quoted_id}/resolve/{quoted_rev}/tokenizer.json"

        with _acquire_hf_key_lock(lock_path, f"{cdir}:{safe_key}"):
            cached_blob, prev_etag = _read_cached_meta()
            if is_immutable_commit and cached_blob is not None:
                return _load_named(cached_blob)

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
                    data = _read_bounded_http_body(resp, _MAX_HF_JSON_BYTES)
                    new_etag = (
                        resp.headers.get("ETag") or resp.headers.get("X-Repo-Commit") or ""
                    ).replace("\r", "").replace("\n", "")
                # Parse & validate BEFORE publishing `blob_path` or `meta_path` so an invalid HTTP 200
                # body never overwrites a previously valid cached tokenizer reference.
                parsed_inst = cls.from_buffer(data)
                parsed_inst._enc.name = identifier
                blob_sha = hashlib.sha256(data).hexdigest()
                blob_path = blobs_dir / f"{blob_sha}.json"
                _atomic_write_bytes(blob_path, data)
                _atomic_write_bytes(meta_path, f"{blob_sha}\n{new_etag}\n".encode("utf-8"))
                return parsed_inst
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
        ids = self._enc.encode(self._prepare(text), allowed_special=allowed_special, disallowed_special=())
        if self._layout is not None:
            rows = [ids]
            self._finish(rows, add_special_tokens)
            return rows[0]
        if add_special_tokens:
            return self._apply_post_processor(ids)
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(self._prepare(text))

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
            self._prepare_batch(texts), num_threads=num_threads, allowed_special=allowed_special, disallowed_special=()
        )
        if self._layout is not None:
            self._finish(batch, add_special_tokens)
            return batch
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
        if self._layout is not None:
            return len(self.encode(text, add_special_tokens=add_special_tokens))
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
        if self._layout is not None:
            return [len(row) for row in self.encode_batch(
                texts, num_threads=num_threads, add_special_tokens=add_special_tokens
            )]
        counts = self._enc.count_batch(
            texts, num_threads=num_threads, allowed_special="all", disallowed_special=()
        )
        if add_special_tokens and (self._post_prefix_ids or self._post_suffix_ids):
            extra = len(self._post_prefix_ids) + len(self._post_suffix_ids)
            return [c + extra for c in counts]
        return counts

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        layout = self._layout
        if layout is not None and layout.pad_length is not None and self.id_to_token(layout.pad_id) is None:
            # tokenizers skips padding IDs outside the vocabulary on decode.
            ids = [t for t in ids if t != layout.pad_id]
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
            raw_b = bytes(token)
            added_b_hit = self._added_raw_bytes_to_id.get(raw_b)
            if added_b_hit is not None:
                return added_b_hit
            res = self._core.lookup_mergeable_token(raw_b)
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
        if len(raw) == 1:
            # A ByteFallback token decodes to one byte but is spelled `<0xXX>` in the vocabulary.
            spelled = f"<0x{raw[0]:02X}>"
            if self._core.lookup_mergeable_token(spelled) == int(token_id):
                return spelled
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
