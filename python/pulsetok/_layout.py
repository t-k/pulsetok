"""Single-sequence layout saved in a Hugging Face tokenizer.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


def _unsigned(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a non-negative integer in tokenizer layout")
    return value


def _left(settings: dict[str, Any]) -> bool:
    direction = settings.get("direction", "Right")
    if direction not in ("Left", "Right"):
        raise ValueError("Invalid tokenizer layout direction")
    return direction == "Left"


@dataclass(frozen=True)
class Layout:
    limit: int | None = None
    truncate_left: bool = False
    only_second: bool = False
    pad_length: int | str | None = None
    pad_left: bool = False
    multiple: int = 1
    pad_id: int = 0
    pad_token: str = "[PAD]"

    @classmethod
    def read(cls, source: str | bytes) -> Layout | None:
        spec = json.loads(source)
        pad = spec.get("padding")
        trunc = spec.get("truncation")
        if pad is None and trunc is None:
            return None
        if (pad is not None and not isinstance(pad, dict)) or (trunc is not None and not isinstance(trunc, dict)):
            raise ValueError("Invalid padding or truncation settings")
        limit = None
        if trunc is not None:
            limit = _unsigned(trunc.get("max_length"))
            _unsigned(trunc.get("stride", 0))
        strategy = (trunc or {}).get("strategy", "LongestFirst")
        if strategy not in ("LongestFirst", "OnlyFirst", "OnlySecond"):
            raise ValueError("Invalid truncation strategy")
        length = None
        if pad is not None:
            size = pad.get("strategy")
            if isinstance(size, dict):
                length = _unsigned(size.get("Fixed"))
            elif size == "BatchLongest":
                length = size
            else:
                raise ValueError("Invalid padding strategy")
        pad = pad or {}
        multiple = pad.get("pad_to_multiple_of")
        token = pad.get("pad_token", "[PAD]")
        if not isinstance(token, str):
            raise ValueError("Invalid padding token")
        return cls(
            limit=limit, truncate_left=_left(trunc or {}), only_second=strategy == "OnlySecond",
            pad_length=length, pad_left=_left(pad), multiple=1 if multiple is None else _unsigned(multiple) or 1,
            pad_id=_unsigned(pad.get("pad_id", 0)), pad_token=token,
        )

    def truncate(self, ids: list[int], extra: int) -> list[int]:
        # The reference leaves the sequence intact when the special tokens alone exceed the limit.
        if self.limit is None or self.limit < extra:
            return ids
        keep = self.limit - extra
        if len(ids) <= keep:
            return ids
        if keep == 0:
            return []
        if self.only_second:
            raise ValueError("Truncation error: Second sequence not provided")
        return ids[-keep:] if self.truncate_left else ids[:keep]

    def pad(self, rows: list[list[int]]) -> list[int]:
        """Pad in place and return the number of synthetic tokens per row."""
        target = self.pad_length
        if target is None:
            return [0] * len(rows)
        if isinstance(target, str):
            target = max(map(len, rows), default=0)
        target += -target % self.multiple
        counts = []
        for row in rows:
            count = max(0, target - len(row))
            counts.append(count)
            if count:
                offset = 0 if self.pad_left else len(row)
                row[offset:offset] = [self.pad_id] * count
        return counts
