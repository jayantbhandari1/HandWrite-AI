"""Lightweight text post-processing helpers for recognized handwritten lines."""

from __future__ import annotations

import re
from collections.abc import Sequence

_MULTISPACE_RE = re.compile(r"[ \t]+")


def clean_line_text(text: str) -> str:
    """Trim leading/trailing whitespace and collapse repeated horizontal spaces."""
    return _MULTISPACE_RE.sub(" ", text).strip()


def join_lines(lines: Sequence[str], *, skip_empty: bool = True) -> str:
    """Clean and join recognized lines into a readable multi-line document string."""
    cleaned = [clean_line_text(line) for line in lines]
    if skip_empty:
        cleaned = [line for line in cleaned if line]
    return "\n".join(cleaned)
