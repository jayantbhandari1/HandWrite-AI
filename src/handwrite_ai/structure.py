"""Structured document block model and headline/subheading/list classifier.

Combines **visual layout cues** (underline presence, left bullet dot, line height ratio)
with **text patterns** (``Q]``, ``# ``, ``Step N:``, ``1)``, ``- ``) so exported DOCX,
PDF, and Markdown documents preserve clean real-world formatting alongside diagrams.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from handwrite_ai.layout import PageElement

BLOCK_TYPES = ("heading", "subheading", "bullet", "numbered", "paragraph", "diagram", "page_break")

_HEADING_PREFIX_RE = re.compile(
    r"^\s*(?:Q[\].:\)]|Chapter\s+\d+|Unit\s+\d+|Topic\s*:|Title\s*:)",
    re.IGNORECASE,
)
_SUBHEADING_PREFIX_RE = re.compile(
    r"^\s*(?:#{1,3}\s+|Step\s+\d+\s*:|Final\s+Result\s*:|Note\s*:|Example\s*:)",
    re.IGNORECASE,
)
_LEADING_HASH_RE = re.compile(r"^\s*#{1,3}\s*")
_NUMBERED_RE = re.compile(r"^\s*(?:\(?\d+[).]|(?:\([a-zA-Z]\)|[a-zA-Z]\)))\s+")
_BULLET_RE = re.compile(r"^\s*[•·◦▪●*\-–—]\s+")


@dataclass(frozen=True)
class DocumentBlock:
    """A single formatted reading-order element ready for editing or rich export."""

    kind: str  # One of BLOCK_TYPES
    text: str = ""
    image: np.ndarray | None = None
    caption: str = ""
    page_index: int = 1


def classify_line_block(
    text: str,
    *,
    has_underline: bool = False,
    has_left_bullet_dot: bool = False,
    line_height_ratio: float = 1.0,
    is_first_text_line: bool = False,
    page_index: int = 1,
) -> DocumentBlock:
    """Classify a single recognized text line into heading, subheading, list, or paragraph."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return DocumentBlock(kind="paragraph", text="", page_index=page_index)

    words = cleaned.split()
    word_count = len(words)

    # 1. Explicit top-level Headline (H1) patterns or tall opening line.
    if _HEADING_PREFIX_RE.match(cleaned) or (
        is_first_text_line and line_height_ratio >= 1.25 and word_count <= 14
    ):
        return DocumentBlock(kind="heading", text=cleaned, page_index=page_index)

    # 2. Subheading (H2): `# ...`, `Step 5:`, underlined short line, or short label ending in `:`.
    numbered_match = _NUMBERED_RE.match(cleaned)
    if _SUBHEADING_PREFIX_RE.match(cleaned):
        stripped = _LEADING_HASH_RE.sub("", cleaned).strip()
        return DocumentBlock(kind="subheading", text=stripped or cleaned, page_index=page_index)

    if has_underline and word_count <= 12:
        stripped = _LEADING_HASH_RE.sub("", cleaned).strip()
        return DocumentBlock(kind="subheading", text=stripped or cleaned, page_index=page_index)

    if not numbered_match and word_count <= 8 and cleaned.endswith(":"):
        return DocumentBlock(kind="subheading", text=cleaned, page_index=page_index)

    # 3. Numbered list item (e.g., `1) `, `2. `, `(3) `, `a) `).
    if numbered_match:
        item_text = cleaned[numbered_match.end() :].strip()
        return DocumentBlock(kind="numbered", text=item_text or cleaned, page_index=page_index)

    # 4. Bullet list item (text bullet marker OR visual left-margin dot).
    bullet_match = _BULLET_RE.match(cleaned)
    if bullet_match:
        item_text = cleaned[bullet_match.end() :].strip()
        return DocumentBlock(kind="bullet", text=item_text or cleaned, page_index=page_index)

    if has_left_bullet_dot:
        return DocumentBlock(kind="bullet", text=cleaned, page_index=page_index)

    # 5. Default flowing body paragraph.
    return DocumentBlock(kind="paragraph", text=cleaned, page_index=page_index)


def build_document_blocks(
    elements: Sequence[PageElement],
    line_texts: Sequence[str],
    *,
    page_index: int = 1,
) -> list[DocumentBlock]:
    """Combine reading-order ``PageElement`` items and OCR strings into ``DocumentBlock``s."""
    text_elements = [el for el in elements if el.kind == "text_line"]
    if len(text_elements) != len(line_texts):
        raise ValueError(f"Expected {len(text_elements)} OCR line texts, got {len(line_texts)}.")

    blocks: list[DocumentBlock] = []
    text_iter = iter(line_texts)
    fig_counter = 0
    seen_first_text = False

    for el in elements:
        if el.kind == "diagram":
            fig_counter += 1
            blocks.append(
                DocumentBlock(
                    kind="diagram",
                    image=el.image,
                    caption=f"Figure {fig_counter}",
                    page_index=page_index,
                )
            )
            continue

        raw_text = next(text_iter)
        block = classify_line_block(
            raw_text,
            has_underline=el.has_underline,
            has_left_bullet_dot=el.has_left_bullet_dot,
            line_height_ratio=el.line_height_ratio,
            is_first_text_line=not seen_first_text,
            page_index=page_index,
        )
        seen_first_text = True
        if block.text:
            blocks.append(block)

    return blocks


def blocks_to_markdown(blocks: Sequence[DocumentBlock], *, title: str | None = None) -> str:
    """Serialize structured blocks to clean Markdown referencing extracted diagram PNGs."""
    lines: list[str] = []
    if title and title.strip():
        lines.append(f"# {title.strip()}")
        lines.append("")

    fig_idx = 0
    num_counter = 0
    for block in blocks:
        if block.kind != "numbered":
            num_counter = 0

        if block.kind == "heading":
            lines.append(f"# {block.text}")
            lines.append("")
        elif block.kind == "subheading":
            lines.append(f"## {block.text}")
            lines.append("")
        elif block.kind == "bullet":
            lines.append(f"- {block.text}")
        elif block.kind == "numbered":
            num_counter += 1
            lines.append(f"{num_counter}. {block.text}")
        elif block.kind == "diagram":
            fig_idx += 1
            caption = block.caption or f"Figure {fig_idx}"
            lines.append("")
            lines.append(f"![{caption}](diagrams/figure_{fig_idx:02d}.png)")
            lines.append("")
        elif block.kind == "page_break":
            lines.append("")
            lines.append("---")
            lines.append("")
        else:
            lines.append(block.text)
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def blocks_to_plain_text(blocks: Sequence[DocumentBlock]) -> str:
    """Serialize structured blocks to readable plain text with simple list markers."""
    lines: list[str] = []
    num_counter = 0
    fig_idx = 0

    for block in blocks:
        if block.kind != "numbered":
            num_counter = 0

        if block.kind == "heading":
            lines.append(block.text)
            lines.append("=" * min(60, max(3, len(block.text))))
        elif block.kind == "subheading":
            lines.append("")
            lines.append(block.text)
        elif block.kind == "bullet":
            lines.append(f"• {block.text}")
        elif block.kind == "numbered":
            num_counter += 1
            lines.append(f"{num_counter}. {block.text}")
        elif block.kind == "diagram":
            fig_idx += 1
            caption = block.caption or f"Figure {fig_idx}"
            lines.append(f"[{caption}]")
        elif block.kind == "page_break":
            lines.append("")
            lines.append("--- Page Break ---")
            lines.append("")
        else:
            lines.append(block.text)

    return "\n".join(lines).strip()
