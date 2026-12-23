"""Unit tests for structured DocumentBlock classification and serialization."""

from __future__ import annotations

import numpy as np
import pytest

from handwrite_ai.layout import PageElement
from handwrite_ai.structure import (
    blocks_to_markdown,
    blocks_to_plain_text,
    build_document_blocks,
    classify_line_block,
)


def test_classify_line_block_detects_headings_subheadings_lists_and_body() -> None:
    h1 = classify_line_block(
        "Q] Explain the K-Means clustering Algorithm with example.",
        is_first_text_line=True,
    )
    assert h1.kind == "heading"

    h1_tall = classify_line_block(
        "Machine Learning Notes",
        line_height_ratio=1.4,
        is_first_text_line=True,
    )
    assert h1_tall.kind == "heading"

    h2_hash = classify_line_block("# Advantages of K-means:")
    assert h2_hash.kind == "subheading"
    assert h2_hash.text == "Advantages of K-means:"

    h2_underlined = classify_line_block("Working of Algorithm", has_underline=True)
    assert h2_underlined.kind == "subheading"

    h2_colon = classify_line_block("Final Result:")
    assert h2_colon.kind == "subheading"

    num = classify_line_block("1) Choose K in advance.")
    assert num.kind == "numbered"
    assert num.text == "Choose K in advance."

    bullet_sym = classify_line_block("• Cluster 1 = Students A, B, C")
    assert bullet_sym.kind == "bullet"
    assert bullet_sym.text == "Cluster 1 = Students A, B, C"

    bullet_visual = classify_line_block("Cluster 2 = Students D, E, F", has_left_bullet_dot=True)
    assert bullet_visual.kind == "bullet"

    body = classify_line_block("Data points in the same cluster are similar to each other.")
    assert body.kind == "paragraph"


def test_build_document_blocks_and_markdown_preserve_diagrams_and_order() -> None:
    dummy_line = np.full((20, 100), 255, dtype=np.uint8)
    dummy_fig = np.full((80, 120, 3), 240, dtype=np.uint8)
    elements = [
        PageElement(kind="text_line", bbox=(0, 10, 100, 20), image=dummy_line),
        PageElement(kind="text_line", bbox=(0, 40, 100, 20), image=dummy_line),
        PageElement(kind="diagram", bbox=(0, 80, 120, 80), image=dummy_fig),
        PageElement(kind="text_line", bbox=(0, 190, 100, 20), image=dummy_line),
    ]
    ocr_texts = [
        "Final Result:",
        "1) First cluster is blue.",
        "• Summary note",
    ]
    blocks = build_document_blocks(elements, ocr_texts, page_index=2)
    assert [b.kind for b in blocks] == ["subheading", "numbered", "diagram", "bullet"]
    assert blocks[2].caption == "Figure 1"
    assert all(b.page_index == 2 for b in blocks)

    md = blocks_to_markdown(blocks, title="K-Means")
    assert "# K-Means" in md
    assert "## Final Result:" in md
    assert "1. First cluster is blue." in md
    assert "![Figure 1](diagrams/figure_01.png)" in md
    assert "- Summary note" in md

    plain = blocks_to_plain_text(blocks)
    assert "[Figure 1]" in plain
    assert "• Summary note" in plain


def test_build_document_blocks_raises_on_length_mismatch() -> None:
    dummy = np.full((20, 100), 255, dtype=np.uint8)
    elements = [PageElement(kind="text_line", bbox=(0, 10, 100, 20), image=dummy)]
    with pytest.raises(ValueError, match="Expected 1"):
        build_document_blocks(elements, ["one", "two"])
