"""Unit tests for multi-page PDF loading and rendering utilities."""

from __future__ import annotations

import pytest

from handwrite_ai.exporters import export_structured_pdf_bytes
from handwrite_ai.pdf_loader import get_pdf_page_count, render_pdf_pages
from handwrite_ai.structure import DocumentBlock


def _build_two_page_pdf() -> bytes:
    blocks = [
        DocumentBlock(kind="heading", text="Page One Heading", page_index=1),
        DocumentBlock(kind="paragraph", text="Content on the first page.", page_index=1),
        DocumentBlock(kind="page_break", page_index=2),
        DocumentBlock(kind="heading", text="Page Two Heading", page_index=2),
        DocumentBlock(kind="bullet", text="Content on the second page.", page_index=2),
    ]
    return export_structured_pdf_bytes(blocks, title="Two Page Test")


def test_pdf_loader_counts_and_renders_pages() -> None:
    pytest.importorskip("pypdfium2")
    pdf_bytes = _build_two_page_pdf()

    assert get_pdf_page_count(pdf_bytes) == 2

    pages = render_pdf_pages(pdf_bytes, start_page=1, end_page=2, scale=1.0)
    assert len(pages) == 2
    assert pages[0][0] == 1
    assert pages[1][0] == 2
    assert pages[0][1].ndim == 3
    assert pages[0][1].shape[2] == 3

    single = render_pdf_pages(pdf_bytes, start_page=2, end_page=2, scale=1.0)
    assert len(single) == 1
    assert single[0][0] == 2


def test_pdf_loader_validates_inputs() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        get_pdf_page_count(b"")

    with pytest.raises(ValueError, match="must be >= 1"):
        render_pdf_pages(b"%PDF-1.4", start_page=0)

    pytest.importorskip("pypdfium2")
    pdf_bytes = _build_two_page_pdf()
    with pytest.raises(ValueError, match="exceeds total PDF pages"):
        render_pdf_pages(pdf_bytes, start_page=5)
    with pytest.raises(ValueError, match="must be >= start_page"):
        render_pdf_pages(pdf_bytes, start_page=2, end_page=1)
