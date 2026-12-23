"""Unit tests for TXT, DOCX, and PDF document exporters."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from docx import Document

from handwrite_ai.exporters import (
    export_bundle_zip_bytes,
    export_document_bytes,
    export_docx_bytes,
    export_markdown_bytes,
    export_pdf_bytes,
    export_structured_docx_bytes,
    export_structured_pdf_bytes,
    export_txt_bytes,
    save_document,
)
from handwrite_ai.structure import DocumentBlock


def test_export_txt_bytes_normalizes_newlines_and_utf8() -> None:
    raw = "Line 1\r\nLine 2\rCafé"
    out = export_txt_bytes(raw)
    assert out.decode("utf-8") == "Line 1\nLine 2\nCafé"


def test_export_docx_bytes_round_trips_title_and_paragraphs() -> None:
    text = "First paragraph.\n\nSecond line with symbols: & < >"
    data = export_docx_bytes(text, title="My Notes")

    doc = Document(io.BytesIO(data))
    paragraphs = [p.text for p in doc.paragraphs]
    assert paragraphs[0] == "My Notes"
    assert paragraphs[1] == "First paragraph."
    assert paragraphs[2] == ""
    assert paragraphs[3] == "Second line with symbols: & < >"


def test_export_docx_bytes_handles_empty_text() -> None:
    data = export_docx_bytes("")
    doc = Document(io.BytesIO(data))
    assert len(doc.paragraphs) >= 1


def test_export_pdf_bytes_generates_valid_pdf_with_xml_escaping() -> None:
    text = 'Notes with <tags> & "quotes" > 5.\n\nSecond paragraph.'
    data = export_pdf_bytes(text, title="HandWrite & Notes <1>")
    assert data.startswith(b"%PDF-")
    assert b"%%EOF" in data


def test_export_pdf_bytes_handles_empty_and_multipage_text() -> None:
    empty_pdf = export_pdf_bytes("")
    assert empty_pdf.startswith(b"%PDF-")

    long_text = "\n".join(f"Line {i}: Handwritten English note content." for i in range(1, 120))
    long_pdf = export_pdf_bytes(long_text, title="Long Export")
    assert long_pdf.startswith(b"%PDF-")
    assert len(long_pdf) > len(empty_pdf)


def test_export_document_bytes_dispatcher_and_error() -> None:
    assert export_document_bytes("hi", ".TXT") == b"hi"
    assert export_document_bytes("hi", "docx")[:2] == b"PK"  # DOCX is a ZIP container
    assert export_document_bytes("hi", "pdf").startswith(b"%PDF-")

    with pytest.raises(ValueError, match="Unsupported export format"):
        export_document_bytes("hi", "rtf")


def test_save_document_infers_format_and_creates_dirs(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "note.docx"
    saved = save_document("Hello world", target, title="Test")
    assert saved == target
    assert target.is_file()
    doc = Document(str(target))
    assert doc.paragraphs[1].text == "Hello world"

    with pytest.raises(ValueError, match="without extension"):
        save_document("Hello", tmp_path / "no_ext")


def _sample_structured_blocks() -> list[DocumentBlock]:
    diagram = np.full((120, 240, 3), 245, dtype=np.uint8)
    diagram[20:100, 40:200] = (30, 100, 220)
    return [
        DocumentBlock(kind="heading", text="K-Means Clustering"),
        DocumentBlock(kind="subheading", text="Advantages:"),
        DocumentBlock(kind="numbered", text="Simple to understand & implement"),
        DocumentBlock(kind="bullet", text="Works well with <large> datasets"),
        DocumentBlock(kind="diagram", image=diagram, caption="Figure 1"),
        DocumentBlock(kind="paragraph", text="Final summary paragraph."),
    ]


def test_export_structured_docx_embeds_styles_and_diagram() -> None:
    blocks = _sample_structured_blocks()
    data = export_structured_docx_bytes(blocks, title="Study Notes")
    doc = Document(io.BytesIO(data))

    assert len(doc.inline_shapes) == 1
    style_names = [p.style.name for p in doc.paragraphs if p.text]
    assert "Heading 1" in style_names
    assert "Heading 2" in style_names
    assert "List Number" in style_names
    assert "List Bullet" in style_names


def test_export_structured_pdf_handles_diagrams_and_xml_chars() -> None:
    blocks = _sample_structured_blocks()
    data = export_structured_pdf_bytes(blocks, title="Study & Notes <v2>")
    assert data.startswith(b"%PDF-")
    assert b"%%EOF" in data


def test_export_bundle_zip_contains_all_formats_and_diagram_png() -> None:
    blocks = _sample_structured_blocks()
    md = export_markdown_bytes(blocks, title="Study Notes").decode("utf-8")
    assert "![Figure 1](diagrams/figure_01.png)" in md

    zip_bytes = export_bundle_zip_bytes(blocks, title="Study Notes", stem="kmeans")
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "kmeans.docx",
            "kmeans.pdf",
            "kmeans.md",
            "kmeans.txt",
            "diagrams/figure_01.png",
        } == names
        assert zf.read("diagrams/figure_01.png").startswith(b"\x89PNG")


def test_export_structured_formats_support_page_breaks() -> None:
    blocks = [
        DocumentBlock(kind="heading", text="Page 1", page_index=1),
        DocumentBlock(kind="page_break", page_index=2),
        DocumentBlock(kind="heading", text="Page 2", page_index=2),
    ]
    md = export_markdown_bytes(blocks).decode("utf-8")
    assert "\n---\n" in md

    docx_bytes = export_structured_docx_bytes(blocks)
    assert docx_bytes[:2] == b"PK"

    pdf_bytes = export_structured_pdf_bytes(blocks)
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes
