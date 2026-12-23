"""Document export utilities for plain text and structured rich exports (TXT, DOCX, PDF, MD, ZIP).

Functions return in-memory ``bytes`` (ideal for Streamlit download buttons) and
``save_document`` writes bytes cleanly to disk.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from docx import Document
from docx.shared import Inches, Pt
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from handwrite_ai.structure import DocumentBlock, blocks_to_markdown, blocks_to_plain_text

SUPPORTED_FORMATS = ("txt", "docx", "pdf", "md", "zip")


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _image_array_to_png_bytes(image: np.ndarray) -> bytes:
    """Encode a grayscale or RGB NumPy image array as PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


def export_txt_bytes(text: str) -> bytes:
    """Encode text as UTF-8 plain text bytes with normalized Unix newlines."""
    return _normalize_newlines(text).encode("utf-8")


def export_docx_bytes(text: str, *, title: str | None = None) -> bytes:
    """Generate an editable Word document (``.docx``) from plain text."""
    document = Document()
    normal_style = document.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    if title and title.strip():
        document.add_heading(title.strip(), level=1)

    lines = _normalize_newlines(text).split("\n")
    if not lines or (len(lines) == 1 and not lines[0].strip()):
        document.add_paragraph("")
    else:
        for line in lines:
            document.add_paragraph(line)

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def export_structured_docx_bytes(
    blocks: Sequence[DocumentBlock],
    *,
    title: str | None = None,
    max_image_width_in: float = 6.0,
) -> bytes:
    """Generate a formatted ``.docx`` with headings, lists, and inline diagram images."""
    document = Document()
    normal_style = document.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    if title and title.strip():
        document.add_heading(title.strip(), level=0)

    fig_idx = 0
    for block in blocks:
        if block.kind == "heading":
            document.add_heading(block.text, level=1)
        elif block.kind == "subheading":
            document.add_heading(block.text, level=2)
        elif block.kind == "bullet":
            document.add_paragraph(block.text, style="List Bullet")
        elif block.kind == "numbered":
            document.add_paragraph(block.text, style="List Number")
        elif block.kind == "diagram" and block.image is not None:
            fig_idx += 1
            png_bytes = _image_array_to_png_bytes(block.image)
            img_stream = io.BytesIO(png_bytes)
            document.add_picture(img_stream, width=Inches(max_image_width_in))
            caption_text = block.caption or f"Figure {fig_idx}"
            cap_p = document.add_paragraph()
            run = cap_p.add_run(caption_text)
            run.italic = True
            run.font.size = Pt(9)
        elif block.kind == "page_break":
            document.add_page_break()
        elif block.text:
            document.add_paragraph(block.text)

    if not blocks and not (title and title.strip()):
        document.add_paragraph("")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _build_pdf_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "HandWriteDocTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            spaceAfter=14,
            textColor=colors.HexColor("#111827"),
        ),
        "h1": ParagraphStyle(
            "HandWriteH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            spaceBefore=12,
            spaceAfter=6,
            textColor=colors.HexColor("#1F2937"),
        ),
        "h2": ParagraphStyle(
            "HandWriteH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            spaceBefore=10,
            spaceAfter=4,
            textColor=colors.HexColor("#1F4E79"),
        ),
        "body": ParagraphStyle(
            "HandWriteBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=15,
            spaceAfter=4,
        ),
        "list_item": ParagraphStyle(
            "HandWriteListItem",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=15,
            leftIndent=20,
            firstLineIndent=-12,
            spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "HandWriteCaption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            textColor=colors.HexColor("#4B5563"),
            spaceAfter=10,
        ),
    }


def export_pdf_bytes(text: str, *, title: str | None = None) -> bytes:
    """Generate a wrapped, multi-page A4 PDF document from plain text."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=(title or "HandWrite AI Export").strip(),
    )
    styles = _build_pdf_styles()

    story = []
    if title and title.strip():
        story.append(Paragraph(escape(title.strip()), styles["h1"]))

    lines = _normalize_newlines(text).split("\n")
    has_content = False
    for line in lines:
        if not line.strip():
            story.append(Spacer(1, 8))
            continue
        has_content = True
        story.append(Paragraph(escape(line), styles["body"]))

    if not story or (not has_content and not (title and title.strip())):
        story.append(Paragraph("", styles["body"]))

    doc.build(story)
    return buffer.getvalue()


def export_structured_pdf_bytes(
    blocks: Sequence[DocumentBlock],
    *,
    title: str | None = None,
) -> bytes:
    """Generate a formatted A4 PDF with headings, lists, and inline diagram images."""
    buffer = io.BytesIO()
    margin = 0.7 * inch
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title=(title or "HandWrite AI Export").strip(),
    )
    max_width_pt = A4[0] - 2 * margin
    styles = _build_pdf_styles()

    story = []
    if title and title.strip():
        story.append(Paragraph(escape(title.strip()), styles["title"]))

    num_counter = 0
    fig_idx = 0
    for block in blocks:
        if block.kind != "numbered":
            num_counter = 0

        if block.kind == "heading":
            story.append(Paragraph(escape(block.text), styles["h1"]))
        elif block.kind == "subheading":
            story.append(Paragraph(escape(block.text), styles["h2"]))
        elif block.kind == "bullet":
            story.append(Paragraph(f"&bull;&nbsp;{escape(block.text)}", styles["list_item"]))
        elif block.kind == "numbered":
            num_counter += 1
            story.append(
                Paragraph(f"{num_counter}.&nbsp;{escape(block.text)}", styles["list_item"])
            )
        elif block.kind == "diagram" and block.image is not None:
            fig_idx += 1
            h_px, w_px = block.image.shape[:2]
            draw_w = min(max_width_pt, float(w_px))
            draw_h = draw_w * (h_px / float(w_px)) if w_px > 0 else 120.0
            # Keep very tall diagrams inside a single page comfortably.
            max_h_pt = A4[1] * 0.45
            if draw_h > max_h_pt:
                scale = max_h_pt / draw_h
                draw_w *= scale
                draw_h *= scale

            png_bytes = _image_array_to_png_bytes(block.image)
            story.append(Spacer(1, 6))
            story.append(RLImage(io.BytesIO(png_bytes), width=draw_w, height=draw_h))
            caption_text = block.caption or f"Figure {fig_idx}"
            story.append(Paragraph(escape(caption_text), styles["caption"]))
        elif block.kind == "page_break":
            story.append(PageBreak())
        elif block.text:
            story.append(Paragraph(escape(block.text), styles["body"]))

    if not story:
        story.append(Paragraph("", styles["body"]))

    doc.build(story)
    return buffer.getvalue()


def export_markdown_bytes(blocks: Sequence[DocumentBlock], *, title: str | None = None) -> bytes:
    """Export structured blocks as UTF-8 Markdown bytes."""
    return blocks_to_markdown(blocks, title=title).encode("utf-8")


def export_bundle_zip_bytes(
    blocks: Sequence[DocumentBlock],
    *,
    title: str | None = None,
    stem: str = "handwrite_notes",
) -> bytes:
    """Bundle formatted DOCX, PDF, Markdown, TXT, and every extracted diagram PNG into a ZIP."""
    safe_stem = stem.strip() or "handwrite_notes"
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{safe_stem}.docx", export_structured_docx_bytes(blocks, title=title))
        zf.writestr(f"{safe_stem}.pdf", export_structured_pdf_bytes(blocks, title=title))
        zf.writestr(f"{safe_stem}.md", export_markdown_bytes(blocks, title=title))
        zf.writestr(f"{safe_stem}.txt", export_txt_bytes(blocks_to_plain_text(blocks)))

        fig_idx = 0
        for block in blocks:
            if block.kind == "diagram" and block.image is not None:
                fig_idx += 1
                zf.writestr(
                    f"diagrams/figure_{fig_idx:02d}.png",
                    _image_array_to_png_bytes(block.image),
                )

    return buffer.getvalue()


def export_document_bytes(
    text: str,
    fmt: str,
    *,
    title: str | None = None,
) -> bytes:
    """Dispatch plain-text export to TXT, DOCX, or PDF bytes based on ``fmt``."""
    normalized = fmt.strip().lower().lstrip(".")
    if normalized == "txt":
        return export_txt_bytes(text)
    if normalized == "docx":
        return export_docx_bytes(text, title=title)
    if normalized == "pdf":
        return export_pdf_bytes(text, title=title)
    supported = ", ".join(SUPPORTED_FORMATS[:3])
    raise ValueError(f"Unsupported export format '{fmt}'. Expected one of: {supported}.")


def save_document(
    text: str,
    output_path: str | Path,
    *,
    fmt: str | None = None,
    title: str | None = None,
) -> Path:
    """Export ``text`` and save it to ``output_path`` (inferring format from suffix)."""
    path = Path(output_path)
    chosen_fmt = fmt if fmt is not None else path.suffix
    if not chosen_fmt:
        raise ValueError(f"Cannot infer export format from path without extension: {path}")

    data = export_document_bytes(text, chosen_fmt, title=title)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path
