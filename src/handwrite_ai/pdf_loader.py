"""Multi-page PDF rendering utilities using pure-wheel ``pypdfium2``.

Converts PDF pages into RGB NumPy arrays so the exact same single-page HandWrite AI
pipeline (Gemini Vision or Offline TrOCR/EasyOCR) can process entire handwritten notebooks.
No external Poppler binary is required on Windows, macOS, or Linux.
"""

from __future__ import annotations

import numpy as np


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Return the total number of pages inside a PDF byte buffer."""
    if not pdf_bytes:
        raise ValueError("PDF data must not be empty.")

    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        return len(doc)
    finally:
        doc.close()


def render_pdf_pages(
    pdf_bytes: bytes,
    *,
    start_page: int = 1,
    end_page: int | None = None,
    scale: float = 2.0,
) -> list[tuple[int, np.ndarray]]:
    """Render a 1-indexed inclusive page range from PDF bytes to RGB NumPy arrays.

    Args:
        pdf_bytes: Raw PDF file bytes.
        start_page: First page to render (1-indexed, inclusive).
        end_page: Last page to render (1-indexed, inclusive). Defaults to last page.
        scale: Render scale factor (``2.0`` ≈ 144 DPI — crisp handwriting, compact size).

    Returns:
        List of ``(page_number, rgb_uint8_array)`` tuples in ascending page order.
    """
    if not pdf_bytes:
        raise ValueError("PDF data must not be empty.")
    if start_page < 1:
        raise ValueError("start_page must be >= 1.")
    if scale <= 0:
        raise ValueError("scale must be positive.")

    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError("PDF contains zero pages.")
        if start_page > total_pages:
            raise ValueError(f"start_page ({start_page}) exceeds total PDF pages ({total_pages}).")

        last_page = total_pages if end_page is None else min(end_page, total_pages)
        if last_page < start_page:
            raise ValueError(f"end_page ({last_page}) must be >= start_page ({start_page}).")

        rendered: list[tuple[int, np.ndarray]] = []
        for page_num in range(start_page, last_page + 1):
            page = doc[page_num - 1]
            try:
                bitmap = page.render(scale=scale)
                try:
                    pil_img = bitmap.to_pil().convert("RGB")
                    rendered.append((page_num, np.array(pil_img, dtype=np.uint8)))
                finally:
                    bitmap.close()
            finally:
                page.close()
        return rendered
    finally:
        doc.close()
