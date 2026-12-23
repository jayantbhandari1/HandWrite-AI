"""Unit tests for page layout separation (text lines vs. diagrams/figures)."""

from __future__ import annotations

import cv2
import numpy as np

from handwrite_ai.layout import draw_layout_overlay, segment_page_layout


def _make_page_with_diagram() -> np.ndarray:
    """Create a realistic page with heading, bullet line, scatter plot diagram, and bottom text."""
    page = np.full((760, 560, 3), 250, dtype=np.uint8)

    # Top underlined heading.
    cv2.putText(page, "Final Result:", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.line(page, (38, 92), (340, 92), (20, 20, 20), 2)

    # Bullet line.
    cv2.circle(page, (48, 152), 4, (20, 20, 20), -1)
    cv2.putText(
        page,
        "Cluster 1 = Students A, B, C",
        (68, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (20, 20, 20),
        2,
    )

    # Scatter plot diagram (two L-shaped axes + colored dots + arrow).
    cv2.line(page, (70, 250), (70, 420), (30, 30, 30), 2)
    cv2.line(page, (70, 420), (220, 420), (30, 30, 30), 2)
    cv2.circle(page, (110, 300), 6, (200, 30, 30), -1)
    cv2.circle(page, (140, 315), 6, (200, 30, 30), -1)
    cv2.circle(page, (170, 375), 6, (30, 30, 200), -1)
    cv2.arrowedLine(page, (250, 340), (310, 340), (30, 30, 30), 2)
    cv2.line(page, (330, 250), (330, 420), (30, 30, 30), 2)
    cv2.line(page, (330, 420), (480, 420), (30, 30, 30), 2)
    cv2.circle(page, (375, 305), 6, (200, 30, 30), -1)
    cv2.circle(page, (430, 380), 6, (30, 30, 200), -1)

    # Bottom text line.
    cv2.putText(
        page,
        "Advantages of K-means:",
        (40, 560),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 20, 20),
        2,
    )
    return page


def test_segment_page_layout_extracts_color_diagram_in_reading_order() -> None:
    page = _make_page_with_diagram()
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)

    elements = segment_page_layout(gray, color_image=page)
    diagrams = [el for el in elements if el.kind == "diagram"]
    text_lines = [el for el in elements if el.kind == "text_line"]

    assert len(diagrams) == 1
    assert diagrams[0].image.ndim == 3  # cropped from color_image!
    assert len(text_lines) >= 3

    # Reading order: top text -> diagram -> bottom text.
    ys = [el.bbox[1] for el in elements]
    assert ys == sorted(ys)
    assert elements[0].kind == "text_line"
    assert elements[-1].kind == "text_line"
    assert any(el.has_underline for el in text_lines)
    assert any(el.has_left_bullet_dot for el in text_lines)


def test_segment_page_layout_no_false_diagrams_on_text_only_page() -> None:
    page = np.full((340, 460), 250, dtype=np.uint8)
    for y in (60, 130, 200, 270):
        cv2.putText(page, "Regular handwritten note", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 20, 2)

    elements = segment_page_layout(page)
    assert all(el.kind == "text_line" for el in elements)
    assert len(elements) == 4


def test_draw_layout_overlay_returns_rgb_image() -> None:
    page = _make_page_with_diagram()
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    elements = segment_page_layout(gray, color_image=page)
    overlay = draw_layout_overlay(page, elements)
    assert overlay.shape == page.shape
    assert overlay.dtype == np.uint8


def test_merged_cursive_paragraph_is_not_flagged_as_diagram() -> None:
    """Tall wavy connected text blobs (no straight axes) must NOT be misclassified as diagrams."""
    page = np.full((600, 500), 250, dtype=np.uint8)
    # Draw 4 tightly stacked wavy lines connected by short diagonal bridges (simulating cursive).
    for row_idx, base_y in enumerate((120, 152, 184, 216)):
        pts = np.array(
            [[x, base_y + int(8 * np.sin(x * 0.18 + row_idx))] for x in range(40, 440, 8)],
            dtype=np.int32,
        )
        cv2.polylines(page, [pts], isClosed=False, color=20, thickness=2)
        if row_idx < 3:
            # Diagonal stroke linking adjacent rows (tall connected component, no straight axis).
            cv2.line(page, (150, base_y + 4), (164, base_y + 28), 20, 2)
            cv2.line(page, (310, base_y + 4), (298, base_y + 28), 20, 2)

    elements = segment_page_layout(page)
    assert all(el.kind != "diagram" for el in elements)
