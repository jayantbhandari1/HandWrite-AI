"""Unit tests for horizontal-projection line segmentation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from handwrite_ai.segmentation import SegmentationConfig, draw_line_boxes, segment_lines


def _make_multiline_page() -> np.ndarray:
    page = np.full((260, 420), 255, dtype=np.uint8)
    for y in (55, 130, 205):
        cv2.putText(
            page,
            "Sample line",
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            20,
            2,
            cv2.LINE_AA,
        )
    return page


def test_segment_lines_detects_three_lines_in_order() -> None:
    page = _make_multiline_page()
    lines = segment_lines(page, SegmentationConfig(pad_x=12, pad_y=8))
    assert len(lines) == 3

    ys = [line.bbox[1] for line in lines]
    assert ys == sorted(ys)
    for line in lines:
        x, y, w, h = line.bbox
        assert x >= 0 and y >= 0
        assert x + w <= page.shape[1]
        assert y + h <= page.shape[0]
        assert line.image.shape == (h, w)


def test_segment_lines_returns_empty_for_blank_page() -> None:
    blank = np.full((200, 300), 255, dtype=np.uint8)
    assert segment_lines(blank) == []


def test_draw_line_boxes_returns_rgb_overlay_with_same_dimensions() -> None:
    page = _make_multiline_page()
    lines = segment_lines(page)
    overlay = draw_line_boxes(page, lines)
    assert overlay.shape == (page.shape[0], page.shape[1], 3)
    assert overlay.dtype == np.uint8


def test_segment_lines_rejects_empty_array() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        segment_lines(np.array([], dtype=np.uint8))


def test_segment_lines_ignores_tall_vertical_border_line() -> None:
    page = _make_multiline_page()
    # Add continuous dark vertical border lines on left and right edges.
    page[:, 2:5] = 0
    page[:, -5:-2] = 0

    lines = segment_lines(page)
    assert len(lines) == 3
