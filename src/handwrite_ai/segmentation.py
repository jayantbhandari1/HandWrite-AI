"""Classical horizontal-projection line segmentation for handwritten note pages.

Models like TrOCR expect **single-line images**. This module splits a multi-line page
into ordered (top-to-bottom) cropped line strips with safe padding around each line.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from handwrite_ai.preprocessing import to_grayscale


@dataclass(frozen=True)
class SegmentationConfig:
    """Parameters controlling horizontal-projection line segmentation."""

    min_line_height: int = 10
    gap_merge_px: int = 2
    projection_threshold_ratio: float = 0.08
    min_row_ink_px: int = 5
    pad_x: int = 14
    pad_y: int = 6
    split_tall_bands: bool = True
    tall_band_multiplier: float = 1.75


@dataclass(frozen=True)
class TextLine:
    """A single detected text line cropped from a page image."""

    bbox: tuple[int, int, int, int]  # (x, y, width, height) in original image coordinates
    image: np.ndarray


def _suppress_tall_vertical_borders(
    ink: np.ndarray, *, min_height_ratio: float = 0.45
) -> np.ndarray:
    """Remove tall narrow vertical border lines (e.g., paper edges) from the ink mask."""
    height, width = ink.shape
    cleaned = ink.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_border_h = int(height * min_height_ratio)
    max_border_w = max(8, int(width * 0.04))

    for label_idx in range(1, num_labels):
        comp_w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        if comp_h >= min_border_h and comp_w <= max_border_w:
            cleaned[labels == label_idx] = 0

    return cleaned


def _find_active_bands(active_mask: np.ndarray, *, gap_merge_px: int) -> list[tuple[int, int]]:
    """Convert a 1D boolean mask into contiguous (start, end) bands, merging tiny gaps."""
    indices = np.flatnonzero(active_mask)
    if indices.size == 0:
        return []

    bands: list[list[int]] = [[int(indices[0]), int(indices[0])]]
    for idx in indices[1:]:
        pos = int(idx)
        if pos - bands[-1][1] <= gap_merge_px + 1:
            bands[-1][1] = pos
        else:
            bands.append([pos, pos])

    return [(start, end + 1) for start, end in bands]


def _split_tall_bands(
    bands: list[tuple[int, int]],
    row_sums: np.ndarray,
    *,
    min_line_height: int,
    tall_band_multiplier: float,
) -> list[tuple[int, int]]:
    """Split merged multi-line bands recursively at their lowest-ink horizontal valley."""
    if len(bands) < 2:
        return bands

    heights = [end - start for start, end in bands]
    median_height = float(np.median(heights))
    max_single_height = max(min_line_height * 2, int(median_height * tall_band_multiplier))

    def _split_one(y_start: int, y_end: int) -> list[tuple[int, int]]:
        band_h = y_end - y_start
        if band_h <= max_single_height or band_h < min_line_height * 2 + 4:
            return [(y_start, y_end)]

        # Search only the middle region so we never shave off the top or bottom few rows.
        margin = max(min_line_height, band_h // 5)
        search_slice = row_sums[y_start + margin : y_end - margin]
        if search_slice.size == 0:
            return [(y_start, y_end)]

        split_offset = int(np.argmin(search_slice))
        split_y = y_start + margin + split_offset
        left = _split_one(y_start, split_y)
        right = _split_one(split_y, y_end)
        return left + right

    result: list[tuple[int, int]] = []
    for y_start, y_end in bands:
        result.extend(_split_one(y_start, y_end))
    return result


def segment_lines(
    image: np.ndarray,
    config: SegmentationConfig | None = None,
) -> list[TextLine]:
    """Detect and crop individual horizontal text lines in top-to-bottom reading order.

    Ink detection uses an internal Otsu-inverted mask, while the returned ``TextLine.image``
    crops are taken directly from ``image`` so grayscale shading is preserved for neural HTR.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")

    cfg = config or SegmentationConfig()
    gray = to_grayscale(image)
    height, width = gray.shape

    # Skip blank or nearly uniform pages cleanly.
    if int(gray.max()) - int(gray.min()) < 10:
        return []

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary_inv > 0).astype(np.uint8)
    ink = _suppress_tall_vertical_borders(ink)

    # Row-wise ink counts (horizontal projection profile).
    row_sums = ink.sum(axis=1)
    max_row_sum = int(row_sums.max())
    if max_row_sum < cfg.min_row_ink_px:
        return []

    row_threshold = max(cfg.min_row_ink_px, int(max_row_sum * cfg.projection_threshold_ratio))
    active_rows = row_sums >= row_threshold
    bands = _find_active_bands(active_rows, gap_merge_px=cfg.gap_merge_px)
    bands = [band for band in bands if (band[1] - band[0]) >= cfg.min_line_height]
    if cfg.split_tall_bands:
        bands = _split_tall_bands(
            bands,
            row_sums,
            min_line_height=cfg.min_line_height,
            tall_band_multiplier=cfg.tall_band_multiplier,
        )

    lines: list[TextLine] = []
    for y_start, y_end in bands:
        band_height = y_end - y_start
        if band_height < cfg.min_line_height:
            continue

        # Trim left/right empty margin to the actual ink span on this line.
        col_sums = ink[y_start:y_end, :].sum(axis=0)
        active_cols = np.flatnonzero(col_sums > 0)
        if active_cols.size == 0:
            continue

        x1 = max(0, int(active_cols[0]) - cfg.pad_x)
        x2 = min(width, int(active_cols[-1]) + 1 + cfg.pad_x)
        y1 = max(0, y_start - cfg.pad_y)
        y2 = min(height, y_end + cfg.pad_y)

        crop = image[y1:y2, x1:x2].copy()
        lines.append(TextLine(bbox=(x1, y1, x2 - x1, y2 - y1), image=crop))

    return lines


def draw_line_boxes(image: np.ndarray, lines: list[TextLine]) -> np.ndarray:
    """Draw numbered green bounding boxes around detected lines for visual debugging."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:
        canvas = image.copy()

    for idx, line in enumerate(lines, start=1):
        x, y, w, h = line.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (34, 139, 34), 2)
        label = f"L{idx}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = y - 4 if y >= th + 8 else y + th + 4
        bg_y1 = max(0, label_y - th - 2)
        bg_y2 = min(canvas.shape[0], label_y + 3)
        bg_x2 = min(canvas.shape[1], x + tw + 6)
        cv2.rectangle(canvas, (x, bg_y1), (bg_x2, bg_y2), (34, 139, 34), -1)
        cv2.putText(
            canvas,
            label,
            (x + 3, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas
