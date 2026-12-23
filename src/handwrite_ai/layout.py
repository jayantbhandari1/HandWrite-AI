"""Page layout separation: distinguishes text lines from non-text diagrams/figures.

Also records lightweight visual metadata on each text line (relative height, underline
presence, and leading bullet-dot cue) for Phase 11 structured formatting.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from handwrite_ai.preprocessing import to_grayscale
from handwrite_ai.segmentation import (
    SegmentationConfig,
    _suppress_tall_vertical_borders,
    segment_lines,
)


@dataclass(frozen=True)
class LayoutConfig:
    """Parameters controlling non-text diagram/figure detection."""

    min_graphic_height_ratio: float = 0.065
    min_graphic_width_px: int = 24
    min_diagram_height_ratio: float = 0.075
    min_diagram_width_ratio: float = 0.18
    max_diagram_area_ratio: float = 0.65
    merge_pad_x_ratio: float = 0.25
    merge_pad_y_px: int = 24
    crop_pad_px: int = 12


@dataclass(frozen=True)
class PageElement:
    """A single reading-order element on a page: either a text line or a diagram crop."""

    kind: str  # "text_line" or "diagram"
    bbox: tuple[int, int, int, int]  # (x, y, width, height)
    image: np.ndarray
    has_underline: bool = False
    has_left_bullet_dot: bool = False
    line_height_ratio: float = 1.0


def _merge_overlapping_boxes(
    boxes: list[tuple[int, int, int, int]],
    *,
    pad_x: int,
    pad_y: int,
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int]]:
    """Iteratively merge bounding boxes that overlap after applying merge padding."""
    if not boxes:
        return []

    current = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        merged: list[list[int]] = []
        used = [False] * len(current)
        for i in range(len(current)):
            if used[i]:
                continue
            x1, y1, x2, y2 = current[i]
            used[i] = True
            for j in range(i + 1, len(current)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = current[j]
                overlaps_x = (bx1 - pad_x) <= x2 and (bx2 + pad_x) >= x1
                overlaps_y = (by1 - pad_y) <= y2 and (by2 + pad_y) >= y1
                if overlaps_x and overlaps_y:
                    x1 = min(x1, bx1)
                    y1 = min(y1, by1)
                    x2 = max(x2, bx2)
                    y2 = max(y2, by2)
                    used[j] = True
                    changed = True
            merged.append([max(0, x1), max(0, y1), min(frame_w, x2), min(frame_h, y2)])
        current = merged

    return [(b[0], b[1], b[2], b[3]) for b in current]


def _detect_underline_below(line_image: np.ndarray) -> bool:
    """Detect whether a text line contains a continuous underline bar near its bottom."""
    gray = to_grayscale(line_image)
    h, w = gray.shape
    if h < 12 or w < 40:
        return False

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = binary_inv > 0

    # Inspect the bottom 38% of the line crop for a long horizontal stroke.
    bottom_band = ink[int(h * 0.62) :, :]
    row_fractions = bottom_band.sum(axis=1) / float(w)
    return bool(np.any(row_fractions >= 0.42))


def _detect_left_bullet_dot(line_image: np.ndarray) -> bool:
    """Detect a small isolated circular bullet dot near the left edge of a line crop."""
    gray = to_grayscale(line_image)
    h, w = gray.shape
    if h < 10 or w < 40:
        return False

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary_inv > 0).astype(np.uint8)
    left_strip = ink[:, : min(w, max(24, int(w * 0.08)))]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(left_strip, connectivity=8)

    for label_idx in range(1, num_labels):
        cw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if 3 <= cw <= 10 and 3 <= ch <= 10 and area >= 6:
            aspect = cw / float(ch)
            fill_ratio = area / float(cw * ch)
            if 0.6 <= aspect <= 1.6 and fill_ratio >= 0.45:
                return True
    return False


def detect_diagram_regions(
    preprocessed_image: np.ndarray,
    color_image: np.ndarray | None = None,
    config: LayoutConfig | None = None,
) -> list[tuple[int, int, int, int]]:
    """Detect non-text diagram/figure bounding boxes ``(x, y, w, h)`` on a page.

    Targets tall geometric ink components (graph axes, boxes, triangles, flowcharts)
    that are far taller than normal handwritten characters, then merges neighboring
    elements (such as paired scatter plots and arrows) into clean figure boxes.
    """
    if not isinstance(preprocessed_image, np.ndarray) or preprocessed_image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")

    cfg = config or LayoutConfig()
    gray = to_grayscale(preprocessed_image)
    height, width = gray.shape
    frame_area = float(height * width)

    if height < 120 or width < 120:
        return []

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary_inv > 0).astype(np.uint8)
    ink = _suppress_tall_vertical_borders(ink)

    min_graphic_h = max(48, int(height * cfg.min_graphic_height_ratio))
    # Require genuine straight vertical graphic strokes (graph axes, boxes, flowcharts)
    # rather than merely tall connected-component blobs. Merged cursive text lines can
    # touch vertically and become tall blobs, but they do NOT contain long straight
    # vertical lines.
    vert_kernel_h = max(36, int(min_graphic_h * 0.72))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_kernel_h))
    vert_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vert_kernel)

    # Also detect long horizontal graphic lines (e.g., X-axes / flowchart box edges).
    horiz_kernel_w = max(48, int(width * 0.14))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_kernel_w, 1))
    horiz_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horiz_kernel)
    graphic_strokes = (vert_lines > 0) | (horiz_lines > 0)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    seed_boxes: list[tuple[int, int, int, int]] = []
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        cw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        # Exclude full-page outer frame artifacts and tiny stray flecks.
        if ch >= min_graphic_h and cw >= cfg.min_graphic_width_px and area >= 150:
            if ch < int(height * 0.60):
                # Reject merged cursive paragraphs: require a real straight vertical/horizontal
                # axis or box edge inside the component's bounding box.
                roi_strokes = graphic_strokes[y : y + ch, x : x + cw]
                roi_vert = vert_lines[y : y + ch, x : x + cw]
                has_long_vert = int((roi_vert > 0).sum()) >= vert_kernel_h
                stroke_density = float(roi_strokes.sum()) / float(max(1, area))
                if has_long_vert or stroke_density >= 0.25:
                    seed_boxes.append((x, y, x + cw, y + ch))

    if not seed_boxes:
        return []

    merge_pad_x = int(width * cfg.merge_pad_x_ratio)
    merged_xyxy = _merge_overlapping_boxes(
        seed_boxes,
        pad_x=merge_pad_x,
        pad_y=cfg.merge_pad_y_px,
        frame_w=width,
        frame_h=height,
    )

    # Expand each diagram box horizontally across any small ink (dots/labels) lying inside its
    # vertical band so scatter-plot dots and "K=2" labels stay inside the figure crop.
    result: list[tuple[int, int, int, int]] = []
    min_diag_h = int(height * cfg.min_diagram_height_ratio)
    min_diag_w = int(width * cfg.min_diagram_width_ratio)

    for x1, y1, x2, y2 in merged_xyxy:
        # Include stray dots/arrows in the same vertical band as the graphic seeds.
        band_ink = ink[y1:y2, :]
        col_ink = np.flatnonzero(band_ink.sum(axis=0) > 0)
        if col_ink.size > 0:
            x1 = min(x1, int(col_ink[0]))
            x2 = max(x2, int(col_ink[-1]) + 1)

        px1 = max(0, x1 - cfg.crop_pad_px)
        py1 = max(0, y1 - cfg.crop_pad_px)
        px2 = min(width, x2 + cfg.crop_pad_px)
        py2 = min(height, y2 + cfg.crop_pad_px)
        bw = px2 - px1
        bh = py2 - py1

        area_ratio = (bw * bh) / frame_area
        if bh >= min_diag_h and bw >= min_diag_w and area_ratio <= cfg.max_diagram_area_ratio:
            result.append((px1, py1, bw, bh))

    result.sort(key=lambda b: b[1])
    return result


def segment_page_layout(
    preprocessed_image: np.ndarray,
    *,
    color_image: np.ndarray | None = None,
    layout_config: LayoutConfig | None = None,
    segmentation_config: SegmentationConfig | None = None,
) -> list[PageElement]:
    """Separate a page into reading-order ``diagram`` and ``text_line`` elements.

    If ``color_image`` (matching dimensions of ``preprocessed_image``) is supplied,
    diagram crops are pulled directly from it so colored drawings remain vibrant.
    """
    diagram_boxes = detect_diagram_regions(
        preprocessed_image,
        color_image=color_image,
        config=layout_config,
    )

    # Mask detected diagram areas white before line segmentation so TrOCR skips drawings.
    text_only_page = preprocessed_image.copy()
    fill_val: int | tuple[int, int, int] = 255 if text_only_page.ndim == 2 else (255, 255, 255)
    for x, y, w, h in diagram_boxes:
        text_only_page[y : y + h, x : x + w] = fill_val

    text_lines = segment_lines(text_only_page, segmentation_config)
    median_line_h = float(np.median([line.bbox[3] for line in text_lines])) if text_lines else 1.0

    elements: list[PageElement] = []
    source_for_diagrams = (
        color_image
        if (color_image is not None and color_image.shape[:2] == preprocessed_image.shape[:2])
        else preprocessed_image
    )

    for x, y, w, h in diagram_boxes:
        crop = source_for_diagrams[y : y + h, x : x + w].copy()
        elements.append(PageElement(kind="diagram", bbox=(x, y, w, h), image=crop))

    for line in text_lines:
        height_ratio = line.bbox[3] / median_line_h if median_line_h > 0 else 1.0
        elements.append(
            PageElement(
                kind="text_line",
                bbox=line.bbox,
                image=line.image,
                has_underline=_detect_underline_below(line.image),
                has_left_bullet_dot=_detect_left_bullet_dot(line.image),
                line_height_ratio=round(height_ratio, 2),
            )
        )

    elements.sort(key=lambda el: el.bbox[1])
    return elements


def draw_layout_overlay(image: np.ndarray, elements: list[PageElement]) -> np.ndarray:
    """Draw green boxes for text lines (``T1``..) and blue boxes for diagrams (``FIG1``..)."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:
        canvas = image.copy()

    text_idx = 0
    fig_idx = 0
    for el in elements:
        x, y, w, h = el.bbox
        if el.kind == "diagram":
            fig_idx += 1
            color = (30, 100, 220)
            label = f"FIG{fig_idx}"
        else:
            text_idx += 1
            color = (34, 139, 34)
            label = f"T{text_idx}"
            if el.has_underline:
                label += " [U]"
            elif el.has_left_bullet_dot:
                label += " [B]"

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        label_y = y - 4 if y >= th + 8 else y + th + 4
        bg_y1 = max(0, label_y - th - 2)
        bg_y2 = min(canvas.shape[0], label_y + 3)
        bg_x2 = min(canvas.shape[1], x + tw + 6)
        cv2.rectangle(canvas, (x, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x + 3, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas
