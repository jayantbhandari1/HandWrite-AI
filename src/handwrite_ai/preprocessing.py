"""Image preprocessing utilities for handwritten note photos and scanned text lines.

Every step is exposed as a small, reusable function so beginners can inspect what each
transformation does and benchmarks can compare modes (e.g., grayscale vs. binarized).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration controlling each preprocessing stage."""

    enabled: bool = True
    auto_crop_page: bool = True
    page_crop_inset_ratio: float = 0.025
    remove_border_slivers: bool = True
    remove_ruled_lines: bool = True
    grayscale: bool = True
    denoise: bool = True
    denoise_diameter: int = 5
    contrast_enhance: bool = True
    clahe_clip_limit: float = 2.0
    deskew: bool = True
    max_skew_angle: float = 15.0
    adaptive_threshold: bool = False
    threshold_block_size: int = 31
    threshold_c: int = 18
    padding_px: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessingConfig:
        """Build a ``PreprocessingConfig`` from a YAML config mapping.

        Accepts either the full config dictionary (containing a ``"preprocessing"`` key)
        or the preprocessing section dictionary directly.
        """
        section = data.get("preprocessing", data)
        if not isinstance(section, dict):
            raise ValueError("Preprocessing configuration section must be a mapping.")
        allowed = set(cls.__dataclass_fields__)
        filtered = {key: value for key, value in section.items() if key in allowed}
        return cls(**filtered)


def load_image_exif_corrected(image_path: str | Path) -> np.ndarray:
    """Load an image from disk and fix sideways rotation stored in camera EXIF metadata.

    Returns an ``RGB`` or grayscale (``L``) NumPy array (``uint8``).
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        if transposed.mode == "L":
            return np.array(transposed, dtype=np.uint8)
        return np.array(transposed.convert("RGB"), dtype=np.uint8)


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image array, got shape {image.shape}.")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB/RGBA image array to single-channel grayscale (``uint8``)."""
    _validate_image(image)
    if image.ndim == 2:
        return image.copy()

    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0].copy()
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    raise ValueError(f"Unsupported number of image channels: {channels}")


def denoise_image(
    image: np.ndarray,
    *,
    diameter: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Reduce paper texture and camera grain while preserving sharp ink edges.

    Uses a bilateral filter rather than plain Gaussian blur so faint thin pen strokes
    remain crisp.
    """
    _validate_image(image)
    if diameter <= 0:
        raise ValueError("denoise diameter must be a positive integer.")
    return cv2.bilateralFilter(image, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def enhance_contrast(
    image: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Improve local contrast using CLAHE to handle uneven shadows and dim lighting."""
    gray = to_grayscale(image)
    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive.")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def estimate_skew_angle(image: np.ndarray, *, max_angle: float = 15.0) -> float:
    """Estimate small tilt angle (in degrees) of dark text on a lighter background.

    Returns ``0.0`` when there are too few ink pixels or the estimated tilt exceeds
    ``max_angle`` (to prevent accidentally rotating upright text by 90 degrees).
    """
    gray = to_grayscale(image)
    # Otsu thresholding separates dark ink (foreground=255) from light paper (background=0).
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary_inv > 0))
    if coords.shape[0] < 20:
        return 0.0

    # minAreaRect expects (x, y) coordinates rather than (row, col).
    xy_coords = coords[:, ::-1].astype(np.float32)
    angle = cv2.minAreaRect(xy_coords)[-1]

    # Normalize OpenCV's angle convention into [-45, 45].
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    if abs(angle) < 0.5 or abs(angle) > max_angle:
        return 0.0
    return float(angle)


def deskew_image(
    image: np.ndarray,
    *,
    max_angle: float = 15.0,
    border_value: int | tuple[int, int, int] = 255,
) -> tuple[np.ndarray, float]:
    """Rotate an image to correct small tilt angles and return ``(deskewed, angle_deg)``."""
    _validate_image(image)
    angle = estimate_skew_angle(image, max_angle=max_angle)
    if angle == 0.0:
        return image.copy(), 0.0

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    return rotated, angle


def binarize_adaptive(
    image: np.ndarray,
    *,
    block_size: int = 31,
    c: int = 18,
) -> np.ndarray:
    """Convert grayscale text into pure black ink on white paper using adaptive thresholding.

    Unlike a single global threshold, adaptive thresholding chooses a local cutoff per region
    so shadows across a notebook page do not wipe out text. Higher ``c`` suppresses faint
    paper-grain speckles (especially after CLAHE contrast enhancement).
    """
    gray = to_grayscale(image)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3.")
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def add_border_padding(
    image: np.ndarray,
    *,
    pad_px: int = 10,
    fill: int | tuple[int, int, int] = 255,
) -> np.ndarray:
    """Add uniform padding around an image so edge strokes are not clipped by models."""
    _validate_image(image)
    if pad_px < 0:
        raise ValueError("pad_px must be >= 0.")
    if pad_px == 0:
        return image.copy()

    return cv2.copyMakeBorder(
        image,
        pad_px,
        pad_px,
        pad_px,
        pad_px,
        borderType=cv2.BORDER_CONSTANT,
        value=fill,
    )


def _order_quad_points(points: np.ndarray) -> np.ndarray:
    """Order 4 corner points as (top-left, top-right, bottom-right, bottom-left)."""
    pts = points.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()
    ordered[0] = pts[np.argmin(sums)]  # top-left
    ordered[2] = pts[np.argmax(sums)]  # bottom-right
    ordered[1] = pts[np.argmin(diffs)]  # top-right
    ordered[3] = pts[np.argmax(diffs)]  # bottom-left
    return ordered


def crop_document_page(
    image: np.ndarray,
    *,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 0.96,
    inset_ratio: float = 0.015,
) -> tuple[np.ndarray, bool]:
    """Detect a bright paper sheet on a darker background and perspective-warp it flat.

    Safely returns ``(image.copy(), False)`` for already-cropped scans or single-line images
    whose bright region already fills nearly the entire frame (``> max_area_ratio``).
    """
    _validate_image(image)
    gray = to_grayscale(image)
    height, width = gray.shape
    frame_area = float(height * width)

    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Close thin ink strokes inside the bright page blob without merging outer desk cables.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image.copy(), False

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / frame_area
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return image.copy(), False

    perimeter = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * perimeter, True)
    if len(approx) == 4:
        corners = _order_quad_points(approx)
    else:
        rect = cv2.minAreaRect(largest)
        corners = _order_quad_points(cv2.boxPoints(rect))

    top_left, top_right, bottom_right, bottom_left = corners
    target_w = int(
        max(
            np.linalg.norm(top_right - top_left),
            np.linalg.norm(bottom_right - bottom_left),
        )
    )
    target_h = int(
        max(
            np.linalg.norm(bottom_left - top_left),
            np.linalg.norm(bottom_right - top_right),
        )
    )
    if target_w < 50 or target_h < 50:
        return image.copy(), False

    dst = np.array(
        [
            [0.0, 0.0],
            [target_w - 1.0, 0.0],
            [target_w - 1.0, target_h - 1.0],
            [0.0, target_h - 1.0],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255 if image.ndim == 2 else (255, 255, 255),
    )

    if inset_ratio > 0.0:
        pad_x = int(target_w * inset_ratio)
        pad_y = int(target_h * inset_ratio)
        if target_w - 2 * pad_x >= 32 and target_h - 2 * pad_y >= 32:
            warped = warped[pad_y : target_h - pad_y, pad_x : target_w - pad_x]

    return warped, True


def remove_border_slivers(
    image: np.ndarray,
    *,
    edge_ratio: float = 0.035,
    min_height_ratio: float = 0.12,
    max_width_ratio: float = 0.04,
) -> np.ndarray:
    """Paint out tall narrow dark border remnants near the left/right edges of a cropped page.

    Targets residual paper-edge slivers left after perspective cropping (which otherwise
    cause phantom leading quotes or ``#``/``I`` symbols in TrOCR). Only removes components
    whose height is at least ``min_height_ratio`` of the image height and that sit inside
    the outer ``edge_ratio`` margins, leaving normal letters untouched.
    """
    _validate_image(image)
    gray = to_grayscale(image)
    height, width = gray.shape
    if height < 100 or width < 100:
        return image.copy()

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary_inv > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    edge_margin_x = max(6, int(width * edge_ratio))
    min_comp_h = int(height * min_height_ratio)
    max_comp_w = max(8, int(width * max_width_ratio))

    cleaned = image.copy()
    fill_val: int | tuple[int, int, int] = 255 if image.ndim == 2 else (255, 255, 255)
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        touches_left = x <= edge_margin_x
        touches_right = (x + w) >= (width - edge_margin_x)
        if (touches_left or touches_right) and h >= min_comp_h and w <= max_comp_w:
            cleaned[labels == label_idx] = fill_val

    return cleaned


def detect_and_remove_ruled_lines(
    image: np.ndarray,
    *,
    min_line_width_ratio: float = 0.25,
    min_ruled_lines: int = 3,
    stroke_guard_px: int = 3,
) -> tuple[np.ndarray, int]:
    """Detect repeated horizontal notebook ruled lines and remove them without erasing ink.

    Uses morphological horizontal opening to isolate lines spanning at least
    ``min_line_width_ratio`` of the page width. Requires at least ``min_ruled_lines``
    parallel lines before modifying the image, which ensures blank pages and single
    underlined headings (e.g., ``# Advantages of K-means:``) remain untouched.

    Preserves handwritten strokes crossing a ruled line by checking for ink directly above
    and below each detected line pixel.

    Returns:
        Tuple of ``(cleaned_image, removed_line_count)``.
    """
    _validate_image(image)
    gray = to_grayscale(image)
    height, width = gray.shape
    if height < 80 or width < 120:
        return image.copy(), 0

    # Adaptive inverse threshold handles both dark/faint printed lines and uneven lighting.
    # Lower C (8) catches faint ruled lines even inside dark-ink word neighborhoods.
    binary_inv = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8,
    )

    kernel_w = max(40, int(width * min_line_width_ratio))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    detected_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, horiz_kernel)

    # Group contiguous horizontal line rows to count distinct ruled lines.
    # Require the row itself to hold substantial horizontal line pixels so tiny
    # horizontal strokes in cursive letters never trigger false positives.
    row_line_counts = (detected_lines > 0).sum(axis=1)
    row_has_line = row_line_counts >= max(40, int(width * min_line_width_ratio))
    line_indices = np.flatnonzero(row_has_line)
    if line_indices.size == 0:
        return image.copy(), 0

    distinct_lines = 1
    for prev_y, curr_y in zip(line_indices[:-1], line_indices[1:], strict=False):
        if int(curr_y) - int(prev_y) > 3:
            distinct_lines += 1

    if distinct_lines < min_ruled_lines:
        # Leave blank pages and single underlined headings intact!
        return image.copy(), 0

    # Expand the full detected horizontal line band across the width (not just unbroken spans)
    # so faint ruled segments hidden near words are also erased cleanly.
    line_mask = np.zeros((height, width), dtype=bool)
    for y in line_indices:
        y_int = int(y)
        y1 = max(0, y_int - 1)
        y2 = min(height, y_int + 2)
        line_mask[y1:y2, :] = True

    # Preserve crossing pen strokes: keep any masked pixel that has non-line ink directly
    # above AND/OR below it (outside the horizontal ruled band).
    non_line_ink = (binary_inv > 0) & (~line_mask)
    above = np.zeros_like(non_line_ink)
    below = np.zeros_like(non_line_ink)
    if stroke_guard_px > 0:
        above[stroke_guard_px:, :] = non_line_ink[:-stroke_guard_px, :]
        below[:-stroke_guard_px, :] = non_line_ink[stroke_guard_px:, :]
    # Also check one pixel further out for slightly thicker ruled lines.
    extra = stroke_guard_px + 2
    if height > extra:
        above[extra:, :] |= non_line_ink[:-extra, :]
        below[:-extra, :] |= non_line_ink[extra:, :]

    crossing_stroke = above | below
    erase_mask = line_mask & (~crossing_stroke)

    cleaned = image.copy()
    fill_val: int | tuple[int, int, int] = 255 if image.ndim == 2 else (255, 255, 255)
    cleaned[erase_mask] = fill_val
    return cleaned, distinct_lines


def preprocess_image_with_steps(
    image: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Run the preprocessing pipeline and keep each intermediate stage for inspection.

    Returns:
        Tuple of ``(final_image, steps_dict, skew_angle_deg)``.
    """
    _validate_image(image)
    cfg = config or PreprocessingConfig()
    steps: dict[str, np.ndarray] = {"original": image.copy()}
    skew_angle = 0.0

    if not cfg.enabled:
        return image.copy(), steps, skew_angle

    current = image.copy()

    if cfg.auto_crop_page:
        current, cropped = crop_document_page(
            current,
            inset_ratio=cfg.page_crop_inset_ratio,
        )
        if cropped:
            steps["page_crop"] = current.copy()
            if cfg.remove_border_slivers:
                current = remove_border_slivers(current)
                steps["border_cleaned"] = current.copy()

    if cfg.grayscale:
        current = to_grayscale(current)
        steps["grayscale"] = current.copy()

    if cfg.remove_ruled_lines:
        current, removed_lines = detect_and_remove_ruled_lines(current)
        if removed_lines > 0:
            steps["ruled_lines_removed"] = current.copy()

    if cfg.denoise:
        current = denoise_image(current, diameter=cfg.denoise_diameter)
        steps["denoise"] = current.copy()

    if cfg.contrast_enhance:
        current = enhance_contrast(current, clip_limit=cfg.clahe_clip_limit)
        steps["contrast"] = current.copy()

    # Pad before deskewing so strokes near the border are never clipped during rotation.
    if cfg.padding_px > 0:
        fill_val: int | tuple[int, int, int] = 255 if current.ndim == 2 else (255, 255, 255)
        current = add_border_padding(current, pad_px=cfg.padding_px, fill=fill_val)
        steps["padded"] = current.copy()

    if cfg.deskew:
        border_val: int | tuple[int, int, int] = 255 if current.ndim == 2 else (255, 255, 255)
        current, skew_angle = deskew_image(
            current, max_angle=cfg.max_skew_angle, border_value=border_val
        )
        steps["deskew"] = current.copy()

    if cfg.adaptive_threshold:
        current = binarize_adaptive(
            current,
            block_size=cfg.threshold_block_size,
            c=cfg.threshold_c,
        )
        steps["binarized"] = current.copy()

    return current, steps, skew_angle


def preprocess_image(
    image: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """Apply the configured preprocessing pipeline and return the final image array."""
    processed, _, _ = preprocess_image_with_steps(image, config=config)
    return processed
