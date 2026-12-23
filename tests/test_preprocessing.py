"""Unit tests for the image preprocessing module."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from handwrite_ai.config import load_config
from handwrite_ai.preprocessing import (
    PreprocessingConfig,
    add_border_padding,
    binarize_adaptive,
    crop_document_page,
    denoise_image,
    deskew_image,
    detect_and_remove_ruled_lines,
    enhance_contrast,
    estimate_skew_angle,
    load_image_exif_corrected,
    preprocess_image,
    preprocess_image_with_steps,
    remove_border_slivers,
    to_grayscale,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_preprocessing_config_loads_from_default_yaml() -> None:
    raw = load_config(REPO_ROOT / "configs" / "default.yaml")
    cfg = PreprocessingConfig.from_dict(raw)
    assert cfg.enabled is True
    assert cfg.grayscale is True
    assert cfg.adaptive_threshold is False
    assert cfg.padding_px == 10


def test_to_grayscale_handles_rgb_rgba_and_gray() -> None:
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    rgba = np.zeros((20, 30, 4), dtype=np.uint8)
    gray = np.zeros((20, 30), dtype=np.uint8)

    assert to_grayscale(rgb).shape == (20, 30)
    assert to_grayscale(rgba).shape == (20, 30)
    assert to_grayscale(gray).shape == (20, 30)


def test_denoise_image_preserves_shape_and_dtype() -> None:
    img = np.full((40, 80), 220, dtype=np.uint8)
    img[15:25, 10:70] = 30
    out = denoise_image(img, diameter=5)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_enhance_contrast_widens_low_contrast_range() -> None:
    # Low-contrast image with dark text (110) on slightly lighter gray background (140).
    img = np.full((64, 128), 140, dtype=np.uint8)
    img[20:44, 20:108] = 110
    enhanced = enhance_contrast(img, clip_limit=2.0)

    original_span = int(img.max()) - int(img.min())
    enhanced_span = int(enhanced.max()) - int(enhanced.min())
    assert enhanced.shape == img.shape
    assert enhanced_span > original_span


def test_deskew_image_handles_blank_and_tilted_text() -> None:
    blank = np.full((100, 300), 255, dtype=np.uint8)
    out_blank, angle_blank = deskew_image(blank)
    assert angle_blank == 0.0
    assert np.array_equal(out_blank, blank)

    # Create a horizontal dark bar and rotate it by +6 degrees.
    canvas = np.full((200, 400), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 90), (360, 110), 0, -1)
    rot_matrix = cv2.getRotationMatrix2D((200.0, 100.0), 6.0, 1.0)
    tilted = cv2.warpAffine(canvas, rot_matrix, (400, 200), borderValue=255)

    estimated = estimate_skew_angle(tilted, max_angle=15.0)
    assert estimated != 0.0

    deskewed, _ = deskew_image(tilted, max_angle=15.0)
    residual = estimate_skew_angle(deskewed, max_angle=15.0)
    assert abs(residual) < abs(estimated)


def test_binarize_adaptive_produces_only_binary_values() -> None:
    img = np.linspace(50, 230, 64 * 128, dtype=np.uint8).reshape((64, 128))
    img[20:40, 30:90] = 20
    binary = binarize_adaptive(img, block_size=21, c=10)
    assert set(np.unique(binary)).issubset({0, 255})


def test_binarize_adaptive_rejects_even_block_size() -> None:
    img = np.full((32, 32), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="odd integer"):
        binarize_adaptive(img, block_size=20)


def test_add_border_padding_adds_expected_pixels() -> None:
    img = np.zeros((20, 50), dtype=np.uint8)
    padded = add_border_padding(img, pad_px=10, fill=255)
    assert padded.shape == (40, 70)
    assert int(padded[0, 0]) == 255
    assert int(padded[15, 15]) == 0


def test_preprocess_image_with_steps_records_stages() -> None:
    img = np.full((60, 180, 3), 240, dtype=np.uint8)
    cv2.putText(img, "Hello", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

    cfg = PreprocessingConfig(adaptive_threshold=True, padding_px=8)
    final, steps, _ = preprocess_image_with_steps(img, cfg)

    assert {"original", "grayscale", "denoise", "contrast", "deskew", "binarized", "padded"} == set(
        steps.keys()
    )
    assert final.shape == (76, 196)
    assert np.array_equal(final, preprocess_image(img, cfg))


def test_load_image_exif_corrected_applies_rotation_tag(tmp_path: Path) -> None:
    # Wide 60x20 image tagged with EXIF Orientation=6 (rotate 90 deg CW -> 20x60).
    img = Image.new("RGB", (60, 20), color=(255, 255, 255))
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag
    out_path = tmp_path / "rotated.jpg"
    img.save(out_path, exif=exif)

    loaded = load_image_exif_corrected(out_path)
    assert loaded.shape == (60, 20, 3)


def test_preprocess_rejects_empty_array() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        preprocess_image(np.array([], dtype=np.uint8))


def test_crop_document_page_crops_bright_sheet_on_dark_desk() -> None:
    scene = np.full((400, 300, 3), 60, dtype=np.uint8)
    scene[50:350, 40:260] = 245
    cv2.putText(scene, "Note", (70, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

    cropped, did_crop = crop_document_page(scene, inset_ratio=0.02)
    assert did_crop is True
    assert cropped.shape[0] < scene.shape[0]
    assert cropped.shape[1] < scene.shape[1]


def test_crop_document_page_skips_already_cropped_white_scan() -> None:
    scan = np.full((128, 800), 250, dtype=np.uint8)
    cv2.putText(scan, "Single line scan", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 2)

    out, did_crop = crop_document_page(scan)
    assert did_crop is False
    assert out.shape == scan.shape


def test_remove_border_slivers_clears_edge_line_but_keeps_text() -> None:
    page = np.full((300, 400), 250, dtype=np.uint8)
    # Tall thin dark border sliver touching the left edge (height=240px, width=3px).
    page[30:270, 2:5] = 20
    # Real word near the left-middle.
    cv2.putText(page, "Hello", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)

    cleaned = remove_border_slivers(page)
    assert int(cleaned[150, 3]) == 255  # sliver removed
    assert int(cleaned[145:155, 40:120].min()) < 100  # text kept


def test_detect_and_remove_ruled_lines_cleans_notebook_and_keeps_text() -> None:
    page = np.full((320, 500), 248, dtype=np.uint8)
    # Draw 7 faint horizontal ruled lines spanning the full page.
    for y in range(40, 300, 38):
        cv2.line(page, (5, y), (495, y), 185, 1)
    # Write text sitting directly on top of the ruled lines.
    cv2.putText(page, "Notebook line", (30, 77), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 25, 2)

    cleaned, removed = detect_and_remove_ruled_lines(page)
    assert removed >= 6
    # Empty area on a ruled line far from text should now be white.
    assert int(cleaned[154, 400]) == 255
    # Ink pixels from the text itself should remain dark.
    assert int(cleaned[55:80, 30:220].min()) < 100


def test_detect_and_remove_ruled_lines_keeps_single_underlined_heading() -> None:
    page = np.full((300, 500), 250, dtype=np.uint8)
    cv2.putText(page, "Advantages", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 25, 2)
    # Single underline beneath the heading (should NOT be treated as ruled notebook paper).
    cv2.line(page, (35, 92), (320, 92), 25, 2)

    cleaned, removed = detect_and_remove_ruled_lines(page)
    assert removed == 0
    assert np.array_equal(cleaned, page)


def test_detect_and_remove_ruled_lines_noop_on_blank_page() -> None:
    page = np.full((300, 500), 250, dtype=np.uint8)
    cv2.putText(page, "Plain blank page note", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 25, 2)

    cleaned, removed = detect_and_remove_ruled_lines(page)
    assert removed == 0
    assert np.array_equal(cleaned, page)
