"""Unit tests for post-processing, TrOCR helpers, and end-to-end pipeline orchestration."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import pytest

from handwrite_ai.ocr.base import BaseOCREngine
from handwrite_ai.ocr.trocr_engine import prepare_pil_rgb
from handwrite_ai.pipeline import HandWritePipeline
from handwrite_ai.postprocessing import clean_line_text, join_lines
from handwrite_ai.preprocessing import PreprocessingConfig


def test_clean_and_join_lines() -> None:
    assert clean_line_text("  hello   world \t ") == "hello world"
    assert join_lines(["  first line  ", "", "   ", "second   line"]) == "first line\nsecond line"


def test_prepare_pil_rgb_converts_grayscale_and_rgba() -> None:
    gray = np.full((32, 120), 200, dtype=np.uint8)
    rgba = np.full((32, 120, 4), 200, dtype=np.uint8)

    pil_gray = prepare_pil_rgb(gray)
    pil_rgba = prepare_pil_rgb(rgba)

    assert pil_gray.mode == "RGB"
    assert pil_gray.size == (120, 32)
    assert pil_rgba.mode == "RGB"


def test_prepare_pil_rgb_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="Unsupported image shape"):
        prepare_pil_rgb(np.zeros((10, 10, 2), dtype=np.uint8))


def test_pipeline_orchestrates_multi_line_page() -> None:
    class StubEngine(BaseOCREngine):
        @property
        def name(self) -> str:
            return "stub"

        def predict_line(self, image: np.ndarray) -> str:
            return f"line_{image.shape[0]}"

        def predict_batch(self, images: Sequence[np.ndarray]) -> list[str]:
            return [f"  text {i + 1}  " for i in range(len(images))]

    page = np.full((220, 380, 3), 255, dtype=np.uint8)
    cv2.putText(page, "Top line", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    cv2.putText(page, "Bottom line", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)

    pipeline = HandWritePipeline(
        StubEngine(),
        preprocessing_config=PreprocessingConfig(deskew=False, padding_px=6),
    )
    result = pipeline.process_image(page)

    assert len(result.lines) == 2
    assert result.line_texts == ["text 1", "text 2"]
    assert result.text == "text 1\ntext 2"
    assert result.debug_overlay.ndim == 3
    assert result.elapsed_sec >= 0.0
