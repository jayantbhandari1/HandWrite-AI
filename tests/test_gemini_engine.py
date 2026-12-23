"""Unit tests for Gemini Vision structured output parsing and bounding-box cropping."""

from __future__ import annotations

import json

import numpy as np
import pytest

from handwrite_ai.ocr.gemini_engine import (
    GeminiVisionExtractor,
    crop_normalized_box,
    parse_gemini_blocks,
)


def test_crop_normalized_box_scales_and_clamps() -> None:
    image = np.full((400, 600, 3), 240, dtype=np.uint8)
    result = crop_normalized_box(image, [250, 100, 500, 900], pad_px=0)
    assert result is not None
    bbox, crop = result
    assert bbox == (60, 100, 480, 100)
    assert crop.shape == (100, 480, 3)

    assert crop_normalized_box(image, [500, 100, 200, 900]) is None
    assert crop_normalized_box(image, [10, 20]) is None


def test_parse_gemini_blocks_preserves_order_symbols_and_diagrams() -> None:
    image = np.full((500, 400, 3), 255, dtype=np.uint8)
    payload = {
        "blocks": [
            {"kind": "heading", "text": "Q] Explain K-Means (K=2)"},
            {"kind": "subheading", "text": "Steps:"},
            {"kind": "numbered", "text": "Compute distance: sqrt((x1-x2)^2)"},
            {"kind": "bullet", "text": "Assign cluster -> repeat until stable"},
            {
                "kind": "diagram",
                "text": "",
                "caption": "Figure 1: K=2 clusters",
                "box_2d": [400, 100, 700, 900],
            },
            {"kind": "paragraph", "text": "Total cost decreases every step."},
        ]
    }
    blocks, elements = parse_gemini_blocks(json.dumps(payload), image, page_index=1)
    assert [b.kind for b in blocks] == [
        "heading",
        "subheading",
        "numbered",
        "bullet",
        "diagram",
        "paragraph",
    ]
    assert blocks[2].text == "Compute distance: sqrt((x1-x2)^2)"
    assert blocks[4].caption == "Figure 1: K=2 clusters"
    assert blocks[4].image is not None
    assert blocks[4].image.ndim == 3
    assert len(elements) == 1


def test_gemini_extractor_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    extractor = GeminiVisionExtractor(api_key="")
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        extractor.process_image(img)
