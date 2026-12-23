"""Whole-page structured handwriting extraction powered by the Gemini Interactions API.

Uses the current ``google-genai`` SDK (``client.interactions.create``) and structured JSON
output to extract accurate English text, numbers, math/punctuation symbols, headings,
subheadings, bullet/numbered lists, and normalized diagram bounding boxes in a single call.

``google-genai`` is imported lazily so offline mode and CI run without it installed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from typing import Any

import numpy as np
from PIL import Image

from handwrite_ai.layout import PageElement, draw_layout_overlay
from handwrite_ai.pipeline import PipelineResult
from handwrite_ai.segmentation import TextLine
from handwrite_ai.structure import DocumentBlock, blocks_to_plain_text

DEFAULT_GEMINI_MODEL = "gemini-helium"

EXTRACTION_PROMPT = """\
You are an expert OCR and document-layout engine. Carefully read this entire handwritten page
image in natural reading order (top to bottom).

Rules:
1. Transcribe every word, number, punctuation mark, math/logic symbol, and sign (+, -, =, ->,
   %, #, brackets, formulas like K=2) faithfully and verbatim.
2. Skip crossed-out / scribbled-out words completely.
3. Classify each element accurately:
   - "heading": Main title or opening question (e.g., "Q] Explain...", "Chapter 1", large title).
   - "subheading": Section title, underlined heading, "# ...", "Step 5:", "Final Result:".
   - "bullet": Bullet list item (strip the leading dot/dash marker from text).
   - "numbered": Numbered list item like 1), 2., (3), a) (strip the leading number marker).
   - "paragraph": Normal body text sentence/line.
   - "diagram": Actual drawn figures, charts, scatter plots, flowcharts, tables drawn as shapes,
     or illustrations. Do NOT mark clean handwritten text or paragraphs as "diagram"!
4. For every "diagram", provide a short descriptive caption and its tight bounding box
   box_2d = [ymin, xmin, ymax, xmax] using normalized integers from 0 to 1000.
5. For text blocks, leave caption empty and omit box_2d (or set null).
"""

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "heading",
                            "subheading",
                            "bullet",
                            "numbered",
                            "paragraph",
                            "diagram",
                        ],
                    },
                    "text": {"type": "string"},
                    "caption": {"type": "string"},
                    "box_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                },
                "required": ["kind", "text"],
            },
        }
    },
    "required": ["blocks"],
}


def crop_normalized_box(
    image: np.ndarray,
    box_2d: list[int] | list[float],
    *,
    pad_px: int = 10,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Convert a Gemini ``[ymin, xmin, ymax, xmax]`` (0..1000) box into a cropped image."""
    if len(box_2d) != 4:
        return None

    height, width = image.shape[:2]
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    if ymax <= ymin or xmax <= xmin:
        return None

    x1 = max(0, min(width - 1, int(xmin / 1000.0 * width) - pad_px))
    y1 = max(0, min(height - 1, int(ymin / 1000.0 * height) - pad_px))
    x2 = max(x1 + 1, min(width, int(xmax / 1000.0 * width) + pad_px))
    y2 = max(y1 + 1, min(height, int(ymax / 1000.0 * height) + pad_px))

    return (x1, y1, x2 - x1, y2 - y1), image[y1:y2, x1:x2].copy()


def parse_gemini_blocks(
    raw_json: str,
    source_image: np.ndarray,
    *,
    page_index: int = 1,
) -> tuple[list[DocumentBlock], list[PageElement]]:
    """Parse structured JSON returned by Gemini into ``DocumentBlock`` and ``PageElement`` lists."""
    payload = json.loads(raw_json)
    raw_blocks = payload.get("blocks", []) if isinstance(payload, dict) else []

    blocks: list[DocumentBlock] = []
    elements: list[PageElement] = []
    fig_idx = 0

    for item in raw_blocks:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "paragraph")).strip().lower()
        text = str(item.get("text", "")).strip()
        caption = str(item.get("caption", "")).strip()
        box_2d = item.get("box_2d")

        if kind == "diagram":
            cropped_result = (
                crop_normalized_box(source_image, box_2d)
                if isinstance(box_2d, list) and len(box_2d) == 4
                else None
            )
            if cropped_result is None:
                continue
            fig_idx += 1
            bbox, crop = cropped_result
            final_caption = caption or f"Figure {fig_idx}"
            blocks.append(
                DocumentBlock(
                    kind="diagram",
                    image=crop,
                    caption=final_caption,
                    page_index=page_index,
                )
            )
            elements.append(PageElement(kind="diagram", bbox=bbox, image=crop))
            continue

        if kind not in ("heading", "subheading", "bullet", "numbered", "paragraph"):
            kind = "paragraph"
        if not text:
            continue

        blocks.append(DocumentBlock(kind=kind, text=text, page_index=page_index))

    return blocks, elements


def _encode_image_png_base64(image: np.ndarray) -> str:
    buf = io.BytesIO()
    pil_img = Image.fromarray(image)
    if pil_img.mode not in ("RGB", "L"):
        pil_img = pil_img.convert("RGB")
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class GeminiVisionExtractor:
    """Whole-page OCR, formatting, and diagram extractor backed by the Gemini API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
    ) -> None:
        self._api_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        self._model_name = model_name
        self._client: Any | None = None

    @property
    def name(self) -> str:
        return f"gemini({self._model_name})"

    def _get_client(self) -> Any:
        if not self._api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to your environment / .env file or paste it "
                "into the Streamlit sidebar."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def process_image(self, image: np.ndarray, *, page_index: int = 1) -> PipelineResult:
        """Extract formatted text blocks and full-color diagram crops from one page image."""
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty NumPy array.")

        start = time.perf_counter()
        client = self._get_client()
        b64_png = _encode_image_png_base64(image)

        interaction = client.interactions.create(
            model=self._model_name,
            input=[
                {"type": "text", "text": EXTRACTION_PROMPT},
                {"type": "image", "data": b64_png, "mime_type": "image/png"},
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": EXTRACTION_SCHEMA,
            },
            store=False,
        )

        raw_output = interaction.output_text or '{"blocks": []}'
        blocks, diagram_elements = parse_gemini_blocks(raw_output, image, page_index=page_index)
        diagrams = [
            (b.caption, b.image) for b in blocks if b.kind == "diagram" and b.image is not None
        ]
        line_texts = [b.text for b in blocks if b.kind != "diagram"]
        lines = [TextLine(bbox=(0, 0, 1, 1), image=image[:1, :1])] * len(line_texts)
        overlay = draw_layout_overlay(image, diagram_elements)
        elapsed = time.perf_counter() - start

        return PipelineResult(
            text=blocks_to_plain_text(blocks),
            line_texts=line_texts,
            lines=lines,
            preprocessed_image=image,
            debug_overlay=overlay,
            skew_angle_deg=0.0,
            elapsed_sec=elapsed,
            elements=diagram_elements,
            blocks=blocks,
            diagrams=diagrams,
        )
