"""End-to-end HandWrite AI orchestration pipeline.

Connects:
    image -> page crop -> preprocessing -> layout (text + diagrams) -> OCR -> structure
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from handwrite_ai.layout import LayoutConfig, PageElement, draw_layout_overlay, segment_page_layout
from handwrite_ai.ocr.base import BaseOCREngine
from handwrite_ai.postprocessing import clean_line_text, join_lines
from handwrite_ai.preprocessing import (
    PreprocessingConfig,
    crop_document_page,
    preprocess_image_with_steps,
    remove_border_slivers,
)
from handwrite_ai.segmentation import SegmentationConfig, TextLine
from handwrite_ai.structure import DocumentBlock, build_document_blocks


@dataclass(frozen=True)
class PipelineResult:
    """Structured output returned by ``HandWritePipeline.process_image``."""

    text: str
    line_texts: list[str]
    lines: list[TextLine]
    preprocessed_image: np.ndarray
    debug_overlay: np.ndarray
    skew_angle_deg: float
    elapsed_sec: float
    elements: list[PageElement] = field(default_factory=list)
    blocks: list[DocumentBlock] = field(default_factory=list)
    diagrams: list[tuple[str, np.ndarray]] = field(default_factory=list)


class HandWritePipeline:
    """Coordinates preprocessing, layout separation, OCR inference, and structure building."""

    def __init__(
        self,
        engine: BaseOCREngine,
        *,
        preprocessing_config: PreprocessingConfig | None = None,
        segmentation_config: SegmentationConfig | None = None,
        layout_config: LayoutConfig | None = None,
    ) -> None:
        self._engine = engine
        self._pre_cfg = preprocessing_config or PreprocessingConfig()
        self._seg_cfg = segmentation_config or SegmentationConfig()
        self._layout_cfg = layout_config or LayoutConfig()

    def process_image(self, image: np.ndarray, *, page_index: int = 1) -> PipelineResult:
        """Convert a raw page or line image into cleaned text, structured blocks, and diagrams."""
        start = time.perf_counter()

        # Keep an aligned color copy after page cropping so extracted diagrams keep full color.
        working_color = image.copy()
        if self._pre_cfg.enabled and self._pre_cfg.auto_crop_page:
            working_color, cropped = crop_document_page(
                working_color,
                inset_ratio=self._pre_cfg.page_crop_inset_ratio,
            )
            if cropped and self._pre_cfg.remove_border_slivers:
                working_color = remove_border_slivers(working_color)

        # Avoid double-cropping or shifting coordinates relative to working_color.
        aligned_pre_cfg = replace(
            self._pre_cfg,
            auto_crop_page=False,
            remove_border_slivers=False,
            padding_px=0,
        )
        preprocessed, _, skew_angle = preprocess_image_with_steps(working_color, aligned_pre_cfg)

        elements = segment_page_layout(
            preprocessed,
            color_image=working_color if skew_angle == 0.0 else None,
            layout_config=self._layout_cfg,
            segmentation_config=self._seg_cfg,
        )
        overlay = draw_layout_overlay(
            working_color if skew_angle == 0.0 else preprocessed,
            elements,
        )

        text_elements = [el for el in elements if el.kind == "text_line"]
        lines = [TextLine(bbox=el.bbox, image=el.image) for el in text_elements]

        if text_elements:
            raw_line_texts = self._engine.predict_batch([el.image for el in text_elements])
            line_texts = [clean_line_text(t) for t in raw_line_texts]
        else:
            line_texts = []

        blocks = build_document_blocks(elements, line_texts, page_index=page_index)
        diagrams = [
            (block.caption, block.image)
            for block in blocks
            if block.kind == "diagram" and block.image is not None
        ]
        document_text = join_lines(line_texts, skip_empty=True)
        elapsed = time.perf_counter() - start

        return PipelineResult(
            text=document_text,
            line_texts=line_texts,
            lines=lines,
            preprocessed_image=preprocessed,
            debug_overlay=overlay,
            skew_angle_deg=skew_angle,
            elapsed_sec=elapsed,
            elements=elements,
            blocks=blocks,
            diagrams=diagrams,
        )
