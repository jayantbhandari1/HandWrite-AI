"""EasyOCR baseline engine wrapper (CNN + BiLSTM + CTC pipeline).

EasyOCR is imported lazily so the core package and CI tests run without PyTorch installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from handwrite_ai.ocr.base import BaseOCREngine


def join_easyocr_detections(results: Sequence[tuple[Any, str, float]]) -> str:
    """Sort EasyOCR detections left-to-right by bounding-box center and join with spaces."""
    if not results:
        return ""

    def _sort_key(item: tuple[Any, str, float]) -> tuple[float, float]:
        bbox = item[0]
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        return (min(xs), sum(ys) / len(ys))

    sorted_items = sorted(results, key=_sort_key)
    texts = [str(text).strip() for _, text, _ in sorted_items if str(text).strip()]
    return " ".join(texts)


class EasyOCREngine(BaseOCREngine):
    """Baseline OCR adapter backed by EasyOCR."""

    def __init__(self, *, languages: Sequence[str] = ("en",), gpu: bool = False) -> None:
        self._languages = list(languages)
        self._gpu = gpu
        self._reader: Any | None = None

    @property
    def name(self) -> str:
        langs = "+".join(self._languages)
        device = "gpu" if self._gpu else "cpu"
        return f"easyocr({langs},{device})"

    def _get_reader(self) -> Any:
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(self._languages, gpu=self._gpu, verbose=False)
        return self._reader

    def predict_line(self, image: np.ndarray) -> str:
        """Run EasyOCR on a single-line image and join detected spans left-to-right."""
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty NumPy array.")
        reader = self._get_reader()
        detections = reader.readtext(image, detail=1, paragraph=False)
        return join_easyocr_detections(detections)
