"""Shared abstract interface for all OCR and handwriting recognition engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class BaseOCREngine(ABC):
    """Common interface so baseline and modern HTR models can be compared fairly."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for logging and benchmark reports."""

    @abstractmethod
    def predict_line(self, image: np.ndarray) -> str:
        """Recognize text inside a single-line image array (grayscale or RGB ``uint8``)."""

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[str]:
        """Recognize a sequence of single-line images (engines may override for batching)."""
        return [self.predict_line(img) for img in images]
