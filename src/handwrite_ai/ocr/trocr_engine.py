"""TrOCR handwriting recognition engine wrapper (ViT encoder + Transformer text decoder).

PyTorch and Hugging Face ``transformers`` are imported lazily so the core package and CI
tests stay lightweight and fast without downloading model weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from handwrite_ai.ocr.base import BaseOCREngine

DEFAULT_TROCR_MODEL = "microsoft/trocr-base-handwritten"


def prepare_pil_rgb(image: np.ndarray) -> Image.Image:
    """Convert a grayscale or RGB/RGBA NumPy array into a 3-channel RGB PIL image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim == 2:
        return Image.fromarray(image).convert("RGB")
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return Image.fromarray(image).convert("RGB")
    raise ValueError(f"Unsupported image shape for TrOCR: {image.shape}")


class TrOCREngine(BaseOCREngine):
    """Single-line handwritten text recognizer backed by Hugging Face TrOCR."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_TROCR_MODEL,
        device: str = "cpu",
        max_new_tokens: int = 64,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._processor: Any | None = None
        self._model: Any | None = None

    @property
    def name(self) -> str:
        return f"trocr({self._model_name},{self._device})"

    def load(self) -> None:
        """Eagerly load processor and model weights (useful before timing benchmarks)."""
        if self._processor is not None and self._model is not None:
            return

        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self._processor = TrOCRProcessor.from_pretrained(self._model_name)
        self._model = VisionEncoderDecoderModel.from_pretrained(self._model_name)
        self._model.to(self._device)
        self._model.eval()

    def predict_line(self, image: np.ndarray) -> str:
        """Recognize text inside a single handwritten line image."""
        return self.predict_batch([image])[0]

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[str]:
        """Recognize a batch of single-line images using batched Transformer decoding."""
        if not images:
            return []

        import torch

        self.load()
        assert self._processor is not None
        assert self._model is not None

        pil_images = [prepare_pil_rgb(img) for img in images]
        pixel_values = self._processor(images=pil_images, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self._device)

        with torch.inference_mode():
            generated_ids = self._model.generate(
                pixel_values,
                max_new_tokens=self._max_new_tokens,
            )

        decoded = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [text.strip() for text in decoded]
