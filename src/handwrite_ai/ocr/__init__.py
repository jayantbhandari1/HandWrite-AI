"""OCR and handwriting recognition engine adapters."""

from handwrite_ai.ocr.base import BaseOCREngine
from handwrite_ai.ocr.easyocr_engine import EasyOCREngine
from handwrite_ai.ocr.gemini_engine import GeminiVisionExtractor
from handwrite_ai.ocr.trocr_engine import TrOCREngine

__all__ = ["BaseOCREngine", "EasyOCREngine", "GeminiVisionExtractor", "TrOCREngine"]
