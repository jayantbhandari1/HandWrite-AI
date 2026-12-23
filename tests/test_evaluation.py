"""Unit tests for OCR evaluation metrics, text normalization, and engine helpers."""

from __future__ import annotations

import numpy as np
import pytest

from handwrite_ai.evaluation import (
    compute_cer,
    compute_wer,
    evaluate_predictions,
    levenshtein_distance,
    normalize_text,
)
from handwrite_ai.ocr.base import BaseOCREngine
from handwrite_ai.ocr.easyocr_engine import join_easyocr_detections


def test_levenshtein_distance_known_examples() -> None:
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance(["a", "b", "c"], ["a", "x", "c", "d"]) == 2


def test_normalize_text_cleans_iam_punctuation_spacing() -> None:
    iam_line = 'assuredness " Bella Bella Marie " ( Parlophone ) , it \'s mid - way .'
    cleaned = normalize_text(iam_line, normalize_punctuation_spacing=True)
    assert cleaned == 'assuredness "Bella Bella Marie" (Parlophone), it\'s mid-way.'


def test_cer_and_wer_exact_match_are_zero() -> None:
    assert compute_cer("Hello world!", "Hello world!") == 0.0
    assert compute_wer("Hello world!", "Hello world!") == 0.0


def test_cer_and_wer_known_errors() -> None:
    # "cat" -> "cut": 1 char edit / 3 chars = 1/3; 1 word edit / 1 word = 1.0.
    assert compute_cer("cat", "cut") == pytest.approx(1 / 3)
    assert compute_wer("cat", "cut") == pytest.approx(1.0)
    # "a b c d" -> "a b x d": 1 word edit / 4 words = 0.25.
    assert compute_wer("a b c d", "a b x d") == pytest.approx(0.25)


def test_cer_punctuation_normalization_avoids_false_penalties() -> None:
    ref = "it 's a good start ."
    pred = "it's a good start."
    assert compute_cer(ref, pred, normalize_punctuation_spacing=False) > 0.0
    assert compute_cer(ref, pred, normalize_punctuation_spacing=True) == 0.0
    assert compute_wer(ref, pred, normalize_punctuation_spacing=True) == 0.0


def test_evaluate_predictions_computes_corpus_and_mean_metrics() -> None:
    refs = ["hello world", "cat"]
    preds = ["hello world", "cut"]
    summary = evaluate_predictions(
        refs,
        preds,
        image_paths=["a.png", "b.png"],
        latencies_sec=[0.2, 0.4],
    )
    # Total chars = 11 + 3 = 14, total edits = 0 + 1 = 1 -> corpus CER = 1/14.
    assert summary.num_samples == 2
    assert summary.corpus_cer == pytest.approx(1 / 14)
    # Mean CER = (0 + 1/3) / 2 = 1/6.
    assert summary.mean_cer == pytest.approx(1 / 6)
    # Total words = 2 + 1 = 3, total word edits = 0 + 1 = 1 -> corpus WER = 1/3.
    assert summary.corpus_wer == pytest.approx(1 / 3)
    assert summary.total_time_sec == pytest.approx(0.6)
    assert summary.avg_latency_sec == pytest.approx(0.3)


def test_evaluate_predictions_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="Length mismatch"):
        evaluate_predictions(["a", "b"], ["a"])


def test_join_easyocr_detections_sorts_left_to_right() -> None:
    detections = [
        ([[200, 10], [260, 10], [260, 40], [200, 40]], "world", 0.9),
        ([[10, 10], [90, 10], [90, 40], [10, 40]], "hello", 0.95),
        ([[100, 10], [150, 10], [150, 40], [100, 40]], " ", 0.5),
    ]
    assert join_easyocr_detections(detections) == "hello world"
    assert join_easyocr_detections([]) == ""


def test_base_ocr_engine_predict_batch_delegates() -> None:
    class DummyEngine(BaseOCREngine):
        @property
        def name(self) -> str:
            return "dummy"

        def predict_line(self, image: np.ndarray) -> str:
            return f"{image.shape[0]}x{image.shape[1]}"

    engine = DummyEngine()
    imgs = [np.zeros((10, 20), dtype=np.uint8), np.zeros((30, 40), dtype=np.uint8)]
    assert engine.predict_batch(imgs) == ["10x20", "30x40"]
