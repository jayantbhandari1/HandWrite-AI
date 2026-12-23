"""Evaluation metrics (CER, WER, latency) and text normalization for OCR/HTR."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

# Regex helpers for normalizing IAM-style tokenized punctuation spacing:
#   e.g. 'it \'s ( Parlophone ) , a song .'  ->  "it's (Parlophone), a song."
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?%)\]])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[])\s+")
_SPACE_BEFORE_APOSTROPHE_RE = re.compile(r"\s+'(s|t|re|ve|ll|d|m)\b", re.IGNORECASE)
_SPACE_AROUND_HYPHEN_RE = re.compile(r"\s*-\s*")
_MULTISPACE_RE = re.compile(r"\s+")
_QUOTED_SPAN_RE = re.compile(r'"\s*([^"]*?)\s*"')


def normalize_text(
    text: str,
    *,
    lowercase: bool = False,
    normalize_punctuation_spacing: bool = False,
) -> str:
    """Normalize whitespace (and optionally case / punctuation spacing) for fair scoring."""
    result = _MULTISPACE_RE.sub(" ", text).strip()

    if normalize_punctuation_spacing:
        result = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", result)
        result = _SPACE_AFTER_OPEN_RE.sub(r"\1", result)
        result = _SPACE_BEFORE_APOSTROPHE_RE.sub(r"'\1", result)
        result = _SPACE_AROUND_HYPHEN_RE.sub("-", result)
        result = _QUOTED_SPAN_RE.sub(r'"\1"', result)
        result = _MULTISPACE_RE.sub(" ", result).strip()

    if lowercase:
        result = result.lower()

    return result


def levenshtein_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance (insertions, deletions, substitutions).

    Implemented with O(min(len(ref), len(hyp))) memory using dynamic programming so the
    metric calculation has zero external dependencies and is easy to study.
    """
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous_row = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current_row = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if ref_item == hyp_item else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row

    return previous_row[-1]


def compute_cer(
    reference: str,
    hypothesis: str,
    *,
    lowercase: bool = False,
    normalize_punctuation_spacing: bool = False,
) -> float:
    """Compute Character Error Rate (CER) = character_edits / len(reference_chars)."""
    ref = normalize_text(
        reference,
        lowercase=lowercase,
        normalize_punctuation_spacing=normalize_punctuation_spacing,
    )
    hyp = normalize_text(
        hypothesis,
        lowercase=lowercase,
        normalize_punctuation_spacing=normalize_punctuation_spacing,
    )
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def compute_wer(
    reference: str,
    hypothesis: str,
    *,
    lowercase: bool = False,
    normalize_punctuation_spacing: bool = False,
) -> float:
    """Compute Word Error Rate (WER) = word_edits / len(reference_words)."""
    ref_words = normalize_text(
        reference,
        lowercase=lowercase,
        normalize_punctuation_spacing=normalize_punctuation_spacing,
    ).split()
    hyp_words = normalize_text(
        hypothesis,
        lowercase=lowercase,
        normalize_punctuation_spacing=normalize_punctuation_spacing,
    ).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


@dataclass(frozen=True)
class SampleEvaluation:
    """Per-sample evaluation result for error inspection."""

    image_path: str
    reference: str
    prediction: str
    cer: float
    wer: float
    latency_sec: float = 0.0


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate corpus-level and per-sample OCR evaluation metrics."""

    num_samples: int
    corpus_cer: float
    corpus_wer: float
    mean_cer: float
    mean_wer: float
    total_time_sec: float
    avg_latency_sec: float
    lowercase: bool
    normalize_punctuation_spacing: bool
    samples: list[SampleEvaluation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "corpus_cer": round(self.corpus_cer, 4),
            "corpus_wer": round(self.corpus_wer, 4),
            "mean_cer": round(self.mean_cer, 4),
            "mean_wer": round(self.mean_wer, 4),
            "total_time_sec": round(self.total_time_sec, 3),
            "avg_latency_sec": round(self.avg_latency_sec, 4),
            "lowercase": self.lowercase,
            "normalize_punctuation_spacing": self.normalize_punctuation_spacing,
            "samples": [
                {
                    "image_path": s.image_path,
                    "reference": s.reference,
                    "prediction": s.prediction,
                    "cer": round(s.cer, 4),
                    "wer": round(s.wer, 4),
                    "latency_sec": round(s.latency_sec, 4),
                }
                for s in self.samples
            ],
        }


def evaluate_predictions(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    image_paths: Sequence[str] | None = None,
    latencies_sec: Sequence[float] | None = None,
    lowercase: bool = False,
    normalize_punctuation_spacing: bool = False,
) -> EvaluationSummary:
    """Evaluate a batch of predictions against ground-truth reference transcripts."""
    if not references:
        raise ValueError("Cannot evaluate an empty list of references.")
    if len(references) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs. {len(predictions)} predictions."
        )

    paths = (
        list(image_paths)
        if image_paths is not None
        else [f"sample_{i}" for i in range(len(references))]
    )
    latencies = list(latencies_sec) if latencies_sec is not None else [0.0] * len(references)
    if len(paths) != len(references) or len(latencies) != len(references):
        raise ValueError("image_paths and latencies_sec must match the length of references.")

    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    sample_results: list[SampleEvaluation] = []

    for path, raw_ref, raw_pred, latency in zip(
        paths, references, predictions, latencies, strict=True
    ):
        ref = normalize_text(
            raw_ref,
            lowercase=lowercase,
            normalize_punctuation_spacing=normalize_punctuation_spacing,
        )
        pred = normalize_text(
            raw_pred,
            lowercase=lowercase,
            normalize_punctuation_spacing=normalize_punctuation_spacing,
        )

        char_edits = levenshtein_distance(ref, pred)
        ref_chars = len(ref)
        total_char_edits += char_edits
        total_ref_chars += ref_chars
        sample_cer = (char_edits / ref_chars) if ref_chars else (0.0 if not pred else 1.0)

        ref_words = ref.split()
        pred_words = pred.split()
        word_edits = levenshtein_distance(ref_words, pred_words)
        ref_word_count = len(ref_words)
        total_word_edits += word_edits
        total_ref_words += ref_word_count
        sample_wer = (
            (word_edits / ref_word_count) if ref_word_count else (0.0 if not pred_words else 1.0)
        )

        sample_results.append(
            SampleEvaluation(
                image_path=path,
                reference=raw_ref,
                prediction=raw_pred,
                cer=sample_cer,
                wer=sample_wer,
                latency_sec=latency,
            )
        )

    num_samples = len(sample_results)
    corpus_cer = (total_char_edits / total_ref_chars) if total_ref_chars else 0.0
    corpus_wer = (total_word_edits / total_ref_words) if total_ref_words else 0.0
    mean_cer = sum(s.cer for s in sample_results) / num_samples
    mean_wer = sum(s.wer for s in sample_results) / num_samples
    total_time = sum(latencies)

    return EvaluationSummary(
        num_samples=num_samples,
        corpus_cer=corpus_cer,
        corpus_wer=corpus_wer,
        mean_cer=mean_cer,
        mean_wer=mean_wer,
        total_time_sec=total_time,
        avg_latency_sec=total_time / num_samples,
        lowercase=lowercase,
        normalize_punctuation_spacing=normalize_punctuation_spacing,
        samples=sample_results,
    )
