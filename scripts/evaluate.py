"""Benchmark any registered OCR/HTR engine on a labeled manifest CSV.

Computes real Character Error Rate (CER), Word Error Rate (WER), and runtime latency.
Reports both raw metrics and (optionally) IAM punctuation-spacing-normalized metrics.

Example:
    python scripts/evaluate.py --engine easyocr --manifest data/raw/iam_subset/manifest.csv
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from handwrite_ai.config import load_config
from handwrite_ai.data_utils import load_manifest
from handwrite_ai.evaluation import evaluate_predictions
from handwrite_ai.ocr.base import BaseOCREngine
from handwrite_ai.ocr.easyocr_engine import EasyOCREngine
from handwrite_ai.ocr.trocr_engine import DEFAULT_TROCR_MODEL, TrOCREngine
from handwrite_ai.preprocessing import (
    PreprocessingConfig,
    load_image_exif_corrected,
    preprocess_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an OCR/HTR engine against real ground truth from a manifest CSV."
    )
    parser.add_argument(
        "--engine",
        default="easyocr",
        choices=("easyocr", "trocr"),
        help="OCR engine to evaluate (default: easyocr).",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help=f"Optional Hugging Face model ID for TrOCR (default: {DEFAULT_TROCR_MODEL}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/iam_subset/manifest.csv"),
        help="Path to the manifest CSV file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--preprocessing",
        default="none",
        choices=("none", "gray", "binary"),
        help="Preprocessing mode to apply before OCR (default: none).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of manifest samples to evaluate.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full JSON evaluation results.",
    )
    parser.add_argument(
        "--worst-k",
        type=int,
        default=5,
        help="Number of worst-CER predictions to display (default: 5).",
    )
    return parser.parse_args()


def build_engine(
    engine_name: str,
    device: str,
    model_name: str | None = None,
) -> BaseOCREngine:
    use_gpu = device.lower() in ("cuda", "gpu")
    if engine_name == "easyocr":
        return EasyOCREngine(languages=("en",), gpu=use_gpu)
    if engine_name == "trocr":
        return TrOCREngine(
            model_name=model_name or DEFAULT_TROCR_MODEL,
            device=device,
        )
    raise ValueError(f"Unsupported OCR engine: {engine_name}")


def main() -> None:
    args = parse_args()
    raw_cfg = load_config(args.config)
    base_pre_cfg = PreprocessingConfig.from_dict(raw_cfg)
    device = str(raw_cfg.get("ocr", {}).get("device", "cpu"))

    if args.preprocessing == "none":
        pre_cfg = replace(base_pre_cfg, enabled=False)
    elif args.preprocessing == "gray":
        pre_cfg = replace(base_pre_cfg, enabled=True, adaptive_threshold=False)
    else:
        pre_cfg = replace(base_pre_cfg, enabled=True, adaptive_threshold=True)

    samples = load_manifest(args.manifest)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    engine = build_engine(args.engine, device=device, model_name=args.model_name)
    print(f"Engine:        {engine.name}")
    print(f"Manifest:      {args.manifest} ({len(samples)} samples)")
    print(f"Preprocessing: {args.preprocessing}")
    print("Loading model (excluded from per-line inference timing)...")
    if hasattr(engine, "load"):
        engine.load()
    print("Running inference...")

    references: list[str] = []
    predictions: list[str] = []
    paths: list[str] = []
    latencies: list[float] = []

    for idx, sample in enumerate(samples, start=1):
        image = load_image_exif_corrected(sample.image_path)
        prepared = preprocess_image(image, pre_cfg)

        start = time.perf_counter()
        prediction = engine.predict_line(prepared)
        elapsed = time.perf_counter() - start

        references.append(sample.text)
        predictions.append(prediction)
        paths.append(sample.image_path.name)
        latencies.append(elapsed)

        if idx % 10 == 0 or idx == len(samples):
            print(f"  Processed {idx}/{len(samples)} lines...")

    raw_summary = evaluate_predictions(
        references,
        predictions,
        image_paths=paths,
        latencies_sec=latencies,
        lowercase=False,
        normalize_punctuation_spacing=False,
    )
    norm_summary = evaluate_predictions(
        references,
        predictions,
        image_paths=paths,
        latencies_sec=latencies,
        lowercase=False,
        normalize_punctuation_spacing=True,
    )

    print("\n=== REAL EVALUATION RESULTS ===")
    print(f"Raw Corpus CER:        {raw_summary.corpus_cer:.4f} ({raw_summary.corpus_cer:.2%})")
    print(f"Raw Corpus WER:        {raw_summary.corpus_wer:.4f} ({raw_summary.corpus_wer:.2%})")
    print(f"Punct-Norm Corpus CER: {norm_summary.corpus_cer:.4f} ({norm_summary.corpus_cer:.2%})")
    print(f"Punct-Norm Corpus WER: {norm_summary.corpus_wer:.4f} ({norm_summary.corpus_wer:.2%})")
    print(f"Total inference time:  {raw_summary.total_time_sec:.2f} s")
    print(f"Avg time per line:     {raw_summary.avg_latency_sec:.3f} s")

    worst = sorted(norm_summary.samples, key=lambda s: s.cer, reverse=True)[: args.worst_k]
    print(f"\nTop {len(worst)} highest-CER samples (punctuation-normalized):")
    for item in worst:
        print(f"  [{item.image_path}] CER={item.cer:.2%} WER={item.wer:.2%}")
        print(f"    REF : {item.reference!r}")
        print(f"    PRED: {item.prediction!r}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "engine": engine.name,
            "manifest": str(args.manifest),
            "preprocessing": args.preprocessing,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "raw_metrics": raw_summary.to_dict(),
            "punct_normalized_metrics": norm_summary.to_dict(),
        }
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
