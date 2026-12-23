"""Generate before/after visual comparisons for the preprocessing pipeline on real images.

Example:
    python scripts/preview_preprocessing.py --manifest data/raw/iam_subset/manifest.csv --count 3
    python scripts/preview_preprocessing.py --image path/to/your_note.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from handwrite_ai.config import load_config
from handwrite_ai.data_utils import load_manifest
from handwrite_ai.preprocessing import (
    PreprocessingConfig,
    load_image_exif_corrected,
    preprocess_image_with_steps,
)

DEFAULT_OUTPUT_DIR = Path("outputs/preprocessing_preview")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save visual step-by-step preprocessing comparisons for inspection."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Single image path to preview.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/iam_subset/manifest.csv"),
        help="Manifest CSV to pull sample images from when --image is not provided.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=3,
        help="Number of images from --manifest to preview (default: 3).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save preview PNGs (default: outputs/preprocessing_preview).",
    )
    return parser.parse_args()


def _to_rgb_canvas(image: np.ndarray, target_width: int) -> np.ndarray:
    """Convert any image to RGB and place it left-aligned on a white canvas of target_width."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:
        rgb = image.copy()

    height, width = rgb.shape[:2]
    if width >= target_width:
        return rgb
    canvas = np.full((height, target_width, 3), 255, dtype=np.uint8)
    canvas[:, :width] = rgb
    return canvas


def _add_label_bar(image: np.ndarray, label: str) -> np.ndarray:
    """Add a clean white header strip above an image with a readable text label."""
    height, width = image.shape[:2]
    bar_height = 28
    labeled = np.full((height + bar_height, width, 3), 255, dtype=np.uint8)
    labeled[bar_height:, :] = image
    cv2.putText(
        labeled,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    return labeled


def build_comparison_strip(
    original: np.ndarray,
    gray_processed: np.ndarray,
    binarized: np.ndarray,
    skew_angle: float,
) -> np.ndarray:
    """Stack Original, Grayscale Preprocessed, and Binarized views vertically."""
    max_width = max(original.shape[1], gray_processed.shape[1], binarized.shape[1])
    rows = [
        _add_label_bar(
            _to_rgb_canvas(original, max_width),
            f"1. Original ({original.shape[1]}x{original.shape[0]})",
        ),
        _add_label_bar(
            _to_rgb_canvas(gray_processed, max_width),
            f"2. Preprocessed Grayscale + Pad (deskew={skew_angle:.2f} deg)",
        ),
        _add_label_bar(
            _to_rgb_canvas(binarized, max_width),
            "3. Preprocessed + Adaptive Threshold (binarized)",
        ),
    ]
    divider = np.full((4, max_width, 3), 180, dtype=np.uint8)
    stacked = [rows[0], divider, rows[1], divider, rows[2]]
    return np.vstack(stacked)


def main() -> None:
    args = parse_args()
    raw_cfg = load_config(args.config)
    base_cfg = PreprocessingConfig.from_dict(raw_cfg)
    gray_cfg = replace(base_cfg, adaptive_threshold=False)
    bin_cfg = replace(base_cfg, adaptive_threshold=True)

    if args.image is not None:
        image_paths = [args.image]
    else:
        samples = load_manifest(args.manifest)
        image_paths = [sample.image_path for sample in samples[: args.count]]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for img_path in image_paths:
        original = load_image_exif_corrected(img_path)
        gray_out, _, skew_angle = preprocess_image_with_steps(original, gray_cfg)
        bin_out, _, _ = preprocess_image_with_steps(original, bin_cfg)

        strip = build_comparison_strip(original, gray_out, bin_out, skew_angle)
        out_path = args.output_dir / f"compare_{img_path.stem}.png"
        Image.fromarray(strip).save(out_path)
        print(
            f"Saved {out_path} | original={original.shape} "
            f"| gray={gray_out.shape} | skew={skew_angle:.2f} deg"
        )


if __name__ == "__main__":
    main()
