"""Compute and print real descriptive statistics for any dataset manifest CSV.

Example:
    python scripts/explore_dataset.py --manifest data/raw/iam_subset/manifest.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from handwrite_ai.data_utils import load_manifest, summarize_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print real summary statistics for a HandWrite AI dataset manifest CSV."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/iam_subset/manifest.csv"),
        help="Path to the manifest CSV file.",
    )
    parser.add_argument(
        "--show-samples",
        type=int,
        default=5,
        help="Number of sample ground-truth transcripts to display (default: 5).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print summary statistics as formatted JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_manifest(args.manifest)
    summary = summarize_dataset(samples)

    if args.json:
        print(json.dumps(summary, indent=2))
        return

    print(f"Manifest: {args.manifest}")
    print(f"Total samples:    {summary['total_samples']}")
    print(f"Valid images:     {summary['valid_images']}")
    print(f"Missing images:   {len(summary['missing_images'])}")
    print(f"Empty labels:     {summary['empty_labels']}")
    print(f"Duplicate labels: {summary['duplicate_labels']}")
    print(f"Color modes:      {summary['color_modes']}")
    print(f"Width (px):       {summary['width_px']}")
    print(f"Height (px):      {summary['height_px']}")
    print(f"Aspect ratio:     {summary['aspect_ratio']}")
    print(f"Char length:      {summary['char_length']}")
    print(f"Word count:       {summary['word_count']}")

    if args.show_samples > 0:
        print(f"\nFirst {min(args.show_samples, len(samples))} sample(s):")
        for idx, sample in enumerate(samples[: args.show_samples]):
            print(f"  [{idx}] {sample.image_path.name}: {sample.text!r}")


if __name__ == "__main__":
    main()
