"""Download a real, reproducible subset of the IAM-line dataset from Hugging Face.

Source dataset: https://huggingface.co/datasets/Teklia/IAM-line
Origin: IAM Handwriting Database (Marti & Bunke, 2002) — non-commercial research use.

Important caveat:
    Pretrained models such as ``microsoft/trocr-base-handwritten`` were fine-tuned on IAM.
    Use this subset for exploration and controlled comparison, and always evaluate on an
    unseen real-world test set (such as your own photographed notes) too.

Example:
    python scripts/download_iam_subset.py --split test --num-samples 50
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from handwrite_ai.data_utils import write_manifest

DEFAULT_DATASET_ID = "Teklia/IAM-line"
DEFAULT_OUTPUT_DIR = Path("data/raw/iam_subset")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a small real subset of Teklia/IAM-line and save a manifest CSV."
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "validation", "test"),
        help="Dataset split to sample from (default: test).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="Number of handwritten line images to save (default: 50).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for images and manifest.csv (default: data/raw/iam_subset).",
    )
    parser.add_argument(
        "--dataset-id",
        default=DEFAULT_DATASET_ID,
        help=f"Hugging Face dataset identifier (default: {DEFAULT_DATASET_ID}).",
    )
    return parser.parse_args()


def download_subset(
    *,
    dataset_id: str,
    split: str,
    num_samples: int,
    output_dir: Path,
) -> Path:
    """Stream the requested number of rows from Hugging Face and save locally."""
    if num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")

    # Imported lazily so the core package stays usable without the `datasets` extra.
    from datasets import load_dataset

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {num_samples} real sample(s) from '{dataset_id}' (split='{split}')...")
    stream = load_dataset(dataset_id, split=split, streaming=True)

    manifest_rows: list[dict[str, Any]] = []
    for index, item in enumerate(stream):
        if index >= num_samples:
            break

        image = item["image"]
        text = str(item["text"]).strip()
        filename = f"{split}_{index:04d}.png"
        image_path = images_dir / filename
        image.save(image_path)

        width, height = image.size
        manifest_rows.append(
            {
                "image_path": f"images/{filename}",
                "text": text,
                "dataset": dataset_id,
                "split": split,
                "width": width,
                "height": height,
            }
        )

    manifest_path = write_manifest(manifest_rows, output_dir / "manifest.csv")
    print(f"Saved {len(manifest_rows)} image(s) to {images_dir}")
    print(f"Manifest written to {manifest_path}")
    return manifest_path


def main() -> None:
    args = parse_args()
    download_subset(
        dataset_id=args.dataset_id,
        split=args.split,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
