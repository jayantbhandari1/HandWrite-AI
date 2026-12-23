"""Dataset manifest loading, validation, and summary statistics utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from PIL import Image

REQUIRED_MANIFEST_COLUMNS = ("image_path", "text")


@dataclass(frozen=True)
class ManifestSample:
    """A single labeled image entry from a dataset manifest CSV."""

    image_path: Path
    text: str
    dataset: str = ""
    split: str = ""
    notes: str = ""


def load_manifest(
    manifest_path: str | Path,
    *,
    resolve_relative_to: str | Path | None = None,
) -> list[ManifestSample]:
    """Load and validate a dataset manifest CSV file.

    Required columns: ``image_path``, ``text``.
    Optional columns: ``dataset``, ``split``, ``notes``.

    Args:
        manifest_path: Path to the manifest CSV file.
        resolve_relative_to: Base directory used to resolve relative ``image_path`` entries.
            Defaults to the directory containing ``manifest_path``.

    Returns:
        List of ``ManifestSample`` entries.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        ValueError: If required columns are missing or no valid rows exist.
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    base_dir = Path(resolve_relative_to) if resolve_relative_to is not None else path.parent

    samples: list[ManifestSample] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest file is empty or missing a header row: {path}")

        missing_cols = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            missing_list = ", ".join(missing_cols)
            raise ValueError(f"Manifest missing required column(s): {missing_list}")

        for row in reader:
            raw_image_path = (row.get("image_path") or "").strip()
            if not raw_image_path:
                continue

            image_path = Path(raw_image_path)
            if not image_path.is_absolute():
                image_path = (base_dir / image_path).resolve()

            samples.append(
                ManifestSample(
                    image_path=image_path,
                    text=(row.get("text") or "").strip(),
                    dataset=(row.get("dataset") or "").strip(),
                    split=(row.get("split") or "").strip(),
                    notes=(row.get("notes") or "").strip(),
                )
            )

    if not samples:
        raise ValueError(f"Manifest contains no usable rows: {path}")

    return samples


def write_manifest(
    samples: list[dict[str, Any]],
    output_path: str | Path,
    fieldnames: tuple[str, ...] = ("image_path", "text", "dataset", "split", "width", "height"),
) -> Path:
    """Write dataset sample metadata to a UTF-8 CSV manifest file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow({key: sample.get(key, "") for key in fieldnames})

    return path


def summarize_dataset(samples: list[ManifestSample]) -> dict[str, Any]:
    """Compute real descriptive statistics from a list of manifest samples.

    Reads image dimensions from disk using Pillow without modifying any files.
    """
    if not samples:
        raise ValueError("Cannot summarize an empty list of samples.")

    widths: list[int] = []
    heights: list[int] = []
    aspect_ratios: list[float] = []
    color_modes: dict[str, int] = {}
    char_lengths: list[int] = []
    word_counts: list[int] = []
    missing_images: list[str] = []
    empty_labels = 0
    seen_texts: set[str] = set()
    duplicate_texts = 0

    for sample in samples:
        text = sample.text
        if not text:
            empty_labels += 1
        else:
            if text in seen_texts:
                duplicate_texts += 1
            seen_texts.add(text)

        char_lengths.append(len(text))
        word_counts.append(len(text.split()) if text else 0)

        if not sample.image_path.is_file():
            missing_images.append(str(sample.image_path))
            continue

        with Image.open(sample.image_path) as img:
            width, height = img.size
            widths.append(width)
            heights.append(height)
            aspect_ratios.append(width / height if height else 0.0)
            color_modes[img.mode] = color_modes.get(img.mode, 0) + 1

    def _stats(values: list[int] | list[float], *, decimals: int = 2) -> dict[str, float] | None:
        if not values:
            return None
        return {
            "min": round(float(min(values)), decimals),
            "median": round(float(median(values)), decimals),
            "max": round(float(max(values)), decimals),
        }

    return {
        "total_samples": len(samples),
        "valid_images": len(widths),
        "missing_images": missing_images,
        "empty_labels": empty_labels,
        "duplicate_labels": duplicate_texts,
        "color_modes": color_modes,
        "width_px": _stats(widths, decimals=0),
        "height_px": _stats(heights, decimals=0),
        "aspect_ratio": _stats(aspect_ratios, decimals=2),
        "char_length": _stats(char_lengths, decimals=1),
        "word_count": _stats(word_counts, decimals=1),
    }
