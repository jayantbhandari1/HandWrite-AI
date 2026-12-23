"""Unit tests for dataset manifest loading, validation, and summary statistics."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from handwrite_ai.data_utils import load_manifest, summarize_dataset, write_manifest


def _create_tiny_image(path: Path, size: tuple[int, int], mode: str = "L") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color=255).save(path)


def test_write_and_load_manifest_round_trip(tmp_path: Path) -> None:
    """Manifest round-trips cleanly and resolves relative image paths."""
    img_path = tmp_path / "images" / "line_0.png"
    _create_tiny_image(img_path, (200, 50))

    manifest_path = tmp_path / "manifest.csv"
    write_manifest(
        [
            {
                "image_path": "images/line_0.png",
                "text": "hello world",
                "dataset": "unit_test",
                "split": "test",
                "width": 200,
                "height": 50,
            }
        ],
        manifest_path,
    )

    samples = load_manifest(manifest_path)
    assert len(samples) == 1
    assert samples[0].image_path == img_path.resolve()
    assert samples[0].text == "hello world"
    assert samples[0].dataset == "unit_test"


def test_load_manifest_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.csv")


def test_load_manifest_missing_required_column_raises(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "bad.csv"
    bad_manifest.write_text("file,label\na.png,hi\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required column"):
        load_manifest(bad_manifest)


def test_summarize_dataset_computes_accurate_stats(tmp_path: Path) -> None:
    _create_tiny_image(tmp_path / "images" / "a.png", (100, 50), mode="L")
    _create_tiny_image(tmp_path / "images" / "b.png", (300, 50), mode="RGB")

    manifest_path = tmp_path / "manifest.csv"
    write_manifest(
        [
            {"image_path": "images/a.png", "text": "one two"},
            {"image_path": "images/b.png", "text": "one two"},
            {"image_path": "images/missing.png", "text": ""},
        ],
        manifest_path,
    )

    samples = load_manifest(manifest_path)
    summary = summarize_dataset(samples)

    assert summary["total_samples"] == 3
    assert summary["valid_images"] == 2
    assert len(summary["missing_images"]) == 1
    assert summary["empty_labels"] == 1
    assert summary["duplicate_labels"] == 1
    assert summary["color_modes"] == {"L": 1, "RGB": 1}
    assert summary["width_px"] == {"min": 100.0, "median": 200.0, "max": 300.0}
    assert summary["height_px"] == {"min": 50.0, "median": 50.0, "max": 50.0}
    assert summary["aspect_ratio"] == {"min": 2.0, "median": 4.0, "max": 6.0}
