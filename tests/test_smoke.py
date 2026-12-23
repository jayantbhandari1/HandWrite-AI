"""Smoke tests for Phase 1 repository setup and configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from handwrite_ai import __version__
from handwrite_ai.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_package_version_is_defined() -> None:
    """Package exposes a non-empty semantic version string."""
    assert isinstance(__version__, str)
    assert len(__version__) > 0


def test_default_config_loads_required_sections() -> None:
    """Default YAML config exists and contains all expected top-level sections."""
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert config["project"]["name"] == "HandWrite AI"
    assert config["project"]["language"] == "en"
    assert "preprocessing" in config
    assert "ocr" in config
    assert "export" in config


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    """Missing configuration path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_missing_section_raises(tmp_path: Path) -> None:
    """Incomplete YAML config raises ValueError naming missing sections."""
    bad_config = tmp_path / "incomplete.yaml"
    bad_config.write_text("project:\n  name: Test\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required configuration section"):
        load_config(bad_config)
