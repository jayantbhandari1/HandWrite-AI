"""Smoke tests for the Streamlit web application (CI-safe when Streamlit is absent)."""

from __future__ import annotations

import io
import py_compile
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app" / "streamlit_app.py"


def test_streamlit_app_compiles_without_syntax_errors() -> None:
    """App file parses and compiles cleanly even without optional Streamlit installed."""
    py_compile.compile(str(APP_PATH), doraise=True)


def test_app_helpers_decode_and_build_config() -> None:
    pytest.importorskip("streamlit")
    from app.streamlit_app import build_preprocessing_config, decode_uploaded_image

    buf = io.BytesIO()
    Image.new("RGB", (80, 40), color=(255, 255, 255)).save(buf, format="PNG")
    decoded = decode_uploaded_image(buf.getvalue())
    assert decoded.shape == (40, 80, 3)

    bin_cfg = build_preprocessing_config("binary", deskew=False)
    assert bin_cfg.enabled is True
    assert bin_cfg.adaptive_threshold is True
    assert bin_cfg.deskew is False

    gray_cfg = build_preprocessing_config("gray", deskew=True)
    assert gray_cfg.enabled is True
    assert gray_cfg.adaptive_threshold is False

    none_cfg = build_preprocessing_config("none")
    assert none_cfg.enabled is False

    with pytest.raises(ValueError, match="Unknown preprocessing mode"):
        build_preprocessing_config("invalid")
