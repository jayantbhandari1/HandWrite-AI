"""Interactive Streamlit web app for HandWrite AI (v2 — Images & Multi-Page PDFs).

Supports blank + lined page preprocessing, automatic diagram extraction, structured
block editing (headlines, subheadings, bullets, numbering, diagrams, page breaks),
multi-page PDF conversion, and rich exports to formatted DOCX, PDF, Markdown, TXT,
and ZIP bundles.

Launch locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import replace

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from handwrite_ai.config import load_config
from handwrite_ai.exporters import (
    export_bundle_zip_bytes,
    export_markdown_bytes,
    export_structured_docx_bytes,
    export_structured_pdf_bytes,
    export_txt_bytes,
)
from handwrite_ai.ocr.base import BaseOCREngine
from handwrite_ai.ocr.easyocr_engine import EasyOCREngine
from handwrite_ai.ocr.gemini_engine import DEFAULT_GEMINI_MODEL, GeminiVisionExtractor
from handwrite_ai.ocr.trocr_engine import TrOCREngine
from handwrite_ai.pdf_loader import get_pdf_page_count, render_pdf_pages
from handwrite_ai.pipeline import HandWritePipeline, PipelineResult
from handwrite_ai.preprocessing import PreprocessingConfig
from handwrite_ai.segmentation import SegmentationConfig
from handwrite_ai.structure import DocumentBlock, blocks_to_plain_text

ENGINE_OPTIONS = {
    "Gemini Vision (Whole Page — Best Accuracy, API Key)": ("gemini", DEFAULT_GEMINI_MODEL),
    "TrOCR Small (Offline CPU)": ("trocr", "microsoft/trocr-small-handwritten"),
    "TrOCR Base (Offline CPU, larger)": ("trocr", "microsoft/trocr-base-handwritten"),
    "EasyOCR (Offline baseline)": ("easyocr", "en"),
}

PREPROCESSING_OPTIONS = {
    "Adaptive Threshold (binary)": "binary",
    "Grayscale + CLAHE": "gray",
    "None (raw image)": "none",
}

BLOCK_KIND_LABELS = {
    "heading": "Headline (H1)",
    "subheading": "Subheading (H2)",
    "bullet": "Bullet Item",
    "numbered": "Numbered Item",
    "paragraph": "Paragraph",
}
LABEL_TO_BLOCK_KIND = {label: kind for kind, label in BLOCK_KIND_LABELS.items()}
BLOCK_KIND_LABEL_LIST = list(BLOCK_KIND_LABELS.values())


def _get_default_gemini_key() -> str:
    """Read GEMINI_API_KEY from env first, falling back to Streamlit Cloud Secrets."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes and apply EXIF rotation correction."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        transposed = ImageOps.exif_transpose(img)
        if transposed.mode == "L":
            return np.array(transposed, dtype=np.uint8)
        return np.array(transposed.convert("RGB"), dtype=np.uint8)


def _image_array_to_png_bytes(image: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


def build_preprocessing_config(
    mode: str,
    *,
    deskew: bool = False,
    auto_crop_page: bool = True,
    remove_ruled_lines: bool = True,
    base_config: PreprocessingConfig | None = None,
) -> PreprocessingConfig:
    """Map UI preprocessing mode selection into a ``PreprocessingConfig``."""
    base = base_config or PreprocessingConfig()
    if mode == "none":
        return replace(base, enabled=False)
    if mode == "gray":
        return replace(
            base,
            enabled=True,
            auto_crop_page=auto_crop_page,
            remove_ruled_lines=remove_ruled_lines,
            deskew=deskew,
            adaptive_threshold=False,
        )
    if mode == "binary":
        return replace(
            base,
            enabled=True,
            auto_crop_page=auto_crop_page,
            remove_ruled_lines=remove_ruled_lines,
            deskew=deskew,
            adaptive_threshold=True,
        )
    raise ValueError(f"Unknown preprocessing mode: {mode}")


@st.cache_resource(show_spinner="Loading recognition model (cached after first load)...")
def load_ocr_engine(engine_kind: str, model_id: str, device: str = "cpu") -> BaseOCREngine:
    """Load and cache the selected OCR/HTR engine across reruns."""
    if engine_kind == "trocr":
        engine = TrOCREngine(model_name=model_id, device=device)
        engine.load()
        return engine
    if engine_kind == "easyocr":
        use_gpu = device.lower() in ("cuda", "gpu")
        return EasyOCREngine(languages=(model_id,), gpu=use_gpu)
    raise ValueError(f"Unsupported engine kind: {engine_kind}")


def _process_single_page(
    page_image: np.ndarray,
    *,
    page_index: int,
    engine_kind: str,
    model_id: str,
    gemini_api_key: str,
    device: str,
    pre_cfg: PreprocessingConfig,
) -> PipelineResult:
    """Process one page image with either Gemini Vision or the offline local pipeline."""
    if engine_kind == "gemini":
        extractor = GeminiVisionExtractor(api_key=gemini_api_key, model_name=model_id)
        return extractor.process_image(page_image, page_index=page_index)

    engine = load_ocr_engine(engine_kind, model_id, device=device)
    pipeline = HandWritePipeline(
        engine,
        preprocessing_config=pre_cfg,
        segmentation_config=SegmentationConfig(),
    )
    return pipeline.process_image(page_image, page_index=page_index)


def _merge_page_results(page_results: list[tuple[int, PipelineResult]]) -> dict[str, object]:
    """Combine one or more processed pages into a unified result dictionary."""
    all_blocks: list[DocumentBlock] = []
    all_diagrams: list[tuple[str, np.ndarray]] = []
    total_lines = 0
    total_elapsed = 0.0

    for idx, (page_num, res) in enumerate(page_results):
        if idx > 0:
            all_blocks.append(DocumentBlock(kind="page_break", page_index=page_num))
        total_lines += len(res.lines)
        total_elapsed += res.elapsed_sec
        for block in res.blocks:
            all_blocks.append(block)
            if block.kind == "diagram" and block.image is not None:
                label = (
                    f"Page {page_num} — {block.caption}" if len(page_results) > 1 else block.caption
                )
                all_diagrams.append((label, block.image))

    return {
        "pages": page_results,
        "blocks": all_blocks,
        "diagrams": all_diagrams,
        "total_lines": total_lines,
        "total_elapsed": total_elapsed,
    }


def _render_block_editor(blocks: list[DocumentBlock], run_key: str) -> list[DocumentBlock]:
    """Render an editable list of text, diagram, and page-break blocks."""
    updated: list[DocumentBlock] = []
    short_key = run_key[:10]

    for idx, block in enumerate(blocks):
        if block.kind == "page_break":
            st.divider()
            st.caption(f"Page Break → Page {block.page_index}")
            updated.append(block)
            continue

        if block.kind == "diagram" and block.image is not None:
            col_keep, col_img, col_cap = st.columns([0.8, 2.2, 2.0])
            with col_keep:
                include = st.checkbox(
                    "Keep",
                    value=True,
                    key=f"keep_{short_key}_{idx}",
                    label_visibility="collapsed",
                    help="Include this diagram in DOCX/PDF/Markdown/ZIP exports.",
                )
            with col_img:
                st.image(block.image, width="stretch")
            with col_cap:
                caption = st.text_input(
                    "Diagram caption",
                    value=block.caption or f"Figure {idx + 1}",
                    key=f"cap_{short_key}_{idx}",
                )
            if include:
                updated.append(
                    DocumentBlock(
                        kind="diagram",
                        image=block.image,
                        caption=caption.strip() or "Figure",
                        page_index=block.page_index,
                    )
                )
            continue

        col_keep, col_kind, col_text = st.columns([0.55, 1.55, 3.4])
        with col_keep:
            include = st.checkbox(
                "Keep",
                value=True,
                key=f"keep_{short_key}_{idx}",
                label_visibility="collapsed",
                help="Uncheck to exclude crossed-out text or stray noise.",
            )
        with col_kind:
            default_label = BLOCK_KIND_LABELS.get(block.kind, "Paragraph")
            chosen_label = st.selectbox(
                "Type",
                BLOCK_KIND_LABEL_LIST,
                index=BLOCK_KIND_LABEL_LIST.index(default_label),
                key=f"kind_{short_key}_{idx}",
                label_visibility="collapsed",
            )
        with col_text:
            edited_text = st.text_input(
                "Text",
                value=block.text,
                key=f"text_{short_key}_{idx}",
                label_visibility="collapsed",
            )

        if include and edited_text.strip():
            updated.append(
                DocumentBlock(
                    kind=LABEL_TO_BLOCK_KIND[chosen_label],
                    text=edited_text.strip(),
                    page_index=block.page_index,
                )
            )

    return updated


def main() -> None:
    st.set_page_config(
        page_title="HandWrite AI",
        page_icon="✍️",
        layout="wide",
    )

    st.title("HandWrite AI")
    st.caption(
        "Convert handwritten English note images or multi-page PDFs (blank or lined, with "
        "diagrams) into formatted DOCX, PDF, Markdown, TXT, or a complete ZIP bundle."
    )

    raw_cfg = load_config("configs/default.yaml")
    base_pre_cfg = PreprocessingConfig.from_dict(raw_cfg)
    device = str(raw_cfg.get("ocr", {}).get("device", "cpu"))

    with st.sidebar:
        st.header("Settings")
        engine_label = st.selectbox("Recognition Engine", list(ENGINE_OPTIONS.keys()), index=0)
        engine_kind, model_id = ENGINE_OPTIONS[engine_label]

        gemini_api_key = _get_default_gemini_key()
        if engine_kind == "gemini":
            key_input = st.text_input(
                "Gemini API Key",
                value=gemini_api_key,
                type="password",
                help=(
                    "Kept only in memory for this session. Locally use $env:GEMINI_API_KEY; "
                    "on Streamlit Cloud use App Settings → Secrets."
                ),
            )
            gemini_api_key = key_input.strip()
            st.caption(
                "Sends page images to Gemini for Google-Lens-style reading (text, numbers, "
                "symbols, headings, lists, and diagram bounding boxes)."
            )

        pre_label = st.selectbox("Preprocessing Mode", list(PREPROCESSING_OPTIONS.keys()), index=0)
        pre_mode = PREPROCESSING_OPTIONS[pre_label]

        auto_crop_enabled = st.checkbox(
            "Auto-crop page border",
            value=True,
            help="Detects a white paper sheet on a darker desk and crops out the background.",
        )
        remove_ruled_enabled = st.checkbox(
            "Remove notebook ruled lines",
            value=True,
            help=(
                "Removes repeated horizontal ruled lines while keeping handwriting and single "
                "underlined headings intact."
            ),
        )
        deskew_enabled = st.checkbox(
            "Enable deskewing",
            value=False,
            help="Corrects small page tilt (0.5–15°). Keep off when page is already flat.",
        )
        show_debug_overlay = st.checkbox(
            "Show layout overlay (text & diagrams)",
            value=True,
            help="Displays green boxes for text lines and blue boxes for extracted diagrams.",
        )
        doc_title = st.text_input("Document Title (DOCX / PDF / MD)", value="HandWrite AI Notes")

        with st.expander("Measured IAM Benchmark (50 lines, CPU)"):
            st.markdown(
                "| Engine | Mode | Raw CER | Raw WER | Time/Line |\n"
                "| :--- | :--- | :---: | :---: | :---: |\n"
                "| EasyOCR | none | 43.62% | 97.74% | 0.89 s |\n"
                "| TrOCR-small | none | 6.16% | 19.86% | 0.625 s |\n"
                "| TrOCR-small | gray | 6.78% | 20.03% | 0.616 s |\n"
                "| TrOCR-small | **binary** | **5.18%** | **17.77%** | **0.611 s** |\n\n"
                "*Note: TrOCR was fine-tuned on IAM; test on unseen phone photos too.*"
            )

    uploaded_file = st.file_uploader(
        "Upload a handwritten note image or PDF",
        type=["png", "jpg", "jpeg", "pdf"],
    )

    if uploaded_file is None:
        st.info(
            "Upload a PNG, JPG, or multi-page PDF (blank or lined paper, with or without "
            "diagrams). Choose **Gemini Vision** (best accuracy) or **TrOCR Small** (offline)."
        )
        return

    file_bytes = uploaded_file.getvalue()
    is_pdf = uploaded_file.name.lower().endswith(".pdf")

    start_page = 1
    end_page = 1
    preview_pages: list[tuple[int, np.ndarray]] = []
    if is_pdf:
        total_pdf_pages = get_pdf_page_count(file_bytes)
        st.caption(f"Detected **{total_pdf_pages}** page(s) in `{uploaded_file.name}`.")
        pc1, pc2 = st.columns(2)
        with pc1:
            start_page = int(
                st.number_input("Start page", min_value=1, max_value=total_pdf_pages, value=1)
            )
        with pc2:
            end_page = int(
                st.number_input(
                    "End page",
                    min_value=start_page,
                    max_value=total_pdf_pages,
                    value=total_pdf_pages,
                )
            )
        preview_pages = render_pdf_pages(file_bytes, start_page=start_page, end_page=start_page)
    else:
        preview_pages = [(1, decode_uploaded_image(file_bytes))]

    run_key = hashlib.sha256(
        file_bytes
        + (
            f"|{start_page}-{end_page}|{engine_kind}|{model_id}|{pre_mode}"
            f"|{auto_crop_enabled}|{remove_ruled_enabled}|{deskew_enabled}"
        ).encode()
    ).hexdigest()

    button_label = (
        f"Recognize PDF Pages ({start_page}–{end_page}) & Extract Diagrams"
        if is_pdf
        else "Recognize Page & Extract Diagrams"
    )
    if st.button(button_label, type="primary"):
        if engine_kind == "gemini" and not gemini_api_key:
            st.error(
                "Please enter your Gemini API key in the sidebar (or set GEMINI_API_KEY), "
                "or switch to **TrOCR Small (Offline CPU)**."
            )
            return

        pre_cfg = build_preprocessing_config(
            pre_mode,
            deskew=deskew_enabled,
            auto_crop_page=auto_crop_enabled,
            remove_ruled_lines=remove_ruled_enabled,
            base_config=base_pre_cfg,
        )
        pages_to_process = (
            render_pdf_pages(file_bytes, start_page=start_page, end_page=end_page)
            if is_pdf
            else preview_pages
        )

        page_results: list[tuple[int, PipelineResult]] = []
        progress_bar = st.progress(0, text="Starting recognition...")
        try:
            for idx, (page_num, page_img) in enumerate(pages_to_process, start=1):
                progress_bar.progress(
                    (idx - 1) / len(pages_to_process),
                    text=f"Processing page {page_num} ({idx}/{len(pages_to_process)})...",
                )
                res = _process_single_page(
                    page_img,
                    page_index=page_num,
                    engine_kind=engine_kind,
                    model_id=model_id,
                    gemini_api_key=gemini_api_key,
                    device=device,
                    pre_cfg=pre_cfg,
                )
                page_results.append((page_num, res))
            progress_bar.progress(1.0, text="Done!")
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Recognition failed: {exc}")
            return

        st.session_state["last_run_key"] = run_key
        st.session_state["last_merged"] = _merge_page_results(page_results)

    has_current_result = st.session_state.get("last_run_key") == run_key
    merged = st.session_state.get("last_merged") if has_current_result else None

    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        st.subheader("Page Preview")
        if merged is not None:
            page_results = merged["pages"]
            diagrams = merged["diagrams"]

            selected_page_idx = 0
            if len(page_results) > 1:
                page_labels = [f"Page {pnum}" for pnum, _ in page_results]
                chosen_page_label = st.selectbox("Preview page", page_labels, index=0)
                selected_page_idx = page_labels.index(chosen_page_label)

            sel_page_num, sel_result = page_results[selected_page_idx]
            orig_preview = (
                render_pdf_pages(file_bytes, start_page=sel_page_num, end_page=sel_page_num)[0][1]
                if is_pdf
                else preview_pages[0][1]
            )

            tab_labels = []
            if show_debug_overlay:
                tab_labels.append("Layout Overlay")
            tab_labels.append(f"Diagrams ({len(diagrams)})")
            tab_labels.extend(["Preprocessed", "Original"])
            tabs = st.tabs(tab_labels)
            tab_map = dict(zip(tab_labels, tabs, strict=True))

            if "Layout Overlay" in tab_map:
                with tab_map["Layout Overlay"]:
                    st.image(sel_result.debug_overlay, width="stretch")

            with tab_map[f"Diagrams ({len(diagrams)})"]:
                if not diagrams:
                    st.info("No diagrams or figures detected.")
                else:
                    for idx, (caption, diag_img) in enumerate(diagrams, start=1):
                        st.image(diag_img, caption=caption, width="stretch")
                        st.download_button(
                            f"Download {caption} PNG",
                            data=_image_array_to_png_bytes(diag_img),
                            file_name=f"figure_{idx:02d}.png",
                            mime="image/png",
                            key=f"dl_fig_{run_key[:8]}_{idx}",
                        )

            with tab_map["Preprocessed"]:
                st.image(sel_result.preprocessed_image, width="stretch")
            with tab_map["Original"]:
                st.image(orig_preview, width="stretch")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pages", len(page_results))
            m2.metric("Text Lines", merged["total_lines"])
            m3.metric("Diagrams", len(diagrams))
            m4.metric("Time", f"{merged['total_elapsed']:.2f} s")
        else:
            st.image(preview_pages[0][1], width="stretch")

    with right_col:
        st.subheader("Formatted Editor & Export")
        if merged is None:
            st.caption(f"Click **{button_label}** to extract text, formatting, and diagrams.")
            return

        blocks = merged["blocks"]
        if not blocks:
            st.warning(
                "No text or diagrams were detected. Try switching engine or preprocessing mode."
            )
            return

        tab_blocks, tab_plain = st.tabs(["Structured Blocks", "Plain Text Preview"])
        with tab_blocks:
            st.caption(
                "Fix typos, switch block types (**Headline**, **Subheading**, **Bullet**, "
                "**Numbered**, **Paragraph**), or uncheck crossed-out lines before exporting."
            )
            edited_blocks = _render_block_editor(blocks, run_key)

        with tab_plain:
            st.text_area(
                "Read-only plain text preview (updates automatically from your block edits):",
                value=blocks_to_plain_text(edited_blocks),
                height=340,
                disabled=True,
            )

        st.subheader("Download Formatted Document")
        file_stem = (uploaded_file.name.rsplit(".", 1)[0] or "handwrite_notes").strip()

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.download_button(
                "Download DOCX (with Diagrams)",
                data=export_structured_docx_bytes(edited_blocks, title=doc_title),
                file_name=f"{file_stem}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
            )
        with r1c2:
            st.download_button(
                "Download PDF (with Diagrams)",
                data=export_structured_pdf_bytes(edited_blocks, title=doc_title),
                file_name=f"{file_stem}.pdf",
                mime="application/pdf",
                width="stretch",
            )

        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            st.download_button(
                "Markdown (.md)",
                data=export_markdown_bytes(edited_blocks, title=doc_title),
                file_name=f"{file_stem}.md",
                mime="text/markdown",
                width="stretch",
            )
        with r2c2:
            st.download_button(
                "Plain Text (.txt)",
                data=export_txt_bytes(blocks_to_plain_text(edited_blocks)),
                file_name=f"{file_stem}.txt",
                mime="text/plain",
                width="stretch",
            )
        with r2c3:
            st.download_button(
                "ZIP Bundle (All + PNGs)",
                data=export_bundle_zip_bytes(edited_blocks, title=doc_title, stem=file_stem),
                file_name=f"{file_stem}_bundle.zip",
                mime="application/zip",
                width="stretch",
            )


if __name__ == "__main__":
    main()
