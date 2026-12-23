# HandWrite AI — System Architecture

Final Phase 8 architecture reflecting all implemented modules, scripts, and tests.

## End-to-End Pipeline

```mermaid
flowchart LR
    A["Input Image (photo / scan)"] --> B["EXIF Fix + Optional 4-Point Page Crop"]
    B --> C["Preprocessing (Gray / Denoise / CLAHE / Deskew / Binary / Pad)"]
    C --> D["Line Segmentation (Border Suppression + Projection + Valley Split)"]
    D --> E["OCR / HTR Engine (BaseOCREngine: TrOCR or EasyOCR)"]
    E --> F["Post-processing (Whitespace Cleanup & Line Join)"]
    F --> G["Human-in-the-Loop Edit (Streamlit UI)"]
    G --> H["In-Memory Export (TXT / DOCX / PDF)"]
```

## Module Responsibilities

| Module / Path | Responsibility | Status |
| :--- | :--- | :--- |
| `configs/default.yaml` | Central configuration defaults (paths, preprocessing, OCR, export). | Done (Phase 1, 3, 7) |
| `configs/personal_manifest_template.csv` | Manifest template for unseen personal handwritten photo tests. | Done (Phase 2) |
| `src/handwrite_ai/config.py` | Loads and validates YAML configuration safely. | Done (Phase 1) |
| `src/handwrite_ai/data_utils.py` | Loads/validates manifest CSVs and computes real dataset stats. | Done (Phase 2) |
| `src/handwrite_ai/preprocessing.py` | EXIF fix, 4-point page crop, grayscale, bilateral denoise, CLAHE, deskew, adaptive threshold, padding. | Done (Phase 3 & photo upgrade) |
| `src/handwrite_ai/evaluation.py` | Exact Levenshtein distance, CER, WER, IAM punctuation normalization, latency stats. | Done (Phase 4) |
| `src/handwrite_ai/ocr/base.py` | Abstract `BaseOCREngine` interface for fair apples-to-apples comparisons. | Done (Phase 4) |
| `src/handwrite_ai/ocr/easyocr_engine.py` | Baseline EasyOCR wrapper (lazy import, left-to-right box sorting, CPU-ready). | Done (Phase 4) |
| `src/handwrite_ai/ocr/trocr_engine.py` | Transformer-based TrOCR engine (`small` / `base`, lazy import, batched inference). | Done (Phase 5) |
| `src/handwrite_ai/ocr/gemini_engine.py` | Whole-page Gemini Vision extractor (`google-genai` Interactions API, structured JSON + diagram boxes). | Done (v2 Upgrade) |
| `src/handwrite_ai/segmentation.py` | Vertical-border suppression, horizontal projection, valley splitting, numbered debug overlays. | Done (Phase 5 & photo upgrade) |
| `src/handwrite_ai/layout.py` | Separates reading-order text lines vs. color diagram crops + visual heading/bullet cues. | Done (Phase 10) |
| `src/handwrite_ai/structure.py` | Classifies headlines, subheadings, bullets, numbered lists, paragraphs, and diagrams. | Done (Phase 11) |
| `src/handwrite_ai/postprocessing.py` | Whitespace cleanup and multi-line joining. | Done (Phase 5) |
| `src/handwrite_ai/pipeline.py` | Orchestrates crop → preprocessing → layout → OCR → structured blocks + diagrams. | Done (Phase 11) |
| `src/handwrite_ai/exporters.py` | Plain & structured TXT, DOCX, PDF (with inline diagrams & page breaks), Markdown, and ZIP bundle. | Done (Phase 11 & 13) |
| `src/handwrite_ai/pdf_loader.py` | Pure-wheel multi-page PDF renderer (`pypdfium2`) converting PDF pages to RGB images. | Done (Phase 13) |
| `app/streamlit_app.py` | Interactive v2 UI: images + multi-page PDFs, Gemini Vision / Offline TrOCR, block editor, rich exports & Streamlit Secrets support. | Done (Phase 12 & 13) |
| `scripts/download_iam_subset.py` | Streams reproducible real subset from `Teklia/IAM-line`. | Done (Phase 2) |
| `scripts/explore_dataset.py` | Prints descriptive statistics for any manifest CSV. | Done (Phase 2) |
| `scripts/preview_preprocessing.py` | Saves stacked Original vs. Grayscale vs. Binarized previews. | Done (Phase 3) |
| `scripts/evaluate.py` | Runs reproducible CLI benchmarks (raw & punct-normalized CER/WER + latency). | Done (Phase 4–5) |

## Key Design Decisions

1. **Separation of concerns:** Core CV/ML logic lives in `src/handwrite_ai/`; the UI (`app/`) is a thin wrapper calling it.
2. **Swappable OCR engines:** `BaseOCREngine` lets EasyOCR and TrOCR be evaluated identically on the same inputs.
3. **Lightweight CI:** Heavy ML/UI libraries (`easyocr`, `transformers`, `streamlit`, `datasets`) use lazy imports and separate requirements files so GitHub Actions CI runs quickly.
4. **Honest evaluation:** Every metric in `docs/evaluation_report.md` comes from a real run, with explicit data-leakage disclosures and real failure cases.
