# HandWrite AI

An AI-powered Python application that converts **English handwritten notes** (blank or lined paper, with headings, lists, and diagrams) into formatted, editable digital documents (**DOCX**, **PDF**, **Markdown**, **TXT**, and **ZIP bundles**).

> **Two Modes in One App:**
> - **Gemini Vision Mode (Whole Page — Best Accuracy):** Reads the full page at once using the `google-genai` Interactions API (`gemini-helium`) — handles cursive handwriting, numbers, math/punctuation signs, skips crossed-out text, classifies headings/lists, and extracts full-color diagram bounding boxes. *(Requires your own `GEMINI_API_KEY`.)*
> - **Offline Local Mode (Free / No API Key):** Runs locally on CPU using OpenCV preprocessing (4-point page crop, ruled-line removal, border-sliver cleanup, valley-splitting segmentation, diagram detection) + **TrOCR** (`microsoft/trocr-small-handwritten` / `base`) or **EasyOCR** baseline.

---

## Project Journey: What We Built & Learned

1. **Repository & Engineering Setup (Phase 1):** Clean `src/` package layout, YAML config loader, `pytest` suite, Ruff linting/formatting, MIT License, and GitHub Actions CI.
2. **Real Data Exploration (Phase 2):** Streamed 50 real test lines from `Teklia/IAM-line`, inspected actual handwriting images, and discovered IAM's tokenized punctuation spacing (`it 's a start .`), wide aspect ratios (~15:1), and tight left-edge crops.
3. **Image Preprocessing (Phase 3):** EXIF rotation fix, grayscale conversion, edge-preserving bilateral denoising, CLAHE contrast enhancement, skew estimation/deskewing, padding before rotation, and adaptive thresholding.
4. **Honest Evaluation Framework (Phase 4):** Built exact Levenshtein **CER** and **WER** metrics (reporting both raw and punctuation-normalized scores), latency tracking, and our **EasyOCR** baseline.
5. **Line Segmentation & TrOCR (Phase 5):** Built `BaseOCREngine`, horizontal-projection segmentation with debug overlays, and batched **TrOCR-small** inference — cutting IAM CER by **~7–8×** over EasyOCR while running *faster* on CPU.
6. **Document Exporters (Phase 6):** Pure-Python in-memory exporters for UTF-8 **TXT**, **DOCX** (`python-docx`), and **PDF** (`reportlab` with XML escaping).
7. **Interactive Web App (Phase 7):** Built `app/streamlit_app.py` with cached model loading (`@st.cache_resource`), session state, side-by-side preview/editing, and instant downloads.
8. **Real-World Phone-Photo Stress Test (Phase 8):** Tested on 3 real unseen K-Means study-note photos on a dark desk with cables and a diagram. Discovered that vertical paper edges broke naive line projection, then added **4-point perspective page cropping**, **vertical-border suppression**, and **valley splitting** (`3` merged garbage boxes → `11 / 12 / 22` lines).
9. **Blank + Lined Paper Preprocessing (Phase 9):** Added stroke-preserving **horizontal ruled-line removal** (requires `>= 3` parallel lines so single underlined headings stay intact) and tall **edge border-sliver removal**. Verified `0/50` false crops and `0/50` false line removals on IAM.
10. **Layout Separation: Text vs. Diagrams (Phase 10):** Built `layout.py` to detect geometric diagrams (like the colored `K=2` scatter plot), crop them from the **original full-color image**, and mask them out before OCR. Later hardened with **straight-stroke verification** so merged cursive paragraphs are not falsely flagged as diagrams.
11. **Structured Formatting & Rich Exports (Phase 11):** Added `DocumentBlock` (`heading`, `subheading`, `bullet`, `numbered`, `paragraph`, `diagram`) combining visual cues (underline, bullet dots, line height) with text patterns (`Q]`, `# `, `Step N:`, `1)`, `•`). Upgraded exports to real Word/PDF headings, lists, inline color diagrams, **Markdown**, and **ZIP bundles** (all formats + standalone diagram PNGs).
12. **Single-Page v2 Studio + Gemini Vision Upgrade (Phase 12+):** Upgraded Streamlit with *Layout Overlay*, *Diagrams*, *Preprocessed*, and *Original* tabs, per-block **type + text editor**, diagram keep/rename controls, and **Gemini Vision whole-page extraction** alongside Offline TrOCR.
13. **Multi-Page PDF Upload & Conversion (Phase 13):** Added `pdf_loader.py` (`pypdfium2`, zero external Poppler install needed), page-range selector (`Start` / `End`), live progress bar, `page_break` blocks across DOCX/PDF/MD/TXT/ZIP, and `st.secrets` support for safe Streamlit Community Cloud deployment.

---

## Real Measured Results (No Fabricated Metrics)

### 1. Public Benchmark (`Teklia/IAM-line`, `test` split, 50 lines, CPU)

| Engine / Model | Preprocessing | Raw CER | Raw WER | Punct-Norm CER | Punct-Norm WER | Avg Time / Line |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `easyocr(en,cpu)` | `none` | `43.62%` | `97.74%` | `43.76%` | `110.28%` | `0.89 s` *(steady-state)* |
| `trocr-small-handwritten` | `none` | `6.16%` | `19.86%` | `5.73%` | `20.56%` | `0.625 s` |
| `trocr-small-handwritten` | `gray` | `6.78%` | `20.03%` | `6.41%` | `20.13%` | `0.616 s` |
| `trocr-small-handwritten` | **`binary`** | **`5.18%`** | **`17.77%`** | **`4.72%`** | **`16.92%`** | **`0.611 s`** |

> **Data-Leakage Disclosure:** Pretrained TrOCR weights were fine-tuned on the IAM Handwriting Database. These scores provide an apples-to-apples comparison between EasyOCR, TrOCR, and preprocessing modes on IAM—not a guarantee of identical accuracy on unseen phone photos. See [docs/evaluation_report.md](docs/evaluation_report.md).

### 2. Unseen Real-World Phone Photos (3 K-Means Study-Note Photos, Offline Mode)

| Photo | Before Page Crop | After Fix (Offline) | Diagrams Detected |
| :--- | :---: | :---: | :---: |
| `WA0002.jpg` (text + `K=2` color plot) | `3` merged boxes | `13` text lines (`5.26 s`) | **`1`** (`580 × 165`, full color) |
| `WA0003.jpg` (text + crossed-out line) | `3` merged boxes | `9` text lines (`5.50 s`) | `0` |
| `WA0004.jpg` (dense cursive page) | `3` merged boxes | `25` text lines (`9.02 s`) | `0` |

*Qualitative note: Gemini Vision mode was tested interactively via Google AI Studio API key and handled cursive handwriting, symbols, formatting, and diagrams noticeably more accurately than offline `trocr-small-handwritten` (no formal WER score recorded yet until ground-truth manifests for personal notes are finalized).*

---

## Project Structure

```text
HandWrite-AI/
├── .github/workflows/ci.yml              # Automated Ruff & pytest CI
├── app/
│   ├── __init__.py
│   └── streamlit_app.py                  # Interactive Streamlit web app
├── configs/
│   ├── default.yaml                      # Central YAML configuration
│   └── personal_manifest_template.csv    # Template for unseen photo tests
├── data/                                 # Local datasets & private photos (git-ignored)
├── docs/
│   ├── architecture.md                   # System design & module responsibilities
│   ├── concepts.md                       # Beginner-friendly AI/ML & OCR glossary
│   ├── dataset_guide.md                  # IAM stats, licenses & photo test guide
│   └── evaluation_report.md              # Real benchmarks & failure analysis
├── notebooks/
│   └── 01_dataset_exploration.ipynb      # Visual IAM subset exploration
├── outputs/                              # Previews & eval JSONs (git-ignored)
├── scripts/
│   ├── download_iam_subset.py            # Streams reproducible Teklia/IAM-line subset
│   ├── explore_dataset.py                # Prints manifest summary statistics
│   ├── preview_preprocessing.py          # Saves before/after preprocessing strips
│   └── evaluate.py                       # Benchmarks OCR engines (CER/WER/latency)
├── src/handwrite_ai/
│   ├── config.py                         # YAML config loader & validator
│   ├── data_utils.py                     # Manifest CSV & stats utilities
│   ├── preprocessing.py                  # EXIF, crop, ruled-line removal, deskew, binary
│   ├── segmentation.py                   # Border suppression, projection, valley split
│   ├── layout.py                         # Text vs. diagram separation + visual cues
│   ├── structure.py                      # DocumentBlock model (H1/H2/bullet/num/fig)
│   ├── postprocessing.py                 # Whitespace cleanup & line joining
│   ├── pipeline.py                       # End-to-end offline orchestration pipeline
│   ├── pdf_loader.py                     # Multi-page PDF renderer (pypdfium2)
│   ├── evaluation.py                     # Levenshtein, CER, WER & IAM normalization
│   ├── exporters.py                      # TXT, DOCX, PDF, Markdown & ZIP exporters
│   └── ocr/
│       ├── base.py                       # Shared BaseOCREngine interface
│       ├── easyocr_engine.py             # EasyOCR baseline wrapper
│       ├── trocr_engine.py               # TrOCR Transformer wrapper (batched)
│       └── gemini_engine.py              # Gemini Vision structured extractor
├── tests/                                # 68 pytest unit & smoke tests
├── .env.example                          # Safe API key template (never commit .env!)
├── .gitignore
├── LICENSE                               # MIT License
├── pyproject.toml                        # Packaging, Ruff & pytest config
├── requirements.txt                      # Core runtime dependencies
├── requirements-dev.txt                  # Lint & test deps (CI)
├── requirements-data.txt                 # Optional dataset exploration deps
├── requirements-ocr.txt                  # Optional EasyOCR, TrOCR & google-genai deps
└── requirements-app.txt                  # Optional Streamlit web UI deps
```

---

## Quick Start (How Anyone Can Run This Project)

### 1. Clone and set up a virtual environment

```bash
git clone https://github.com/jayantbhandari1/HandWrite-AI.git
cd HandWrite-AI
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install dependencies

```bash
# Core + dev tools (fast; same as CI)
pip install -r requirements-dev.txt
pip install --no-deps -e .

# CPU PyTorch + OCR engines + Gemini SDK + Streamlit UI
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt
```

### 3. API Key Safety (for Gemini Vision Mode)

> **Never commit your real API key to GitHub!**  
> Each user should provide their own key (from [Google AI Studio](https://aistudio.google.com/apikey)) in one of two safe ways:
> 1. **Paste it into the Streamlit sidebar** (`Gemini API Key` password box — kept in memory only), **OR**
> 2. **Set an environment variable** before launching:
>    - PowerShell: `$env:GEMINI_API_KEY="YOUR_KEY"`
>    - macOS/Linux: `export GEMINI_API_KEY="YOUR_KEY"`
>
> *(Or skip the key entirely and select **TrOCR Small (Offline CPU)** in the sidebar!)*

### 4. Launch the app

```bash
streamlit run app/streamlit_app.py
```

### 5. Run checks & benchmarks

```bash
ruff check .
ruff format --check .
pytest
python scripts/evaluate.py --engine trocr --model-name microsoft/trocr-small-handwritten --preprocessing binary
```

---

## Roadmap

- [x] **Phases 1–8 (v1):** Repo standards, IAM exploration, preprocessing, CER/WER eval, EasyOCR vs. TrOCR, exporters, Streamlit UI, real-photo testing
- [x] **Phases 9–12 (v2):** Blank + lined paper support, diagram extraction, structured H1/H2/bullet/numbered formatting, rich DOCX/PDF/MD/ZIP exports, block editor
- [x] **Gemini Vision Upgrade + Offline Diagram Fix:** Whole-page `google-genai` extractor + straight-stroke false-diagram fix
- [x] **Phase 13:** Multi-page PDF upload & conversion (`pypdfium2`, page breaks, progress bar, Streamlit Secrets support)
- [ ] **Future (Optional):** Colab/Kaggle GPU fine-tuning notebook for custom TrOCR weights

---

## Documentation

- [Beginner Concepts & Glossary](docs/concepts.md)
- [System Architecture](docs/architecture.md)
- [Dataset Guide & Real Stats](docs/dataset_guide.md)
- [Evaluation Report](docs/evaluation_report.md)

## License

This project is licensed under the [MIT License](LICENSE).
