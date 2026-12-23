# HandWrite AI — Beginner Concepts & Glossary

This guide explains the key software engineering and AI/ML concepts used in **HandWrite AI** in plain language. It grows with each development phase.

---

## Phase 1: Software & Repository Concepts

### Virtual Environment (`.venv`)
An isolated Python folder for this project only. Packages installed inside `.venv` will not clash with other projects on your computer.

### `src/` Layout
Placing our Python package inside `src/handwrite_ai/` (instead of the repo root) prevents accidental imports of local files and makes sure tests test the *installed* package cleanly—just like real users will.

### Editable Install (`pip install -e .`)
Installs our package into `.venv` as a live link to `src/handwrite_ai/`. When you edit code in `src/`, Python picks up the changes immediately without reinstalling.

### `.gitignore`
A list of files/folders Git should ignore—such as `.venv/`, downloaded datasets (`data/raw/*`), large model weights (`*.pt`, `*.bin`), and secrets (`.env`). This keeps the repository fast, clean, and safe.

### Linting & Formatting (`Ruff`)
- **Linter (`ruff check`):** Automatically spots bugs, unused imports, and risky patterns.
- **Formatter (`ruff format`):** Keeps indentation, quotes, and line lengths consistent across every file.

### Continuous Integration (CI / GitHub Actions)
A robot defined in `.github/workflows/ci.yml` that runs automatically on GitHub whenever code is pushed. It installs the project, runs Ruff, and runs `pytest` so broken code is caught right away.

---

## Core AI/ML & OCR Concepts (Preview for Upcoming Phases)

### OCR vs. HTR
- **OCR (Optical Character Recognition):** Converting images of *printed* text into machine-readable text.
- **HTR (Handwritten Text Recognition):** The harder version focused on *handwritten* text, where shapes, slant, spacing, and pen thickness vary from person to person.

### Preprocessing
Cleaning an image *before* handing it to the model—for example fixing sideways phone photos, converting to grayscale, removing noise, or straightening tilted pages (*deskewing*).

### Line Segmentation
Splitting a full page of handwritten notes into individual horizontal strips (one line of text per image). This is essential for models like **TrOCR**, which are designed to read **one line at a time**.

### TrOCR (Transformer-based OCR)
A deep learning model from Microsoft that combines two parts:
1. **Vision Encoder (ViT):** Looks at small patches of the line image to understand visual strokes.
2. **Text Decoder:** Writes out the matching text one token (sub-word/character) at a time.

### CER & WER (How We Measure Accuracy)
- **CER (Character Error Rate):** The fraction of character edits (insertions, deletions, substitutions) needed to fix a prediction so it matches the true text. Lower is better (`0.0` = perfect).
- **WER (Word Error Rate):** The same idea counted by whole words instead of characters. Lower is better.

### Data Leakage (Why Unseen Tests Matter)
If a model was trained on a dataset (for example, `microsoft/trocr-base-handwritten` used the IAM dataset), testing it *only* on that same dataset can make it look more accurate than it really is on brand-new photos. Always evaluate on unseen real-world data too.

---

## Phase 2: Dataset & Data Quality Concepts

### Ground Truth
The verified, human-written correct text matching an image. Without ground truth, we cannot calculate honest error rates like CER or WER.

### Dataset Manifest (`manifest.csv`)
A simple table linking each image file (`image_path`) to its ground-truth text (`text`) and metadata (`dataset`, `split`, `width`, `height`). Using a consistent manifest format lets every evaluation script work across multiple datasets cleanly.

### Train / Validation / Test Splits
- **Train:** Used to teach a model (if fine-tuning).
- **Validation:** Used to pick settings or compare model choices.
- **Test:** Held out until evaluation so scores reflect performance on unseen examples.

### Aspect Ratio
`width / height`. Handwritten text lines are usually wide and short (for example, 10× wider than they are tall). Checking aspect ratios prevents accidentally squishing text when resizing images for a model.

### Streaming Datasets
Downloading only a small number of rows (e.g., 50 lines) over the internet as needed, instead of downloading gigabytes of data up front.

### Out-of-Domain Evaluation
Testing a model on data that looks different from what it was trained on—for example, testing a model trained on clean scanned IAM forms against real smartphone photos of lined notebook paper.

---

## Phase 3: Image Preprocessing Concepts

### EXIF Orientation Fix
Smartphones often save photos sideways in raw pixels and store a hidden rotation note (*EXIF tag*) so gallery apps show them upright. Libraries like OpenCV ignore that tag, so `ImageOps.exif_transpose()` rotates the pixels properly first.

### Bilateral Filter (Denoising)
A smart blur that smooths out flat noisy areas (like paper grain) while **keeping sharp edges** (like pen strokes). Plain Gaussian blur smudges ink lines, which can make thin handwriting harder to read.

### CLAHE (Contrast Limited Adaptive Histogram Equalization)
Enhances contrast separately inside small tiles of the image rather than globally. That rescues faint ink sitting in a phone shadow without turning the rest of the page overly dark or washed out.

### Deskewing
Measuring the slight tilt angle of handwritten text lines and rotating the image back toward horizontal. Even a small 3–6° tilt can hurt line segmentation and OCR accuracy.

### Adaptive Thresholding (Binarization)
Turns grayscale pixels into pure black (`0`) or pure white (`255`) using a local cutoff per region. Great for clean scans and classical OCR, though neural models like **TrOCR** sometimes perform better on soft grayscale images—so we keep binarization configurable and benchmark both!

### Border Padding
Adding a thin white margin around text images. Based on our Phase 2 inspection of real IAM lines, tight crops can graze the edges of the first or last letter; padding gives models safe breathing room.

---

## Phase 4: Evaluation & Baseline OCR Concepts

### Levenshtein Edit Distance
The minimum number of single-step edits (insert a character, delete a character, or swap one character for another) needed to change the predicted text into the true text.

### Corpus vs. Mean CER / WER
- **Corpus CER/WER:** Adds up *all* edits across the whole dataset and divides by *all* reference characters/words. Long lines count proportionally more than tiny 2-word lines.
- **Mean CER/WER:** Computes the error rate of each line separately, then averages them.

### Why We Report Both Raw and Punctuation-Normalized Metrics
IAM ground-truth labels insert spaces before punctuation (e.g., `it 's a start .`). Raw metrics measure exact string matching against the file; punctuation-normalized metrics avoid punishing an OCR engine for natural punctuation formatting. Showing **both** keeps reporting transparent.

### Abstract Base Class (`BaseOCREngine`)
A contract defining the methods every OCR engine must provide (`name`, `predict_line`). This makes it effortless to swap `EasyOCREngine`, `TrOCREngine`, or `TesseractEngine` into the exact same evaluation script for fair apples-to-apples comparisons.

### Lazy Imports
Importing heavy ML libraries (like `easyocr` or `torch`) *inside* a method only when actually needed. That keeps unit tests and GitHub Actions CI lightweight and fast.

---

## Phase 5: Line Segmentation & TrOCR Concepts

### Horizontal Projection Profile
Counting how many dark ink pixels sit on each horizontal row of a page. Text lines show up as high-ink bands separated by empty white gaps, letting us slice a full page into single-line strips.

### Why We Segment on Binary Mask But Crop Grayscale
Otsu thresholding makes it easy to spot where ink rows are, but we crop the *original grayscale* pixels for TrOCR so smooth stroke shading isn't destroyed.

### Vision Encoder-Decoder (TrOCR)
TrOCR connects a **Vision Transformer (ViT)** encoder (reads patches of the line image) to a **Transformer text decoder** (writes text token-by-token). Because it is trained on English handwriting lines, it reads cursive much more accurately than scene-text OCR like EasyOCR.

### `torch.inference_mode()`
A PyTorch context manager that turns off gradient tracking during prediction, making inference faster and using less RAM on CPU.

### Model Warm-up / Load Timing
Downloading and loading neural network weights happens once when the app starts. Loading the model *before* timing inference ensures our latency metrics measure actual per-line reading speed rather than one-time download time.

---

## Phase 6: Document Export Concepts

### In-Memory Bytes (`io.BytesIO`)
Instead of cluttering disk with temporary files every time a user clicks "Download", exporters build `.txt`, `.docx`, and `.pdf` data directly in memory as `bytes`. Web frameworks like Streamlit stream those bytes straight to the browser.

### XML Escaping in PDF Generation
Libraries like ReportLab treat text inside `Paragraph(...)` like tiny XML markup (e.g., `<b>bold</b>`). If a handwritten math note contains `<`, `>`, or `&`, unescaped characters would crash PDF generation. Calling `xml.sax.saxutils.escape()` keeps arbitrary text safe.

### DOCX Is Actually a ZIP File
Under the hood, a `.docx` file is a compressed archive containing XML documents—which is why valid `.docx` bytes always begin with `PK` (the ZIP file signature).

---

## Phase 7: Web App (Streamlit) Concepts

### `@st.cache_resource`
Streamlit re-runs your Python script from top to bottom every time a user clicks a button or edits a text box. Decorating `load_ocr_engine()` with `@st.cache_resource` keeps the heavy ML model loaded in RAM so it only loads **once**.

### `st.session_state`
A per-user memory dictionary that survives reruns. Storing the pipeline result and edited text in `st.session_state` lets users fix typos and click **Download PDF** without accidentally re-running OCR from scratch.

### Human-in-the-Loop Editing
No OCR/HTR model is 100% perfect on messy handwriting. Showing the original image right beside an editable text box lets a person catch rare mistakes in seconds before exporting.

---

## Phase 8: Real-World Photo & Portfolio Concepts

### Perspective Warp (4-Point Page Crop)
Phone photos taken slightly at an angle turn a rectangular sheet of paper into a trapezoid and include dark desk edges or cables. Finding the largest bright 4-corner contour and applying `cv2.getPerspectiveTransform()` + `cv2.warpPerspective()` flattens the paper into a clean top-down scan.

### Connected-Component Border Suppression
Even a thin vertical sliver of dark paper border running down the left or right edge puts ink on *every* row of the horizontal projection, merging all lines into one giant box. Finding tall, narrow connected components (`cv2.connectedComponentsWithStats`) and erasing them from the detection mask prevents false merging.

### Valley Splitting
When two tightly spaced cursive lines touch through one descender/ascender (`g`, `y`, `l`, `h`), their combined band becomes roughly twice as tall as a typical line. Searching that tall band for its lowest-ink horizontal row (*valley*) splits it back into separate lines.

### Why Honest Failure Analysis Matters
Showing real limitations (e.g., short lines, diagrams, crossed-out text, and IAM data-leakage disclosures) builds more credibility in an AI/ML portfolio than cherry-picked screenshots or unverified accuracy claims.

---

## Phase 9: Lined & Blank Page Preprocessing Concepts

### Morphological Horizontal Opening (Ruled-Line Detection)
Sliding a very wide, 1-pixel-tall bar (`width × 1`) across the page finds *only* long straight horizontal lines—filtering out curved letters completely. We require **at least 3** parallel full-width lines before removing them so a **single underlined heading** stays intact!

### Stroke-Preserving Repair
When handwriting crosses over a notebook line (like the bottom of `g` or `y`), simply painting the whole line white cuts letters in half. Checking for real ink directly above/below each line pixel lets us keep the crossing pen stroke connected while erasing the empty ruled line between words.

### Edge Border Slivers
Thin strips of dark paper edge remaining along the outer 3.5% margin of a cropped photo can trick TrOCR into emitting phantom leading `"`, `I`, or `#` symbols. Checking connected components by height (`≥ 12%` of page height) removes only those edge slivers while keeping short real letters safe.

---

## Phase 10: Layout Separation (Text vs. Diagrams) Concepts

### Why Separate Diagrams *Before* OCR?
Single-line models like TrOCR try to read *everything* as English words—so feeding a scatter plot or flowchart produces nonsense text. Masking out detected diagram regions before line segmentation lets TrOCR focus purely on words while preserving diagrams cleanly.

### Cropping Diagrams from the Original Color Image
Even when OCR uses a high-contrast black-and-white copy of the page, diagrams (like your red/blue **K=2** clusters) look much better in full color. Keeping both arrays aligned lets us crop every `FIG` straight from the original color photo.

### Geometric Seed Detection
Handwritten letters are small (~1–3% of page height), whereas graph axes, flowchart boxes, and diagrams are tall (`≥ 6.5%` of page height). Finding tall connected components, merging nearby boxes, and expanding across their horizontal band groups both axes + colored dots + `K=2` arrow into one clean figure crop.

---

## Phase 11: Structured Formatting & Rich Export Concepts

### Intermediate Document Model (`DocumentBlock`)
Instead of gluing OCR output into one flat string, we represent a page as a list of typed blocks (`heading`, `subheading`, `bullet`, `numbered`, `paragraph`, `diagram`). The same block list can then render cleanly into **DOCX**, **PDF**, **Markdown**, **TXT**, or a **ZIP bundle** with diagram PNGs!

### Combining Visual Cues + Text Patterns
Handwriting OCR sometimes drops small dots (`•`) or turns `#` into noise. Using *both* visual layout cues (underline beneath text, small dot at left edge, tall opening line) *and* text patterns (`Q]`, `Step 5:`, `1)`, `- `) produces far cleaner formatting than text rules alone.

---

## Whole-Page Vision AI (Gemini Vision) & Better Offline Filtering

### Why Whole-Page Vision Models Beat Line-Slicing
A Vision-Language Model (like **Gemini**) looks at the **entire page image at once** instead of fragile cropped strips. It uses surrounding context to read cursive handwriting, numbers, formulas (`K=2`, `→`, `=`), skip crossed-out words, detect headings/bullets/numbering, and return normalized `[ymin, xmin, ymax, xmax]` diagram boxes (`0–1000`).

### Why Straight-Stroke Verification Fixes False Diagrams (Offline Mode)
Connected cursive paragraphs can merge vertically into tall blobs—fooling naive height-only detectors into treating a whole paragraph as a diagram. Requiring genuine straight vertical/horizontal graphic strokes (`cv2.morphologyEx` with `(1, H)` / `(W, 1)` kernels) keeps real graph axes/flowcharts while rejecting merged cursive paragraphs.

---

## Phase 13: Multi-Page PDF & Deployment Concepts

### Rendering PDFs with `pypdfium2`
A scanned or photographed handwritten PDF stores pages as embedded images or vector drawings. `pypdfium2` renders each page into an RGB NumPy array right inside Python (no external Poppler install needed on Windows), letting us reuse our exact single-page pipeline for every page!

### Streamlit Secrets (`st.secrets`)
When deploying a Streamlit app online (e.g., Streamlit Community Cloud), you store sensitive keys like `GEMINI_API_KEY` inside the platform's private Secrets vault—never inside GitHub. Code reads `os.environ` locally and falls back to `st.secrets` in the cloud.
