# HandWrite AI — Evaluation Report

All metrics below are computed from **real, reproducible runs** against real labeled datasets using `scripts/evaluate.py`. No synthetic or fabricated numbers are used.

---

## Hardware & Environment

- **OS:** Windows (`Windows-10-10.0.26300-SP0`)
- **Python:** `3.11.9`
- **CPU:** `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` (CPU-only; no CUDA GPU detected)
- **Dataset:** `Teklia/IAM-line` (`test` split, first 50 samples, `data/raw/iam_subset/manifest.csv`)

> [!IMPORTANT]
> **Data-Leakage Disclosure:** Pretrained models `microsoft/trocr-small-handwritten` and `microsoft/trocr-base-handwritten` were fine-tuned on the **IAM Handwriting Database**. Scores on IAM show controlled apples-to-apples comparisons against EasyOCR and across preprocessing modes—they do **not** guarantee identical accuracy on unseen smartphone photos of lined notebook paper. Evaluating on an unseen personal photo set remains essential.

---

## Results Summary (`Teklia/IAM-line`, `test` split, 50 lines, CPU)

| Run Date (UTC) | Engine / Model | Preprocessing | Raw CER | Raw WER | Punct-Norm CER | Punct-Norm WER | Avg Time / Line | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-22 | `easyocr(en,cpu)` | `none` | `43.62%` | `97.74%` | `43.76%` | `110.28%` | `0.89 s` *(lines 2–50)* | Line 1 took `27.84 s` (initial lazy weight download/load); `71.66 s` total incl. line 1. |
| 2026-12-22 | `trocr(microsoft/trocr-small-handwritten,cpu)` | `none` | `6.16%` | `19.86%` | `5.73%` | `20.56%` | `0.625 s` | Model load excluded via `engine.load()`; `31.24 s` total inference. |
| 2026-12-22 | `trocr(microsoft/trocr-small-handwritten,cpu)` | `gray` | `6.78%` | `20.03%` | `6.41%` | `20.13%` | `0.616 s` | Slightly worse than `none`; `30.81 s` total inference. |
| 2026-12-22 | `trocr(microsoft/trocr-small-handwritten,cpu)` | **`binary`** | **`5.18%`** | **`17.77%`** | **`4.72%`** | **`16.92%`** | **`0.611 s`** | Tuned adaptive threshold (`c=18`) gave the best IAM result; `30.53 s` total inference. |

### Why Did `binary` Beat `gray` Here?
Earlier we hypothesized grayscale would beat binarized input for TrOCR—and **real measurement proved otherwise on this 50-line IAM subset**:
- Our `gray` pipeline ran CLAHE contrast enhancement, which slightly amplified background paper grain on already-clean IAM scans (`6.16% → 6.78%` raw CER).
- Our `binary` pipeline (adaptive Gaussian threshold with `block_size=31, c=18`, tuned in Phase 3) stripped that background noise cleanly while preserving ink strokes (`6.16% → 5.18%` raw CER, `19.86% → 17.77%` raw WER).
- **Important caveat:** 50 lines from IAM is still a small in-domain sample—in the web app (Phase 7) we will let users toggle preprocessing modes and verify on unseen phone photos too!

---

## Side-by-Side Error & Failure Analysis

Raw JSON outputs saved locally under `outputs/evaluations/` (git-ignored):
- `outputs/evaluations/easyocr_iam50_none.json`
- `outputs/evaluations/trocr_small_iam50_none.json`
- `outputs/evaluations/trocr_small_iam50_gray.json`
- `outputs/evaluations/trocr_small_iam50_binary.json`

### Comparing Hardest Cases (Punctuation-Normalized)

1. **`test_0014.png`** — REF: `" McNamara's Band , " " Greensleeves " and " English Rose . "`
   - **EasyOCR (`none`):** `Mz Nawafa 2 S bovjd , 11 1 / 6eem} leeves 21 Gq el )) Eng Esl Ao Se_` (CER `81.13%`)
   - **TrOCR-small (`binary`):** `" He Namara's bond , " " Greeyskeers " and " English base . "` (CER `20.75%`)
   - *Takeaway:* TrOCR preserves word boundaries and punctuation dramatically better, though rare proper nouns (`McNamara`, `Greensleeves`) remain challenging.

2. **`test_0034.png`** — REF: `vision .`
   - **EasyOCR (`none`):** `usko4` (CER `71.43%`)
   - **TrOCR-small (`none`):** `usjoy` (CER `71.43%`)
   - **TrOCR-small (`gray`):** `vistor` (CER `42.86%`)
   - **TrOCR-small (`binary`):** `indoor` (CER `71.43%`)
   - *Takeaway:* Isolated single-word lines give the text decoder almost no surrounding sentence context, so both engines struggle when handwriting is ambiguous.

3. **`test_0013.png`** — REF: `( B B C , 10.15 ) .`
   - **EasyOCR (`none`):** `Cbe € 1 0 . (S` (CER `73.33%`)
   - **TrOCR-small (`binary`):** `CBBE , 10. 15 ) .` (CER `33.33%`)
   - *Takeaway:* Unusual spaced abbreviations/punctuation (`( B B C ,`) remain tough across all approaches.

### Why `trocr-small-handwritten` Is Great on CPU
- **~7×–8× lower CER** than EasyOCR on the exact same 50 handwritten IAM lines (`43.62%` → `5.18%` with `binary`).
- **Faster on CPU** than EasyOCR (`0.61 s/line` vs. `0.89 s/line` steady-state).
- `trocr-base-handwritten` can still be selected anytime via `--model-name microsoft/trocr-base-handwritten` for future comparison or GPU runs.

---

## Real-World Phone Photo Testing (3 Unseen K-Means Study-Note Photos)

We tested the full pipeline on **3 real, unseen WhatsApp smartphone photos** (`IMG-20261127-WA0002.jpg`, `WA0003.jpg`, `WA0004.jpg` — neat cursive K-Means notes on A4 paper photographed on a dark desk with cables and a scatter-plot diagram). Because these are only 3 photos (and contain diagrams/crossed-out words), this is a **qualitative real-world stress test** rather than a large statistical CER/WER benchmark.

### Before vs. After Real-World Fixes (`trocr-small-handwritten`, `binary`)

| Photo | Before Page Crop | After Page Crop + Border Suppression + Valley Split | Sample Recognized Lines (After Fix) |
| :--- | :---: | :---: | :--- |
| `WA0002.jpg` | `3` merged boxes (unreadable) | `11` lines (`5.26 s`) | `"helps identify hidden patterns and groups in data ."`, `"useful in customer segmentation and data analysis"` |
| `WA0003.jpg` | `3` merged boxes (unreadable) | `12` lines (`5.50 s`) | `"Results depend on the initial selection of centroids ."`, `"Different initial centroids may produce different result"` |
| `WA0004.jpg` | `3` merged boxes (unreadable) | `22` lines (`9.02 s`) | `"K-means is an unsupervised machine learning algorithm used"`, `"for clustering data into different groups ."`, `"It divides a dataset into K number of clusters , based on the"` |

### Segmentation Comparison on `WA0003.jpg` (Visual Inspection)
- **EasyOCR CRAFT word detector (grouped into lines) → TrOCR-small:** `16` boxes, but split single words (`Document`, `news`) and overlapped stacked cursive lines—producing noisier recognition than horizontal projection.
- **OpenCV horizontal projection + page crop + valley splitting → TrOCR-small:** Clean, non-overlapping horizontal line alignment that kept words together.

### Remaining Real-World Limitations (Honest Failure Cases)
1. **Short indented lines can be skipped:** Short lines (e.g., `create.`, `be created.`, `formula.`) have lower total row ink than full-width lines and can fall below `projection_threshold_ratio = 0.08`.
2. **Residual sheet-edge slivers:** Very thin border remnants near the left/right edges can cause phantom leading punctuation (`"`, `I`, `#`).
3. **Diagrams & crossed-out words:** Hand-drawn scatter plots (`WA0002.jpg`) and crossed-out text (`4) Sensitive to`) are not automatically excluded—this is why the Streamlit UI includes side-by-side human-in-the-loop editing.
4. **Domain shift:** Unseen cursive handwriting in phone photos is harder than clean scanned IAM lines, reinforcing why IAM numbers must not be presented as real-world phone-photo accuracy.
