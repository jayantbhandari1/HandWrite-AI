# HandWrite AI — Dataset Guide

This guide documents the real datasets used in **HandWrite AI**, their licenses, data-leakage caveats, and how to prepare your own unseen test set of handwritten notes.

---

## 1. Public Benchmark: IAM-line (`Teklia/IAM-line`)

- **Source:** [Hugging Face — `Teklia/IAM-line`](https://huggingface.co/datasets/Teklia/IAM-line)
- **Original Archive:** [IAM Handwriting Database (Version 3.0) on Zenodo](https://zenodo.org/records/4243023) (DOI: `10.5281/zenodo.4243023`)
- **Citation:** U. Marti and H. Bunke, *"The IAM-database: An English Sentence Database for Off-line Handwriting Recognition"*, International Journal on Document Analysis and Recognition, Vol. 5, pp. 39–46, 2002.
- **License:** Non-commercial research use. Because of this, downloaded images are stored under `data/raw/` and **ignored by Git**.
- **Format:** Single-line handwritten English images (`image`, resized to height 128 px preserving aspect ratio) paired with ground-truth text (`text`).
- **Standard splits:** `train` (6,482), `validation` (976), `test` (2,915) — 10,373 lines total.

### Important Data-Leakage Caveat

Pretrained models like `microsoft/trocr-base-handwritten` were fine-tuned on the **IAM Handwriting Database**.  
Therefore:
- Use `iam_subset` for **exploring real handwritten line data**, testing our pipeline, and comparing engines consistently.
- **Never** treat IAM-only scores as proof of real-world phone-photo accuracy. Always report IAM results alongside an unseen test set!

### How to Download the Subset Locally

```powershell
# Install optional data dependencies
pip install -r requirements-data.txt

# Stream 50 real test-split lines into data/raw/iam_subset/
python scripts/download_iam_subset.py --split test --num-samples 50

# Compute and print real descriptive statistics
python scripts/explore_dataset.py --manifest data/raw/iam_subset/manifest.csv
```

### Measured Subset Statistics (`test` split, 50 samples)

Measured using `python scripts/explore_dataset.py --manifest data/raw/iam_subset/manifest.csv`:

| Metric | Measured Value |
| :--- | :--- |
| Total / valid samples | 50 / 50 (0 missing, 0 empty labels, 0 duplicates) |
| Image color mode | Grayscale (`L`) — all 50 images |
| Width (px) | min `348`, median `1894`, max `3500` |
| Height (px) | min `128`, median `128`, max `128` |
| Aspect ratio (W / H) | min `2.72`, median `14.79`, max `27.34` |
| Transcript length (chars) | min `8.0`, median `54.5`, max `93.0` |
| Word count per line | min `2.0`, median `11.0`, max `22.0` |

### Key Observations from Real Images

1. **Tokenized punctuation spacing in IAM transcripts:** Labels include spaces before punctuation and around contractions (for example: `"Bella Bella Marie" ( Parlophone ) ,` and `it 's a good start .`). In **Phase 4 (Evaluation)**, we should carefully document and optionally normalize punctuation spacing so our CER/WER comparisons aren't skewed by formatting differences rather than reading errors.
2. **Tight border cropping:** Some line crops (e.g., `test_0000.png`, `test_0001.png`) sit very close to the left image edge. When building our own line segmenter in Phase 5, adding small horizontal padding around cropped lines will help prevent cutting off the first/last letter.
3. **Wide aspect ratios:** Lines are typically ~15× wider than they are tall (up to 27×). Preprocessing and model pipelines must respect line aspect ratios rather than squishing whole lines blindly.
4. **Grayscale already:** IAM lines are single-channel grayscale (`L`), whereas smartphone photos in the real world will be color (`RGB`/`RGBA`) and often rotated via EXIF tags.

---

## 2. Unseen Real-World Test Set (Your Own Handwritten Notes)

To evaluate **full-page preprocessing, line segmentation, and OCR** honestly on inputs no pretrained model has ever seen, collect 10–20 real photos of handwritten English notes:

1. Create `data/raw/personal_notes/images/` (already git-ignored).
2. Add your photos (`.jpg` or `.png`) — try a realistic mix: neat print, cursive, lined paper, shadows, slight camera tilt.
3. Copy [`configs/personal_manifest_template.csv`](../configs/personal_manifest_template.csv) to `data/raw/personal_notes/manifest.csv`.
4. Replace the example row with your exact manual transcription for each image (keep capitalization and punctuation faithful to what is written).
5. Verify your manifest with:

```powershell
python scripts/explore_dataset.py --manifest data/raw/personal_notes/manifest.csv
```

---

## 3. Additional Real Datasets (Future Option)

- **GNHK (GoodNotes Handwriting Dataset):** Real camera photos of English handwritten notes in natural lighting — great for out-of-domain full-page testing.
- **CVL Database:** Multi-writer cursive/print English documents (check its non-commercial research license before downloading).
