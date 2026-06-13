# Fashion Image Quality & Product Success Predictor

Can measurable image quality features predict customer ratings for fashion products on Amazon?

**Author:** Juliana Oliveira Cerqueira — B.Sc. International Business Information Systems, HFU
**Supervisor:** Prof. Leonardo Noriega
**Semester:** Summer Semester 2026

---

## Overview

This project investigates whether the *technical quality of a product photo* — sharpness, brightness, contrast, colour vividness, hue composition — is associated with how customers rate the product on Amazon.

The pipeline:

1. Filters the Amazon Fashion dataset to the **Shoes** category and the **top 5 brands** (up to 500 products).
2. Downloads each product image from its Amazon URL.
3. Pre-processes images with CLAHE contrast enhancement and Gaussian denoising.
4. Extracts **10 hand-crafted features** (5 quality + 5 colour) per image.
5. Defines a **binary success label** based on the median rating.
6. Trains and compares **Logistic Regression** and **Random Forest** classifiers.
7. Reports model performance and feature importance.

**Hypothesis:** Higher image quality — measured via sharpness, brightness, and colour composition — is positively associated with customer ratings for fashion products.

---

## Dataset

- **Source file:** `amazonfashionproducts.csv` (Amazon Fashion catalogue)
- **Working subset:** Shoes category, top 5 brands by count, capped at 500 rows
- **Final feature matrix:** 360 products × 19 columns (after dropping rows where image download or feature extraction failed)
- **Target:** `rating` (continuous) → binarised to `success` via median split

> The dataset does **not** include a review-count column, so the success label is rating-only: `rating >= median(rating)`.

---

## Features Extracted

### Image Quality (signal-level)
| Feature | Method | Measures |
|---|---|---|
| `sharpness` | Laplacian variance | Focus / edge crispness |
| `brightness` | Mean V channel (HSV) | Overall exposure |
| `contrast` | Std dev of grayscale | Dynamic range |
| `noise_est` | Mean abs. diff vs. Gaussian blur | High-frequency noise |
| `edge_density` | Canny edge pixel ratio | Structural detail |

### Colour Physics
| Feature | Method | Measures |
|---|---|---|
| `mean_saturation` | Mean S channel (HSV) | Colour vividness |
| `colour_entropy` | Shannon entropy of hue histogram | Colour diversity |
| `warm_ratio` | Fraction of warm hues (red/orange/yellow) | Warm vs. cool tones |
| `dominant_hue` | Peak bin of hue histogram | Primary colour |
| `hue_std` | Std dev of H channel | Hue spread |

---

## Project Structure

```
ipvc_project/
├── amazonfashionproducts.csv      # raw dataset
├── eda.ipynb                      # exploratory data analysis
├── eda_finalshoesWithFeatures.ipynb  # post-extraction inspection + correlation
│
├── featureextraction.py           # Step 3 — download images from URLs
├── displaysamples.py              # Step 4 — show a grid of sample products
├── preprocessimages.py            # Step 5 — CLAHE + Gaussian denoising
├── qualityfeatures.py             # Step 6 — sharpness / brightness / ...
├── colourfeatures.py              # Step 7 — saturation / entropy / hue / batch run
├── successlabel.py                # Step 8 — binary success label
├── traintestsplit.py              # Step 9 — stratified 80/20 split
├── logisticregression.py          # Step 10 — train LR pipeline
├── randomforest.py                # Step 11 — train RF pipeline
├── evaluatemodels.py              # Step 12 — metrics, confusion matrix, ROC
├── featureimportance.py           # Step 13 — coefficient & Gini importance
│
├── images/                        # downloaded product images (auto-created)
│
├── finalshoes_with_paths.csv      # rows that downloaded successfully
├── finalshoes_with_features.csv   # rows with all 10 features extracted
└── finalshoes_labelled.csv        # adds the binary `success` column
```

---

## Setup

**Python:** 3.9 or higher (project tested with 3.12).

```bash
pip install pandas numpy matplotlib seaborn scikit-learn \
            opencv-python-headless requests Pillow tqdm
```

---

## How to Run

Each script writes its output to a CSV that the next step picks up, so the steps can be run independently and re-run without redoing earlier work.

```bash
# 1. Download images and persist URL→path mapping
python featureextraction.py        # writes finalshoes_with_paths.csv + images/

# 2. (Optional) Inspect a sample grid and the preprocessing pipeline
python displaysamples.py
python preprocessimages.py

# 3. Extract all 10 features for every product
python colourfeatures.py           # writes finalshoes_with_features.csv

# 4. Build the binary success label
python successlabel.py             # writes finalshoes_labelled.csv

# 5. Train and evaluate both classifiers
python evaluatemodels.py           # prints metrics, shows confusion matrix + ROC

# 6. Inspect which features drive the predictions
python featureimportance.py
```

The Jupyter notebooks (`eda.ipynb`, `eda_finalshoesWithFeatures.ipynb`) provide an interactive view of the data before and after feature extraction.

---

## Models

| Model | Why |
|---|---|
| **Logistic Regression** | Interpretable baseline — coefficient signs and magnitudes directly show which features push toward "successful". Class-weight balanced. |
| **Random Forest** | Captures non-linear interactions between features; provides Gini-based importance rankings. 200 trees, max depth 10. |

Both are wrapped in a `Pipeline` with `StandardScaler` to keep the workflow symmetric. Train/test split is 80/20, stratified on the success label, with `random_state=42`.

---

## Key Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| `TARGET_SIZE` | 224 × 224 | Standard for visual ML |
| CLAHE `clipLimit` | 2.0 | Moderate enhancement, no artefacts |
| Canny thresholds | 50 / 150 | Standard 1:3 ratio |
| `RATING_THRESHOLD` | median | Data-driven, adapts to distribution |
| `test_size` | 0.2 | Stratified to preserve class balance |
| RF `n_estimators` | 200 | Stable importance estimates |
| `class_weight` | "balanced" | Handles class imbalance |

---

## Limitations

- **Sample size:** 360 products from only 5 brands limits generalisability.
- **Brand bias:** Top brands likely have systematically better product photography, conflating brand strength with image quality.
- **Label simplification:** Median split discards information; a regression on raw ratings would be richer.
- **Unobserved confounders:** Price, brand recognition, and listing age all affect ratings but are not captured here.

---

## Future Work

- Expand to the full shoes dataset, or to other categories from `amazonfashionproducts.csv`.
- Replace hand-crafted features with **CNN embeddings** (e.g. ResNet-50) for a richer image representation.
- Add NLP features from product titles/descriptions for a multimodal predictor.
- Include `price` and `brand` as control variables to isolate the effect of image quality.
