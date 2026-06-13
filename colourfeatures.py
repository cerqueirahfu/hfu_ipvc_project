# Step 7 — Extract colour physics features
# Defines extract_colour_features(), and runs the full batch extraction
# (quality + colour) across finalshoes_df, saving the feature matrix to disk.

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

from preprocessimages import preprocess_image
from qualityfeatures import extract_quality_features


def extract_colour_features(img_bgr: np.ndarray) -> dict:
    """
    Compute five colour-composition metrics on a preprocessed BGR image:
      mean_saturation — mean S channel in HSV (colour vividness)
      colour_entropy  — Shannon entropy of the hue histogram (diversity)
      warm_ratio      — fraction of pixels with warm hues (red/orange/yellow)
      dominant_hue    — hue bin with the highest count (primary colour)
      hue_std         — std dev of the H channel (hue spread / complexity)
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, _ = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    mean_saturation = float(s.mean())

    hue_hist, _    = np.histogram(h.flatten(), bins=180, range=(0, 180))
    hue_hist_p     = hue_hist / (hue_hist.sum() + 1e-9)
    colour_entropy = float(-np.sum(hue_hist_p * np.log2(hue_hist_p + 1e-9)))

    # OpenCV hue [0,179]: warm tones (red/orange/yellow) ≈ [0,30] ∪ [150,179]
    warm_mask    = ((h <= 30) | (h >= 150))
    warm_ratio   = float(warm_mask.mean())
    dominant_hue = float(np.argmax(hue_hist))
    hue_std      = float(h.std())

    return {
        "mean_saturation": mean_saturation,
        "colour_entropy":  colour_entropy,
        "warm_ratio":      warm_ratio,
        "dominant_hue":    dominant_hue,
        "hue_std":         hue_std,
    }


# ── Batch extraction across all images ───────────────────────────────────────
if __name__ == "__main__":
    finalshoes_df = pd.read_csv("finalshoes_with_paths.csv")
    print(f"Loaded {len(finalshoes_df)} rows from 'finalshoes_with_paths.csv'")

    quality_cols = ["sharpness", "brightness", "contrast", "noise_est", "edge_density"]
    colour_cols  = ["mean_saturation", "colour_entropy", "warm_ratio",
                    "dominant_hue", "hue_std"]

    quality_records = []
    colour_records  = []

    for _, row in tqdm(finalshoes_df.iterrows(), total=len(finalshoes_df),
                       desc="Extracting features"):
        img = preprocess_image(row["local_path"])
        if img is None:
            quality_records.append({k: np.nan for k in quality_cols})
            colour_records.append({k: np.nan for k in colour_cols})
        else:
            quality_records.append(extract_quality_features(img))
            colour_records.append(extract_colour_features(img))

    df_quality = pd.DataFrame(quality_records)
    df_colour  = pd.DataFrame(colour_records)

    finalshoes_df = pd.concat(
        [finalshoes_df.reset_index(drop=True), df_quality, df_colour], axis=1
    )
    finalshoes_df = finalshoes_df.dropna(subset=quality_cols).reset_index(drop=True)

    print(f"\nFeature matrix shape: {finalshoes_df.shape}")
    print(finalshoes_df[quality_cols + colour_cols].describe())

    # Persist the full feature matrix for downstream steps
    finalshoes_df.to_csv("finalshoes_with_features.csv", index=False)
    print("\nSaved feature matrix to 'finalshoes_with_features.csv'")
