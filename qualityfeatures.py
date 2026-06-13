# Step 6 — Extract image quality features
# Defines extract_quality_features() — used by the batch run in Step 7.

import numpy as np
import pandas as pd
import cv2

from preprocessimages import preprocess_image


def extract_quality_features(img_bgr: np.ndarray) -> dict:
    """
    Compute five signal-level quality metrics on a preprocessed BGR image:
      sharpness    — Laplacian variance (focus / edge crispness)
      brightness   — mean V channel in HSV (overall exposure)
      contrast     — std dev of grayscale (dynamic range)
      noise_est    — mean abs. diff from a Gaussian blur (high-freq noise)
      edge_density — fraction of Canny edge pixels (structural detail)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    sharpness    = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness   = float(hsv[:, :, 2].mean())
    contrast     = float(gray.std())
    blurred      = cv2.GaussianBlur(gray, (5, 5), 0)
    noise_est    = float(np.abs(gray.astype(np.float32) - blurred).mean())
    edges        = cv2.Canny(gray, threshold1=50, threshold2=150)
    edge_density = float(edges.mean() / 255.0)

    return {
        "sharpness":    sharpness,
        "brightness":   brightness,
        "contrast":     contrast,
        "noise_est":    noise_est,
        "edge_density": edge_density,
    }


# ── Quick sanity check on one sample ─────────────────────────────────────────
if __name__ == "__main__":
    finalshoes_df = pd.read_csv("finalshoes_with_paths.csv")
    sample_path = finalshoes_df.iloc[0]["local_path"]

    img = preprocess_image(sample_path)
    feats = extract_quality_features(img)

    print(f"Quality features for {sample_path}:")
    for k, v in feats.items():
        print(f"  {k:<13} {v:.4f}")
