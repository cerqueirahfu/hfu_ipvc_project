# Step 5 — Preprocess images
# Defines preprocess_image() (reused by later feature-extraction steps)
# and shows a before/after demo on one sample image.

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt


TARGET_SIZE = (224, 224)


def preprocess_image(path: str) -> np.ndarray | None:
    """
    Load → resize → contrast-enhance (CLAHE) → denoise.
    Returns a uint8 BGR image or None on read failure.
    """
    img = cv2.imread(path)
    if img is None:
        return None

    # 1. Resize
    img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # 2. Convert to LAB colour space for luminance-only CLAHE
    lab     = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 3. Contrast Limited Adaptive Histogram Equalisation on L channel only
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq  = clahe.apply(l)

    # 4. Merge back and convert to BGR
    img_eq = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)

    # 5. Gaussian noise reduction
    img_denoised = cv2.GaussianBlur(img_eq, (3, 3), sigmaX=0.5)

    return img_denoised


# ── Visualise before / after on one sample ───────────────────────────────────
if __name__ == "__main__":
    finalshoes_df = pd.read_csv("finalshoes_with_paths.csv")
    sample_path = finalshoes_df.iloc[0]["local_path"]

    raw  = cv2.resize(cv2.imread(sample_path), TARGET_SIZE)
    proc = preprocess_image(sample_path)

    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    ax1.imshow(cv2.cvtColor(raw,  cv2.COLOR_BGR2RGB)); ax1.set_title("Original");     ax1.axis("off")
    ax2.imshow(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)); ax2.set_title("Preprocessed"); ax2.axis("off")
    plt.suptitle("Preprocessing Pipeline — CLAHE + Gaussian Denoising")
    plt.tight_layout()
    plt.show()
