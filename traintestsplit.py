# Step 9 — Train/test split
# Exposes FEATURE_COLS and get_split() so the modelling steps can reuse them.

import pandas as pd
from sklearn.model_selection import train_test_split


FEATURE_COLS = [
    # Quality features
    "sharpness", "brightness", "contrast", "noise_est", "edge_density",
    # Colour features
    "mean_saturation", "colour_entropy", "warm_ratio", "dominant_hue", "hue_std",
]


def get_split(csv_path: str = "finalshoes_labelled.csv"):
    """
    Load the labelled dataset and return a stratified 80/20 split.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS]
    y = df["success"]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y,      # preserve the 57/43 class balance in both splits
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()

    print(f"Train : {X_train.shape[0]} samples  (positive rate: {y_train.mean():.2%})")
    print(f"Test  : {X_test.shape[0]}  samples  (positive rate: {y_test.mean():.2%})")
    print(f"\nFeature columns ({len(FEATURE_COLS)}):")
    for col in FEATURE_COLS:
        print(f"  - {col}")
