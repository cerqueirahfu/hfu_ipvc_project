# Step 4 — Display sample images
# Loads finalshoes_with_paths.csv produced by featureextraction.py

import pandas as pd
import cv2
import matplotlib.pyplot as plt


finalshoes_df = pd.read_csv("finalshoes_with_paths.csv")
print(f"Loaded {len(finalshoes_df)} rows from 'finalshoes_with_paths.csv'")


def show_sample_grid(dataframe: pd.DataFrame, n: int = 12, cols: int = 4) -> None:
    """Display a grid of n random product images with their ratings."""
    sample = dataframe.sample(n=min(n, len(dataframe)), random_state=7)
    rows   = (n + cols - 1) // cols
    _, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes = axes.flatten()

    # Detect rating column
    rating_col = next(
        (c for c in dataframe.columns
         if any(kw in c.lower() for kw in ["rating", "stars", "score"])),
        None
    )

    for ax, (_, row) in zip(axes, sample.iterrows()):
        img = cv2.cvtColor(cv2.imread(row["local_path"]), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        title = row["brand"] if "brand" in row else ""
        if rating_col:
            title += f"\n★ {row[rating_col]:.1f}"
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle("Sample Shoes — Top 5 Brands (Amazon Fashion)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


show_sample_grid(finalshoes_df)
