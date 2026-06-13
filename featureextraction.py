#code for downloading the images from the dataset finalshoes_df

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import requests
from PIL import Image
from io import BytesIO
from tqdm import tqdm


# ── Step 2 (recap) — rebuild finalshoes_df from the raw CSV ──────────────────
df = pd.read_csv("amazonfashionproducts.csv")
df.dropna(inplace=True)

shoes_df   = df[df['category'] == 'Shoes']
top_brands = shoes_df['brand'].value_counts().nlargest(5).index
finalshoes_df = (
    shoes_df[shoes_df['brand'].isin(top_brands)]
    .head(500)
    .reset_index(drop=True)
    .copy()
)
print(f"finalshoes_df shape: {finalshoes_df.shape}")


# ── Step 3 — Download images from URLs ───────────────────────────────────────
IMAGE_DIR = "images"
os.makedirs(IMAGE_DIR, exist_ok=True)

TIMEOUT = 5  # seconds per request

# Detect the image URL column
URL_COL = next(
    (c for c in finalshoes_df.columns
     if any(kw in c.lower() for kw in ["image", "img", "photo", "url", "picture"])),
    None
)
if URL_COL is None:
    raise ValueError(
        "Could not detect an image URL column. "
        f"Available columns: {list(finalshoes_df.columns)}"
    )
print(f"Using URL column: '{URL_COL}'")

# Detect a unique ID column
ID_COL = next(
    (c for c in finalshoes_df.columns
     if any(kw in c.lower() for kw in ["id", "asin", "uniq", "sku"])),
    None
)
if ID_COL is None:
    finalshoes_df["_id"] = finalshoes_df.index.astype(str)
    ID_COL = "_id"
print(f"Using ID column: '{ID_COL}'")


def download_image(url: str, img_id: str) -> str | None:
    """Download one image; return local path or None on failure."""
    dest = os.path.join(IMAGE_DIR, f"{img_id}.jpg")
    if os.path.exists(dest):
        return dest
    try:
        resp = requests.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img.save(dest)
        return dest
    except Exception:
        return None


paths = []
for url, uid in tqdm(
    zip(finalshoes_df[URL_COL], finalshoes_df[ID_COL].astype(str)),
    total=len(finalshoes_df),
    desc="Downloading images",
):
    paths.append(download_image(url, uid))

finalshoes_df["local_path"] = paths

# Drop rows where the download failed
before = len(finalshoes_df)
finalshoes_df = finalshoes_df[finalshoes_df["local_path"].notna()].reset_index(drop=True)
print(f"Downloaded: {len(finalshoes_df)} / {before} images")

# Persist the enriched dataframe so later steps can pick up from here
finalshoes_df.to_csv("finalshoes_with_paths.csv", index=False)
print("Saved enriched dataframe to 'finalshoes_with_paths.csv'")
