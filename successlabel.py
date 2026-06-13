# Step 8 — Create the binary success label
# Loads finalshoes_with_features.csv, builds the `success` column from
# rating, and saves the labelled dataframe.

import pandas as pd
import matplotlib.pyplot as plt


finalshoes_df = pd.read_csv("finalshoes_with_features.csv")
print(f"Loaded {len(finalshoes_df)} rows from 'finalshoes_with_features.csv'")


# ── Detect rating column ─────────────────────────────────────────────────────
RATING_COL = next(
    (c for c in finalshoes_df.columns
     if any(kw in c.lower() for kw in ["rating", "stars", "score"])),
    None
)
if RATING_COL is None:
    raise ValueError(
        "Could not detect a rating column. "
        f"Available columns: {list(finalshoes_df.columns)}"
    )
print(f"Rating column : {RATING_COL}")


# ── Coerce numeric & compute threshold ───────────────────────────────────────
finalshoes_df[RATING_COL] = pd.to_numeric(finalshoes_df[RATING_COL], errors="coerce")

RATING_THRESHOLD = finalshoes_df[RATING_COL].median()

finalshoes_df["success"] = (finalshoes_df[RATING_COL] >= RATING_THRESHOLD).astype(int)

print(f"\nRating threshold : {RATING_THRESHOLD:.2f}")
print("\nClass distribution:")
print(
    finalshoes_df["success"].value_counts(normalize=True)
    .rename({0: "Not Successful", 1: "Successful"}).round(3)
)


# ── Visualise rating distribution + class balance ────────────────────────────
_, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(finalshoes_df[RATING_COL].dropna(), bins=20,
             color="steelblue", edgecolor="white")
axes[0].axvline(RATING_THRESHOLD, color="red", linestyle="--",
                label=f"Median = {RATING_THRESHOLD:.1f}")
axes[0].set_title("Distribution of Ratings")
axes[0].legend()

finalshoes_df["success"].value_counts().plot(
    kind="bar", ax=axes[1],
    color=["#e05c5c", "#4caf7d"], edgecolor="white"
)
axes[1].set_xticklabels(["Not Successful", "Successful"], rotation=0)
axes[1].set_title("Success Label Balance")

plt.suptitle("Rating-Based Success Label Distribution")
plt.tight_layout()
plt.show()


# ── Persist the labelled dataframe for the modelling steps ───────────────────
finalshoes_df.to_csv("finalshoes_labelled.csv", index=False)
print("\nSaved labelled dataframe to 'finalshoes_labelled.csv'")
