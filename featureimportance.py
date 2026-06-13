# Step 13 — Visualise feature importance
# Plots LR coefficients, RF Gini importances, and a side-by-side comparison.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from traintestsplit import get_split, FEATURE_COLS
from logisticregression import train_lr
from randomforest import train_rf


if __name__ == "__main__":
    X_train, _, y_train, _ = get_split()

    lr_pipeline = train_lr(X_train, y_train)
    rf_pipeline = train_rf(X_train, y_train)

    # ── LR coefficients (signed) ─────────────────────────────────────────────
    lr_coefs = pd.Series(
        lr_pipeline.named_steps["clf"].coef_[0],
        index=FEATURE_COLS,
    ).sort_values()

    plt.figure(figsize=(9, 5))
    colors = ["#e05c5c" if c < 0 else "#4caf7d" for c in lr_coefs]
    lr_coefs.plot(kind="barh", color=colors, edgecolor="white")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Logistic Regression — Feature Coefficients\n"
              "(green = associated with success, red = against)")
    plt.xlabel("Coefficient value")
    plt.tight_layout()
    plt.show()

    # ── RF Gini importances ──────────────────────────────────────────────────
    rf_importances = pd.Series(
        rf_pipeline.named_steps["clf"].feature_importances_,
        index=FEATURE_COLS,
    ).sort_values(ascending=False)

    plt.figure(figsize=(9, 5))
    rf_importances.plot(kind="bar", color="steelblue", edgecolor="white")
    plt.title("Random Forest — Feature Importances (Mean Gini Decrease)")
    plt.ylabel("Importance")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()

    # ── Side-by-side normalised heatmap ──────────────────────────────────────
    importance_df = pd.DataFrame({
        "LR |coefficient|":    lr_coefs.abs(),
        "RF Gini importance":  rf_importances,
    }).fillna(0)

    importance_norm = importance_df.div(importance_df.max())  # scale each column to [0,1]

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        importance_norm, annot=True, fmt=".2f",
        cmap="YlGnBu", linewidths=0.5,
        cbar_kws={"label": "Normalised importance"},
    )
    plt.title("Feature Importance Comparison — LR vs. Random Forest (Normalised)")
    plt.tight_layout()
    plt.show()

    # ── Print the raw numbers for the write-up ───────────────────────────────
    print("\n=== Logistic Regression — coefficients (sorted) ===")
    print(lr_coefs.to_string())

    print("\n=== Random Forest — Gini importances (sorted) ===")
    print(rf_importances.to_string())
