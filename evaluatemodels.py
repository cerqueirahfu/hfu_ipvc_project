# Step 12 — Evaluate models
# Loads the shared train/test split, trains both pipelines, and reports
# classification metrics + confusion matrices + ROC curves.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    ConfusionMatrixDisplay,
)

from traintestsplit import get_split
from logisticregression import train_lr
from randomforest import train_rf


def evaluate_model(name: str, pipeline, X_te, y_te) -> dict:
    """Print metrics and show confusion matrix + ROC curve for one model."""
    y_pred = pipeline.predict(X_te)
    y_prob = pipeline.predict_proba(X_te)[:, 1]
    auc    = roc_auc_score(y_te, y_prob)

    print(f"\n{'='*52}")
    print(f"  {name}")
    print(f"{'='*52}")
    print(classification_report(
        y_te, y_pred,
        target_names=["Not Successful", "Successful"]
    ))
    print(f"  ROC-AUC: {auc:.4f}")

    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ConfusionMatrixDisplay.from_predictions(
        y_te, y_pred,
        display_labels=["Not Successful", "Successful"],
        cmap="Blues", ax=ax1,
    )
    ax1.set_title(f"{name} — Confusion Matrix")

    fpr, tpr, _ = roc_curve(y_te, y_prob)
    ax2.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    ax2.plot([0, 1], [0, 1], "k--", lw=1)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title(f"{name} — ROC Curve")
    ax2.legend()

    plt.tight_layout()
    plt.show()

    return {"model": name, "auc": auc}


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()

    lr_pipeline = train_lr(X_train, y_train)
    rf_pipeline = train_rf(X_train, y_train)

    results = []
    results.append(evaluate_model("Logistic Regression", lr_pipeline, X_test, y_test))
    results.append(evaluate_model("Random Forest",       rf_pipeline, X_test, y_test))

    print("\n=== Model Performance Summary ===")
    print(pd.DataFrame(results).set_index("model"))
