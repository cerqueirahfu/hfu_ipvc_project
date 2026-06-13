# Step 10 — Train Logistic Regression
# Exposes train_lr() so the evaluation step can reuse the fitted pipeline.

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from traintestsplit import get_split


def train_lr(X_train=None, y_train=None) -> Pipeline:
    """
    Fit a scaled Logistic Regression. Returns the trained pipeline.
    If X_train / y_train are not passed, performs the standard split.
    """
    if X_train is None or y_train is None:
        X_train, _, y_train, _ = get_split()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
                       max_iter=1000,
                       class_weight="balanced",
                       random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


if __name__ == "__main__":
    lr_pipeline = train_lr()
    print("Logistic Regression trained ✓")
    print(f"  intercept: {lr_pipeline.named_steps['clf'].intercept_[0]:+.4f}")
    print(f"  n features: {lr_pipeline.named_steps['clf'].coef_.shape[1]}")
