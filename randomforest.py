# Step 11 — Train Random Forest
# Exposes train_rf() so the evaluation step can reuse the fitted pipeline.

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from traintestsplit import get_split


def train_rf(X_train=None, y_train=None) -> Pipeline:
    """
    Fit a Random Forest (scaled, though trees don't need it — kept for
    pipeline symmetry with logistic regression). Returns the trained pipeline.
    """
    if X_train is None or y_train is None:
        X_train, _, y_train, _ = get_split()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(
                       n_estimators=200,
                       max_depth=10,
                       class_weight="balanced",
                       random_state=42,
                       n_jobs=-1)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


if __name__ == "__main__":
    rf_pipeline = train_rf()
    print("Random Forest trained ✓")
    print(f"  n estimators: {rf_pipeline.named_steps['clf'].n_estimators}")
    print(f"  max depth   : {rf_pipeline.named_steps['clf'].max_depth}")
    print(f"  n features  : {rf_pipeline.named_steps['clf'].n_features_in_}")
