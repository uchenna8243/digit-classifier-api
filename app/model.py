"""Train, save and load the digit classifier.

The model is trained on scikit-learn's built-in handwritten digits dataset
(8x8 greyscale images, pixel values 0-16), so training needs no downloads.
"""
from pathlib import Path

import joblib
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.joblib"
N_FEATURES = 64


def train(path: Path = MODEL_PATH) -> float:
    """Train the model, save it to `path` and return its test accuracy."""
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return accuracy


def load(path: Path = MODEL_PATH):
    """Load the saved model, training it first if it does not exist yet."""
    if not path.exists():
        train(path)
    return joblib.load(path)


if __name__ == "__main__":
    print(f"Test accuracy: {train():.3f}")
