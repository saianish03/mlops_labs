import argparse
import json
import os
from pathlib import Path

import joblib
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = {
    "svm": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
    "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}


def load_data():
    """Return the wine features (178 x 13) and labels (3 wine types)."""
    data = load_wine()
    return data.data, data.target


def build_model(name):
    """Return a fresh model for 'svm' or 'knn'."""
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Pick one of: {', '.join(MODELS)}.")
    return MODELS[name]()


def train_and_evaluate(model_name, test_size):
    """Train on one part of the data, score on the other. Returns (model, metrics)."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    model = build_model(model_name)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "model": model_name,
        "test_size": test_size,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "f1_macro": round(f1_score(y_test, preds, average="macro"), 4),
    }
    return model, metrics


def save_artifacts(model, metrics, output_dir):
    """Write model.joblib and metrics.json into output_dir. Returns both paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return model_path, metrics_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a wine classifier.")
    parser.add_argument("--model", choices=list(MODELS), default="svm")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "/output"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    model, metrics = train_and_evaluate(args.model, args.test_size)
    model_path, metrics_path = save_artifacts(model, metrics, args.output_dir)
    print(f"Metrics: {json.dumps(metrics)}")
    print(f"Saved: {model_path} and {metrics_path}")


if __name__ == "__main__":
    main()
