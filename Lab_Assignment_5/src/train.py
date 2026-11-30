import os

import matplotlib

matplotlib.use("Agg")  # draw plots without opening a window

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT = "digits-classifier"

MODELS = {
    "logistic_regression": lambda **p: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, **p)
    ),
    "random_forest": lambda **p: RandomForestClassifier(random_state=42, **p),
    "svm": lambda **p: make_pipeline(StandardScaler(), SVC(**p)),
}

# Each entry is one run in the sweep: (model family, settings)
SWEEP = [
    ("logistic_regression", {"C": 0.001}),
    ("logistic_regression", {"C": 0.1}),
    ("logistic_regression", {"C": 10.0}),
    ("random_forest", {"n_estimators": 10, "max_depth": 3}),
    ("random_forest", {"n_estimators": 100, "max_depth": 10}),
    ("random_forest", {"n_estimators": 300, "max_depth": None}),
    ("svm", {"C": 1.0, "gamma": "scale"}),
    ("svm", {"C": 10.0, "gamma": 0.001}),
    ("svm", {"C": 0.1, "gamma": 0.1}),
]


def load_data():
    """Return X_train, X_test, y_train, y_test for the digits (64 pixel columns)."""
    data = load_digits(as_frame=True)
    return train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )


def build_model(family, params):
    """Return a fresh model for a family name and its settings."""
    if family not in MODELS:
        raise ValueError(f"Unknown model '{family}'. Pick one of: {', '.join(MODELS)}.")
    return MODELS[family](**params)


def run_one(family, params, data):
    """Train one model inside one MLflow run. Returns its scores and run id."""
    X_train, X_test, y_train, y_test = data
    with mlflow.start_run(run_name=f"{family}-{len(params)}p") as run:
        model = build_model(family, params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        metrics = {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "f1_macro": round(f1_score(y_test, preds, average="macro"), 4),
        }
        mlflow.set_tag("family", family)
        mlflow.log_param("model_family", family)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        disp = ConfusionMatrixDisplay.from_predictions(y_test, preds)
        disp.ax_.set_title(f"{family} {params}", fontsize=8)
        mlflow.log_figure(disp.figure_, "confusion_matrix.png")
        plt.close(disp.figure_)

        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_test, preds),
            input_example=X_test.iloc[:3],
            # MLflow 3 default (skops) refuses tree models like Random Forest.
            # These are our own models, so cloudpickle is fine.
            serialization_format="cloudpickle",
        )
        mlflow.set_tag("model_uri", model_info.model_uri)  # register.py uses this
    return {"run_id": run.info.run_id, "family": family, "params": params, **metrics}


def run_sweep(sweep=SWEEP, tracking_uri=TRACKING_URI):
    """Run every entry in the sweep. Returns a list of results."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    data = load_data()
    results = []
    for family, params in sweep:
        result = run_one(family, params, data)
        print(f"{family:20} {str(params):45} f1={result['f1_macro']}")
        results.append(result)
    return results


if __name__ == "__main__":
    run_sweep()
    print("Done. Start the UI with: mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001")
