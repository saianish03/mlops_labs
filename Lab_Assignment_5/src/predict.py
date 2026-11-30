import argparse

import mlflow
import requests

from src.register import ALIAS, MODEL_NAME
from src.train import TRACKING_URI, load_data


def predict_local(rows, model_name=MODEL_NAME, alias=ALIAS, tracking_uri=TRACKING_URI):
    """Load the model by its alias and predict. `rows` is a DataFrame of pixel columns."""
    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")
    return [int(p) for p in model.predict(rows)]


def predict_remote(rows, url):
    """Send rows to a model served with `mlflow models serve`."""
    payload = {"dataframe_split": {"columns": list(rows.columns), "data": rows.values.tolist()}}
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    return [int(p) for p in response.json()["predictions"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict digits with the champion model.")
    parser.add_argument("--n", type=int, default=5, help="how many test digits to predict")
    parser.add_argument("--url", help="use a served model, e.g. http://127.0.0.1:5002/invocations")
    args = parser.parse_args(argv)

    _, X_test, _, y_test = load_data()
    rows = X_test.iloc[: args.n]
    preds = predict_remote(rows, args.url) if args.url else predict_local(rows)
    for guess, truth in zip(preds, y_test.iloc[: args.n]):
        print(f"predicted {guess}  actual {truth}  {'OK' if guess == truth else 'WRONG'}")


if __name__ == "__main__":
    main()
