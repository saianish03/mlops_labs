import mlflow
from mlflow import MlflowClient

from src.train import EXPERIMENT, TRACKING_URI

MODEL_NAME = "digits-classifier"
ALIAS = "champion"


def find_best_run(experiment_name=EXPERIMENT, metric="f1_macro"):
    """Return the run with the highest value of `metric`."""
    if mlflow.get_experiment_by_name(experiment_name) is None:
        raise ValueError(f"No experiment named '{experiment_name}'. Run the sweep first.")
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise ValueError(f"Experiment '{experiment_name}' has no runs.")
    return runs[0]


def register_best(model_name=MODEL_NAME, alias=ALIAS, tracking_uri=TRACKING_URI):
    """Register the best run's model and point the alias at the new version."""
    mlflow.set_tracking_uri(tracking_uri)
    best = find_best_run()
    version = mlflow.register_model(best.data.tags["model_uri"], model_name)
    MlflowClient().set_registered_model_alias(model_name, alias, version.version)
    return best, version


if __name__ == "__main__":
    best, version = register_best()
    print(f"Best run: {best.info.run_name} (f1_macro={best.data.metrics['f1_macro']})")
    print(f"Registered '{MODEL_NAME}' version {version.version} with alias '{ALIAS}'")
