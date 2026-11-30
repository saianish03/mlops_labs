import mlflow
import pytest
from mlflow import MlflowClient

from src import predict, register, train

TINY_SWEEP = [
    ("logistic_regression", {"C": 1.0}),
    ("logistic_regression", {"C": 0.00001}),
]


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    """Use a throwaway MLflow database and artifact folder for each test."""
    monkeypatch.chdir(tmp_path)  # artifacts go to ./mlruns, so they land in tmp_path too
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    return uri


def test_load_data_shapes():
    X_train, X_test, y_train, y_test = train.load_data()
    assert X_train.shape[1] == 64
    assert len(X_train) + len(X_test) == 1797
    assert len(y_train) == len(X_train) and len(y_test) == len(X_test)
    assert set(y_train) == set(range(10))


@pytest.mark.parametrize("family", list(train.MODELS))
def test_build_model_known_families(family):
    model = train.build_model(family, {})
    assert hasattr(model, "fit") and hasattr(model, "predict")


def test_build_model_unknown_family():
    with pytest.raises(ValueError, match="Unknown model"):
        train.build_model("tree", {})


def test_run_sweep_logs_params_metrics_and_model(tracking):
    results = train.run_sweep(TINY_SWEEP[:1], tracking_uri=tracking)
    assert len(results) == 1

    run = MlflowClient().get_run(results[0]["run_id"])
    assert run.data.params["model_family"] == "logistic_regression"
    assert run.data.params["C"] == "1.0"
    assert run.data.metrics["accuracy"] > 0.9
    assert 0 <= run.data.metrics["f1_macro"] <= 1
    assert run.data.tags["family"] == "logistic_regression"

    artifacts = [a.path for a in MlflowClient().list_artifacts(run.info.run_id)]
    assert "confusion_matrix.png" in artifacts

    model = mlflow.pyfunc.load_model(run.data.tags["model_uri"])
    _, X_test, _, _ = train.load_data()
    assert len(model.predict(X_test.iloc[:4])) == 4


@pytest.mark.parametrize("family, params", [
    ("random_forest", {"n_estimators": 5, "max_depth": 3}),
    ("svm", {"C": 1.0, "gamma": "scale"}),
])
def test_every_family_logs_a_loadable_model(tracking, family, params):
    results = train.run_sweep([(family, params)], tracking_uri=tracking)
    run = MlflowClient().get_run(results[0]["run_id"])
    model = mlflow.pyfunc.load_model(run.data.tags["model_uri"])
    _, X_test, _, _ = train.load_data()
    assert len(model.predict(X_test.iloc[:3])) == 3


def test_find_best_run_picks_highest_f1(tracking):
    results = train.run_sweep(TINY_SWEEP, tracking_uri=tracking)
    best = register.find_best_run()
    assert best.data.metrics["f1_macro"] == max(r["f1_macro"] for r in results)


def test_find_best_run_without_experiment_fails(tracking):
    with pytest.raises(ValueError, match="Run the sweep first"):
        register.find_best_run()


def test_register_best_sets_and_moves_alias(tracking):
    train.run_sweep(TINY_SWEEP[:1], tracking_uri=tracking)
    _, first = register.register_best(tracking_uri=tracking)
    alias_version = MlflowClient().get_model_version_by_alias(register.MODEL_NAME, register.ALIAS)
    assert str(alias_version.version) == str(first.version) == "1"

    _, second = register.register_best(tracking_uri=tracking)
    alias_version = MlflowClient().get_model_version_by_alias(register.MODEL_NAME, register.ALIAS)
    assert str(alias_version.version) == str(second.version) == "2"


def test_predict_local_uses_champion(tracking):
    train.run_sweep(TINY_SWEEP[:1], tracking_uri=tracking)
    register.register_best(tracking_uri=tracking)
    _, X_test, _, y_test = train.load_data()
    preds = predict.predict_local(X_test.iloc[:20], tracking_uri=tracking)
    assert len(preds) == 20
    assert all(0 <= p <= 9 for p in preds)
    assert sum(p == t for p, t in zip(preds, y_test.iloc[:20])) >= 15


def test_predict_remote_sends_rows_and_reads_predictions(monkeypatch):
    sent = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"predictions": [3, 7]}

    def fake_post(url, json, timeout):
        sent["url"], sent["payload"] = url, json
        return FakeResponse()

    monkeypatch.setattr(predict.requests, "post", fake_post)
    _, X_test, _, _ = train.load_data()
    preds = predict.predict_remote(X_test.iloc[:2], "http://fake/invocations")

    assert preds == [3, 7]
    assert sent["url"] == "http://fake/invocations"
    assert len(sent["payload"]["dataframe_split"]["data"]) == 2
    assert len(sent["payload"]["dataframe_split"]["columns"]) == 64
