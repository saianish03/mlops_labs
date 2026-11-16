import json

import joblib
import pytest

from src import train


def test_load_data_shape():
    X, y = train.load_data()
    assert X.shape == (178, 13)
    assert y.shape == (178,)
    assert set(y) == {0, 1, 2}


@pytest.mark.parametrize("name", ["svm", "knn"])
def test_build_model_known_names(name):
    model = train.build_model(name)
    assert hasattr(model, "fit") and hasattr(model, "predict")


def test_build_model_unknown_name():
    with pytest.raises(ValueError, match="Unknown model"):
        train.build_model("tree")


@pytest.mark.parametrize("name", ["svm", "knn"])
def test_train_and_evaluate_scores(name):
    model, metrics = train.train_and_evaluate(name, 0.2)
    assert metrics["model"] == name
    assert metrics["train_rows"] + metrics["test_rows"] == 178
    assert 0.9 <= metrics["accuracy"] <= 1.0
    assert 0.9 <= metrics["f1_macro"] <= 1.0


@pytest.mark.parametrize("bad", [0, 1, -0.2, 1.5])
def test_train_and_evaluate_bad_test_size(bad):
    with pytest.raises(ValueError, match="test_size"):
        train.train_and_evaluate("svm", bad)


def test_save_artifacts_writes_loadable_model(tmp_path):
    model, metrics = train.train_and_evaluate("svm", 0.2)
    model_path, metrics_path = train.save_artifacts(model, metrics, tmp_path / "new_folder")

    assert model_path.exists() and metrics_path.exists()
    assert json.loads(metrics_path.read_text()) == metrics

    X, _ = train.load_data()
    assert len(joblib.load(model_path).predict(X[:5])) == 5


def test_main_end_to_end(tmp_path, capsys):
    train.main(["--model", "knn", "--test-size", "0.3", "--output-dir", str(tmp_path)])

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["model"] == "knn"
    assert metrics["test_size"] == 0.3
    assert (tmp_path / "model.joblib").exists()
    assert "Saved:" in capsys.readouterr().out


def test_main_rejects_unknown_model(tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--model", "tree", "--output-dir", str(tmp_path)])
