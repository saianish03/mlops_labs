import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import clustering

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_points.csv"


@pytest.mark.parametrize("shape", clustering.SHAPES)
def test_make_dataset_size_and_columns(shape):
    df = clustering.make_dataset(shape, n_samples=120)
    assert list(df.columns) == ["x", "y"]
    assert len(df) == 120
    assert not df.isna().any().any()


def test_make_dataset_is_repeatable_with_same_seed():
    first = clustering.make_dataset("moons", 100, 0.1, seed=1)
    second = clustering.make_dataset("moons", 100, 0.1, seed=1)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("kwargs, message", [
    ({"shape": "square"}, "Unknown shape"),
    ({"shape": "blobs", "n_samples": 5}, "at least"),
    ({"shape": "blobs", "noise": -0.1}, "negative"),
])
def test_make_dataset_bad_input(kwargs, message):
    with pytest.raises(ValueError, match=message):
        clustering.make_dataset(**kwargs)


def test_load_uploaded_reads_sample_file():
    points = clustering.load_uploaded(SAMPLE_CSV)
    assert list(points.columns) == ["x", "y"]
    assert len(points) == 60


def test_load_uploaded_accepts_messy_column_names():
    csv = io.StringIO("X , Y\n" + "\n".join(f"{i},{i * 2}" for i in range(12)))
    assert len(clustering.load_uploaded(csv)) == 12


@pytest.mark.parametrize("text, message", [
    ("", "empty"),
    ("a,b\n" + "\n".join("1,2" for _ in range(12)), "columns named x and y"),
    ("x,y\n" + "\n".join("1,oops" for _ in range(12)), "only numbers"),
    ("x,y\n" + "\n".join("1," for _ in range(12)), "missing values"),
    ("x,y\n1,2\n3,4\n", "at least"),
])
def test_load_uploaded_bad_files(text, message):
    with pytest.raises(ValueError, match=message):
        clustering.load_uploaded(io.StringIO(text))


@pytest.mark.parametrize("algorithm", clustering.ALGORITHMS)
def test_cluster_returns_one_label_per_point(algorithm):
    points = clustering.make_dataset("blobs", 150)
    labels = clustering.cluster(points, algorithm)
    assert len(labels) == 150


@pytest.mark.parametrize("algorithm", ["kmeans", "agglomerative"])
def test_cluster_finds_requested_number_of_clusters(algorithm):
    points = clustering.make_dataset("blobs", 150)
    labels = clustering.cluster(points, algorithm, k=4)
    assert len(set(labels)) == 4


def test_dbscan_marks_noise_when_min_samples_is_high():
    points = clustering.make_dataset("moons", 200, noise=0.2)
    labels = clustering.cluster(points, "dbscan", eps=0.1, min_samples=15)
    assert (labels == -1).any()


@pytest.mark.parametrize("kwargs, message", [
    ({"algorithm": "spectral"}, "Unknown algorithm"),
    ({"algorithm": "kmeans", "k": 1}, "k must be"),
    ({"algorithm": "kmeans", "k": 500}, "k must be"),
])
def test_cluster_bad_input(kwargs, message):
    points = clustering.make_dataset("blobs", 100)
    with pytest.raises(ValueError, match=message):
        clustering.cluster(points, **kwargs)


def test_summarize_well_separated_blobs_scores_high():
    points = clustering.make_dataset("blobs", 150, noise=0.0)
    summary = clustering.summarize(points, clustering.cluster(points, "kmeans", k=3))
    assert summary["clusters"] == 3
    assert summary["noise"] == 0
    assert summary["silhouette"] > 0.5


def test_summarize_single_cluster_has_no_silhouette():
    points = clustering.make_dataset("blobs", 50)
    summary = clustering.summarize(points, np.zeros(50, dtype=int))
    assert summary == {"clusters": 1, "noise": 0, "silhouette": None}


def test_summarize_ignores_noise_points():
    points = clustering.make_dataset("blobs", 50)
    labels = np.array([0] * 20 + [1] * 20 + [-1] * 10)
    summary = clustering.summarize(points, labels)
    assert summary["clusters"] == 2
    assert summary["noise"] == 10


@pytest.mark.parametrize("score, word", [(None, "n/a"), (0.8, "good"), (0.3, "fair"), (0.1, "weak")])
def test_quality_label(score, word):
    assert clustering.quality_label(score) == word
