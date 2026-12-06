import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SHAPES = ("blobs", "moons", "circles")
ALGORITHMS = ("kmeans", "dbscan", "agglomerative")
MIN_POINTS = 10


def make_dataset(shape, n_samples=300, noise=0.1, seed=42):
    """Return a DataFrame with columns x and y for a generated shape."""
    if shape not in SHAPES:
        raise ValueError(f"Unknown shape '{shape}'. Pick one of: {', '.join(SHAPES)}.")
    if n_samples < MIN_POINTS:
        raise ValueError(f"Need at least {MIN_POINTS} points.")
    if noise < 0:
        raise ValueError("Noise must not be negative.")

    if shape == "blobs":
        X, _ = make_blobs(n_samples=n_samples, centers=3, cluster_std=0.4 + noise * 4, random_state=seed)
    elif shape == "moons":
        X, _ = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    else:
        X, _ = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=seed)
    return pd.DataFrame(X, columns=["x", "y"])


def load_uploaded(file):
    """Read an uploaded CSV. It must have numeric columns x and y and enough rows."""
    try:
        df = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty.")
    except pd.errors.ParserError:
        raise ValueError("Could not read the file as a CSV.")

    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"x", "y"}.issubset(df.columns):
        raise ValueError("The CSV needs two columns named x and y.")

    points = df[["x", "y"]]
    if not all(pd.api.types.is_numeric_dtype(points[c]) for c in points):
        raise ValueError("Columns x and y must contain only numbers.")
    if points.isna().any().any():
        raise ValueError("The CSV has missing values.")
    if len(points) < MIN_POINTS:
        raise ValueError(f"Need at least {MIN_POINTS} rows, found {len(points)}.")
    return points.reset_index(drop=True)


def cluster(points, algorithm, k=3, eps=0.3, min_samples=5):
    """Cluster the points. Returns one label per point (-1 means noise, DBSCAN only)."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Pick one of: {', '.join(ALGORITHMS)}.")
    scaled = StandardScaler().fit_transform(points)

    if algorithm == "dbscan":
        return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(scaled)

    if not 2 <= k < len(points):
        raise ValueError("k must be at least 2 and less than the number of points.")
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
    return AgglomerativeClustering(n_clusters=k).fit_predict(scaled)


def summarize(points, labels):
    """Count clusters and noise, and compute the silhouette score (None if not possible)."""
    labels = np.asarray(labels)
    n_clusters = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())

    silhouette = None
    kept = labels != -1
    if n_clusters >= 2 and kept.sum() > n_clusters:
        scaled = StandardScaler().fit_transform(points)
        silhouette = round(float(silhouette_score(scaled[kept], labels[kept])), 3)
    return {"clusters": n_clusters, "noise": n_noise, "silhouette": silhouette}


def quality_label(silhouette):
    """Turn a silhouette score into a word."""
    if silhouette is None:
        return "n/a"
    if silhouette >= 0.5:
        return "good"
    if silhouette >= 0.25:
        return "fair"
    return "weak"
