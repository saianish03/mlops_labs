import sys
from pathlib import Path

# Lets `streamlit run src/app.py` find the `src` package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.clustering import (
    ALGORITHMS,
    SHAPES,
    cluster,
    load_uploaded,
    make_dataset,
    quality_label,
    summarize,
)


def sidebar_data():
    """Draw the data choices. Returns (points, description) or (None, '')."""
    st.header("1. Data")
    source = st.radio("Data source", ["Generated shapes", "Upload CSV"], key="source")

    if source == "Generated shapes":
        shape = st.selectbox("Shape", SHAPES, key="shape")
        n_samples = st.slider("Points", 50, 1000, 300, 50, key="n_samples")
        noise = st.slider("Noise", 0.0, 0.5, 0.1, 0.05, key="noise")
        return make_dataset(shape, n_samples, noise), f"{shape}, {n_samples} pts, noise {noise}"

    uploaded = st.file_uploader("CSV with columns x and y", type=["csv"], key="upload")
    if uploaded is None:
        st.info("Upload a CSV to continue. Try data/sample_points.csv")
        return None, ""
    try:
        points = load_uploaded(uploaded)
    except ValueError as error:
        st.error(str(error))
        return None, ""
    st.success(f"Loaded {len(points)} points")
    st.write("Preview")
    st.dataframe(points.head(), hide_index=True)
    return points, f"uploaded, {len(points)} pts"


def sidebar_algorithm():
    """Draw the algorithm choices. Returns (algorithm, settings)."""
    st.header("2. Algorithm")
    algorithm = st.selectbox("Algorithm", ALGORITHMS, key="algorithm")
    if algorithm == "dbscan":
        eps = st.slider("Neighborhood radius (eps)", 0.05, 1.0, 0.3, 0.05, key="eps")
        min_samples = st.slider("Minimum points (min_samples)", 2, 20, 5, key="min_samples")
        return algorithm, {"eps": eps, "min_samples": min_samples}
    k = st.slider("Number of clusters (k)", 2, 10, 3, key="k")
    return algorithm, {"k": k}


def draw_scatter(points, labels):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    noise = labels == -1
    ax.scatter(points["x"][~noise], points["y"][~noise], c=labels[~noise], cmap="tab10", s=18)
    if noise.any():
        ax.scatter(points["x"][noise], points["y"][noise], c="gray", marker="x", s=18, label="noise")
        ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig


def show_result(result):
    summary = result["summary"]
    st.subheader(f"{result['algorithm']} on {result['data']}")
    st.pyplot(draw_scatter(result["points"], result["labels"]))

    col1, col2, col3 = st.columns(3)
    col1.metric("Clusters found", summary["clusters"])
    col2.metric("Noise points", summary["noise"])
    col3.metric("Silhouette", "n/a" if summary["silhouette"] is None else summary["silhouette"])

    quality = quality_label(summary["silhouette"])
    if quality == "n/a":
        st.warning("Fewer than 2 clusters found, so there is no silhouette score. Try other settings.")
    elif quality == "good":
        st.success("Good separation: clusters are clear.")
    elif quality == "fair":
        st.info("Fair separation: clusters overlap a bit.")
    else:
        st.warning("Weak separation: clusters overlap a lot.")


def run():
    st.set_page_config(page_title="Clustering Playground", page_icon="🔵")
    st.session_state.setdefault("history", [])

    with st.sidebar:
        points, data_description = sidebar_data()
        algorithm, settings = sidebar_algorithm()
        run_button = st.button("Run clustering", type="primary", disabled=points is None)

    st.title("Clustering Playground")
    st.write("Pick data and an algorithm in the sidebar, then click **Run clustering**.")

    if run_button:
        try:
            with st.spinner("Clustering..."):
                labels = cluster(points, algorithm, **settings)
        except ValueError as error:
            st.error(str(error))
        else:
            summary = summarize(points, labels)
            st.session_state["last"] = {
                "points": points,
                "labels": labels,
                "summary": summary,
                "algorithm": algorithm,
                "data": data_description,
            }
            st.session_state["history"].append({
                "run": len(st.session_state["history"]) + 1,
                "data": data_description,
                "algorithm": algorithm,
                "settings": ", ".join(f"{k}={v}" for k, v in settings.items()),
                "clusters": summary["clusters"],
                "noise": summary["noise"],
                "silhouette": summary["silhouette"],
            })
            st.toast("Clustering done", icon="✅")

    if "last" in st.session_state:
        show_result(st.session_state["last"])
    else:
        st.info("No results yet.")

    if st.session_state["history"]:
        st.subheader("Run history")
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)


if __name__ == "__main__":
    run()
