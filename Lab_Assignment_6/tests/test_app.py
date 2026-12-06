from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "src" / "app.py")
SAMPLE_CSV = ROOT / "data" / "sample_points.csv"


def open_app():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def click_run(at):
    at.button[0].click().run()
    assert not at.exception


def test_app_loads_with_no_results_yet():
    at = open_app()
    assert at.title[0].value == "Clustering Playground"
    assert len(at.metric) == 0
    assert any("No results yet" in info.value for info in at.info)


def test_run_button_shows_metrics_and_one_history_row():
    at = open_app()
    click_run(at)

    assert [m.label for m in at.metric] == ["Clusters found", "Noise points", "Silhouette"]
    assert at.metric[0].value == "3"
    assert len(at.session_state["history"]) == 1
    assert at.session_state["history"][0]["algorithm"] == "kmeans"


def test_every_click_adds_a_history_row():
    at = open_app()
    click_run(at)
    click_run(at)
    assert len(at.session_state["history"]) == 2


def test_choosing_dbscan_swaps_the_sliders():
    at = open_app()
    assert at.slider(key="k") is not None

    at.selectbox(key="algorithm").select("dbscan").run()
    assert not at.exception
    assert at.slider(key="eps") is not None
    assert at.slider(key="min_samples") is not None
    assert "k" not in [s.key for s in at.slider]


def test_dbscan_on_moons_runs():
    at = open_app()
    at.selectbox(key="shape").select("moons")
    at.selectbox(key="algorithm").select("dbscan").run()
    click_run(at)

    assert at.session_state["history"][0]["algorithm"] == "dbscan"
    assert at.session_state["history"][0]["clusters"] == 2


def test_single_cluster_shows_warning_and_no_score():
    at = open_app()
    at.selectbox(key="shape").select("circles")
    at.selectbox(key="algorithm").select("dbscan").run()
    at.slider(key="eps").set_value(1.0).run()
    click_run(at)

    assert at.metric[0].value == "1"
    assert at.metric[2].value == "n/a"
    assert any("Fewer than 2 clusters" in w.value for w in at.warning)


def upload(at, name, content):
    at.radio(key="source").set_value("Upload CSV").run()
    at.file_uploader(key="upload").set_value((name, content, "text/csv")).run()
    assert not at.exception


def test_uploading_the_sample_file_and_running():
    at = open_app()
    upload(at, "sample_points.csv", SAMPLE_CSV.read_bytes())

    assert any("Loaded 60 points" in s.value for s in at.success)
    assert not at.button[0].disabled
    click_run(at)
    assert at.session_state["history"][0]["data"] == "uploaded, 60 pts"
    assert at.metric[0].value == "3"


def test_uploading_a_bad_file_shows_error_and_disables_run():
    at = open_app()
    upload(at, "bad.csv", b"a,b\n1,2\n3,4\n")

    assert any("columns named x and y" in e.value for e in at.error)
    assert at.button[0].disabled


def test_upload_mode_without_file_disables_run_button():
    at = open_app()
    at.radio(key="source").set_value("Upload CSV").run()
    assert not at.exception
    assert at.button[0].disabled
    assert any("Upload a CSV" in info.value for info in at.info)
