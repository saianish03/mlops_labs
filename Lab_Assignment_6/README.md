# Lab Assignment 6 - Clustering Playground in Streamlit (API Labs - Streamlit Labs)

A web page where you pick some points, pick a clustering method, and see how the method groups the points. You change the sliders and click a button. The page shows a picture and scores.

## Original lab and what I changed

Original lab: [API Labs - Streamlit Labs](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/Streamlit_Labs)

| Part | Original | Mine |
|---|---|---|
| Problem | Predict Iris flower type (classification) | Group points into clusters (no labels) |
| Needs a backend | Yes, FastAPI server must be running | No, everything runs inside the Streamlit app |
| Data | 4 sliders, or a JSON file | Generated shapes, or your own CSV file |
| Methods | One saved model | KMeans, DBSCAN, Agglomerative, each with its own sliders |
| Result | One flower name | Picture, cluster count, noise count, silhouette score, quality message |
| History | None | Table of every run you did |
| Code | One file | Logic in `clustering.py`, page in `app.py` |
| Tests and versions | None, no versions | 39 pytest tests (logic and page), versions pinned |

## What I built

- **Data:** Make shapes (`blobs`, `moons`, `circles`) with sliders for number of points and noise. Or upload a CSV with columns `x` and `y`.
- **Methods:** `kmeans`, `dbscan`, `agglomerative`. KMeans and Agglomerative ask for `k` (number of clusters). DBSCAN asks for `eps` and `min_samples`.
- **Results:**
  - Scatter picture. DBSCAN noise points are gray crosses.
  - **Clusters found** and **Noise points**.
  - **Silhouette** score. Higher is better. A message says `good` (0.5 and up), `fair` (0.25 and up), or `weak`.
  - If less than 2 clusters are found, there is no silhouette score and a warning shows.
- **Run history:** A table below the picture keeps every run, so you can compare.
- **Checks:** A bad CSV (missing columns, text instead of numbers, empty cells, fewer than 10 rows) shows a red error box and the button is turned off.

## Files

```
Lab_Assignment_6/
├── src/
│   ├── __init__.py
│   ├── clustering.py         make data, check CSV, cluster, score
│   └── app.py                the Streamlit page
├── data/
│   └── sample_points.csv     60 points to try the uploader
├── tests/
│   ├── __init__.py
│   ├── test_clustering.py    tests for the logic
│   └── test_app.py           tests for the page (Streamlit AppTest)
├── requirements.txt          packages to run (versions pinned)
├── requirements-dev.txt      adds pytest (versions pinned)
├── .gitignore
└── README.md
```

## Setup (do one time)

You need Python 3.10 or newer. Open terminal inside the `Lab_Assignment_6` folder.

1. Make virtual environment:
   ```
   python3 -m venv venv
   ```
2. Turn it on:
   ```
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```
3. Check the venv is really on. This must print a path ending in `Lab_Assignment_6/venv/bin/python`:
   ```
   which python
   ```
   (Windows: `where python`.) If it shows `anaconda` or `homebrew` instead, go back to step 2.
4. Install packages (includes pytest):
   ```
   pip install -r requirements-dev.txt
   ```

## Run it

Stay in the `Lab_Assignment_6` folder for every step.

1. Run the tests:
   ```
   python -m pytest -q
   ```
   All 39 should pass.

2. Start the app:
   ```
   python -m streamlit run src/app.py
   ```
   Browser opens at http://localhost:8501. If it does not, open that link yourself. Press `Ctrl + C` in the terminal to stop.

3. First run. Leave the settings as they are (`blobs`, `kmeans`, `k = 3`) and click **Run clustering**. You see 3 clean groups and a high silhouette score.

   ![First run](screenshots/first_run.png)

4. Try DBSCAN on moons:
   - Data: shape `moons`.
   - Algorithm: `dbscan`. Sliders for `eps` and `min_samples` appear.
   - Click **Run clustering**. DBSCAN follows the two curved moons (silhouette about 0.38). The gray crosses are noise points.

   ![DBSCAN on moons](screenshots/dbscan_moons.png)

   - Now pick `kmeans`, set `k = 2`, and run again. KMeans cuts the moons with a straight line, so each moon is split in a wrong way. But its silhouette is higher (about 0.49).
   - Lesson: silhouette likes round, tight clusters. A higher score does not always mean the better picture. Look at the picture too. Compare the rows in **Run history**.

5. Try your own file:
   - Data source: **Upload CSV**.
   - Upload `data/sample_points.csv`. A preview shows.
   - Click **Run clustering**. Here DBSCAN finds 3 groups and 1 noise point.
   - Now upload a bad file (for example a CSV with columns `a` and `b`) to see the red error box.

   ![CSV upload](screenshots/csv_upload.png)

6. Look at **Run history** at the bottom of the page after a few runs. Every run is one row, so you can compare methods and settings. A run with fewer than 2 clusters has no silhouette score (shown as `None`, like run 4 here):

   ![Run history](screenshots/run_history.png)

## Sliders and options

| Setting | Range | What it do |
|---|---|---|
| Shape | blobs, moons, circles | Shape of the generated points |
| Points | 50 to 1000 | How many points |
| Noise | 0 to 0.5 | How messy the points are |
| Algorithm | kmeans, dbscan, agglomerative | How to group the points |
| k | 2 to 10 | Number of clusters (KMeans, Agglomerative) |
| eps | 0.05 to 1.0 | How close points must be to join (DBSCAN) |
| min_samples | 2 to 20 | Points needed to start a cluster (DBSCAN) |

## Good to know

- Points are scaled before clustering, so `x` and `y` count the same.
- Same settings always give the same picture. Generated data uses a fixed seed.
- The history lives in the browser page. If you refresh the page, it starts empty.
- Port busy? Use another one: `python -m streamlit run src/app.py --server.port 8502`
- Use `python -m streamlit`, not just `streamlit`. Plain `streamlit` can start a copy from another Python (for example Anaconda) that has different package versions.
- Error `'NoneType' object has no attribute 'split'` with `threadpoolctl` in the message? The app is running with Anaconda's old packages, not the venv. Stop it, turn on the venv (Setup step 2), check `which python` (step 3), and start again with `python -m streamlit run src/app.py`.
- Tests do not open a browser. They run the page in memory.
