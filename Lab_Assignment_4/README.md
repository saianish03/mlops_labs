# Lab Assignment 4 - Wine Classifier in Docker (Docker Labs - Lab 1)

An machine learning training script inside a Docker container. You run the container, it trains a wine classifier, and saves the model on your own computer.

## Original lab and what I changed

Original lab: [Docker Labs - Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab1)

| Part | Original | Mine |
|---|---|---|
| Problem | Random Forest on Iris | Wine classifier, choose `svm` or `knn` |
| Settings | None, hard-coded | Command line: `--model`, `--test-size`, `--output-dir` |
| Model output | Saved inside the container, lost when it stops | Saved to a folder on your computer (Docker volume) |
| Dockerfile | One stage, `python:3.10` | 3 stages (base, test, runtime), slim pinned Python, non-root user |
| Packages | No versions | Every version pinned |
| Tests | None | pytest tests, run automatically inside Docker build |
| Extra files | None | `.dockerignore`, `.gitignore`, `requirements-dev.txt` |

## What I built

- **Data:** Wine dataset from scikit-learn (178 wines, 13 chemical numbers, 3 wine types). No download needed.
- **Models:** `svm` (default) or `knn`. Both scale the data first.
- **Script:** `src/train.py` trains, scores (accuracy and f1), and saves `model.joblib` and `metrics.json`.
- **Docker image:** Runs the script. Extra words after the image name go to the script.
- **Tests:** 13 pytest tests check the data, both models, bad input, saved files, and the full command.

## Files

```
Lab_Assignment_4/
├── src/
│   ├── __init__.py
│   └── train.py              the training script
├── tests/
│   ├── __init__.py
│   └── test_train.py         pytest tests
├── Dockerfile                3 stages: base, test, runtime
├── .dockerignore             files Docker should skip
├── requirements.txt          packages to run (versions pinned)
├── requirements-dev.txt      adds pytest (versions pinned)
└── README.md
```

## How the Dockerfile works

| Stage | What it do |
|---|---|
| `base` | Python 3.12.16 slim + packages from `requirements.txt` |
| `test` | Adds pytest, runs all tests. **If a test fails, the build stops.** |
| `runtime` | Final small image. No pytest, no tests. Runs as normal user, not root |

Packages are copied and installed before our code, so Docker can reuse that step when only code changes (faster rebuilds).

## Setup (do one time)

You need **Docker Desktop** installed and running. Nothing else. No Python needed on your computer.

Open terminal inside the `Lab_Assignment_4` folder.

## Run it

1. Run the tests (this builds the `test` stage):
   ```
   docker build --target test -t wine-trainer:test .
   ```
   If it finishes with no error, all tests passed.

2. Build the real image:
   ```
   docker build -t wine-trainer:v1 .
   ```

3. Run it, and save the results to an `output` folder on your computer:
   ```
   docker run --rm -v "$(pwd)/output:/output" wine-trainer:v1
   ```
   You will see the scores printed. Now look in `output/`:
   - `model.joblib` - the trained model
   - `metrics.json` - the scores

4. Try other settings (everything after the image name goes to the script):
   ```
   docker run --rm -v "$(pwd)/output:/output" wine-trainer:v1 --model knn --test-size 0.3
   ```

5. See all options:
   ```
   docker run --rm wine-trainer:v1 --help
   ```

6. (Optional) Save the image to a file, to share it:
   ```
   docker save wine-trainer:v1 -o wine-trainer.tar
   ```
   Someone else loads it with `docker load -i wine-trainer.tar`.

## Settings

| Option | Default | What it do |
|---|---|---|
| `--model` | `svm` | `svm` or `knn` |
| `--test-size` | `0.2` | Share of wines kept for testing. Must be between 0 and 1 |
| `--output-dir` | `/output` | Where to save files inside the container |

Bad value (for example `--model tree`) stops with an error and a non-zero exit code.

## Good to know

- `-v "$(pwd)/output:/output"` links your `output` folder to the container's `/output`. Without it, files are lost when the container stops.
- `--rm` deletes the container after it finishes, so they do not pile up.
- `docker build .` with no `--target` builds the last stage (`runtime`) and skips tests. That is why step 1 is separate.
- Linux: if you cannot write to `output/`, add `--user "$(id -u):$(id -g)"` to `docker run`.
- Clean up when done: `docker rmi wine-trainer:v1 wine-trainer:test`
