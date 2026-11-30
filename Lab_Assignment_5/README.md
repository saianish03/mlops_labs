# Lab Assignment 5 - Digit Classifier with MLflow (Experiment Tracking Labs - MLflow Lab 1)

We train many models on handwritten digit pictures. MLflow remembers every try and we can look at them in a web page, pick the best one, give it a name, and use it by that name.

## Original lab and what I changed

Original lab: [Experiment Tracking Labs - MLflow Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1)

| Part | Original | Mine |
|---|---|---|
| Problem | Predict a number (regression) on Diabetes and Wine CSV data | Classify digit pictures (10 classes) |
| Data | Diabetes data, plus a CSV downloaded from a URL | Digits dataset built into scikit-learn, no download |
| Experiments | One model, one run at a time | A sweep of 9 runs over 3 model types |
| What is logged | Settings and scores | Settings, scores, tags, confusion matrix picture, model with input example |
| Finding best model | Look at UI, copy run id by hand | Code searches MLflow and picks best by f1 score |
| Using the model | Hard-coded `mlruns/...` folder path | Model Registry: register once, load by name and alias `champion` |
| Storage | Plain files (cannot use registry) | SQLite database (registry works) |
| Code | Notebooks | Python scripts you run from the terminal |
| Tests and versions | None, no versions | 13 pytest tests, versions pinned |

## What I built

- **Data:** Digits dataset from scikit-learn. 1,797 pictures, each 8x8 pixels (64 numbers), digits 0 to 9.
- **Models:** Logistic Regression, Random Forest, SVM. 3 settings each, so 9 runs.
- **Score:** f1 (macro) and accuracy on test pictures.
- **Registry:** The best model is saved as `digits-classifier` with alias `champion`.
- **Serving:** MLflow can run the champion as a web service. A small client sends digits and prints the answers.

## Files

```
Lab_Assignment_5/
├── src/
│   ├── __init__.py
│   ├── train.py              runs the 9 runs, logs everything to MLflow
│   ├── register.py           finds best run, registers it, sets alias "champion"
│   └── predict.py            predicts with champion (local or from served model)
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py      pytest tests
├── requirements.txt          packages to run (versions pinned)
├── requirements-dev.txt      adds pytest (versions pinned)
├── .gitignore
└── README.md
```

Made when you run it (not saved in git): `mlflow.db` (the database) and `mlruns/` (models and pictures).

## Setup (do one time)

You need Python 3.10 or newer. Open terminal inside the `Lab_Assignment_5` folder.

1. Make virtual environment:
   ```
   python3 -m venv venv
   ```
2. Turn it on:
   ```
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```
3. Install packages (includes pytest):
   ```
   pip install -r requirements-dev.txt
   ```

## Run it

Stay in the `Lab_Assignment_5` folder for every step.

1. Run the tests (takes about 1 minute):
   ```
   python -m pytest -q
   ```

2. Train all 9 models. Each one is saved as an MLflow run:
   ```
   python -m src.train
   ```
   You will see one line per run with its f1 score.

3. Open the MLflow web page:
   ```
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
   ```
   Open http://localhost:5001 in browser. Click experiment **digits-classifier**. Things to try:
   - **Table view:** all 9 runs, with settings and scores side by side.
   - **Chart view:** pick runs and compare scores.
   - Select 2 or more runs and click **Compare**.
   - Click one run. See params, metrics, tags, and the **confusion_matrix.png** under Artifacts.
   - Click **model** under Artifacts to see the input and output shape (signature).

   The 9 runs:

   ![Runs table](screenshots/2_ui_runs_table.png)

   The confusion matrix of the best run (SVM, `C=10`, `gamma=0.001`). Almost every digit is on the diagonal, which means it was guessed right:

   ![Run details](screenshots/3_ui_run_details.png)

   Press `Ctrl + C` to stop the page when done.

4. Register the best model:
   ```
   python -m src.register
   ```
   It prints which run won. Now open the **Models** tab in the web page. You will see `digits-classifier` with alias `champion`.

   ![Model registry](screenshots/4_ui_model_registry.png)

5. Predict with the champion model, by name (no run ids):
   ```
   python -m src.predict --n 5
   ```
   It prints each predicted digit next to the real digit.

6. Serve the champion as a web service (keep this terminal open):
   ```
   mlflow models serve -m "models:/digits-classifier@champion" --env-manager local -h 127.0.0.1 -p 5002
   ```
   Wait until it says it is listening. Then open a **second terminal** (turn on the venv again) and run:
   ```
   python -m src.predict --n 5 --url http://127.0.0.1:5002/invocations
   ```
   The answers come from the running service. Left: the service. Right: the client.

   ![Served prediction](screenshots/5_predict_served.png)

   Press `Ctrl + C` in the first terminal to stop it.

## Ports

| What | Port |
|---|---|
| MLflow web page | 5001 |
| Served model | 5002 |

Port busy? Change the number in the command.

## Run it again

- Run step 2 again to add 9 more runs. Step 4 then makes version 2 and moves `champion` to it. Old versions stay.
- Start from zero: stop everything, then delete `mlflow.db` and the `mlruns` folder.

## Good to know

- The database and model files live in the folder where you run the commands. Always run from `Lab_Assignment_5`.
- Tests use their own temporary database. They never touch your real runs.
- `--env-manager local` means the service uses your current venv, so it starts fast.
- To use another database, set `MLFLOW_TRACKING_URI` before running the commands.
