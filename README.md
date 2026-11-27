# MechGuard | Machine Breakdown Prediction

MechGuard is a predictive maintenance demo that classifies a machine's current operating readings and explains the result. Enter a product type and five sensor readings in the Django dashboard to get a failure score, an alert decision, and a TreeSHAP waterfall showing which features raised or lowered the score.

## Dashboard screenshots

**Failure alert** on a held-out example. The score crosses the alert threshold, and the waterfall shows the contributions from the reference score to the final score.

![Failure alert dashboard with operating readings, threshold, and TreeSHAP waterfall](Document%20and%20report/screenshots/failure-alert.png)

**No failure alert** on a second held-out example. The score stays below the same threshold.

![No failure alert dashboard with operating readings, threshold, and TreeSHAP waterfall](Document%20and%20report/screenshots/no-alert.png)

## Quick start

From the repository root, use Python 3.11 to create a virtual environment, install the dependencies, train the model, and start Django.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r "Source Code/django/requirements.txt"
.\.venv\Scripts\python.exe "Source Code/django/train_dashboard_model.py"
.\.venv\Scripts\python.exe "Source Code/django/manage.py" runserver 127.0.0.1:8000
```

**macOS and Linux**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r "Source Code/django/requirements.txt"
.venv/bin/python "Source Code/django/train_dashboard_model.py"
.venv/bin/python "Source Code/django/manage.py" runserver 127.0.0.1:8000
```

Open [the local dashboard](http://127.0.0.1:8000/). Try **Failure example** and **No-alert example**, or enter your own readings and select **Classify reading**. The [demo examples](data/demo_examples.csv) include ten sample readings with expected scores and decisions. Try **Just below the threshold** and **Lower-scoring alert** to see decisions on either side of the cutoff.

Training generates `Source Code/django/dashboard/model.joblib`, which is excluded from Git. Retrain after changing the dataset or training code and restart Django to load the new bundle. The development server is configured for local use.

## Architecture

```mermaid
flowchart LR
    subgraph Training["Offline training"]
        CSV["data/ai4i2020.csv"] --> Split["Stratified train, validation, and test split"]
        Split --> Fit["Fit preprocessing and random forest"]
        Fit --> Tune["Select alert threshold on validation data"]
        Tune --> Evaluate["Evaluate on held-out test data"]
        Evaluate --> Bundle["Joblib model bundle"]
    end
    subgraph Inference["Django dashboard"]
        Form["Operating readings"] --> Features["Validate and engineer features"]
        Features --> Predict["Compute score and TreeSHAP contributions"]
        Predict --> View["Render decision and waterfall"]
    end
    Bundle --> Predict
```

The training script exports the fitted preprocessing pipeline and classifier, validation threshold, two held-out presets, and evaluation statistics. Django loads the bundle and caches the fitted model and TreeSHAP explainer. The dashboard raises an alert when the positive-class score meets or exceeds the threshold. It renders the signed feature contributions from the reference score to the prediction.

## What we built

1. **Prepared the data.** We checked duplicates, missing values, and label consistency. The target is the supplied `Machine failure` column. The inputs are product type, air temperature, process temperature, rotational speed, torque, and tool wear. Identifiers and the five failure-mode flags are excluded to prevent target leakage.
2. **Engineered features.** We added the process-to-air temperature difference, estimated mechanical power from torque and rotational speed, and the torque × tool wear interaction. The pipeline uses median imputation for numeric values and most-frequent imputation followed by one-hot encoding for product type.
3. **Compared and tuned models.** We used a stratified 60/20/20 train, validation, and test split. The notebook compares a dummy baseline, logistic regression, and random forests with and without class weighting and engineered features. The selected model is an unweighted, 150-tree random forest with engineered features. We selected the alert threshold by maximizing validation F2, which weights recall more heavily than precision.
4. **Explained predictions.** The notebook includes global TreeSHAP summaries and a per-reading waterfall. The dashboard serves per-reading explanations for both presets and custom inputs.

## Model results

The selected forest achieved **0.863 validation average precision**. With the validation-selected threshold of **0.4269**, it produced the following results on **2,000 held-out observations**.

| Metric | Result |
| --- | ---: |
| Failures caught | 58 |
| Failures missed | 10 |
| False alerts | 6 |
| Correct no-alert decisions | 1,926 |
| Failure recall | 85.3% |
| Alert precision | 90.6% |

The benchmark uses synthetic data. Scores describe the model's classification of a supplied reading. The project establishes neither a verified warning lead time nor performance on production equipment.

## Repository guide

| Path | Purpose |
| --- | --- |
| [machine_breakdown_prediction.ipynb](Source%20Code/notebooks/machine_breakdown_prediction.ipynb) | Data exploration, baseline comparisons, evaluation, SHAP plots, and an interactive notebook demo |
| [train_dashboard_model.py](Source%20Code/django/train_dashboard_model.py) | Reproduces the dashboard model, alert threshold, and test results |
| [Source Code/django/](Source%20Code/django/) | Django entry point, dependencies, form, route, inference code, template, and stylesheet |
| [ai4i2020.csv](data/ai4i2020.csv) | Dataset used by the notebook and training script |
| [demo_examples.csv](data/demo_examples.csv) | Sample readings for the dashboard |
| [Document and report/reports/](Document%20and%20report/reports/) | Project lab report |
| [Document and report/presentations/](Document%20and%20report/presentations/) | Project presentation in PowerPoint and PDF |
| [Document and report/screenshots/](Document%20and%20report/screenshots/) | Dashboard screenshots used in this README |

To reproduce the notebook, start Jupyter Notebook or JupyterLab from the repository root and open the notebook under `Source Code/notebooks/`. Use its dependency installation cell if needed, then run all cells.

## Dataset attribution

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository, DOI `10.24432/C5HS5C`. The dataset contains 10,000 synthetic observations and is distributed under CC BY 4.0. [UCI dataset and license](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset)
