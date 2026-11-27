"""Reproduce the selected notebook forest and validation threshold."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from dashboard.model import ENGINEERED, INPUTS, MODEL_PATH, NUMERIC, add_features


def train(csv_path):
    target = "Machine failure"
    data = pd.read_csv(csv_path).drop_duplicates().dropna(subset=[target])
    X, y = data[INPUTS], data[target].astype(int)
    train_x, held_x, train_y, held_y = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42
    )
    val_x, test_x, val_y, test_y = train_test_split(
        held_x, held_y, test_size=0.5, stratify=held_y, random_state=42
    )
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC + ENGINEERED),
        ("category", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), ["Type"]),
    ], verbose_feature_names_out=False)
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=1
        )),
    ]).fit(add_features(train_x), train_y)
    validation_scores = model.predict_proba(add_features(val_x))[:, 1]
    precision, recall, thresholds = precision_recall_curve(val_y, validation_scores)
    precision, recall = precision[:-1], recall[:-1]
    denominator = 4 * precision + recall
    f2 = np.divide(5 * precision * recall, denominator, out=np.zeros_like(precision), where=denominator != 0)
    threshold = float(thresholds[np.lexsort((thresholds, precision, f2))[-1]])

    test_scores = pd.Series(model.predict_proba(add_features(test_x))[:, 1], index=test_x.index)
    tn, fp, fn, tp = confusion_matrix(test_y, test_scores.ge(threshold), labels=[0, 1]).ravel()
    failure = test_scores[test_y.eq(1)].idxmax()
    healthy = test_scores[test_y.eq(0)].idxmin()
    bundle = {
        "model": model, "threshold": threshold,
        "examples": {"failure": test_x.loc[failure].to_dict(), "healthy": test_x.loc[healthy].to_dict()},
        "metrics": {
            "caught": int(tp), "failures": int(tp + fn), "false_alarms": int(fp),
            "test_rows": len(test_y), "ap": float(average_precision_score(val_y, validation_scores)),
        },
    }
    with NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        os.replace(temporary_path, MODEL_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {MODEL_PATH.name}. Threshold {threshold:.4f}. Test confusion matrix: {tn}, {fp}, {fn}, {tp}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "ai4i2020.csv")
    train(parser.parse_args().csv)
