from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

MODEL_PATH = Path(__file__).with_name("model.joblib")

# Form name, model column, display label, unit.
FIELDS = [
    ("air", "Air temperature [K]", "Air temperature", "K"),
    ("process", "Process temperature [K]", "Process temperature", "K"),
    ("speed", "Rotational speed [rpm]", "Rotational speed", "rpm"),
    ("torque", "Torque [Nm]", "Torque", "Nm"),
    ("wear", "Tool wear [min]", "Tool wear", "min"),
]
NUMERIC = [column for _, column, _, _ in FIELDS]
INPUTS = NUMERIC + ["Type"]
ENGINEERED = ["Temperature difference [K]", "Mechanical power estimate [W]", "Torque x tool wear"]
FEATURE_LABELS = {column: label for _, column, label, _ in FIELDS} | {
    "Temperature difference [K]": "Temperature difference",
    "Mechanical power estimate [W]": "Mechanical power estimate",
    "Type_L": "Product type L", "Type_M": "Product type M", "Type_H": "Product type H",
}


def add_features(frame):
    return frame.assign(**{
        ENGINEERED[0]: frame[NUMERIC[1]] - frame[NUMERIC[0]],
        ENGINEERED[1]: frame[NUMERIC[3]] * frame[NUMERIC[2]] * (2 * np.pi / 60),
        ENGINEERED[2]: frame[NUMERIC[3]] * frame[NUMERIC[4]],
    })


@lru_cache(maxsize=1)
def load_model():
    bundle = joblib.load(MODEL_PATH)
    classifier = bundle["model"].named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier, feature_perturbation="tree_path_dependent")
    return bundle, explainer


def predict(readings):
    bundle, explainer = load_model()
    pipeline = bundle["model"]
    positive = list(pipeline.classes_).index(1)
    frame = add_features(pd.DataFrame([readings], columns=INPUTS))
    score = float(pipeline.predict_proba(frame)[0, positive])
    preprocess = pipeline.named_steps["preprocess"]
    transformed = pd.DataFrame(
        preprocess.transform(frame), columns=preprocess.get_feature_names_out()
    )
    attribution = explainer(transformed)[0, :, positive]
    reference = float(attribution.base_values)
    if not np.isclose(reference + attribution.values.sum(), score, atol=1e-6):
        raise RuntimeError("SHAP contributions do not reconstruct the model score.")

    order = np.argsort(-np.abs(attribution.values), kind="stable")
    cumulative = reference
    rows = []
    for index in order:
        effect = float(attribution.values[index])
        if abs(effect) < 1e-12:
            continue
        name = attribution.feature_names[index]
        next_score = cumulative + effect
        rows.append({
            "feature": FEATURE_LABELS.get(name, name), "effect": effect,
            "start": cumulative, "end": next_score,
            "direction": "raise" if effect > 0 else "lower",
        })
        cumulative = next_score

    # Keep the threshold, reference and all intermediate waterfall values in view.
    positions = [reference, score, bundle["threshold"]]
    positions.extend(point for row in rows for point in (row["start"], row["end"]))
    low, high = min(0, *positions), max(1, *positions)

    def position(value):
        return f"{100 * (value - low) / (high - low):.4f}"

    for row in rows:
        row["left"] = position(min(row["start"], row["end"]))
        row["width"] = f"{100 * abs(row['effect']) / (high - low):.4f}"
        row["value"] = f"{row['effect']:+.4f}"

    threshold = bundle["threshold"]
    return {
        "alert": score >= threshold, "score": score, "threshold": threshold,
        "score_percent": f"{100 * score:.4f}",
        "threshold_percent": f"{100 * threshold:.4f}",
        "reference": reference, "rows": rows, "top": rows[0] if rows else None,
        "reference_position": position(reference), "score_position": position(score),
        "threshold_position": position(threshold),
    }
