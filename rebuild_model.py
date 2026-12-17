"""Rebuild the model file for this computer.

A model file saved with one version of numpy / scikit-learn sometimes cannot be opened with another.
This script first checks whether models/best_model.pkl opens here. If it does, nothing is done.
If it does not, the same model is trained again from the raw data, with the same steps and the
same random seed as notebook Sections 5, 8, 9, 10, 12 and 13, and saved as models/best_model_local.pkl.
The original file is never changed.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

FOLDER = Path(__file__).parent
ORIGINAL = FOLDER / "models" / "best_model.pkl"
LOCAL = FOLDER / "models" / "best_model_local.pkl"
SEED, THRESHOLD, BMI_CAPS = 42, 0.45, (15, 60)
NUMERIC = ["BMI", "MentHlth", "PhysHlth", "HealthScore", "LifestyleRisk", "BMI_x_Age"]


def add_engineered_features(frame):
    out = frame.copy()
    out["BMI_cat"] = pd.cut(out["BMI"], bins=[-np.inf, 18.5, 25, 30, np.inf], labels=False, right=False).astype(int)
    out["HealthScore"] = out["GenHlth"] + out["MentHlth"] / 30 * 2 + out["PhysHlth"] / 30 * 2
    out["LifestyleRisk"] = (out["Smoker"] + out["HvyAlcoholConsump"]
                            + (1 - out["PhysActivity"]) + (1 - out["Fruits"]) + (1 - out["Veggies"]))
    out["BMI_x_Age"] = out["BMI"] * out["Age"]
    return out


def main():
    try:
        joblib.load(ORIGINAL)
        print("The original model file opens on this computer. Nothing to rebuild.")
        return
    except Exception as error:
        print("The original model file does not open here:", type(error).__name__)
        print("Training the same model again on this computer (about one minute)...")

    raw = pd.read_csv(FOLDER / "data" / "raw" / "cdc_diabetes.csv")
    raw_features = [c for c in raw.columns if c not in ("ID", "Diabetes_binary")]
    data = raw[raw_features].astype(float)
    data["BMI"] = data["BMI"].clip(*BMI_CAPS)
    data = add_engineered_features(data)
    features = list(data.columns)
    y = raw["Diabetes_binary"].astype(int)

    # same 60 / 20 / 20 split as notebook Section 9
    X_trainval, X_test, y_trainval, y_test = train_test_split(data, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, _, y_train, _ = train_test_split(X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=SEED)

    scaler = StandardScaler().fit(X_train[NUMERIC])
    def scale(frame):
        out = frame.copy(); out[NUMERIC] = scaler.transform(frame[NUMERIC]); return out

    model = GradientBoostingClassifier(n_estimators=150, random_state=SEED)
    model.fit(scale(X_train), y_train, sample_weight=compute_sample_weight("balanced", y_train))

    flag = model.predict_proba(scale(X_test))[:, 1] >= THRESHOLD
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, flag).ravel())
    here = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    notebook = json.load(open(FOLDER / "results" / "final_summary.json"))["confusion_matrix_test"]

    joblib.dump({"model": model, "model_name": "GradientBoosting (baseline)", "threshold": THRESHOLD, "scaler": scaler,
                 "numeric_cols": NUMERIC, "raw_feature_order": raw_features, "feature_order": features,
                 "bmi_caps": BMI_CAPS, "random_state": SEED,
                 "library_versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}, LOCAL)
    print("Saved:", LOCAL.name)
    print("Test result on this computer:", here)
    print("Test result in the notebook :", notebook)
    print("SAME as the notebook." if here == notebook else
          "NOT exactly the same as the notebook (different library versions). The differences are shown above.")


if __name__ == "__main__":
    main()
