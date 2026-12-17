"""Model helper for the diabetes self-check app.

Loads the model saved by 01_Diabetes_Screening_Main_v2.ipynb and turns the
21 survey answers into a result and a short explanation.
Nothing in this file saves or logs the answers.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

FOLDER = Path(__file__).parent
MODEL_FILE = FOLDER / "models" / "best_model.pkl"
LOCAL_MODEL_FILE = FOLDER / "models" / "best_model_local.pkl"
SUMMARY_FILE = FOLDER / "results" / "final_summary.json"
AGE_GROUPS_FILE = FOLDER / "results" / "fairness_groups_age.csv"

# Features that overlap are explained together, because their separate
# SHAP values cannot be read one at a time (see notebook Section 16.5).
EXPLANATION_GROUPS = {
    "Weight (BMI) and age": ["BMI", "Age", "BMI_cat", "BMI_x_Age"],
    "General, mental and physical health": ["GenHlth", "MentHlth", "PhysHlth", "HealthScore"],
    "Lifestyle habits": ["Smoker", "HvyAlcoholConsump", "PhysActivity", "Fruits", "Veggies", "LifestyleRisk"],
    "High blood pressure": ["HighBP"],
    "High cholesterol": ["HighChol"],
    "Cholesterol check in the last 5 years": ["CholCheck"],
    "Stroke": ["Stroke"],
    "Heart disease or heart attack": ["HeartDiseaseorAttack"],
    "Difficulty walking or climbing stairs": ["DiffWalk"],
    "Health care coverage": ["AnyHealthcare"],
    "Could not see a doctor because of cost": ["NoDocbcCost"],
    "Sex": ["Sex"],
    "Education": ["Education"],
    "Income": ["Income"],
}


def load_model_file():
    """Open the saved model. If no saved copy opens on this computer, train the same model again.

    A model file saved with one version of scikit-learn / numpy may not open with another,
    so the app tries the local copy, then the original, then rebuilds (about one minute, once).
    """
    for path in (LOCAL_MODEL_FILE, MODEL_FILE):
        if path.exists():
            try:
                return joblib.load(path)
            except Exception:
                pass
    import rebuild_model
    rebuild_model.main()
    return joblib.load(LOCAL_MODEL_FILE)


def load_artefacts():
    """Load the saved model file and the test results the app quotes."""
    art = load_model_file()
    art["explainer"] = shap.TreeExplainer(art["model"])
    with open(SUMMARY_FILE) as f:
        art["summary"] = json.load(f)
    art["age_groups"] = pd.read_csv(AGE_GROUPS_FILE)
    return art


def add_engineered_features(frame):
    """Same four engineered features as notebook Section 8."""
    out = frame.copy()
    out["BMI_cat"] = pd.cut(out["BMI"], bins=[-np.inf, 18.5, 25, 30, np.inf], labels=False, right=False).astype(int)
    out["HealthScore"] = out["GenHlth"] + out["MentHlth"] / 30 * 2 + out["PhysHlth"] / 30 * 2
    out["LifestyleRisk"] = (out["Smoker"] + out["HvyAlcoholConsump"]
                            + (1 - out["PhysActivity"]) + (1 - out["Fruits"]) + (1 - out["Veggies"]))
    out["BMI_x_Age"] = out["BMI"] * out["Age"]
    return out


def prepare(answers, art):
    """Turn raw answers (one row per person) into the 25 scaled model columns."""
    frame = answers[art["raw_feature_order"]].astype(float).copy()
    frame["BMI"] = frame["BMI"].clip(*art["bmi_caps"])
    frame = add_engineered_features(frame)[art["feature_order"]]
    frame[art["numeric_cols"]] = art["scaler"].transform(frame[art["numeric_cols"]])
    return frame


def predict(answers, art):
    """Return the model score and the flag (1 = higher risk) for each row."""
    score = art["model"].predict_proba(prepare(answers, art))[:, 1]
    flag = (score >= art["threshold"]).astype(int)
    return score, flag


def explain(answers, art):
    """For one person: how much each group of answers pushed the score up or down."""
    shap_values = np.asarray(art["explainer"].shap_values(prepare(answers.iloc[[0]], art)))[0]
    by_feature = dict(zip(art["feature_order"], shap_values))
    grouped = {name: sum(by_feature[f] for f in feats) for name, feats in EXPLANATION_GROUPS.items()}
    return pd.Series(grouped).sort_values(key=abs, ascending=False)


def test_facts(art):
    """Plain facts from the notebook's test set, used in the result text."""
    cm = art["summary"]["confusion_matrix_test"]
    young = art["age_groups"][art["age_groups"]["Age"].isin(["18-24", "25-29", "30-34", "35-39"])]
    young_cases = young["Diabetes cases"].sum()
    young_caught = (young["Recall"] * young["Diabetes cases"]).sum()
    return {
        "people_tested": cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"],
        "flagged_with_diabetes_per_100": round(cm["tp"] / (cm["tp"] + cm["fp"]) * 100),
        "not_flagged_with_diabetes_per_100": round(cm["fn"] / (cm["fn"] + cm["tn"]) * 100),
        "cases_missed_per_100": round(cm["fn"] / (cm["fn"] + cm["tp"]) * 100),
        "under_40_caught_per_100": round(young_caught / young_cases * 100),
    }
