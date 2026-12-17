"""Tests for the diabetes self-check app.

Run with:   python test_app.py
Test 1 - the app's model code on the full unseen test set (must match the notebook).
Test 2 - the real app screen, filled in automatically with unseen test rows.
Test 3 - hand-made example people, including extreme answers.
Results are saved in results/app_test_*.csv
"""
import json
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

import risk_model

warnings.filterwarnings("ignore")
FOLDER = Path(__file__).parent
RESULTS = FOLDER / "results"
art = risk_model.load_artefacts()

RADIO_KEYS = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
              "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk"]
GENERAL_HEALTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]
HEIGHT_CM = 170


def unseen_test_rows():
    """Rebuild the notebook's test split: 50,736 rows the model never saw in training or tuning."""
    raw = pd.read_csv(FOLDER / "data" / "raw" / "cdc_diabetes.csv")
    _, test = train_test_split(raw, test_size=0.20, stratify=raw["Diabetes_binary"], random_state=art["random_state"])
    return test


def fill_and_submit(person):
    """Open the app, type one person's answers into the real widgets, press the button."""
    app = AppTest.from_file(str(FOLDER / "app.py"), default_timeout=60).run()
    bmi = int(min(max(person["BMI"], art["bmi_caps"][0]), art["bmi_caps"][1]))
    app.number_input(key="height").set_value(HEIGHT_CM)
    app.number_input(key="weight").set_value(round(bmi * (HEIGHT_CM / 100) ** 2))
    app.radio(key="Sex").set_value("Male" if person["Sex"] == 1 else "Female")
    app.selectbox(key="Age").set_value(app.selectbox(key="Age").options[int(person["Age"]) - 1])
    app.selectbox(key="Education").set_value(app.selectbox(key="Education").options[int(person["Education"]) - 1])
    app.selectbox(key="Income").set_value(app.selectbox(key="Income").options[int(person["Income"]) - 1])
    app.select_slider(key="GenHlth").set_value(GENERAL_HEALTH[int(person["GenHlth"]) - 1])
    app.slider(key="PhysHlth").set_value(int(person["PhysHlth"]))
    app.slider(key="MentHlth").set_value(int(person["MentHlth"]))
    for key in RADIO_KEYS:
        app.radio(key=key).set_value("Yes" if person[key] == 1 else "No")
    app.button[0].click()
    app.run()
    assert not app.exception, app.exception
    shown = " ".join(e.value for e in list(app.error) + list(app.info))
    result = "Higher risk" if "Higher risk" in shown else "Lower risk" if "Lower risk" in shown else "NO RESULT"
    score_line = [m.value for m in app.markdown if "Model score" in m.value][0]
    score = float(score_line.split("**")[1])
    under_40_warning = any("under 40" in w.value for w in app.warning)
    return result, score, under_40_warning


# ---------------------------------------------------------------- Test 1
print("TEST 1 - model code on the full unseen test set")
test = unseen_test_rows()
score, flag = risk_model.predict(test, art)
tn, fp, fn, tp = confusion_matrix(test["Diabetes_binary"], flag).ravel()
auc = roc_auc_score(test["Diabetes_binary"], score)
expected = json.load(open(RESULTS / "final_summary.json"))["confusion_matrix_test"]
got = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
print("  rows:", len(test), "| app:", got, "| notebook:", expected, "| ROC-AUC:", round(auc, 3))
assert got == expected, "The app does not reproduce the notebook's test result"
pd.DataFrame([{"Rows": len(test), "True negatives": tn, "False positives": fp, "False negatives": fn,
               "True positives": tp, "Recall": round(tp / (tp + fn), 3), "Precision": round(tp / (tp + fp), 3),
               "ROC-AUC": round(auc, 3), "Matches notebook": got == expected}]
             ).to_csv(RESULTS / "app_test_1_unseen_test_set.csv", index=False)
print("  PASS")

# ---------------------------------------------------------------- Test 2
print("TEST 2 - the real app screen with 30 unseen test rows")
sample = test.sample(30, random_state=1)
direct_score, direct_flag = risk_model.predict(sample, art)
rows = []
for (row_id, person), s, f in zip(sample.iterrows(), direct_score, direct_flag):
    result, screen_score, warned = fill_and_submit(person)
    rows.append({"Dataset row": row_id, "Age band": int(person["Age"]), "BMI": int(person["BMI"]),
                 "Really has diabetes": int(person["Diabetes_binary"]),
                 "Result on screen": result, "Score on screen": screen_score,
                 "Score from model code": round(float(s), 3),
                 "Screen matches model": result == ("Higher risk" if f == 1 else "Lower risk")
                                         and abs(screen_score - float(s)) < 0.0006,
                 "Under-40 warning shown": warned, "Under-40 warning expected": person["Age"] <= 4})
ui = pd.DataFrame(rows)
ui.to_csv(RESULTS / "app_test_2_screen_vs_model.csv", index=False)
print(ui.to_string(index=False))
assert ui["Screen matches model"].all()
assert (ui["Under-40 warning shown"] == ui["Under-40 warning expected"]).all()
correct = ((ui["Result on screen"] == "Higher risk") == (ui["Really has diabetes"] == 1)).sum()
print(f"  PASS - screen matched the model for all {len(ui)} people; the result agreed with the real label for {correct} of {len(ui)}")

# ---------------------------------------------------------------- Test 3
print("TEST 3 - hand-made example people")
base = {"HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 23, "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
        "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 1, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0, "Age": 3, "Education": 6, "Income": 8}
people = {
    "Healthy woman, 30-34, BMI 23": base,
    "Man, 50-54, BMI 29, high blood pressure, good health": {**base, "Sex": 1, "Age": 7, "BMI": 29, "HighBP": 1, "GenHlth": 3, "Income": 6, "Education": 4},
    "Woman, 65-69, BMI 36, high BP and cholesterol, fair health": {**base, "Age": 10, "BMI": 36, "HighBP": 1, "HighChol": 1, "GenHlth": 4, "PhysHlth": 10, "PhysActivity": 0, "Income": 3, "Education": 4},
    "Lowest possible answers (every option at its first value)": {**{k: 0 for k in base}, "BMI": 15, "GenHlth": 1, "Age": 1, "Education": 1, "Income": 1},
    "Highest possible answers (every option at its last value)": {**{k: 1 for k in base}, "BMI": 60, "GenHlth": 5, "MentHlth": 30, "PhysHlth": 30, "Age": 13, "Education": 6, "Income": 8},
}
rows = []
for name, person in people.items():
    result, screen_score, warned = fill_and_submit(person)
    rows.append({"Example person": name, "Result on screen": result, "Score on screen": screen_score,
                 "Under-40 warning shown": warned})
hand = pd.DataFrame(rows)
hand.to_csv(RESULTS / "app_test_3_example_people.csv", index=False)
print(hand.to_string(index=False))
assert (hand["Result on screen"] != "NO RESULT").all()
print("  PASS - the app gave a result for every example without errors")
print("\nALL TESTS PASSED")
