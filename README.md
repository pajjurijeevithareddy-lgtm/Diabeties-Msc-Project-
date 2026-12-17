# Diabetes Risk Self-Check

A machine learning project that estimates whether an adult is at risk of diabetes or prediabetes from
**21 lifestyle and health survey answers, with no blood test**. It includes the full analysis notebook,
a fairness audit, model explanations, and a small web app.

> **This is not a medical tool.** It is a student research project. It cannot diagnose diabetes.
> Only a blood test can do that.

**Live app:** _add the Streamlit link here after deploying_

![The app showing a higher-risk result](app_screenshots/05_result_higher_risk.png)

## What is in this repository

```
├── 01_Diabetes_Project_Notebook.ipynb   # the whole analysis, already run, with observations
├── app.py                               # the Streamlit web app
├── risk_model.py                        # loads the model, works out the result and the explanation
├── rebuild_model.py                     # trains the same model again if the saved file will not open
├── test_app.py                          # tests for the app
├── run_app.bat                          # Windows: double-click to start the app
├── requirements.txt                     # Python packages
├── data/raw/cdc_diabetes.csv            # the dataset
├── models/best_model.pkl                # the saved final model
├── figures/                             # 23 plots from the notebook
├── results/                             # result tables (CSV / JSON) and app test results
└── app_screenshots/                     # screenshots of the running app
```

## The data

CDC Diabetes Health Indicators (BRFSS 2015): 253,680 anonymised survey responses from the United States.

- Kaggle: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- Also hosted by the UCI Machine Learning Repository (dataset 891)

The file in `data/raw/` is the UCI copy. The target is `Diabetes_binary`
(0 = no diabetes, 1 = prediabetes or diabetes). About 14% of people are in the diabetes class.

## What the notebook does

1. Cleans the data and checks for repeated rows.
2. Explores the data and ranks the features with four methods.
3. Adds four engineered features (25 features in total).
4. Splits the data 60 / 20 / 20 into training, validation and test sets **before** any scaling.
5. Compares four ways of handling class imbalance and uses class weights.
6. Trains seven models, tunes the best three, and chooses the model and the decision threshold on the validation set.
7. Evaluates once on the test set.
8. Audits fairness across sex, age, income and education (Fairlearn).
9. Explains the model with SHAP.
10. Saves the model and checks that the saved file reproduces the results.

## Results on the test set (50,736 people the model never saw)

| Measure | Value |
|---|---|
| Final model | Gradient Boosting, decision threshold 0.45 |
| ROC-AUC | 0.826 |
| Recall (share of diabetes cases caught) | 0.831 |
| Precision (share of flagged people who have diabetes) | 0.289 |
| F1 / F2 | 0.429 / 0.604 |
| Accuracy | 0.692 |

The model catches 5,872 of 7,069 people with diabetes. To do that it flags 40% of all people,
and about 71% of the people it flags do not have diabetes.

### Fairness

| Attribute | Equalized-odds gap (lower is fairer) |
|---|---|
| Sex | 0.068 |
| Income | 0.428 |
| Education | 0.450 |
| Age | 0.822 |

The model is close to equal for men and women. It is **not** equal across age, income or education groups,
and it misses most cases in adults under 40.

## Limitations

- Precision is low, so most people who get a "higher risk" result do not have diabetes.
- The model's scores are not real probabilities, so the app shows a risk level and not a percentage.
- Performance is unequal across age, income and education groups.
- The data is self-reported, from the United States, from 2015. Results may not transfer to other countries or to today.
- "Diabetes" in the data means a doctor had already told the person, so undiagnosed cases are counted as healthy.
- The target mixes prediabetes and diabetes in one class.

## Run the app on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. On Windows you can double-click `run_app.bat` instead.

The saved model was made with scikit-learn 1.9.1. If your computer has a different version and the file
will not open, the app trains the same model again automatically (about one minute, the first time only).

The app does not save or log the answers you enter.

## Run the notebook

```bash
pip install -r requirements.txt
jupyter notebook 01_Diabetes_Project_Notebook.ipynb
```

Run the cells from top to bottom. A full run takes about 14 minutes on a 2-core CPU. No GPU is needed.

## Run the tests

```bash
python test_app.py
```

The tests check the app on the full unseen test set, on the real app screen, and on hand-made examples.

## Libraries used for the saved results

Python 3.13, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0,
imbalanced-learn 0.14.2, fairlearn 0.15.0, shap 0.54.1, streamlit 1.68.0.
With other versions the numbers may differ slightly.
