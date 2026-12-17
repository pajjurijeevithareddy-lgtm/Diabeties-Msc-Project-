"""Diabetes risk self-check — Streamlit app.

Run with:   streamlit run app.py
The answers are used once to work out the result. The app does not save or log them.
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import risk_model

st.set_page_config(page_title="Diabetes risk self-check", page_icon="🩺", layout="centered")

# ---------------------------------------------------------------- answer options
# Each option shows plain words to the user and maps to the number code the model was trained on.
YES_NO = {"No": 0, "Yes": 1}
SEX = {"Female": 0, "Male": 1}
AGE = {"18-24": 1, "25-29": 2, "30-34": 3, "35-39": 4, "40-44": 5, "45-49": 6, "50-54": 7,
       "55-59": 8, "60-64": 9, "65-69": 10, "70-74": 11, "75-79": 12, "80 or older": 13}
EDUCATION = {"Never attended school, or only kindergarten": 1,
             "Primary school (grades 1-8)": 2,
             "Some secondary school (grades 9-11)": 3,
             "Finished secondary school (high school graduate)": 4,
             "Some college or technical school": 5,
             "College or university graduate": 6}
INCOME = {"Less than $10,000": 1, "$10,000 to $14,999": 2, "$15,000 to $19,999": 3,
          "$20,000 to $24,999": 4, "$25,000 to $34,999": 5, "$35,000 to $49,999": 6,
          "$50,000 to $74,999": 7, "$75,000 or more": 8}
GENERAL_HEALTH = {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}


@st.cache_resource
def get_artefacts():
    return risk_model.load_artefacts()


def yes_no(question, key, help=None):
    return YES_NO[st.radio(question, list(YES_NO), horizontal=True, key=key, help=help)]


art = get_artefacts()
facts = risk_model.test_facts(art)

# ---------------------------------------------------------------- header
st.title("🩺 Diabetes risk self-check")
st.write("Answer 21 short questions about your health and lifestyle. No blood test is needed. "
         "The tool tells you whether your answers look like those of people with diabetes or prediabetes, "
         "and which answers mattered most.")
st.warning("**This is not a medical diagnosis.** It is a first check only. "
           "If you are worried about diabetes, please speak to your GP, whatever result you get here.")
st.caption("🔒 Your answers are used only to work out your result. This app does not save or log them, "
           "and they are gone when you close or refresh this page.")

# ---------------------------------------------------------------- questions
with st.form("questions"):
    st.subheader("1. About you")
    col1, col2 = st.columns(2)
    sex = SEX[col1.radio("Sex", list(SEX), horizontal=True, key="Sex")]
    age = AGE[col2.selectbox("Age group", list(AGE), index=5, key="Age")]
    education = EDUCATION[st.selectbox("Highest level of education", list(EDUCATION), index=3, key="Education")]
    income = INCOME[st.selectbox("Household income per year (US dollars)", list(INCOME), index=5, key="Income",
                                 help="The model was trained on a US survey, so the bands are in US dollars.")]

    st.subheader("2. Height and weight")
    col1, col2 = st.columns(2)
    height_cm = col1.number_input("Height (cm)", min_value=120, max_value=220, value=170, key="height")
    weight_kg = col2.number_input("Weight (kg)", min_value=30, max_value=250, value=75, key="weight")

    st.subheader("3. Your health")
    general_health = GENERAL_HEALTH[st.select_slider("In general, how would you rate your health?",
                                                     list(GENERAL_HEALTH), value="Good", key="GenHlth")]
    physical_days = st.slider("In the past 30 days, on how many days was your **physical** health not good?",
                              0, 30, 0, key="PhysHlth", help="Physical illness or injury.")
    mental_days = st.slider("In the past 30 days, on how many days was your **mental** health not good?",
                            0, 30, 0, key="MentHlth", help="Stress, depression or problems with emotions.")
    high_bp = yes_no("Has a doctor or nurse ever told you that you have high blood pressure?", "HighBP")
    high_chol = yes_no("Has a doctor or nurse ever told you that you have high cholesterol?", "HighChol")
    chol_check = yes_no("Have you had your cholesterol checked in the last 5 years?", "CholCheck")
    stroke = yes_no("Have you ever been told you had a stroke?", "Stroke")
    heart = yes_no("Have you ever been told you had coronary heart disease or a heart attack?", "HeartDiseaseorAttack")
    diff_walk = yes_no("Do you have serious difficulty walking or climbing stairs?", "DiffWalk")

    st.subheader("4. Your lifestyle")
    smoker = yes_no("Have you smoked at least 100 cigarettes in your whole life?", "Smoker",
                    help="100 cigarettes is about 5 packs.")
    heavy_alcohol = yes_no("Are you a heavy drinker?", "HvyAlcoholConsump",
                           help="More than 14 drinks a week for men, or more than 7 drinks a week for women.")
    active = yes_no("In the past 30 days, did you do any physical activity or exercise outside your job?", "PhysActivity")
    fruits = yes_no("Do you eat fruit at least once a day?", "Fruits")
    veggies = yes_no("Do you eat vegetables at least once a day?", "Veggies")

    st.subheader("5. Access to health care")
    healthcare = yes_no("Do you have any kind of health care coverage?", "AnyHealthcare",
                        help="For example health insurance or a public health service you can use.")
    no_doctor_cost = yes_no("In the past 12 months, was there a time you needed a doctor but could not go because of cost?",
                            "NoDocbcCost")

    submitted = st.form_submit_button("Check my risk", type="primary", use_container_width=True)

# ---------------------------------------------------------------- result
if submitted:
    bmi = round(weight_kg / (height_cm / 100) ** 2)
    answers = pd.DataFrame([{
        "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check, "BMI": bmi, "Smoker": smoker,
        "Stroke": stroke, "HeartDiseaseorAttack": heart, "PhysActivity": active, "Fruits": fruits,
        "Veggies": veggies, "HvyAlcoholConsump": heavy_alcohol, "AnyHealthcare": healthcare,
        "NoDocbcCost": no_doctor_cost, "GenHlth": general_health, "MentHlth": mental_days,
        "PhysHlth": physical_days, "DiffWalk": diff_walk, "Sex": sex, "Age": age,
        "Education": education, "Income": income,
    }])
    score, flag = risk_model.predict(answers, art)
    score, flag = float(score[0]), int(flag[0])

    st.divider()
    st.header("Your result")
    if flag == 1:
        st.error("### Higher risk\n"
                 "Your answers are similar to those of people who have diabetes or prediabetes. "
                 "**Please ask your GP about a blood test.**")
        st.write(f"What this means: when this tool was tested on {facts['people_tested']:,} survey responses it had never seen, "
                 f"about **{facts['flagged_with_diabetes_per_100']} in 100** people who got this result really had diabetes or prediabetes. "
                 "So most people with this result do **not** have it, but a blood test is the only way to know.")
    else:
        st.info("### Lower risk\n"
                "Your answers are not similar to those of people who have diabetes or prediabetes.")
        st.write(f"What this means: when this tool was tested on {facts['people_tested']:,} survey responses it had never seen, "
                 f"about **{facts['not_flagged_with_diabetes_per_100']} in 100** people who got this result still had diabetes or prediabetes. "
                 f"The tool also missed about {facts['cases_missed_per_100']} in 100 of all the people who had it. "
                 "If you have symptoms or are worried, speak to your GP.")

    st.write(f"Your BMI, worked out from your height and weight, is **{bmi}**.")
    if age <= 4:
        st.warning(f"**This tool is less reliable for adults under 40.** In testing it caught only about "
                   f"{facts['under_40_caught_per_100']} in 100 cases in this age range, so a lower-risk result is weaker evidence for you.")

    st.subheader("Which answers mattered most")
    st.write("Red bars pushed your result towards higher risk. Blue bars pushed it towards lower risk. Longer bars mattered more.")
    top = risk_model.explain(answers, art).head(6).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(top.index, top.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in top.values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("← lowers risk          raises risk →")
    ax.set_xticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("The bars show what moved the model's result. They are patterns from survey data, not medical causes, "
               "and they are not advice to change any single habit.")

    with st.expander("Technical details"):
        st.write(f"Model score: **{score:.3f}** · Higher-risk line: **{art['threshold']}** · Model: {art['model_name']}")
        st.write("The score is used to rank people and to decide which side of the line they fall on. "
                 "It is **not** a percentage chance of having diabetes.")

# ---------------------------------------------------------------- footer
st.divider()
with st.expander("About this tool and its limits"):
    st.markdown(f"""
- Built for an MSc Computer Science project at Teesside University (CIS4055).
- Trained on a public, anonymised US health survey from 2015 (CDC BRFSS, 253,680 responses). It may be less accurate for people outside the United States.
- In the survey, "diabetes" means a doctor had already told the person they have diabetes or prediabetes.
- On {facts['people_tested']:,} unseen responses the tool caught about {100 - facts['cases_missed_per_100']} in 100 people with diabetes or prediabetes.
  About {facts['flagged_with_diabetes_per_100']} in 100 of the people it flagged really had it.
- It works less equally across age, income and education groups than across men and women. It misses more cases in younger adults.
- It cannot diagnose. Only a blood test can do that.
""")
