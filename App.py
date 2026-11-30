"""
Default Risk Prediction App
Created on Sun Jun 1 2025 by Lazarus Mapfurira (Lazzie)
Interface refreshed December 2026.

Predicts the probability that a loan applicant will default, using LightGBM and
XGBoost models trained on behavioural and alternative data, and explains each
prediction with SHAP.
"""

import pickle

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="Default Risk Prediction App",
    page_icon="🏦",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    with open("Models_/LightGBM_model", "rb") as f:
        lgbm = pickle.load(f)
    with open("Models_/XGBoost_model", "rb") as f:
        xgb = pickle.load(f)
    return {"LightGBM": lgbm, "XGBoost": xgb}


@st.cache_resource
def get_explainer(_model, name):
    return shap.TreeExplainer(_model)


MODELS = load_models()
MODEL_AUC = {"LightGBM": 0.88, "XGBoost": 0.86}
THRESHOLD = 0.5

FEATURE_NAMES = [
    "GENDER_SUITE_ENCODED", "EDUCATION_OCCUPATION_ENCODED",
    "REL_EDUCATION_ENCODED", "NAME_HOUSING_TYPE_ENCODED",
    "AGE_YEARS", "OWN_CAR_AGE", "EMPLOYED_TO_AGE_RATIO", "YEARS_EMPLOYED",
    "PREV_APP_STATUS_REFUSED", "PREV_APP_RATIO_PREV_APP_STATUS_UNUSED_OFFER",
    "PREV_APK_AMT_CREDIT_APPLICATION_RATIO", "PREV_APK_AMT_CREDIT", "PREV_APK_AMT_DECLINED",
    "NUM_INSTALMENTS_EARLY_PAYMENTS", "NUM_INSTALMENTS_LATE_PAYMENTS", "NUM_INSTALMENT_PARTIAL_PAYMENTS",
    "AMT_ANNUITY", "AMT_CREDIT", "ANNUITY_CREDIT_RATIO", "CNT_FAM_MEMBERS", "YEARS_DETAILS_CHANGE_SUM",
    "WEIGHTED_EXT_SOURCE", "EXT_SOURCE_MEAN",
    "OBS_DEF_30_MUL", "OBS_DEF_60_MUL", "DEF_30_CREDIT_RATIO", "DEF_60_CREDIT_RATIO",
    "CHILDREN_INCOME_RATIO", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO",
    "REGION_RATING_MUL", "REGION_RATING_POPULATION_MUL", "REGIONS_RATING_INCOME_MUL", "FLAG_DOCUMENT_3",
]

# Plain-English labels for the SHAP chart and the "main reasons" summary
FRIENDLY_NAMES = {
    "GENDER_SUITE_ENCODED": "Gender and companion",
    "EDUCATION_OCCUPATION_ENCODED": "Education and occupation",
    "REL_EDUCATION_ENCODED": "Relationship and education",
    "NAME_HOUSING_TYPE_ENCODED": "Housing status",
    "AGE_YEARS": "Age",
    "OWN_CAR_AGE": "Age of car",
    "EMPLOYED_TO_AGE_RATIO": "Share of life in employment",
    "YEARS_EMPLOYED": "Years employed",
    "PREV_APP_STATUS_REFUSED": "Previously refused applications",
    "PREV_APP_RATIO_PREV_APP_STATUS_UNUSED_OFFER": "Share of unused previous offers",
    "PREV_APK_AMT_CREDIT_APPLICATION_RATIO": "Previous amount applied vs granted",
    "PREV_APK_AMT_CREDIT": "Previous credit granted",
    "PREV_APK_AMT_DECLINED": "Recently declined amount",
    "NUM_INSTALMENTS_EARLY_PAYMENTS": "Early instalment payments",
    "NUM_INSTALMENTS_LATE_PAYMENTS": "Late instalment payments",
    "NUM_INSTALMENT_PARTIAL_PAYMENTS": "Partial instalment payments",
    "AMT_ANNUITY": "Loan annuity",
    "AMT_CREDIT": "Credit amount",
    "ANNUITY_CREDIT_RATIO": "Annuity to credit ratio",
    "CNT_FAM_MEMBERS": "Family size",
    "YEARS_DETAILS_CHANGE_SUM": "Years since personal details changed",
    "WEIGHTED_EXT_SOURCE": "Weighted external credit score",
    "EXT_SOURCE_MEAN": "Average external credit score",
    "OBS_DEF_30_MUL": "Social circle risk (last month)",
    "OBS_DEF_60_MUL": "Social circle risk (last 2 months)",
    "DEF_30_CREDIT_RATIO": "Credit vs social-circle defaults (1 month)",
    "DEF_60_CREDIT_RATIO": "Credit vs social-circle defaults (2 months)",
    "CHILDREN_INCOME_RATIO": "Children relative to income",
    "CREDIT_INCOME_RATIO": "Credit to income ratio",
    "ANNUITY_INCOME_RATIO": "Annuity to income ratio",
    "REGION_RATING_MUL": "Region and city rating",
    "REGION_RATING_POPULATION_MUL": "Region rating × population",
    "REGIONS_RATING_INCOME_MUL": "Region rating × income",
    "FLAG_DOCUMENT_3": "Provided Document 3",
}

# ---------------------------------------------------------------------------
# Label-encoding mappings (must match model training)
# ---------------------------------------------------------------------------
Housing_mapping = {
    "Co-op apartment": 0,
    "House_or_apartment": 1,
    "Municipal apartment": 2,
    " Office apartment": 3,
    "Rented apartment": 4,
    "With parents": 5,
}

education_occupation = {
    "Academic degree_Accountants": 0, "Academic degree_Cooking staff": 1, "Academic degree_Core staff": 2,
    "Academic degree_Drivers": 3, "Academic degree_Laborers": 4, "Academic degree_Managers": 5,
    "Academic degree_Private service staff": 6, "Academic degree_Sales staff": 7, "Academic degree_Unknown": 8,
    "Academic degree_IT staff": 82, "Academic degree_Medicine staff": -1,
    "Higher education_Accountants": 9, "Higher education_Cleaning staff": 10, "Higher education_Cooking staff": 11,
    "Higher education_Core staff": 12, "Higher education_Drivers": 13, "Higher education_HR staff": 14,
    "Higher education_High skill tech staff": 15, "Higher education_IT staff": 16, "Higher education_Laborers": 17,
    "Higher education_Low-skill Laborers": 18, "Higher education_Managers": 19, "Higher education_Medicine staff": 20,
    "Higher education_Private service staff": 21, "Higher education_Realty agents": 22,
    "Higher education_Sales staff": 23, "Higher education_Secretaries": 24, "Higher education_Security staff": 25,
    "Higher education_Waiters/barmen staff": 26, "Higher education_Unknown": 27,
    "Incomplete higher_Accountants": 28, "Incomplete higher_Cleaning staff": 29, "Incomplete higher_Cooking staff": 30,
    "Incomplete higher_Core staff": 31, "Incomplete higher_Drivers": 32, "Incomplete higher_HR staff": 33,
    "Incomplete higher_High skill tech staff": 34, "Incomplete higher_IT staff": 35, "Incomplete higher_Laborers": 36,
    "Incomplete higher_Low-skill Laborers": 37, "Incomplete higher_Managers": 38, "Incomplete higher_Medicine staff": 39,
    "Incomplete higher_Private service staff": 40, "Incomplete higher_Realty agents": 41,
    "Incomplete higher_Sales staff": 42, "Incomplete higher_Secretaries": 43, "Incomplete higher_Security staff": 44,
    "Incomplete higher_Waiters/barmen staff": 45, "Incomplete higher_Unknown": 46,
    "Lower secondary_Accountants": 47, "Lower secondary_Cleaning staff": 48, "Lower secondary_Cooking staff": 49,
    "Lower secondary_Core staff": 50, "Lower secondary_Drivers": 51, "Lower secondary_High skill tech staff": 52,
    "Lower secondary_Laborers": 53, "Lower secondary_Low-skill Laborers": 54, "Lower secondary_Managers": 55,
    "Lower secondary_Medicine staff": 56, "Lower secondary_Private service staff": 57, "Lower secondary_Sales staff": 58,
    "Lower secondary_Security staff": 59, "Lower secondary_Waiters/barmen staff": 60, "Lower secondary_Unknown": 61,
    "Secondary_Accountants": 62, "Secondary_Cleaning staff": 63, "Secondary_Cooking staff": 64,
    "Secondary_Core staff": 65, "Secondary_Drivers": 66, "Secondary_HR staff": 67,
    "Secondary_High skill tech staff": 68, "Secondary_IT staff": 69, "Secondary_Laborers": 70,
    "Secondary_Low-skill Laborers": 71, "Secondary_Managers": 72, "Secondary_Medicine staff": 73,
    "Secondary_Private service staff": 74, "Secondary_Realty agents": 75, "Secondary_Sales staff": 76,
    "Secondary_Secretaries": 77, "Secondary_Security staff": 78, "Secondary_Waiters/barmen staff": 79,
    "Secondary_Unknown": 80,
}

gender_suite = {
    "Female_Children": 0, "Female_Family": 1, "Female_Group of people": 2, "Female_Other_A": 3,
    "Female_Other_B": 4, "Female_Spouse_or_partner": 5, "Female_Unaccompanied": 6, "Female_Unknown": 7,
    "Male_Children": 8, "Male_Family": 9, "Male_Group of people": 10, "Male_Other_A": 11,
    "Male_Other_B": 12, "Male_Spouse_or_partner": 13, "Male_Unaccompanied": 14, "Male_Unknown": 15,
}

rel_education = {
    "In Relationship_Academic degree": 0, "In Relationship_Higher education": 1,
    "In Relationship_Incomplete higher": 2, "In Relationship_Lower secondary": 3, "In Relationship_Secondary": 4,
    "Previously Married_Academic degree": 5, "Previously Married_Higher education": 6,
    "Previously Married_Incomplete higher": 7, "Previously Married_Lower secondary": 8,
    "Previously Married_Secondary": 9,
    "Single_Academic degree": 10, "Single_Higher education": 11, "Single_Incomplete higher": 12,
    "Single_Lower secondary": 13, "Single_Secondary": 14,
}

gender_mapping = {"Male": 1, "Female": 0}
doc_mapping = {"Yes": 1, "No": 0}
rating_mapping = {"Low Density": 1, "Medium Density": 2, "High Density": 3}
region_mapping = {"Urban": 1, "Semi - urban": 2, "Rural": 3}

edu = ["Academic degree", "Higher education", "Incomplete higher", "Lower secondary", "Secondary"]
occu = ["Laborers", "Cooking staff", "Sales staff", "Unknown", "Managers", "Private service staff",
        "Core staff", "High skill tech staff", "Medicine staff", "Drivers", "Security staff",
        "Low-skill Laborers", "Accountants", "Cleaning staff", "Realty agents", "Secretaries",
        "Waiters/barmen staff", "IT staff", "HR staff"]
rel = ["Single", "Previously Married", "In Relationship"]
suite = ["Unaccompanied", "Family", "Spouse_or_partner", "Other_A", "Children", "Other_B",
         "Unknown", "Group of people"]


def occupations_for(education):
    """Only offer occupations the model saw for this education level."""
    return [o for o in occu if f"{education}_{o}" in education_occupation]


def nice(label):
    return label.strip().replace("_or_", " or ").replace("_", " ")


# ---------------------------------------------------------------------------
# Feature engineering (identical to the original app)
# ---------------------------------------------------------------------------
def normalize_credit_score(score, min_score=250, max_score=850):
    return (score - min_score) / (max_score - min_score)


def normalize_population(population, min_pop=10000, max_pop=500000):
    return min(1.0, max(0.0, (population - min_pop) / (max_pop - min_pop)))


def build_features(v):
    """Turn raw form values into the 34 model features, in training order."""
    age, income, credit, annuity = v["age"], v["income"], v["credit"], v["annuity"]
    ext_1, ext_2, ext_3 = (normalize_credit_score(v[k]) for k in ("ext_1", "ext_2", "ext_3"))
    region_rating = region_mapping[v["region"]]
    city_rating = rating_mapping[v["city"]]
    region_rating_mul = region_rating * city_rating
    return [
        gender_suite[f"{v['gender']}_{v['suite']}"],
        education_occupation[f"{v['education']}_{v['occupation']}"],
        rel_education[f"{v['relationship']}_{v['education']}"],
        Housing_mapping[v["housing"]],
        age,
        v["car_age"],
        v["years_employed"] / (age + 000.1),
        v["years_employed"],
        v["prev_refused"],
        v["prev_unused"] / (v["prev_apps"] + 0.00001),
        v["prev_amt_app"] / (v["prev_amt_credit"] + 0.00001),
        v["prev_amt_credit"],
        v["prev_declined"],
        v["early"],
        v["late"],
        v["partial"],
        annuity,
        credit,
        annuity / (credit + 0.00001),
        v["family"],
        v["yrs_phone"] + v["yrs_reg"] + v["yrs_id"],
        (ext_1 * 2) + (ext_2 * 3) + (ext_3 * 4),
        (ext_1 + ext_2 + ext_3) / 3,
        v["obs_30"] * v["def_30"],
        v["obs_60"] * v["def_60"],
        credit / (v["def_30"] + 0.00001),
        credit / (v["def_60"] + 0.00001),
        v["children"] / (income + 0.00001),
        credit / (income + 0.0000001),
        annuity / (income + 0.0000001),
        region_rating_mul,
        region_rating_mul * v["population"],
        (region_rating + city_rating) * income,
        doc_mapping[v["doc_3"]],
    ]


# ---------------------------------------------------------------------------
# Form defaults
# ---------------------------------------------------------------------------
BLANK = dict(
    housing="Co-op apartment", gender="Male", suite="Unaccompanied", education="Academic degree",
    occupation="Laborers", relationship="Single", age=18, car_age=-1, children=0, family=0,
    years_employed=0.0, income=0, credit=450, annuity=0,
    prev_apps=0, prev_refused=0, prev_unused=0, prev_amt_app=0.0, prev_amt_credit=0.0, prev_declined=0.0,
    early=0, partial=0, late=0, ext_1=250, ext_2=250, ext_3=250,
    obs_60=0, def_60=0, obs_30=0, def_30=0, doc_3="Yes",
    region="Urban", city="Low Density", population=10000, yrs_phone=0.0, yrs_reg=0.0, yrs_id=0.0,
)

SAMPLE = dict(
    housing="House_or_apartment", gender="Female", suite="Family", education="Higher education",
    occupation="Accountants", relationship="In Relationship", age=38, car_age=4, children=1, family=3,
    years_employed=9.0, income=24000, credit=12000, annuity=900,
    prev_apps=3, prev_refused=0, prev_unused=0, prev_amt_app=1000.0, prev_amt_credit=1000.0, prev_declined=0.0,
    early=6, partial=0, late=0, ext_1=720, ext_2=740, ext_3=700,
    obs_60=0, def_60=0, obs_30=0, def_30=0, doc_3="Yes",
    region="Urban", city="Medium Density", population=150000, yrs_phone=3.0, yrs_reg=8.0, yrs_id=10.0,
)


HIGH_RISK = dict(
    housing="Rented apartment", gender="Male", suite="Unaccompanied", education="Secondary",
    occupation="Laborers", relationship="Single", age=26, car_age=-1, children=2, family=3,
    years_employed=1.0, income=6000, credit=20000, annuity=1500,
    prev_apps=5, prev_refused=3, prev_unused=1, prev_amt_app=2000.0, prev_amt_credit=1000.0, prev_declined=1000.0,
    early=0, partial=4, late=6, ext_1=420, ext_2=450, ext_3=400,
    obs_60=3, def_60=2, obs_30=2, def_30=1, doc_3="Yes",
    region="Rural", city="High Density", population=60000, yrs_phone=0.5, yrs_reg=1.0, yrs_id=2.0,
)


def load_values(values):
    for k, val in values.items():
        st.session_state[k] = val
    st.session_state.pop("result", None)


if "age" not in st.session_state:
    load_values(SAMPLE)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .hero {background: linear-gradient(135deg, #0B1F3A 0%, #1D4ED8 100%);
             border-radius: 14px; padding: 26px 28px; color: #FFFFFF; margin-bottom: 18px;}
      .hero h1 {color: #FFFFFF; font-size: 2.0rem; margin: 0 0 6px 0; padding: 0;}
      .hero p {color: #DCE6F7; margin: 0; font-size: 1.0rem;}
      .result-card {border-radius: 14px; padding: 22px 24px; margin: 8px 0 14px 0; border: 1px solid;}
      .result-card .band {font-size: 0.85rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;}
      .result-card .prob {font-size: 2.6rem; font-weight: 800; line-height: 1.1; margin: 4px 0;}
      .result-card .decision {font-size: 1.1rem; font-weight: 600;}
      .meter {height: 12px; border-radius: 6px; background: #E5E7EB; margin-top: 14px; position: relative;}
      .meter .fill {height: 12px; border-radius: 6px;}
      .meter .tick {position: absolute; left: 50%; top: -4px; width: 2px; height: 20px; background: #374151;}
      .meter-labels {display: flex; justify-content: space-between; font-size: 0.75rem; color: #6B7280; margin-top: 4px;}
      .reasons li {margin-bottom: 4px;}
    </style>
    """,
    unsafe_allow_html=True,
)

RISK_STYLES = {
    "Low": dict(bg="#ECFDF5", border="#10B981", text="#065F46"),
    "Medium": dict(bg="#FFFBEB", border="#F59E0B", text="#92400E"),
    "High": dict(bg="#FEF2F2", border="#EF4444", text="#991B1B"),
}


def risk_band(p):
    if p < 0.30:
        return "Low"
    if p < THRESHOLD:
        return "Medium"
    return "High"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.radio(
        "Model",
        list(MODELS.keys()),
        format_func=lambda m: f"{m} (AUC {MODEL_AUC[m]:.2f})",
        key="model_name",
    )
    st.caption("Try an example applicant")
    c1, c2 = st.columns(2)
    c1.button("✅ Low risk", on_click=load_values, args=(SAMPLE,), use_container_width=True)
    c2.button("❌ High risk", on_click=load_values, args=(HIGH_RISK,), use_container_width=True)
    st.button("Clear form", on_click=load_values, args=(BLANK,), use_container_width=True)

    st.divider()
    st.subheader("How to read the result")
    st.markdown(
        "- **Low risk:** below 30% chance of default\n"
        "- **Medium risk:** 30–49%\n"
        "- **High risk:** 50% or more. The model predicts a default.\n\n"
        "The SHAP chart shows which details pushed the score **up** (red) or **down** (blue)."
    )
    st.divider()
    st.subheader("About the model")
    st.markdown(
        "Gradient-boosting models trained on the "
        "[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data, "
        "combining credit history with behavioural and alternative signals.\n\n"
        "*Portfolio project for demonstration only; not for real lending decisions.*"
    )
    st.divider()
    st.markdown(
        "Built by **Lazarus Mapfurira**  \n"
        "[GitHub](https://github.com/lazziemapfurira) · "
        "[LinkedIn](https://www.linkedin.com/in/lazarusmapfurira10/) · "
        "[Source code](https://github.com/lazziemapfurira/Loan-default-prediction-app)"
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🏦 Default Risk Prediction</h1>
      <p>Estimate how likely a loan applicant is to default, and see exactly why.
      Fill in the applicant's details below or load an example applicant from the sidebar.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Applicant form
# ---------------------------------------------------------------------------
errors = []

with st.expander("👤 Personal details", expanded=True):
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Housing status", list(Housing_mapping.keys()), format_func=nice, key="housing")
    c2.selectbox("Gender", list(gender_mapping.keys()), key="gender")
    c3.selectbox("Accompanied by", suite, format_func=nice, key="suite",
                 help="Who accompanied the applicant when applying")
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Highest education", edu, key="education")
    occ_options = occupations_for(st.session_state["education"])
    if st.session_state.get("occupation") not in occ_options:
        st.session_state["occupation"] = occ_options[0]
    c2.selectbox("Occupation", occ_options, key="occupation")
    c3.selectbox("Relationship status", rel, key="relationship")
    c1, c2, c3, c4 = st.columns(4)
    c1.number_input("Age", min_value=18, max_value=70, key="age")
    c2.number_input("Age of car", min_value=-1, key="car_age", help="Enter -1 if the applicant has no car")
    c3.number_input("Children", min_value=0, key="children")
    c4.number_input("Family members", min_value=0, key="family")

with st.expander("💼 Employment, income and loan", expanded=True):
    c1, c2 = st.columns(2)
    c1.number_input("Years employed", min_value=0.0, step=0.5, key="years_employed")
    c2.number_input("Annual income (USD)", min_value=0, step=1000, key="income")
    c1, c2 = st.columns(2)
    c1.number_input("Credit amount (USD)", min_value=450, max_value=50000, step=500, key="credit")
    c2.number_input("Annuity (USD)", min_value=0, max_value=2000, step=50, key="annuity",
                    help="Regular repayment amount on the loan")
    if st.session_state["years_employed"] > st.session_state["age"]:
        errors.append("Years employed cannot be greater than the applicant's age.")

with st.expander("📚 Previous loan applications"):
    c1, c2, c3 = st.columns(3)
    c1.number_input("Previous applications", min_value=0, key="prev_apps")
    c2.number_input("Refused applications", min_value=0, key="prev_refused")
    c3.number_input("Unused offers", min_value=0, key="prev_unused")
    c1, c2, c3 = st.columns(3)
    c1.number_input("Amount applied for (USD)", min_value=0.0, step=500.0, key="prev_amt_app")
    c2.number_input("Amount granted (USD)", min_value=0.0, step=500.0, key="prev_amt_credit")
    c3.number_input("Recently declined amount (USD)", min_value=0.0, step=500.0, key="prev_declined")
    if st.session_state["prev_refused"] + st.session_state["prev_unused"] > st.session_state["prev_apps"]:
        errors.append("Refused and unused applications cannot exceed the total number of previous applications.")

with st.expander("📊 Instalment payment behaviour"):
    c1, c2, c3 = st.columns(3)
    c1.number_input("Early payments", min_value=0, key="early")
    c2.number_input("Partial payments", min_value=0, max_value=140000, key="partial")
    c3.number_input("Late payments", min_value=0, key="late")

with st.expander("💳 Credit scores and social circle"):
    c1, c2, c3 = st.columns(3)
    for col, k, n in zip((c1, c2, c3), ("ext_1", "ext_2", "ext_3"), (1, 2, 3)):
        col.number_input(f"Credit bureau score {n}", min_value=250, max_value=850, key=k,
                         help="Score from an external credit bureau (250–850)")
    st.caption("People in the applicant's social circle who…")
    c1, c2 = st.columns(2)
    c1.number_input("…struggled to pay in the last 2 months", 0, 5, key="obs_60")
    c2.number_input("…defaulted in the last 2 months", 0, 5, key="def_60")
    c1, c2 = st.columns(2)
    c1.number_input("…struggled to pay in the last month", 0, 5, key="obs_30")
    c2.number_input("…defaulted in the last month", 0, 5, key="def_30")
    st.selectbox("Applicant provided Document 3?", list(doc_mapping.keys()), key="doc_3")

with st.expander("🌍 Region and stability"):
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Region type", list(region_mapping.keys()), key="region")
    c2.selectbox("City density", list(rating_mapping.keys()), key="city")
    c3.number_input("Region population", min_value=10000, max_value=500000, step=1000, key="population",
                    help="Population of the applicant's region (10,000 to 500,000)")
    c1, c2, c3 = st.columns(3)
    c1.number_input("Years since phone changed", min_value=0.0, key="yrs_phone")
    c2.number_input("Years since property registered", min_value=0.0, key="yrs_reg")
    c3.number_input("Years since ID issued", min_value=0.0, key="yrs_id")

for e in errors:
    st.error(f"🚨 {e}")

predict = st.button("🔍 Predict default risk", type="primary", use_container_width=True,
                    disabled=bool(errors))

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if predict:
    values = {k: st.session_state[k] for k in BLANK}
    model = MODELS[model_name]
    input_df = pd.DataFrame([build_features(values)], columns=FEATURE_NAMES)
    proba = float(model.predict_proba(input_df)[0][1])
    explanation = get_explainer(model, model_name)(input_df)
    st.session_state["result"] = dict(proba=proba, explanation=explanation, model=model_name)

result = st.session_state.get("result")
if result:
    proba = result["proba"]
    band = risk_band(proba)
    s = RISK_STYLES[band]
    decision = "Likely to default" if proba >= THRESHOLD else "Likely to repay"
    icon = {"Low": "✅", "Medium": "⚠️", "High": "❌"}[band]

    st.markdown(
        f"""
        <div class="result-card" style="background:{s['bg']}; border-color:{s['border']}; color:{s['text']};">
          <div class="band">{band} risk · {result['model']}</div>
          <div class="prob">{proba * 100:.1f}%</div>
          <div class="decision">{icon} {decision}</div>
          <div class="meter"><div class="fill" style="width:{proba * 100:.1f}%; background:{s['border']};"></div>
            <div class="tick" title="Decision threshold 50%"></div></div>
          <div class="meter-labels"><span>0%</span><span>Decision threshold 50%</span><span>100%</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    exp = result["explanation"][0]
    friendly = [FRIENDLY_NAMES.get(f, f) for f in FEATURE_NAMES]
    contrib = pd.Series(exp.values, index=friendly).sort_values()
    up = [n for n, val in contrib[::-1].items() if val > 0][:3]
    down = [n for n, val in contrib.items() if val < 0][:3]

    st.subheader("Why this score?")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**⬆️ Pushing risk up**")
        st.markdown("\n".join(f"- {n}" for n in up) or "- None")
    with c2:
        st.markdown("**⬇️ Pulling risk down**")
        st.markdown("\n".join(f"- {n}" for n in down) or "- None")

    with st.expander("Detailed SHAP breakdown", expanded=True):
        st.caption("Red bars increase the default risk; blue bars reduce it. Values are in log-odds.")
        pretty = shap.Explanation(
            values=exp.values, base_values=exp.base_values, data=exp.data, feature_names=friendly
        )
        fig = plt.figure()
        shap.plots.waterfall(pretty, max_display=10, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
