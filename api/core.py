"""Shared model logic for the Default Risk API.

Label encodings and feature engineering are copied unchanged from App.py
(the Streamlit app), so both front ends give identical predictions.
"""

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


