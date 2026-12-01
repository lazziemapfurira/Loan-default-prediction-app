![banner](images/Default_Prediction.png)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![ML](https://img.shields.io/badge/ML-Binary%20classification-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Last commit](https://img.shields.io/github/last-commit/lazziemapfurira/Loan-default-prediction-app)

# 🏦 Default Risk Prediction App

A Streamlit web app that estimates the probability that a loan applicant will default, using **XGBoost** and **LightGBM** models trained on behavioural and alternative data. Each prediction is explained with **SHAP**, so a credit officer can see *why* an applicant was scored as high or low risk.

**[▶ Open the web app](https://lazziemapfurira.github.io/Loan-default-prediction-app/)** · [Streamlit version](https://loan-default-prediction-using-alternative-data.streamlit.app/) · [API docs](https://loan-default-api-jzox.onrender.com/docs) · Modelling and analysis: [Loan-default-prediction-using-alternative-data](https://github.com/lazziemapfurira/Loan-default-prediction-using-alternative-data)

![App preview](images/app_preview.png)

## Why it matters
Lenders, especially those serving customers with thin credit files, need a fast and explainable way to judge default risk before approving a loan. This app turns a trained model into a tool a non-technical user can run: enter the applicant's details, get a risk probability and see the factors driving it.

## Features
- **Risk scorecard:** default probability, a Low / Medium / High risk band and a gauge against the 50% decision threshold
- **Plain-English explanations:** the top factors pushing risk up and down, plus a detailed SHAP waterfall chart
- **Two models:** switch between LightGBM and XGBoost in the sidebar
- **Example applicants:** load a low-risk or high-risk applicant in one click, or clear the form
- **Input checks:** flags impossible entries (for example, years employed greater than age), and only offers occupations the model was trained on for each education level

## Architecture

The project is served in two ways from the same trained models:

```
┌─────────────────────────┐   POST /predict   ┌──────────────────────────────┐
│ Web app (GitHub Pages)  │ ────────────────► │ Default Risk API (Render)    │
│ docs/index.html         │ ◄──────────────── │ FastAPI · LightGBM · XGBoost │
│ custom HTML/CSS/JS      │   probability,    │ exact TreeSHAP contributions │
└─────────────────────────┘   band, factors   └──────────────────────────────┘

┌─────────────────────────┐
│ Streamlit app (App.py)  │  original all-in-one version
└─────────────────────────┘
```

**API endpoints** (interactive docs at `/docs`):

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Wakes the free server and confirms the models are loaded |
| GET | `/options` | Dropdown values, valid occupations per education, example applicants |
| POST | `/predict` | Returns default probability, risk band, decision and every feature's SHAP contribution |

Example request:
```bash
curl -X POST https://loan-default-api-jzox.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"model": "LightGBM", "applicant": { ... }}'
```

The API validates every input (ranges, valid category combinations, years employed not exceeding age) and returns a clear error message for anything invalid. It computes SHAP values natively in LightGBM and XGBoost, which keeps the service small enough for a free 512 MB instance.

## Model performance

Models were trained on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset and evaluated by ROC AUC.

| Model | ROC AUC |
|---|---|
| LightGBM | 0.88 |
| XGBoost | 0.86 |

On the hold-out set, the LightGBM model achieved **90.7% accuracy** and **89.8% precision** on the default class, catching **51% of actual defaulters**. In practice, the decision threshold would be lowered to catch more defaulters, trading some precision for recall.

<img src="images/cm.png" width="420" alt="LightGBM confusion matrix">

## Tech stack
Python · pandas · XGBoost · LightGBM · SHAP · FastAPI · Pydantic · Streamlit · HTML/CSS/JavaScript · Render · GitHub Pages

## Project structure
```
Loan-default-prediction-app/
├── App.py               # Streamlit app
├── api/
│   ├── main.py          # FastAPI service
│   ├── core.py          # shared encodings and feature engineering
│   └── requirements.txt
├── docs/index.html      # custom web front end (GitHub Pages)
├── Models_/             # trained XGBoost and LightGBM models (pickled)
├── images/              # screenshots and confusion matrix
├── render.yaml          # Render deployment blueprint
└── requirements.txt     # Streamlit app dependencies
```

## Run locally
```bash
git clone https://github.com/lazziemapfurira/Loan-default-prediction-app.git
cd Loan-default-prediction-app
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Streamlit version
pip install -r requirements.txt
streamlit run App.py

# API + web app
pip install -r api/requirements.txt
cd api && uvicorn main:app --reload        # API on http://localhost:8000
# then open docs/index.html?api=http://localhost:8000 in a browser
```

## Limitations and next steps
- Recall on defaulters is moderate; tune the decision threshold against the lender's cost of a missed default compared with a declined good customer.
- Add probability calibration so scores can be read as true default rates.
- Monitor for data drift once the app is used on new applicants.

## Author
**Lazarus Mapfurira**: Data Analyst, Harare · [GitHub](https://github.com/lazziemapfurira) · [LinkedIn](https://www.linkedin.com/in/lazarusmapfurira10/)

Licensed under the [MIT License](LICENSE).
