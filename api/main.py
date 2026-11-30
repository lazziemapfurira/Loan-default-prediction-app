"""Default Risk API.

A small FastAPI service that scores loan applicants with the LightGBM and
XGBoost models and explains each score with exact TreeSHAP contributions
(computed natively by each library, so the heavy `shap` package is not needed).

Run locally:  uvicorn main:app --reload   (from the api/ folder)
"""

import pickle
from pathlib import Path
from typing import Literal

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

import core

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models_"


def _load(name):
    with open(MODELS_DIR / name, "rb") as f:
        return pickle.load(f)


MODELS = {"LightGBM": _load("LightGBM_model"), "XGBoost": _load("XGBoost_model")}

app = FastAPI(
    title="Default Risk API",
    description="Scores loan applicants for default risk and explains each score.",
    version="1.0.0",
)

# The front end is a static site on a different domain (GitHub Pages).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Applicant(BaseModel):
    housing: Literal[tuple(core.Housing_mapping)]
    gender: Literal[tuple(core.gender_mapping)]
    suite: Literal[tuple(core.suite)]
    education: Literal[tuple(core.edu)]
    occupation: Literal[tuple(core.occu)]
    relationship: Literal[tuple(core.rel)]
    age: int = Field(ge=18, le=70)
    car_age: int = Field(ge=-1)
    children: int = Field(ge=0)
    family: int = Field(ge=0)
    years_employed: float = Field(ge=0)
    income: float = Field(ge=0)
    credit: float = Field(ge=450, le=50000)
    annuity: float = Field(ge=0, le=2000)
    prev_apps: int = Field(ge=0)
    prev_refused: int = Field(ge=0)
    prev_unused: int = Field(ge=0)
    prev_amt_app: float = Field(ge=0)
    prev_amt_credit: float = Field(ge=0)
    prev_declined: float = Field(ge=0)
    early: int = Field(ge=0)
    partial: int = Field(ge=0, le=140000)
    late: int = Field(ge=0)
    ext_1: int = Field(ge=250, le=850)
    ext_2: int = Field(ge=250, le=850)
    ext_3: int = Field(ge=250, le=850)
    obs_60: int = Field(ge=0, le=5)
    def_60: int = Field(ge=0, le=5)
    obs_30: int = Field(ge=0, le=5)
    def_30: int = Field(ge=0, le=5)
    doc_3: Literal["Yes", "No"]
    region: Literal[tuple(core.region_mapping)]
    city: Literal[tuple(core.rating_mapping)]
    population: int = Field(ge=10000, le=500000)
    yrs_phone: float = Field(ge=0)
    yrs_reg: float = Field(ge=0)
    yrs_id: float = Field(ge=0)

    @model_validator(mode="after")
    def check_consistency(self):
        if f"{self.education}_{self.occupation}" not in core.education_occupation:
            raise ValueError(f"'{self.occupation}' is not a valid occupation for '{self.education}'.")
        if self.years_employed > self.age:
            raise ValueError("Years employed cannot be greater than age.")
        if self.prev_refused + self.prev_unused > self.prev_apps:
            raise ValueError("Refused and unused applications cannot exceed previous applications.")
        return self


class PredictRequest(BaseModel):
    model: Literal["LightGBM", "XGBoost"] = "LightGBM"
    applicant: Applicant


def risk_band(p):
    if p < 0.30:
        return "Low"
    if p < core.THRESHOLD:
        return "Medium"
    return "High"


def contributions(model_name, X):
    """Exact TreeSHAP values in log-odds; the last column is the base value."""
    model = MODELS[model_name]
    if model_name == "LightGBM":
        row = model.predict(X, pred_contrib=True)[0]
    else:
        row = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
    return [float(v) for v in row[:-1]], float(row[-1])


@app.get("/")
def root():
    return {"service": "Default Risk API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODELS)}


@app.get("/options")
def options():
    """Everything the front end needs to build the form."""
    return {
        "housing": [{"value": h, "label": core.nice(h)} for h in core.Housing_mapping],
        "gender": list(core.gender_mapping),
        "suite": [{"value": s, "label": core.nice(s)} for s in core.suite],
        "education": core.edu,
        "occupations": {e: core.occupations_for(e) for e in core.edu},
        "relationship": core.rel,
        "region": list(core.region_mapping),
        "city": list(core.rating_mapping),
        "doc_3": list(core.doc_mapping),
        "models": [{"name": n, "auc": core.MODEL_AUC[n]} for n in MODELS],
        "threshold": core.THRESHOLD,
        "examples": {"low": core.SAMPLE, "high": core.HIGH_RISK},
    }


@app.post("/predict")
def predict(req: PredictRequest):
    values = req.applicant.model_dump()
    try:
        X = pd.DataFrame([core.build_features(values)], columns=core.FEATURE_NAMES)
    except KeyError as exc:  # should be caught by validation, kept as a safety net
        raise HTTPException(status_code=422, detail=f"Unknown category: {exc}") from exc

    proba = float(MODELS[req.model].predict_proba(X)[0][1])
    contrib, base = contributions(req.model, X)
    factors = sorted(
        (
            {"feature": f, "label": core.FRIENDLY_NAMES.get(f, f), "value": float(x), "impact": c}
            for f, x, c in zip(core.FEATURE_NAMES, X.iloc[0].tolist(), contrib)
        ),
        key=lambda d: abs(d["impact"]),
        reverse=True,
    )
    return {
        "model": req.model,
        "probability": proba,
        "risk_band": risk_band(proba),
        "decision": "Likely to default" if proba >= core.THRESHOLD else "Likely to repay",
        "threshold": core.THRESHOLD,
        "base_value": base,
        "factors": factors,
    }
