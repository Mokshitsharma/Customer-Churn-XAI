"""REST API: uvicorn api:app"""

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.data import clean
from src.model import ChurnModel

app = FastAPI(title="Customer churn", version="1.0.0")
get_model = lru_cache(ChurnModel)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "test_roc_auc": get_model().metrics["test"]["roc_auc"]}


@app.post("/predict")
def predict(customer: dict) -> dict:
    """Send the Telco columns as JSON."""
    model = get_model()
    try:
        row = clean(pd.DataFrame([customer]))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    risk = float(model.score(row)[0])
    return {
        "churn_risk": round(risk, 4), "at_risk": risk >= model.threshold,
        "reasons": [{"feature": r.feature, "value": r.value, "effect": round(r.effect, 4), "text": r.text} for r in model.reasons(row)],
        "offers": [{"offer": text, "churn_risk_after": round(after, 4)} for text, after in model.offers(row)],
    }
