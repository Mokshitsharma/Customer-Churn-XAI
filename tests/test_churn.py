from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from api import app
from src.data import RAW, clean, encode, load
from src.model import ChurnModel

RISKY = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 85.0,
}
LOYAL = {**RISKY, "tenure": 70, "Contract": "Two year", "OnlineSecurity": "Yes", "TechSupport": "Yes", "InternetService": "DSL",
         "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 60.0, "TotalCharges": 4200.0}


@pytest.fixture(scope="module")
def model():
    return ChurnModel()


def row(values):
    return clean(pd.DataFrame([values]))


def test_first_month_customers_have_no_total_yet():
    customers, churned = load()
    assert len(customers) == 7043 and churned.sum() == 1869
    assert (customers.loc[customers["tenure"] == 0, "TotalCharges"] == 0).all()


def test_one_customer_encodes_like_the_whole_table():
    customers, _ = load()
    pd.testing.assert_frame_equal(encode(customers).iloc[[5]], encode(customers.iloc[[5]]))


@pytest.mark.parametrize("change, message", [({"Contract": "Weekly"}, "Contract"), ({"tenure": "abc"}, "tenure"), ({"MonthlyCharges": -5}, "MonthlyCharges")])
def test_wrong_values_get_a_clear_message(change, message):
    with pytest.raises(ValueError, match=message):
        row({**RISKY, **change})


def test_the_saved_model_has_the_published_score(model):
    customers, churned = load()
    _, X, _, y = train_test_split(customers, churned, test_size=0.2, random_state=42, stratify=churned)
    assert roc_auc_score(y, model.score(X)) == pytest.approx(model.metrics["test"]["roc_auc"], abs=0.001)
    assert model.metrics["test"]["roc_auc"] > 0.83


def test_risky_and_loyal_customers(model):
    assert model.score(row(RISKY))[0] > 0.6
    assert model.score(row(LOYAL))[0] < 0.1


def test_the_reasons_add_up_to_the_score(model):
    customers, _ = load()
    sample = customers.head(50)
    log_odds = np.log(model.score(sample) / (1 - model.score(sample)))
    base = log_odds - model.effects(sample).sum(axis=1)
    assert base.std() < 1e-3  # what is left over is the same average for everybody


def test_offers_are_new_to_the_customer_and_lower_the_risk(model):
    before = model.score(row(RISKY))[0]
    offers = model.offers(row(RISKY))
    assert "contract" in offers[0][0]
    assert all(after < before for _, after in offers)
    assert not any("contract" in text for text, _ in model.offers(row(LOYAL)))


def test_the_list_is_sorted_by_money_at_risk(model):
    ranked = model.rank(clean(pd.read_csv(RAW).head(200)))
    assert ranked["monthly_revenue_at_risk"].is_monotonic_decreasing
    assert len(ranked) == 200


def test_api():
    client = TestClient(app)
    good = client.post("/predict", json=RISKY).json()
    assert good["at_risk"] and len(good["reasons"]) == 5 and good["offers"]
    assert client.post("/predict", json={"tenure": 1}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_app():
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    assert not at.exception
    before = at.metric[0].value
    next(s for s in at.selectbox if s.label == "Contract").set_value("Two year").run()
    assert not at.exception and at.metric[0].value != before
    next(s for s in at.selectbox if s.label == "Internet").set_value("No").run()
    assert not at.exception
