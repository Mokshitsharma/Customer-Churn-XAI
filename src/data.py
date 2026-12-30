"""The Telco customer table: columns, cleaning and encoding."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[1]
RAW = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

YES_NO = ["No", "Yes"]
ADD_ON = ["No", "Yes", "No internet service"]
CHOICES: dict[str, list] = {
    "gender": ["Female", "Male"], "SeniorCitizen": [0, 1], "Partner": YES_NO, "Dependents": YES_NO,
    "PhoneService": YES_NO, "MultipleLines": ["No", "Yes", "No phone service"], "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ADD_ON, "OnlineBackup": ADD_ON, "DeviceProtection": ADD_ON, "TechSupport": ADD_ON,
    "StreamingTV": ADD_ON, "StreamingMovies": ADD_ON, "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}
NUMBERS = ["tenure", "MonthlyCharges", "TotalCharges"]
FEATURES = [*CHOICES, *NUMBERS]
LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Partner", "Dependents": "Dependents", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet", "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method", "tenure": "Months as a customer",
    "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """The feature columns, checked. Raises ValueError with a message for the user."""
    df = df.rename(columns=str.strip)
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    out = df[FEATURES].copy()
    for name in NUMBERS:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    # The blank totals in this dataset belong to customers in their first month, who have paid nothing yet
    out["TotalCharges"] = out["TotalCharges"].fillna(out["tenure"] * out["MonthlyCharges"])
    for name in NUMBERS:
        if out[name].isna().any() or (out[name] < 0).any():
            raise ValueError(f"{name} must be a number of 0 or more in every row")
    out["SeniorCitizen"] = out["SeniorCitizen"].replace({"No": 0, "Yes": 1, "0": 0, "1": 1})
    for name, allowed in CHOICES.items():
        wrong = set(out[name].dropna().unique()) - set(allowed)
        if wrong or out[name].isna().any():
            raise ValueError(f"{name} must be one of {allowed}, but the file has {sorted(map(str, wrong)) or 'blank cells'}")
    return out


def encode(clean_df: pd.DataFrame) -> pd.DataFrame:
    """One 0/1 column for every choice, in a fixed order, so one row encodes exactly like the whole table."""
    columns = {
        f"{name}={value}": (clean_df[name] == value).astype("float32") for name, values in CHOICES.items() for value in values
    }
    return pd.DataFrame({**columns, **{n: clean_df[n].astype("float32") for n in NUMBERS}}, index=clean_df.index)


def load() -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(RAW)
    return clean(raw), (raw["Churn"] == "Yes").astype(int)
