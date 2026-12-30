"""Scores customers, explains each score and tests what would lower it."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from src.data import CHOICES, LABELS, NUMBERS, ROOT, encode

MODEL = ROOT / "models" / "churn_model.json"
METRICS = ROOT / "models" / "metrics.json"

# Things a company can offer. Each one is tried on the model for the customer at hand.
OFFERS: list[tuple[str, dict]] = [
    ("Offer a one-year contract", {"Contract": "One year"}),
    ("Offer a two-year contract", {"Contract": "Two year"}),
    ("Add online security", {"OnlineSecurity": "Yes"}),
    ("Add tech support", {"TechSupport": "Yes"}),
    ("Add online backup", {"OnlineBackup": "Yes"}),
    ("Add device protection", {"DeviceProtection": "Yes"}),
    ("Move to automatic payment", {"PaymentMethod": "Credit card (automatic)"}),
    ("Cut the monthly price by 10%", {"MonthlyCharges": 0.9}),
]
CONTRACT_ORDER = CHOICES["Contract"]


@dataclass
class Reason:
    feature: str
    value: str
    effect: float  # in log-odds; above 0 raises the risk

    @property
    def text(self) -> str:
        return f"{LABELS[self.feature]}: {self.value} {'raises' if self.effect > 0 else 'lowers'} the risk"


class ChurnModel:
    def __init__(self) -> None:
        self.booster = xgb.Booster(model_file=str(MODEL))
        self.metrics: dict = json.loads(METRICS.read_text())
        self.threshold: float = self.metrics["threshold"]

    def score(self, customers: pd.DataFrame) -> np.ndarray:
        """Churn probability of each cleaned customer."""
        return self.booster.predict(xgb.DMatrix(encode(customers)))

    def effects(self, customers: pd.DataFrame) -> pd.DataFrame:
        """Exact TreeSHAP values, added up to one number for each original column."""
        encoded = encode(customers)
        values = self.booster.predict(xgb.DMatrix(encoded), pred_contribs=True)[:, :-1]  # the last column is the average
        table = pd.DataFrame(values, columns=encoded.columns, index=customers.index)
        return table.T.groupby(lambda c: c.split("=")[0]).sum().T

    def reasons(self, customer: pd.DataFrame, count: int = 5) -> list[Reason]:
        effects = self.effects(customer).iloc[0].sort_values(key=abs, ascending=False).head(count)
        row = customer.iloc[0]
        return [Reason(name, self._show(name, row[name]), float(effect)) for name, effect in effects.items()]

    @staticmethod
    def _show(name: str, value) -> str:
        if name == "SeniorCitizen":
            return "Yes" if value else "No"
        return f"{value:g}" if name in NUMBERS else str(value)

    def offers(self, customer: pd.DataFrame, count: int = 3) -> list[tuple[str, float]]:
        """The offers that lower this customer's score most, with the new score."""
        before = float(self.score(customer)[0])
        row, found = customer.iloc[0], []
        for text, change in OFFERS:
            (name, value), = change.items()
            current = row[name]
            if name == "Contract" and CONTRACT_ORDER.index(value) <= CONTRACT_ORDER.index(current):
                continue
            if current == value or current == "No internet service" or (name == "PaymentMethod" and "automatic" in current):
                continue
            changed = customer.copy()
            changed[name] = current * value if name == "MonthlyCharges" else value
            after = float(self.score(changed)[0])
            if before - after >= 0.01:
                found.append((text, after))
        return sorted(found, key=lambda offer: offer[1])[:count]

    def rank(self, customers: pd.DataFrame) -> pd.DataFrame:
        """Every customer with risk, main reason and money at risk. The most expensive risks come first."""
        effects = self.effects(customers)
        main = effects.idxmax(axis=1)
        result = pd.DataFrame({
            "churn_risk": self.score(customers).round(3),
            "main_reason": [f"{LABELS[n]}: {self._show(n, customers.at[i, n])}" for i, n in main.items()],
        }, index=customers.index)
        result["at_risk"] = result["churn_risk"] >= self.threshold
        result["monthly_revenue_at_risk"] = (result["churn_risk"] * customers["MonthlyCharges"]).round(2)
        return result.sort_values("monthly_revenue_at_risk", ascending=False)
