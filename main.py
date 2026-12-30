"""Trains the model and writes models/ and reports/: python main.py

The settings and the threshold are chosen by cross-validation on the training customers only. The 1,409 test customers
are used once, for the final numbers.
"""

import json
from itertools import product

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import ROOT, encode, load
from src.model import METRICS, MODEL

SEED = 42


def make(depth: int, trees: int, child: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        max_depth=depth, n_estimators=trees, min_child_weight=child, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, eval_metric="logloss", n_jobs=2,
    )


def scores(y: pd.Series, p: np.ndarray, threshold: float) -> dict:
    flagged = p >= threshold
    return {
        "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p >= 0.5), "brier": brier_score_loss(y, p),
        "recall": recall_score(y, flagged), "precision": precision_score(y, flagged), "f1": f1_score(y, flagged),
    }


def main() -> None:
    customers, churned = load()
    X = encode(customers)
    X_train, X_test, y_train, y_test = train_test_split(X, churned, test_size=0.2, random_state=SEED, stratify=churned)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)

    best_auc, best, best_p = 0.0, None, None
    for depth, trees, child in product((2, 3, 5), (150, 300), (1, 5)):
        p = cross_val_predict(make(depth, trees, child), X_train, y_train, cv=folds, method="predict_proba")[:, 1]
        auc = roc_auc_score(y_train, p)
        if auc > best_auc:
            best_auc, best, best_p = auc, (depth, trees, child), p
    grid = np.arange(0.2, 0.6, 0.01)
    threshold = round(float(grid[np.argmax([f1_score(y_train, best_p >= t) for t in grid])]), 2)

    model = make(*best).fit(X_train, y_train)
    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_train, y_train)
    metrics = {
        "customers": len(X), "test_customers": len(X_test), "churn_rate": churned.mean(), "threshold": threshold,
        "settings": dict(zip(("max_depth", "n_estimators", "min_child_weight"), best)), "cv_roc_auc": best_auc,
        "test": scores(y_test, model.predict_proba(X_test)[:, 1], threshold),
        "logistic_regression": scores(y_test, linear.predict_proba(X_test)[:, 1], threshold),
        "always_stays_accuracy": 1 - y_test.mean(),
    }
    MODEL.parent.mkdir(exist_ok=True)
    model.get_booster().save_model(MODEL)
    metrics = json.loads(json.dumps(metrics, default=float), parse_float=lambda x: round(float(x), 4))
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    draw(model, X_test)


def draw(model: xgb.XGBClassifier, X_test: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    folder = ROOT / "reports" / "shap_outputs"
    folder.mkdir(parents=True, exist_ok=True)
    values = shap.TreeExplainer(model).shap_values(X_test)
    for name, kind in (("summary_plot", "dot"), ("feature_importance", "bar")):
        shap.summary_plot(values, X_test, plot_type=kind, show=False)
        plt.savefig(folder / f"{name}.png", bbox_inches="tight", dpi=130)
        plt.close()


if __name__ == "__main__":
    main()
