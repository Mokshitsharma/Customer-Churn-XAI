"""KKBox benchmark: a time-ordered test of the churn pipeline on a real company's customers.

    python -m benchmarks.kkbox.run tune    # settings, chosen on memberships that ran out in February 2017
    python -m benchmarks.kkbox.run final   # one score on March 2017, with the settings from `tune`
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from benchmarks.kkbox.data import DATA, ROOT, broken_days, cohort, features, labels, month_bounds, prepare

HERE = ROOT / "benchmarks" / "kkbox"
SETTINGS, RESULTS = HERE / "settings.json", HERE / "results.json"
SEED = 42
TUNE = {"train": [201610, 201611, 201612], "score": 201702, "truth": "train"}
FINAL = {"train": [201611, 201612, 201701], "score": 201703, "truth": "train_v2"}
# The app's published settings, then larger trees for a table that is 400 times longer
SHIPPED = {"max_depth": 2, "min_child_weight": 1, "learning_rate": 0.05, "trees": 150}
GRID = [{"max_depth": d, "min_child_weight": c, "learning_rate": 0.1} for d in (4, 6, 8) for c in (5, 100)]
TARGETS = {"roc_auc": 0.80, "difference_low": 0.0, "suspicious_roc_auc": 0.95}


# ---- measures ----

class Ranked:
    """Measures of one score that can be computed again quickly for resampled customers."""

    def __init__(self, y: np.ndarray, p: np.ndarray) -> None:
        self.y, self.p = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64")
        values, self.place = np.unique(-self.p, return_inverse=True)  # the riskiest customers first, ties together
        self.size = len(values)

    def measure(self, w: np.ndarray) -> dict[str, float]:
        churned = np.bincount(self.place, w * self.y, self.size)
        everyone = np.bincount(self.place, w, self.size)
        stayed, found, seen = everyone - churned, np.cumsum(churned), np.cumsum(everyone)
        total, count = found[-1], seen[-1]
        auc = (stayed * (found - churned / 2)).sum() / (total * (count - total))
        precision = np.divide(found, seen, out=np.zeros_like(found), where=seen > 0)
        cut = 0.1 * count  # a group of tied customers at the 10% line counts for the part above the line
        k = np.searchsorted(seen, cut)
        inside = found[k] - churned[k] + churned[k] * (cut - (seen[k] - everyone[k])) / max(everyone[k], 1e-12)
        return {
            "roc_auc": auc, "pr_auc": (precision * churned).sum() / total, "recall_top_10pct": inside / total,
            "precision_top_10pct": inside / cut, "brier": (w * (self.p - self.y) ** 2).sum() / count,
            "mean_predicted": (w * self.p).sum() / count, "churn_rate": total / count,
        }


def compare(y: np.ndarray, scores: dict[str, np.ndarray], rounds: int = 1000) -> dict:
    """Every measure with a 95% interval, and paired differences from the first score. Customers are resampled."""
    ranked = {name: Ranked(y, p) for name, p in scores.items()}
    ones, rng = np.ones(len(y)), np.random.default_rng(SEED)
    point = {name: r.measure(ones) for name, r in ranked.items()}
    draws: dict[str, list] = {name: [] for name in ranked}
    for _ in range(rounds):
        w = rng.poisson(1, len(y)).astype("float64")
        for name, r in ranked.items():
            draws[name].append(r.measure(w))
    first, *others = scores
    frames = {name: pd.DataFrame(d) for name, d in draws.items()}

    def interval(value, d):
        return {"value": value, "low": d.quantile(0.025), "high": d.quantile(0.975)}

    return {
        "scores": {n: {m: interval(v, frames[n][m]) for m, v in point[n].items()} for n in scores},
        "differences": {f"{first} - {n}": {m: interval(point[first][m] - point[n][m], frames[first][m] - frames[n][m])
                                           for m in point[n]} for n in others},
        "bootstrap_rounds": rounds,
    }


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    table = pd.DataFrame({"y": y, "p": p, "bin": pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)})
    table = table.groupby("bin").agg(customers=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    line = LogisticRegression(C=np.inf).fit(logit, y)
    return {
        "expected_calibration_error": float((table["customers"] * (table["predicted"] - table["actual"]).abs()).sum() / len(y)),
        "slope": float(line.coef_[0, 0]), "intercept": float(line.intercept_[0]), "tenths": table.reset_index().to_dict("records"),
    }


# ---- models ----

class Logistic:
    """The baseline gets a fair chance: outliers cut, gaps filled and flagged, scaled, and C is tuned."""

    def __init__(self, c: float) -> None:
        self.c = c

    def table(self, X: pd.DataFrame) -> np.ndarray:
        gaps = X[self.gaps].isna().to_numpy("float32")
        filled = X.clip(self.low, self.high, axis=1).fillna(self.middle)
        return np.hstack([((filled - self.mean) / self.scale).to_numpy("float32"), gaps])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Logistic:
        sample = X.sample(min(len(X), 300_000), random_state=SEED)
        self.low, self.high, self.middle = sample.quantile(0.005), sample.quantile(0.995), sample.median()
        flat = self.low == self.high  # rare 0/1 columns would be cut to a constant
        self.low[flat], self.high[flat] = X.min()[flat], X.max()[flat]
        self.gaps = [c for c in X if sample[c].isna().any()]
        cut = sample.clip(self.low, self.high, axis=1).fillna(self.middle)
        self.mean, self.scale = cut.mean(), cut.std().replace(0, 1)
        self.model = LogisticRegression(C=self.c, max_iter=300).fit(self.table(X), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.table(X))[:, 1]


def boost(settings: dict, train: xgb.DMatrix, trees: int, check: xgb.DMatrix | None = None) -> xgb.Booster:
    """The app's model family with its row and column sampling."""
    params = {k: v for k, v in settings.items() if k != "trees"}
    params |= {"objective": "binary:logistic", "eval_metric": "auc", "subsample": 0.8, "colsample_bytree": 0.8, "seed": SEED, "tree_method": "hist"}
    if check is None:
        return xgb.train(params, train, trees)
    return xgb.train(params, train, trees, evals=[(check, "check")], early_stopping_rounds=40, verbose_eval=False)


# ---- the two steps ----

def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


def training_rows(tx: pd.DataFrame, members: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, np.ndarray, list]:
    """Earlier months, each seen from its own cutoff. Labels use nothing after the day before the scored month."""
    as_of = month_bounds(plan["score"])[0] - 1
    X, y, counts = [], [], []
    for month in plan["train"]:
        users = cohort(tx, month)
        known = labels(tx, users, month, as_of)
        table = features(tx, members, known.index.to_numpy(), month_bounds(month)[0] - 1)
        broken = broken_days(table, known)
        keep = ~table["days_to_expiry"].isin(broken)
        X.append(table[keep])
        y.append(known[keep].to_numpy())
        counts.append({"month": month, "customers": len(users), "outcome_known": len(known), "broken_expiry_days": broken,
                       "used": int(keep.sum()), "churned": int(known[keep].sum())})
        say(counts[-1])
    return pd.concat(X, ignore_index=True), np.concatenate(y), counts


def scored_rows(tx: pd.DataFrame, members: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Every customer in Kaggle's own label file, including those without payments on file."""
    truth = load(plan["truth"])["is_churn"]
    return features(tx, members, truth.index.to_numpy(), month_bounds(plan["score"])[0] - 1), truth.to_numpy()


def say(message) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def write(path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, default=float) + "\n")


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return Ranked(y, p).measure(np.ones(len(y)))["roc_auc"]


def tune() -> None:
    tx, members = load("payments"), load("members")
    X, y, counts = training_rows(tx, members, TUNE)
    V, truth = scored_rows(tx, members, TUNE)
    del tx
    train = xgb.QuantileDMatrix(X, y)
    check = xgb.QuantileDMatrix(V, truth, ref=train)
    tried = [{**SHIPPED, "roc_auc": auc(truth, boost(SHIPPED, train, SHIPPED["trees"]).predict(check))}]
    say(tried[-1])
    for settings in GRID:
        model = boost(settings, train, 600, check)
        tried.append({**settings, "trees": model.best_iteration + 1, "roc_auc": model.best_score})
        say(tried[-1])
    linear = []
    for c in (0.0001, 0.001, 0.1):
        linear.append({"C": c, "roc_auc": auc(truth, Logistic(c).fit(X, y).predict(V))})
        say(linear[-1])
    best, line = max(tried, key=lambda t: t["roc_auc"]), max(linear, key=lambda t: t["roc_auc"])
    write(SETTINGS, {
        "xgboost": {k: v for k, v in best.items() if k != "roc_auc"}, "logistic_regression": {"C": line["C"]},
        "validation": {"month": TUNE["score"], "customers": len(truth), "churned": int(truth.sum()), "train": counts,
                       "xgboost_tried": tried, "logistic_regression_tried": linear},
    })


def segments(X: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Where the errors are. `missed` = churned but not among the 10% riskiest."""
    top = np.zeros(len(y), bool)
    top[np.argsort(-p, kind="stable")[: len(y) // 10]] = True
    groups = {
        "Auto-renew on, not cancelled": (X["last_is_auto_renew"] == 1) & (X["last_is_cancel"] == 0),
        "Auto-renew on, last action was a cancellation": (X["last_is_auto_renew"] == 1) & (X["last_is_cancel"] == 1),
        "Auto-renew off": X["last_is_auto_renew"] == 0,
        "No payment on file before the cutoff": X["last_is_auto_renew"].isna(),
        "Already paid past the scored month": X["days_to_expiry"] > 31,
        "Membership already over at the cutoff": X["days_to_expiry"] <= 0,
        "Last plan longer than 31 days": X["last_payment_plan_days"] > 31,
        "Last plan shorter than 28 days": X["last_payment_plan_days"] < 28,
        "First payment less than 90 days ago": X["history_days"] < 90,
        "Lapsed 30 days or more before": X["earlier_churns"] > 0,
    }
    rows = []
    for name, inside in groups.items():
        m = inside.to_numpy()
        n, churned = int(m.sum()), int(y[m].sum())
        rows.append({
            "group": name, "customers": n, "churned": churned, "churn_rate": churned / n if n else None,
            "mean_predicted": p[m].mean() if n else None, "missed": int((y[m] * ~top[m]).sum()),
            "roc_auc": auc(y[m], p[m]) if 0 < churned < n else None,
        })
    return rows


def label_check(tx: pd.DataFrame, F: pd.DataFrame, y: np.ndarray) -> dict:
    """Read after scoring only: how many customers that Kaggle calls churned did pay during the scored month?"""
    first, last = month_bounds(FINAL["score"])
    paid = F.index.isin(tx.loc[tx["day"].between(first, last) & (tx["is_cancel"] == 0), "u"])
    ahead = (F["days_to_expiry"] > 31).to_numpy()
    return {"churned_but_paid_in_the_month": int((y * paid).sum()), "churned_but_already_paid_past_the_month": int((y * ahead).sum()),
            "churned_and_either": int((y * (paid | ahead)).sum())}


def final() -> None:
    settings = json.loads(SETTINGS.read_text())
    tx, members = load("payments"), load("members")
    X, y, counts = training_rows(tx, members, FINAL)
    trees = settings["xgboost"]["trees"]
    train = xgb.QuantileDMatrix(X, y)
    model, shipped = boost(settings["xgboost"], train, trees), boost(SHIPPED, train, SHIPPED["trees"])
    line = Logistic(settings["logistic_regression"]["C"]).fit(X, y)
    say("models ready, scoring the final month")
    F, truth = scored_rows(tx, members, FINAL)
    past = tx[tx["day"] < month_bounds(FINAL["score"])[0]]
    unchanged = F.equals(features(past, members, F.index.to_numpy(), month_bounds(FINAL["score"])[0] - 1))
    if not unchanged:
        sys.exit("Leakage: the features change when later payments are removed")
    table = xgb.DMatrix(F)
    p = {"xgboost": model.predict(table), "logistic_regression": line.predict(F), "app_settings": shipped.predict(table)}
    result = compare(truth, p)
    usual = ~(F["days_to_expiry"] > 31).to_numpy()
    without_ahead = compare(truth[usual], {n: v[usual] for n, v in p.items()}, rounds=200)
    alone = {c: auc(truth, F[c].fillna(F[c].median()).to_numpy()) for c in F}
    alone = sorted(((c, max(a, 1 - a)) for c, a in alone.items()), key=lambda x: -x[1])[:10]
    score = result["scores"]["xgboost"]["roc_auc"]["value"]
    low = result["differences"]["xgboost - logistic_regression"]["roc_auc"]["low"]
    gain = model.get_score(importance_type="total_gain")
    result = {
        "final": {"month": FINAL["score"], "customers": len(truth), "churned": int(truth.sum()), "train": counts},
        "targets": {"roc_auc_at_least_0.80": bool(score >= TARGETS["roc_auc"]),
                    "better_than_logistic_regression": bool(low > TARGETS["difference_low"]),
                    "above_0.95_so_check_for_leakage": bool(score > TARGETS["suspicious_roc_auc"])},
        **result, "calibration": {n: calibration(truth, v) for n, v in p.items()},
        "segments": segments(F, truth, p["xgboost"]),
        "features_unchanged_without_later_payments": unchanged,
        "label_check": label_check(tx, F, truth),
        "extra_without_customers_who_paid_ahead": {
            "customers": int(usual.sum()), "roc_auc": {n: v["roc_auc"] for n, v in without_ahead["scores"].items()},
            "roc_auc_difference": without_ahead["differences"]["xgboost - logistic_regression"]["roc_auc"]},
        "best_single_features_roc_auc": dict(alone),
        "share_of_gain": {k: v / sum(gain.values()) for k, v in sorted(gain.items(), key=lambda x: -x[1])[:12]},
    }
    write(RESULTS, result)
    print(json.dumps(result["targets"], indent=2))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    step = sys.argv[1] if len(sys.argv) == 2 else ""
    if step not in ("tune", "final"):
        sys.exit(__doc__)
    if not (DATA / "train_v2.parquet").exists():
        prepare()
    {"tune": tune, "final": final}[step]()
