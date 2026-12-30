"""The KKBox benchmark on small made-up payments: no Kaggle files needed."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from benchmarks.kkbox.data import broken_days, cohort, days, features, labels, month_bounds, months_between, order
from benchmarks.kkbox.run import FINAL, TUNE, Ranked, compare, training_rows

CUTOFF = month_bounds(201702)[0] - 1


def pay(u, day, expire, cancel=0, price=149, plan=30, method=41):
    return {"u": u, "payment_method_id": method, "payment_plan_days": plan, "plan_list_price": price, "actual_amount_paid": price,
            "is_auto_renew": 1, "transaction_date": day, "membership_expire_date": expire, "is_cancel": cancel}


def history(seed=0, customers=300):
    rng, rows = np.random.default_rng(seed), []
    for u in range(customers):
        start = rng.integers(1, 28)
        for month in (201609, 201610, 201611, 201612, 201701, 201702, 201703):
            if rng.random() < 0.85:
                following = month + 1 if month % 100 < 12 else month + 89
                rows.append(pay(u, month * 100 + start, following * 100 + start, int(rng.random() < 0.1), int(rng.integers(99, 200))))
    return pd.DataFrame(rows)


@pytest.fixture
def members():
    n = 300
    return pd.DataFrame({"city": 1, "bd": 30, "gender": "male", "registered_via": 7, "registered": CUTOFF - 100 + np.arange(n)},
                        index=pd.RangeIndex(n, name="u"))


def test_dates():
    assert days([19700101, 20170228, 20160229]).tolist() == [0, 17225, 16860]
    assert month_bounds(201612) == (days(20161201), days(20161231))


def test_a_short_february_is_still_one_month():
    start, end = days([20170131, 20170205, 20161205, 20170228]), days([20170228, 20170305, 20170105, 20170331])
    np.testing.assert_allclose(months_between(start, end), 1)
    assert np.isnan(months_between([np.nan], [17225]))[0]


def test_a_hole_in_the_payment_log_is_found():
    due = np.repeat(np.arange(1, 11), 1000)
    X = pd.DataFrame({"last_is_auto_renew": 1.0, "last_is_cancel": 0.0, "days_to_expiry": due})
    churned = pd.Series((np.arange(10_000) % 100 < np.where(due == 5, 66, 1)).astype(int))
    assert broken_days(X, churned) == [5]


def test_nothing_after_the_cutoff_changes_the_features(members):
    """The leakage test: remove, change and invent later payments, and move later registrations."""
    raw, users = history(), np.arange(300)
    past = raw[raw["transaction_date"] <= 20170131]
    changed = raw.copy()
    later = changed["transaction_date"] > 20170131
    assert later.sum() > 100
    changed.loc[later, ["actual_amount_paid", "is_cancel", "membership_expire_date"]] = [9999, 1, 20300101]
    invented = pd.DataFrame([pay(u, 20170201, 20180201, price=1) for u in users])
    want = features(order(past), members, users, CUTOFF)
    moved = members.assign(registered=members["registered"].where(members["registered"] <= CUTOFF, CUTOFF + 5000))
    pd.testing.assert_frame_equal(want, features(order(raw), members, users, CUTOFF))
    pd.testing.assert_frame_equal(want, features(order(pd.concat([changed, invented])), moved, users, CUTOFF))
    assert want["days_registered"].min() >= 0 and want["days_since_payment"].min() >= 0
    np.testing.assert_array_equal(cohort(order(past), 201702), cohort(order(raw), 201702))


@pytest.mark.parametrize("plan", [TUNE, FINAL])
def test_training_never_sees_the_scored_month(plan, members):
    first = month_bounds(plan["score"])[0]
    assert all(month_bounds(month)[1] < first for month in plan["train"])
    tx = order(history())
    X, y, _ = training_rows(tx, members, plan)
    X_cut, y_cut, _ = training_rows(tx[tx["day"] < first], members, plan)
    pd.testing.assert_frame_equal(X, X_cut)
    np.testing.assert_array_equal(y, y_cut)


def test_kaggle_churn_rule():
    january = [pay(u, 20170110, 20170210) for u in range(6)]
    later = [
        pay(0, 20170211, 20170311),                                      # renewed: stays
        pay(1, 20170312, 20170412),                                      # exactly 30 days late: churned
        pay(2, 20170311, 20170411),                                      # 29 days late: stays
        pay(3, 20170201, 20170201, cancel=1), pay(3, 20170305, 20170405),  # 32 days after cancelling: churned
        pay(4, 20170211, 20170311), pay(4, 20170212, 20170212, cancel=1),  # cancelled only after renewing: stays
    ]                                                                    # customer 5 never came back: churned
    tx, users = order(pd.DataFrame(january + later)), np.arange(6)
    assert labels(tx, users, 201702, days(20170331).item()).tolist() == [0, 1, 0, 1, 0, 1]
    assert labels(tx, users, 201702, days(20170310).item()).empty  # too early to know, also for those who renewed


def test_customers_without_payments_are_kept(members):
    X = features(order(history()), members, np.array([5, 299, 1000]), CUTOFF)
    assert X.index.tolist() == [5, 299, 1000] and np.isnan(X.loc[1000, "last_plan_list_price"])


def test_measures_match_scikit_learn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.round(np.clip(y * 0.2 + rng.random(2000) * 0.8, 0, 1), 2)  # with ties
    w = rng.poisson(1, 2000).astype(float)
    got = Ranked(y, p).measure(w)
    assert got["roc_auc"] == pytest.approx(roc_auc_score(y, p, sample_weight=w))
    assert got["pr_auc"] == pytest.approx(average_precision_score(y, p, sample_weight=w))
    q = rng.permutation(2000) / 2000
    top = np.argsort(-q)[:200]
    assert Ranked(y, q).measure(np.ones(2000))["recall_top_10pct"] == pytest.approx(y[top].sum() / y.sum())


def test_a_score_does_not_beat_itself():
    rng = np.random.default_rng(2)
    y, p = rng.integers(0, 2, 500), rng.random(500)
    d = compare(y, {"a": p, "b": p}, rounds=50)["differences"]["a - b"]["roc_auc"]
    assert d["low"] == d["high"] == 0
