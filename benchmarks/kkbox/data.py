"""KKBox files, cohorts, labels and features. Every feature uses only payments dated on or before the cutoff."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[2]
DATA = ROOT / "data" / "kkbox"
COMPETITION = "kkbox-churn-prediction-challenge"
FILES = ["train", "train_v2", "members_v3", "transactions", "transactions_v2"]  # the user logs are not used
CHURN_DAYS = 30
CATEGORIES = {  # one 0/1 column for each common value and "other" for the rest
    "payment_method_id": [41, 40, 38, 39, 37, 36, 34, 35, 33, 31, 30, 29, 32],
    "city": [1, 13, 5, 4, 15, 22, 6, 14], "registered_via": [3, 4, 7, 9, 13],
}
PAYMENT_COLUMNS = ["payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid", "is_auto_renew", "is_cancel"]


def days(yyyymmdd) -> np.ndarray:
    """Whole days since 1970 for dates like 20170228."""
    v = np.asarray(yyyymmdd, dtype="int64")
    months = (v // 10000 - 1970) * 12 + v // 100 % 100 - 1
    return months.astype("datetime64[M]").astype("datetime64[D]").astype("int64") + v % 100 - 1


def month_bounds(month: int) -> tuple[int, int]:
    """First and last day of a month like 201702."""
    first = int(days(month * 100 + 1))
    following = month + 1 if month % 100 < 12 else month + 89
    return first, int(days(following * 100 + 1)) - 1


def months_between(start, end) -> np.ndarray:
    """Calendar months, so 31 January to 28 February is 1 and so is 5 February to 5 March. Days would say 28 for both."""
    def position(day):
        day = np.asarray(day, dtype="float64")
        known = np.nan_to_num(day).astype("int64")
        month = known.astype("datetime64[D]").astype("datetime64[M]")
        first = month.astype("datetime64[D]").astype("int64")
        final = (month + np.timedelta64(1, "M")).astype("datetime64[D]").astype("int64") - 1
        within = np.where(known == final, 30, known - first)
        return np.where(np.isnan(day), np.nan, month.astype("int64") + within / 31)

    return position(end) - position(start)


def order(tx: pd.DataFrame) -> pd.DataFrame:
    """Payments sorted as in Kaggle's WSDMChurnLabeller.scala, with dates as day numbers. Filters keep this order."""
    tx = tx.copy()
    tx["day"], tx["expire"] = days(tx.pop("transaction_date")), days(tx.pop("membership_expire_date"))
    plans = tx[["plan_list_price", "payment_plan_days", "payment_method_id"]].astype("int64")
    code = plans.iloc[:, 0] * 10**6 + plans.iloc[:, 1] * 100 + plans.iloc[:, 2]
    values, position = np.unique(code.to_numpy(), return_inverse=True)
    text = np.array([f"{v // 10**6}{v // 100 % 10**4}{v % 100}" for v in values])
    signature = -np.unique(text, return_inverse=True)[1][position]  # same day: the larger text comes first
    direction = np.where(tx["is_cancel"] == 1, -tx["expire"], tx["expire"])
    rows = np.lexsort((direction, tx["is_cancel"], signature, tx["day"], tx["u"]))
    return tx.iloc[rows].reset_index(drop=True)


def cohort(tx: pd.DataFrame, month: int) -> np.ndarray:
    """Customers known before the month starts to have a membership that runs out in it."""
    first, last = month_bounds(month)
    past = tx[tx["day"] < first]
    return np.sort(past.loc[past["expire"].between(first, last), "u"].unique())


def labels(tx: pd.DataFrame, users: np.ndarray, month: int, as_of: int) -> pd.Series:
    """Kaggle's churn rule, 1 = no new payment within 30 days of expiry, seen from day `as_of`.

    Customers whose 30 days are not over by `as_of` are left out, whatever they did, because nobody could know yet.
    """
    first, _ = month_bounds(month)
    tx = tx[(tx["day"] <= as_of) & tx["u"].isin(users)]
    past, future = tx[tx["day"] < first], tx[tx["day"] >= first]
    expire = past.drop_duplicates("u", keep="last").set_index("u")["expire"].reindex(users)
    renewed = future[future["is_cancel"] == 0].drop_duplicates("u").set_index("u")["day"].reindex(users)
    paid_before = (future["is_cancel"] == 0).astype("int64").groupby(future["u"]).cumsum()
    cancels = future[(future["is_cancel"] == 1) & (paid_before == 0)].groupby("u")["expire"].min().reindex(users)
    known = expire + CHURN_DAYS - 1 <= as_of
    gap = renewed - np.fmin(expire, cancels)
    return (~(gap < CHURN_DAYS)).astype("int8")[known]


def broken_days(X: pd.DataFrame, y: pd.Series) -> list[int]:
    """Expiry days on which the payment log has a hole. Only for cleaning training rows.

    On 5 December 2016 the log holds half the usual payments, so 66% of the auto-renewing customers due that day look
    churned, not 1%. A day counts as broken when that rate is more than 5 times the month's middle day.
    """
    steady = (X["last_is_auto_renew"] == 1) & (X["last_is_cancel"] == 0) & X["days_to_expiry"].between(1, 31)
    rate = y[steady].groupby(X.loc[steady, "days_to_expiry"]).agg(["mean", "size"])
    rate = rate[rate["size"] >= 1000]
    return [int(day) for day in rate.index[rate["mean"] > 5 * rate["mean"].median()]]


def last_rows(t: pd.DataFrame) -> np.ndarray:
    return t.index[~t["u"].duplicated(keep="last")]


def features(tx: pd.DataFrame, members: pd.DataFrame, users: np.ndarray, cutoff: int) -> pd.DataFrame:
    """One row for each customer, also for those without any payment on file."""
    t = tx[(tx["day"] <= cutoff) & tx["u"].isin(users)]
    t = t.assign(expire=t["expire"].where(t["expire"] > 10_000).clip(upper=cutoff + 1000))  # 1970 means unknown
    group = t.groupby("u", sort=True)
    out = pd.DataFrame(index=pd.Index(np.sort(users), name="u"))

    final = last_rows(t)
    last, before = t.loc[final].set_index("u"), group.shift(1)
    previous = before.loc[final].set_index(t.loc[final, "u"])
    for name in PAYMENT_COLUMNS:
        out[f"last_{name}"] = last[name]
        if name != "payment_method_id":
            out[f"previous_{name}"] = previous[name]
    out["last_discount"] = last["plan_list_price"] - last["actual_amount_paid"]
    out["last_price_per_day"] = last["actual_amount_paid"] / last["payment_plan_days"].clip(lower=1)
    out["price_change"] = last["plan_list_price"] - previous["plan_list_price"]
    out["changed_method"] = (last["payment_method_id"] != previous["payment_method_id"]).astype("float32")
    out["days_since_payment"] = cutoff - last["day"]
    out["days_to_expiry"] = last["expire"] - cutoff
    out["days_to_latest_expiry"] = group["expire"].max() - cutoff
    earlier = previous.reindex(last.index)
    out["months_bought"] = pd.Series(months_between(last["day"], last["expire"]), last.index)
    out["expiry_moved_months"] = pd.Series(months_between(earlier["expire"], last["expire"]), last.index)
    out["months_between_last_payments"] = pd.Series(months_between(earlier["day"], last["day"]), last.index)

    cancelled = t[t["is_cancel"] == 1]
    out["days_since_cancel"] = cutoff - cancelled.groupby("u")["day"].max()
    out["cancels"] = cancelled.groupby("u").size()
    next_month = np.datetime64(cutoff + 1, "D").astype("datetime64[M]")  # whole months: 30 days before 28 February has two month ends
    for window in (1, 3, 6, 12):
        recent = t[t["day"] >= (next_month - np.timedelta64(window, "M")).astype("datetime64[D]").astype("int64")].groupby("u")
        out[f"payments_{window}m"] = recent.size()
        out[f"cancels_{window}m"] = recent["is_cancel"].sum()
        out[f"paid_{window}m"] = recent["actual_amount_paid"].sum()
    out["payments"] = group.size()
    counts = [c for c in out if c.startswith(("cancels", "payments", "paid"))]
    out[counts] = out[counts].fillna(0)
    out["history_days"] = cutoff - group["day"].min()
    out["auto_renew_share"] = group["is_auto_renew"].mean()
    out["mean_plan_days"] = group["payment_plan_days"].mean()
    out["max_plan_days"] = group["payment_plan_days"].max()
    out["mean_paid"] = group["actual_amount_paid"].mean()
    out["methods_used"] = group["payment_method_id"].nunique()

    # How late earlier renewals were: the customer's own record of lapsing
    late = (t["day"] - before["expire"]).where(t["is_cancel"] == 0)
    late_by = late.groupby(t["u"])
    out["mean_days_late"], out["max_days_late"], out["last_days_late"] = late_by.mean(), late_by.max(), late_by.last()
    out["late_renewals"] = (late > 0).groupby(t["u"]).sum()
    out["earlier_churns"] = (late >= CHURN_DAYS).groupby(t["u"]).sum()

    m = members.reindex(out.index)
    out["age"] = m["bd"].where(m["bd"].between(10, 90))
    registered = m["registered"].where(m["registered"] <= cutoff)  # a later date was not known yet
    out["days_registered"] = cutoff - registered
    out["is_female"], out["is_male"] = (m["gender"] == "female").astype("float32"), (m["gender"] == "male").astype("float32")
    raw = {"payment_method_id": out.pop("last_payment_method_id"), "city": m["city"], "registered_via": m["registered_via"]}
    for name, values in CATEGORIES.items():
        for value in values:
            out[f"{name}={value}"] = (raw[name] == value).astype("float32")
        out[f"{name}=other"] = (raw[name].notna() & ~raw[name].isin(values)).astype("float32")
    return out.astype("float32").loc[users]


# ---- files ----

def prepare(raw: Path = DATA) -> None:
    """Downloads the five files if needed (Kaggle login and accepted rules required) and caches compact tables."""
    import pyarrow as pa
    import pyarrow.csv as pc

    raw.mkdir(parents=True, exist_ok=True)

    def read(name: str) -> pd.DataFrame:
        found = list(raw.rglob(f"{name}.csv"))
        if not found:
            import kagglehub
            import py7zr

            archive = kagglehub.competition_download(COMPETITION, path=f"{name}.csv.7z")
            with py7zr.SevenZipFile(archive) as z:
                z.extractall(raw / name)
            found = list(raw.rglob(f"{name}.csv"))
        text = pc.ConvertOptions(column_types={"msno": pa.dictionary(pa.int32(), pa.string())})
        return pc.read_csv(found[0], convert_options=text).combine_chunks().to_pandas()

    tables = {name: read(name) for name in FILES}
    ids = pd.Index([])
    for name in ("transactions", "transactions_v2", "train", "train_v2"):
        ids = ids.union(pd.Index(tables[name]["msno"].cat.categories), sort=False)
    for table in tables.values():
        codes = table.pop("msno").cat
        table["u"] = ids.get_indexer(codes.categories)[codes.codes]
    # transactions.csv leaves out all payments that run past 31 March 2017. They are in transactions_v2.csv under their
    # own, earlier dates, so both files together are the complete log.
    order(pd.concat([tables["transactions"], tables["transactions_v2"]], ignore_index=True)).to_parquet(raw / "payments.parquet")
    members = tables["members_v3"]
    members = members[members["u"] >= 0].assign(registered=lambda d: days(d["registration_init_time"]))
    members.drop(columns="registration_init_time").set_index("u").to_parquet(raw / "members.parquet")
    for name in ("train", "train_v2"):
        tables[name].set_index("u").to_parquet(raw / f"{name}.parquet")
