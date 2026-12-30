import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import CHOICES, FEATURES, LABELS, RAW, clean
from src.model import ChurnModel

st.set_page_config(page_title="Customer churn", page_icon="🔍", layout="wide")


@st.cache_resource
def get_model() -> ChurnModel:
    return ChurnModel()


@st.cache_data
def score_file(data) -> pd.DataFrame:
    raw = pd.read_csv(data)
    ranked = get_model().rank(clean(raw))
    if "customerID" in raw:
        ranked.insert(0, "customerID", raw["customerID"])
    return ranked


model = get_model()
test = model.metrics["test"]
st.title("Who will leave, why, and what could keep them")
st.caption(f"XGBoost with TreeSHAP. ROC-AUC {test['roc_auc']:.2f} on {model.metrics['test_customers']:,} customers it had never seen.")
one, many = st.tabs(["One customer", "Whole customer list"])

with one:
    with st.expander("Customer details", expanded=True):
        columns, entered = st.columns(4), {}
        defaults = {"InternetService": "Fiber optic", "PaperlessBilling": "Yes", "PhoneService": "Yes"}
        position = 0
        for name in FEATURES:
            box = columns[position % 4]
            if name == "tenure":
                entered[name] = box.slider(LABELS[name], 0, 72, 3)
            elif name == "MonthlyCharges":
                entered[name] = box.number_input(LABELS[name], 0.0, 500.0, 80.0, 5.0)
            elif name == "TotalCharges":
                entered[name] = entered["tenure"] * entered["MonthlyCharges"]
                continue
            elif name in ("MultipleLines",) and entered["PhoneService"] == "No":
                entered[name] = "No phone service"
                continue
            elif "No internet service" in CHOICES[name] and entered["InternetService"] == "No":
                entered[name] = "No internet service"
                continue
            else:
                options = [o for o in CHOICES[name] if o not in ("No internet service", "No phone service")]
                entered[name] = box.selectbox(LABELS[name], options, options.index(defaults[name]) if name in defaults else 0,
                                              format_func=lambda v: {0: "No", 1: "Yes"}.get(v, v))
            position += 1

    customer = clean(pd.DataFrame([entered]))
    risk = float(model.score(customer)[0])
    left, middle, right = st.columns([1, 2, 2])
    left.metric("Churn risk", f"{risk:.0%}")
    left.write("**At risk**" if risk >= model.threshold else "Likely to stay")
    left.caption(f"At risk from {model.threshold:.0%}. The average customer: {model.metrics['churn_rate']:.0%}.")

    reasons = model.reasons(customer)[::-1]
    chart = go.Figure(go.Bar(
        x=[r.effect for r in reasons], y=[f"{LABELS[r.feature]}: {r.value}" for r in reasons], orientation="h",
        marker_color=["#dc2626" if r.effect > 0 else "#16a34a" for r in reasons],
    ))
    chart.update_layout(title="Why (red raises the risk, green lowers it)", height=300, margin={"l": 10, "r": 10, "t": 40, "b": 10}, xaxis_visible=False)
    middle.plotly_chart(chart)

    right.markdown("**What could lower it**")
    offers = model.offers(customer)
    for text, after in offers:
        right.markdown(f"- {text}: {risk:.0%} → **{after:.0%}**")
    right.caption("The model's estimate for this customer with that one thing changed. Test an offer on a small group before you roll it out." if offers
                  else "No single offer changes this customer's risk by a point or more.")

with many:
    upload = st.file_uploader("Customer list (CSV with the Telco columns)", type="csv")
    st.caption("Without a file, this shows the public Telco dataset, which includes customers the model learned from.")
    try:
        ranked = score_file(upload or RAW)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(ranked):,}")
    b.metric("At risk", f"{int(ranked['at_risk'].sum()):,}")
    c.metric("Monthly revenue at risk", f"{ranked['monthly_revenue_at_risk'].sum():,.0f}")
    st.dataframe(ranked, hide_index=True, column_config={
        "churn_risk": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=1), "main_reason": "Main reason",
        "at_risk": "At risk", "monthly_revenue_at_risk": "Monthly revenue at risk"})
    st.download_button("Download the ranked list", ranked.to_csv(index=False), "churn-risk.csv", "text/csv")
