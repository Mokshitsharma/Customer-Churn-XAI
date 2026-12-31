<!-- readme-refresh 2026-11 -->
<div align="center">

# 🔍 Customer Churn with Explainable AI

**Predicts who will churn, explains why and suggests what to do**

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /> <img src="https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge" alt="XGBoost" /> <img src="https://img.shields.io/badge/SHAP-0B1628?style=for-the-badge" alt="SHAP" /> <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" /> <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />

</div>

<!-- headline -->
- **ROC-AUC 0.85** and **80.1% accuracy** on 1,409 customers the model had never seen
- Finds **74%** of the customers who leave, and explains each score with SHAP
- Tries real offers on the model, so every suggestion shows the risk before and after

[**Live demo**](https://customer-churn-explanation.streamlit.app/) · [**Research notes**](docs/RESEARCH_NOTES.md)
<!-- /headline -->

## Tested on real data

970,960 real customers of the music service KKBox, tested on a later month. **ROC-AUC 0.834** (95% interval 0.833 to 0.836),
against 0.782 for logistic regression. In the riskiest 10% of customers the two are about equal. This is a separate benchmark;
the demo uses the Telco model.

[Full report](docs/REAL_DATA_EVAL.md)

## 🎯 Problem Statement

Telecom companies lose customers every month. A churn score alone does not help the person who has to call the customer:
they need to know why the customer may leave, and which offer is worth making.

## 💡 Solution

- **Score**: XGBoost gives each customer a churn probability.
- **Explain**: TreeSHAP splits the score into the effect of contract, tenure, price and services. The effects add up
  exactly to the score.
- **Act**: contract, security, support, payment and price offers are tried on the model for that customer, and the ones
  that lower the risk most are shown with the new risk.
- **Prioritise**: upload a whole customer list and get it ranked by monthly revenue at risk.

## 📈 Results

Telco Customer Churn dataset (7,043 customers, 26.5% left), stratified 80/20 split. Settings and threshold were chosen by
5-fold cross-validation on the training part only.

| Measure | Test result |
|---|---|
| ROC-AUC | **0.846** (0.849 in cross-validation) |
| Accuracy | **80.1%** |
| Customers who left and were found | **74%** |
| Precision of the "at risk" flag | 57%, more than twice the 26.5% base rate |

![What drives churn](reports/shap_outputs/summary_plot.png)

## ⚙️ Architecture

```
main.py       train: cross-validation -> model -> metrics.json and SHAP plots
src/data.py   checks and encodes the customer table (one row encodes like the whole table)
src/model.py  score, reasons, offers, ranked list
app.py        Streamlit: one customer, or a whole list
api.py        FastAPI: POST /predict
```

**Tech stack:** Python, XGBoost, SHAP, scikit-learn, pandas, Streamlit, Plotly, FastAPI, Docker, pytest.

## ▶️ Run

```bash
pip install -r requirements.txt
streamlit run app.py          # dashboard
uvicorn api:app               # REST API, docs at /docs
```

The trained model is in the repo. To train it again or run the 12 tests:

```bash
pip install -r requirements-dev.txt
python main.py
pytest
```

---

<div align="center"><sub>Built by <a href="https://github.com/Mokshitsharma">Mokshit Sharma</a> · <a href="https://mokshitsharma27.vercel.app/">Portfolio</a> · <a href="https://www.linkedin.com/in/mokshit-sharma-75b5ab305">LinkedIn</a></sub></div>
