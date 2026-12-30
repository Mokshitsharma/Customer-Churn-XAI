---
title: Customer Churn XAI
emoji: 🔍
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Churn prediction with SHAP reasons and retention actions
---

# Customer Churn with Explainable AI

An XGBoost churn model for the Telco customer dataset (80.1% accuracy and ROC-AUC 0.85 on unseen customers), explained with SHAP. For each customer it shows:

- the churn risk
- the reasons behind it, in plain English
- recommended retention actions

**Code:** [github.com/Mokshitsharma/Customer-Churn-XAI](https://github.com/Mokshitsharma/Customer-Churn-XAI)
