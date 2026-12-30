# Customer-Churn-XAI: research notes

Detailed results, scope and next steps. The overview is in the [README](../README.md).

## Measured on 30 December 2026

`python main.py`, seed 42. All numbers are in [`models/metrics.json`](../models/metrics.json).

| Model | ROC-AUC | Accuracy | Brier | Recall | Precision |
|---|---|---|---|---|---|
| XGBoost (depth 2, 150 trees) | 0.846 | 0.801 | 0.135 | 0.735 | 0.568 |
| Logistic regression | 0.842 | 0.808 | 0.138 | 0.709 | 0.544 |
| Always "stays" | 0.500 | 0.735 | | 0 | |

Accuracy uses a cut-off of 0.5. Recall and precision use the "at risk" threshold of 0.35, chosen for the best F1 in
cross-validation. A simple linear model comes close to XGBoost on this dataset.

The earlier version (depth 5, 300 trees) had ROC-AUC 0.837 and accuracy 0.799 on the same split.

## Limits

- An offer's effect is what the model predicts for a customer who looks like that. It is not proof that the offer works;
  that needs a test with a control group.
- The dataset is one public snapshot of a fictional telecom company.
