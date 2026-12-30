# Real-data evaluation: KKBox

The churn pipeline tested on customers of a real company, the music service KKBox
([Kaggle competition](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge)). This is a separate benchmark.
The app, its Telco model and the README numbers are unchanged.

## Target and result

Final set: all 970,960 customers in Kaggle's March 2017 label file, of whom 87,330 (9.0%) churned. None were dropped.

| Target (fixed before the work) | Result | |
|---|---|---|
| ROC-AUC at least 0.80 | **0.834** (95% interval 0.833 to 0.836) | **Pass** |
| Better than logistic regression, interval above zero | **+0.052** (95% interval +0.051 to +0.054) | **Pass** |

ROC-AUC is below 0.95, so the rule for suspected leakage did not apply. The best single feature reaches 0.746.

| March 2017 | XGBoost (chosen) | Logistic regression | XGBoost, the app's settings |
|---|---|---|---|
| ROC-AUC | **0.834** (0.833 to 0.836) | 0.782 (0.780 to 0.784) | 0.827 (0.825 to 0.829) |
| PR-AUC | 0.472 (0.469 to 0.476) | 0.471 (0.467 to 0.475) | **0.484** (0.480 to 0.487) |
| Churners found in the riskiest 10% | 56.3% (56.0 to 56.6) | 55.9% (55.6 to 56.2) | **58.1%** (57.8 to 58.3) |
| Precision in the riskiest 10% | 50.6% | 50.3% | **52.2%** |
| Brier score (lower is better) | 0.0656 | 0.0652 | **0.0644** |
| Mean predicted churn (actual 9.0%) | 5.2% | 4.7% | 5.0% |
| Expected calibration error | 0.038 | 0.043 | 0.040 |

**What the two passes do not say:**

- **The lead over logistic regression is in ROC-AUC, not at the top of the list.** The PR-AUC difference is +0.001 (-0.001 to
  +0.003), which is no clear difference. In the riskiest 10% the lead is only 0.4 points, and the Brier score is slightly worse.
- **The app's smaller trees did better on PR-AUC, the top 10% and Brier.** The larger trees were chosen on February's
  ROC-AUC, as planned, and stay the official result. Switching after seeing March would be choosing on the final set.
- **About half of the lead comes from one odd group** (see error pattern 1). Without the customers who had already paid past
  March, the lead is +0.025 (+0.024 to +0.027). This extra check was added after scoring.

The intervals resample customers (1,000 rounds). They do not cover how much results change from one month to another.

## Method

| Step | Train: memberships that ran out in | Rows (churned) | Scored on |
|---|---|---|---|
| Tuning | October to December 2016 | 2,811,912 (198,608) | February 2017, 992,931 customers (6.4% churned) |
| Final | November 2016 to January 2017 | 2,713,855 (206,617) | March 2017, 970,960 customers (9.0% churned) |

- **Prediction date:** the last day before the month in which the membership runs out. Features use only payments dated up to
  then. Registration dates after it are blanked.
- **Training labels:** Kaggle gives labels only for February and March. For earlier months the published rule is applied to
  the payments: churned = no new payment within 30 days of expiry. Outcomes not yet known on the prediction date are left out,
  so no training label uses anything from the scored month.
- **February is not used to fit the final model**, because its outcomes run into March.
- **Settings** were chosen on February and committed (`settings.json`) before March was scored. Seven XGBoost settings and
  three logistic regression settings were tried in that run. The baseline gets the same rows and features, with outliers cut,
  gaps flagged and its penalty tuned.
- **March was scored with one locked configuration.** The step was run twice: the first run crashed while printing its yes/no
  summary, after writing the scores. The second run added the extra checks and gave identical scores.
- **Files:** labels, transactions and members. The user logs were not used.

### Data problems found and fixed before scoring March

The first version lost on February: XGBoost 0.804, logistic regression 0.820. Problems 2 and 3 were behind that. Problem 1 was
found earlier and never reached a model.

1. **Missing payments in one file.** `transactions.csv` leaves out every payment that runs past 31 March 2017. They are in
   `transactions_v2.csv` with their original dates. Using the first file alone turns buyers of long plans into false churners.
   Both files are combined.
2. **A hole in the log.** On 5 December 2016 about half the usual payments are recorded, so 66% of the auto-renewing customers
   due that day look churned, not about 1%. That expiry day is left out of training (30,894 rows). No scored customer was removed.
3. **A short February.** A payment on 31 January runs to 28 February: 28 days, not 31. The trees had not seen this and flagged
   110,000 loyal customers. Time is now measured in calendar months.

After the fixes February gave 0.856 for XGBoost and 0.837 for logistic regression. Because several versions were compared on
February, that month is optimistic. March (0.834 and 0.782) is the honest number.

### Leakage tests

`tests/test_kkbox.py` checks that features stay the same when later payments are removed, changed or invented, that training
rows and labels stay the same when the scored month is removed, and that too-early outcomes are left out. The final step also
rebuilds the features of all 970,960 customers without later payments and stops if anything differs. Nothing did.

One limit: the members file is a later snapshot, so city, age and gender may have been edited after the prediction date.

## Calibration

The model ranks well but its probabilities are too low: 5.2% predicted, 9.0% actual. March churn was higher than in the
training months. Slope 0.68 (1 is ideal), so the scores are also too spread out.

| Customers, by risk | Predicted | Actual |
|---|---|---|
| Riskiest tenth | 39.9% | 50.6% |
| Second tenth | 4.8% | 13.7% |
| Middle six tenths | 0.5% to 2.0% | 2.9% to 5.0% |
| Two safest tenths | 0.2% to 0.3% | 1.5% to 2.1% |

## Main error patterns

"Missed" means churned but not in the riskiest 10%. In total 38,157 of 87,330 churners were missed. The groups overlap.

| Group | Customers | Churned | Predicted | Missed | ROC-AUC inside the group |
|---|---|---|---|---|---|
| Auto-renew on, not cancelled | 841,249 | 3.6% | 1.5% | 28,948 | 0.628 |
| Auto-renew off | 114,274 | 41.4% | 21.4% | 9,141 | 0.720 |
| Auto-renew on, last action was a cancellation | 12,913 | 63.8% | 81.3% | 68 | 0.619 |
| Already paid past March | 85,465 | 16.6% | 3.0% | 10,640 | 0.528 |
| Last plan longer than 31 days | 23,656 | 82.7% | 28.4% | 1,570 | 0.563 |
| No payment on file | 2,524 | 54.7% | 98.3% | 0 | 0.326 |

1. **Already paid past March, but labelled churned: 10,640 missed.** The payments say these customers were covered. The model
   is close to guessing here.
2. **Quiet auto-renewers: 28,948 missed, 76% of all misses.** Nothing in their payments warns that they will leave.
3. **Long plans: 82.7% churned, 28.4% predicted.** These customers mostly do not renew, and the model is far too optimistic.
4. **No payment on file:** the model says 98% for everyone, and 55% churned. It never saw such customers in training.

**The labels are part of the problem.** 39,699 of the 87,330 churned customers made a payment during March 2017. Some of these can
be right, for example a payment that was cancelled later or came too late, but they were not checked one by one. On February, applying Kaggle's
published rule agrees with Kaggle's own labels for 97.9% of customers but finds only 74% of its churners; many of the others are
steady monthly payers. This limits the score of any model based on payments.

## Top 3 fixes

1. **Add listening activity** from the user logs, to warn about quiet auto-renewers (76% of the misses).
2. **Handle long plans and customers without payments separately**, and settle with the data owner how customers who paid ahead
   should be labelled.
3. **Tune on several months, with PR-AUC or top-10% recall next to ROC-AUC, and recalibrate monthly.** One month and one measure
   chose larger trees that are worse at the top of the list.

## Run it again

Needs a Kaggle login (`KAGGLE_API_TOKEN`), accepted competition rules, about 4 GB of disk and 16 GB of memory. It took about 20
minutes on 4 cores. The data goes to `data/kkbox/`, which git ignores.

```bash
pip install -r benchmarks/kkbox/requirements.txt
python -m benchmarks.kkbox.run tune     # downloads the data, chooses the settings
python -m benchmarks.kkbox.run final    # scores March 2017, writes results.json
pytest
```

To repeat only the published score, skip `tune`: the locked settings are in the repo. All numbers are in
[`results.json`](../benchmarks/kkbox/results.json).
