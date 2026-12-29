# Customer-Churn-XAI: research notes

Detailed results, scope and next steps. The overview is in the [README](../README.md).

## How the metrics were measured

Re-run on 27 December 2026 with the settings in `src/models/train.py` (XGBoost, seed 42) and the split in
`src/data/preprocess.py`: accuracy 0.799, ROC-AUC 0.837. Always predicting "stays" gives 0.735 accuracy.
Earlier versions of the README said "~80-85%" and "~0.85+"; the measured values replace them.

## 🚀 Future Improvements
- Batch prediction via CSV upload
- Real-time API (FastAPI)
- Deployment (Docker / Cloud)
- Advanced recommendation engine
- What-if simulation dashboard
