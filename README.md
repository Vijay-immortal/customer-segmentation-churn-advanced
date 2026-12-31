# Customer Segmentation & Churn Prediction — Advanced

**Original:** [Customer-Segmentation-and-Prediction-Python-](https://github.com/Vijay-immortal/Customer-Segmentation-and-Prediction-Python-) (RFM + K-Means + Logistic Regression on OnlineRetail).
**This version keeps the same identity** and raises the standard: leakage-free time-split churn labels, model comparison, lift analysis, tests, reproducible seeded data.

> ⚠️ Data is **seeded synthetic** (314,114 transactions, 11,989 customers, 24 months) generated in `src/run.py` — not real customers. Every number below is computed from that data by running the code.

## Method
- Features (Recency, Frequency, Monetary, avg basket, items/order, tenure) built from months 0–17 only.
- Churn label = no purchase in months 18–23. **No future information in features** (the original notebook's churn definition could leak).
- Segmentation: K-Means on log-RFM, k chosen by silhouette (k=3, silhouette 0.395; k=4–8 lower).
- Churn models compared on a stratified holdout: Logistic Regression vs Gradient Boosting, ROC-AUC + PR-AUC (PR-AUC matters at 13.1% churn).

## Results (computed, synthetic data)
- Churn rate 13.05%. Logistic Regression ROC-AUC 0.925 / PR-AUC 0.654; Gradient Boosting ROC-AUC **0.955** / PR-AUC **0.847**.
- Segments: high-value (3,610 customers, median monetary 6,061, churn 0.0%), core (4,620, median 1,616, churn 2.7%), at-risk/low (3,759, median recency 131d, churn **38.2%**).
- Confusion matrix at 0.5 (GB): [[2577,30],[113,278]] — catches 278/391 churners at 30 false alarms.
- Lift by risk decile in `outputs/churn_lift_by_decile.csv` + `charts/churn_lift.png`.

## Run
```bash
pip install -r requirements.txt && python src/run.py
python -m pytest tests -q
```
## Limitations
Synthetic behaviour types make separation easier than real retail data; treat AUCs as pipeline validation, not a business claim. Next step on real data: calibration curve, cost-based threshold, survival model.
## Recruiter talking points
Time-split label design; why PR-AUC over accuracy; silhouette-based k; segment→action mapping (win-back the 38%-churn segment, protect high-value).

## Update 2026-12-31 — segment action plan
Churn concentrates, it does not spread evenly: at-risk segment (3,759 customers, median recency 131d) churned 38.2%, core 2.7%, high-value 0.0%. Added `outputs/segment_action_plan.csv` mapping each segment to its action: win-back the at-risk group before they disappear, watch recency drift in core, protect high-value without churn discounts.
