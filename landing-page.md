# Landing page spec — Segmentation & Churn
- **Hero:** "Which customers are about to leave — and what are they worth?"
- **Problem / Approach:** RFM + K-Means + time-split churn modelling, no leakage.
- **Interactive:** segment explorer (click segment → profile card from outputs/segment_profiles.csv); risk-decile lift chart with hover (outputs/churn_lift_by_decile.csv); model toggle Logistic vs GB (outputs/summary.json); scatter of segments (charts/segments.png as fallback).
- **Key findings:** GB PR-AUC 0.847; at-risk segment 38.2% churn; high-value segment churn ~0%.
- **Methods & limitations:** synthetic seeded data labelled on page; silhouette k selection; calibration not yet done.
- **GitHub:** placeholder — link advanced repo once pushed (original linked in README).
