# Architectural & Data Decisions

## Synthetic Data Generation
Real credit card transaction datasets with fraud labels are highly sensitive and heavily anonymized (e.g., PCA transformed like the Kaggle dataset). To build a fully explainable end-to-end system where features correspond to real-world attributes (like merchant category and time of day), we synthetically generated data that mirrors literature baselines of extreme imbalance (~0.17% fraud).

## Addressing Class Imbalance
We evaluated combinations of sampling mechanisms (SMOTE, ADASYN, combined SMOTETomek). SMOTE was chosen for the default configuration because it effectively creates a denser decision boundary for the minority class without removing potentially valuable synthetic normal points.

## Metrics Selection 
ROC-AUC can be misleading for extremely imbalanced datasets because mostly negative predictions with a few correct positive ones still yield a high AUC. We prioritized PR-AUC (Precision-Recall Area Under Curve), maximizing Recall so that the business captures the most fraud events.

## Business Cost Thresholding
Instead of relying on the default $0.5$ probability threshold or optimizing purely for F1 score, we implement a cost matrix search. Assuming typical industry averages:
- False Negative (Missing a fraud): $500 cost  
- False Positive (Flagging a legit transaction): $10 cost  

Our trainer searches probability bounds from 1% to 99% to find the exact classification split minimizing bottom-line operating costs.

## Explainability (SHAP)
Deep trees (like XGBoost, LightGBM) are naturally opaque. SHAP (SHapley Additive exPlanations) is integrated because it provides theoretically grounded global feature importance and granular, transaction-specific local explanations via our API `risk_factors` response. This empowers the human-in-the-loop review teams to understand *why* the model scored a transaction as "HIGH" risk.
