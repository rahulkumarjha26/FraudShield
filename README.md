# 🛡️ FraudShield: AI Fraud Detection System

FraudShield is a state-of-the-art, end-to-end Machine Learning pipeline detecting anomalous credit card transactions in real-time. Designed to handle extreme data imbalance, it features automated feature engineering, tree-based model ensembles, an interactive Streamlit dashboard, and a fully typed FastAPI operational backend.

## Key Features
- **Data Generator**: Synthesizes 100K+ transactional records with realistic temporal and merchant fraud patterns. 
- **Explainable AI**: Integrates SHAP values for global dashboard visualizations and transaction-level risk factors.
- **Cost-Optimized Classification**: Autotunes prediction thresholds weighted by business costs (FN=$500 vs FP=$10).
- **FastAPI Backend**: Exposes single `/predict` and `predict/batch` inferencing endpoints.
- **Monitoring Dashboard**: Live Streamlit UI showing KPIs, model performance, and an interactive transaction analyzer.

## Setup & Running

1. **Virtual Environment & Dependencies**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run Pipeline (Data → Engineers → Models)**:
   This will create `data/raw/` and populate `models/` with artifacts.
   ```bash
   python -m src.pipeline.run_pipeline
   ```

3. **Start FastAPI Backend**:
   ```bash
   uvicorn src.api.main:app --reload
   ```

4. **Launch Streamlit Dashboard**:
   ```bash
   streamlit run src/ui/dashboard.py
   ```

## Development Decisions
Refer to `DECISIONS.md` for architectural context surrounding thresholding, metrics selection, and class imbalance handling.
