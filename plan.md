

## 💳 PROJECT 42: Fraud Detection System

```markdown
# BUILD REQUEST: AI Fraud Detection System — "FraudShield"

## ROLE
You are a senior ML engineer building a production-quality fraud detection system.
Build the COMPLETE project from scratch — every file, every function, fully working.

## PROJECT OVERVIEW
Build an ML-powered Fraud Detection System called "FraudShield" that:
1. Trains on credit card transaction data (synthetic) to detect fraud
2. Handles extreme class imbalance (fraud is ~0.17% of transactions)
3. Provides real-time predictions via API
4. Features a rich Streamlit monitoring dashboard
5. Includes model explainability (SHAP)
6. Demonstrates proper ML engineering practices

## TECH STACK (MANDATORY)
- **ML**: scikit-learn, XGBoost, LightGBM
- **Imbalanced Data**: imbalanced-learn (SMOTE, ADASYN)
- **Explainability**: SHAP
- **API**: FastAPI
- **Dashboard**: Streamlit + Plotly
- **Data**: Synthetic data generator (simulating credit card transactions)

## DETAILED ARCHITECTURE

### 1. Synthetic Data Generator (`src/data/generate_fraud_data.py`)

```python
def generate_fraud_dataset(n_transactions: int = 100000,
  fraud_ratio: float = 0.0017,
  output_path: str = "data/raw/transactions.csv") -> pd.DataFrame:
  """
  Generate realistic synthetic credit card transaction data.

  Columns:
  - transaction_id: unique ID
  - timestamp: datetime over 30-day period
  - amount: transaction amount
    - Normal: lognormal distribution (mean ~$80, std ~$150)
    - Fraud: bimodal — small test charges (~$1-2) OR large ($500-5000)
  - merchant_category: 10 categories (grocery, gas, restaurant, online,
    travel, entertainment, healthcare, education, utilities, other)
  - card_type: Visa, Mastercard, Amex, Discover
  - is_international: bool (5% normal, 30% fraud)
  - is_online: bool (25% normal, 70% fraud)
  - hour_of_day: 0-23
    - Normal: peaks at 12pm and 7pm
    - Fraud: peaks at 2am-5am
  - day_of_week: 0-6
  - customer_age: 18-80 (normal distribution)
  - distance_from_home: km
    - Normal: exponential (mean 15km)
    - Fraud: uniform 0-500km
  - transactions_last_hour: int (rolling count)
    - Normal: Poisson(1)
    - Fraud: Poisson(4)
  - avg_amount_last_24h: float
  - is_fraud: target variable (0/1)

  Ensure realistic correlations and patterns.
  """

2. Feature Engineering (src/data/feature_engineer.py)
python
class FraudFeatureEngineer:
  def __init__(self):
      """Initialize feature engineering pipeline."""

  def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
      """
      - is_night: hour between 22-5
      - is_weekend: day_of_week in [5, 6]
      - hour_sin, hour_cos: cyclical encoding of hour
      - day_sin, day_cos: cyclical encoding of day
      """

  def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
      """
      - amount_log: log1p(amount)
      - amount_zscore: z-score of amount
      - amount_to_avg_ratio: amount / avg_amount_last_24h
      - is_round_amount: amount % 100 == 0
      - is_small_amount: amount < 2.0
      """

  def create_risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
      """
      - velocity_score: transactions_last_hour / 5 (normalized)
      - distance_risk: distance_from_home / 100 (normalized)
      - combined_risk: weighted sum of risk factors
      - category_risk: encode merchant_category by historical fraud rate
      """

  def create_all_features(self, df: pd.DataFrame,
      fit: bool = True) -> pd.DataFrame:
      """Run full feature engineering pipeline. Save fitted transformers."""

  def get_feature_names(self) -> List[str]:
      """Return list of all engineered feature names."""

3. Model Training (src/models/fraud_trainer.py)
python
class FraudModelTrainer:
  def __init__(self, config: dict):
      """Initialize with training config."""

  def handle_imbalance(self, X_train, y_train,
      method: str = "smote") -> Tuple:
      """
      Handle class imbalance using:
      - 'smote': SMOTE oversampling
      - 'adasyn': ADASYN oversampling
      - 'undersample': RandomUnderSampling
      - 'combined': SMOTE + Tomek links
      Return balanced X_train, y_train.
      Report balance ratio before/after.
      """

  def train_models(self, X_train, y_train, X_test, y_test) -> dict:
      """
      Train 4 models:
      1. Logistic Regression (baseline)
      2. Random Forest
      3. XGBoost (with scale_pos_weight)
      4. LightGBM (with is_unbalance=True)

      For each model:
      - Train with cross-validation (5-fold StratifiedKFold)
      - Evaluate on test set
      - Record: precision, recall, f1, roc_auc, pr_auc,
        confusion_matrix, precision_recall_curve, roc_curve

      Return comparison dict.
      """

  def find_optimal_threshold(self, model, X_test,
      y_test) -> float:
      """
      Find optimal classification threshold using:
      - Precision-Recall curve analysis
      - F1 score optimization
      - Business cost optimization (assuming:
        false_negative_cost = $500, false_positive_cost = $10)
      Return optimal threshold.
      """

  def select_best_model(self, results: dict) -> tuple:
      """
      Select best model prioritizing:
      1. Recall (catching fraud is priority)
      2. PR-AUC (better for imbalanced datasets than ROC-AUC)
      3. F1 Score
      Return (model, metrics, model_name).
      """

  def explain_model(self, model, X_test,
      feature_names: List[str]) -> dict:
      """
      Generate SHAP explanations:
      - Global feature importance (SHAP summary plot)
      - Top 10 most important features
      - Save SHAP explainer for later use
      Return dict with explanation data.
      """

4. FastAPI Service (src/api/main.py)
python
# Endpoints:

# GET /health — service status + model info

# POST /predict — single transaction
# Input (TransactionData):
# {
#   "amount": float,
#   "merchant_category": str,
#   "card_type": str,
#   "is_international": bool,
#   "is_online": bool,
#   "hour_of_day": int,
#   "day_of_week": int,
#   "customer_age": int,
#   "distance_from_home": float,
#   "transactions_last_hour": int,
#   "avg_amount_last_24h": float
# }
# Output:
# {
#   "transaction_id": str (generated UUID),
#   "is_fraud": bool,
#   "fraud_probability": float,
#   "risk_level": "LOW" | "MEDIUM" | "HIGH" | "CRITICAL",
#   "risk_factors": [
#     {"factor": str, "contribution": float, "description": str}
#   ],
#   "recommended_action": "APPROVE" | "REVIEW" | "BLOCK",
#   "processing_time_ms": float
# }
# Risk levels: LOW (<0.1), MEDIUM (0.1-0.5), HIGH (0.5-0.8), CRITICAL (>0.8)

# POST /predict/batch — batch of transactions
# POST /explain/{transaction_id} — SHAP explanation for a specific prediction

# GET /model/metrics — returns training metrics and threshold info
# GET /model/features — returns feature importance ranking

5. Monitoring Dashboard (src/ui/dashboard.py)

Streamlit dashboard with:

Page: "🛡️ FraudShield — Real-Time Monitoring"

Sidebar:

Date range filter
Risk level filter
Merchant category filter
Refresh interval selector
"🔄 Refresh Data" button

Main Area:

Row 1: KPI Cards (5 columns):

Total Transactions Today
Fraud Detected (count + %)
Blocked Amount ($)
False Positive Rate
Average Response Time (ms)

Row 2: Charts (2 columns):

Left: Real-time fraud detection timeline (Plotly line chart with fraud events as red dots)
Right: Transaction amount distribution (normal vs fraud — overlapping histograms)

Row 3: Analysis (2 columns):

Left: Fraud by merchant category (horizontal bar chart)
Right: Hourly fraud heatmap (hour vs day_of_week)

Row 4: Feature Importance (full width):

SHAP summary plot (beeswarm) — rendered as image

Row 5: Recent Alerts Table (full width):

DataTable of recent flagged transactions
Columns: time, amount, category, risk_level, probability, recommended_action
Color-coded by risk level
Expandable rows showing risk factors

Row 6: Model Performance (2 columns):

Left: ROC Curve with AUC annotation
Right: Precision-Recall Curve with PR-AUC annotation

Second Page: "🔍 Transaction Analyzer"

Input form for manual transaction analysis
Submit → shows prediction + SHAP waterfall plot for that transaction
"What-if Analysis": sliders to change values and see how prediction changes
6. Pipeline Runner (src/pipeline/run_pipeline.py)
python
def run_full_pipeline():
  """
  1. Generate synthetic data
  2. Feature engineering
  3. Train/evaluate models with multiple imbalance strategies
  4. Select best model + optimal threshold
  5. Generate SHAP explanations
  6. Save model, scaler, feature engineer, threshold
  7. Print comprehensive report
  """

7. Configuration & Files
configs/model_config.yaml
yaml
data:
n_transactions: 100000
fraud_ratio: 0.0017
test_size: 0.2
random_state: 42

features:
numerical: [amount, distance_from_home, transactions_last_hour,
  avg_amount_last_24h, customer_age]
categorical: [merchant_category, card_type]
boolean: [is_international, is_online]

training:
imbalance_method: "smote"
cv_folds: 5
optimize_threshold: true
false_negative_cost: 500
false_positive_cost: 10

models:
xgboost:
  n_estimators: 200
  max_depth: 8
  learning_rate: 0.1
  scale_pos_weight: 588
lightgbm:
  n_estimators: 200
  max_depth: 8
  learning_rate: 0.1
  is_unbalance: true

requirements.txt
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.1.0
imbalanced-learn>=0.11.0
shap>=0.43.0
fastapi>=0.108.0
uvicorn>=0.25.0
streamlit>=1.30.0
plotly>=5.18.0
pandas>=2.1.0
numpy>=1.26.0
pydantic>=2.5.0
pyyaml>=6.0.0
joblib>=1.3.0
matplotlib>=3.8.0
seaborn>=0.13.0
python-dotenv>=1.0.0

DECISIONS.md

Covering:

Why synthetic data (privacy — real fraud data is sensitive)
Why SMOTE over random oversampling (generates synthetic minority samples)
Why PR-AUC over ROC-AUC for evaluation (better for imbalanced data)
Why cost-based threshold optimization (business-aligned decisions)
Why SHAP for explainability (model-agnostic, theoretically grounded)
Why LightGBM as likely winner (handles imbalance natively, fast)
Production considerations and scaling discussion
README.md

Full README with:

Project overview and business context
Architecture diagram
Key features
Results summary (expected metrics)
Setup and running instructions
Dashboard screenshots description
API documentation summary
ML methodology explanation
FILE STRUCTURE
fraud-shield/
├── configs/
│   └── model_config.yaml
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── generate_fraud_data.py
│   │   └── feature_engineer.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── fraud_trainer.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── ui/
│   │   └── dashboard.py
│   └── pipeline/
│       ├── __init__.py
│       └── run_pipeline.py
├── tests/
│   ├── __init__.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_api.py
├── requirements.txt
├── .gitignore
├── DECISIONS.md
├── README.md
└── LICENSE

IMPORTANT REQUIREMENTS
Type hints and docstrings everywhere
Comprehensive error handling
Logging throughout the pipeline
SHAP plots must be saved as images AND displayable in Streamlit
The system must work end-to-end with generated synthetic data
All tests must pass
No placeholder code — every line must be written
OUTPUT

Provide COMPLETE code for EVERY file. Write every single line. Do not skip, summarize, or use "..." anywhere.


---
