# FraudShield AI — Credit Card Fraud Detection & Transaction Risk Analysis

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-card-fraud-sheild-ai.streamlit.app/)

> **Live app:** [credit-card-fraud-sheild-ai.streamlit.app](https://credit-card-fraud-sheild-ai.streamlit.app/)

An end-to-end fraud analytics project on 25,000 Indian credit card transactions. It covers data cleaning, exploratory analysis, feature engineering, a comparison of 4 classification and 4 regression models, and an interactive Streamlit dashboard for scoring and exploring transactions.

---

## Key Findings

The overall fraud rate is **8.15%** (2,038 fraud vs 22,962 genuine transactions).

| Signal | Fraud rate | Compared with |
| :--- | :---: | :--- |
| Jewelry purchases | 17.5% | 4.4% for Clothing (lowest category) |
| Travel purchases | 13.7% | 8.15% overall |
| Night transactions (00:00–05:59) | 12.5% | 6.7% during the day |
| International transactions | 15.6% | 7.4% domestic |
| 4+ failed attempts in last 24h | 18.9% | 6.3% with no failed attempts |
| Customer risk profile = High | 14.7% | 0.9% for Low |
| More than 150 km from home | 9.0% | 3.2% within 50 km |

**What this means:**
- Merchant category, time of day, international use, and recent failed attempts are the strongest behavioural warning signs.
- Device type and payment method barely matter (every value sits between 7.7% and 8.5%).
- The fraud rate rises steadily with each additional failed attempt, making it a good candidate for a real-time rule.

---

## Model Results

All metrics are computed on a held-out test set of 5,000 transactions (80/20 stratified split). Full results are in `models/metrics_summary.json`.

### Fraud classifier (fraud vs genuine)

Models are ranked by **recall** and **PR-AUC**, because accuracy is misleading when only 8% of transactions are fraud.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (selected)** | 0.154 | **0.647** | 0.249 | **0.715** | **0.203** |
| Random Forest | 0.178 | 0.527 | 0.266 | 0.709 | 0.199 |
| LightGBM | 0.173 | 0.453 | 0.251 | 0.681 | 0.168 |
| XGBoost | 0.180 | 0.427 | 0.254 | 0.667 | 0.172 |

**How to read these numbers:**
- A random model's PR-AUC equals the fraud rate (0.08), so 0.20 is roughly a **2.5× improvement** over guessing.
- At the default 0.5 threshold, the model catches **264 of 408** frauds but also flags **1,450** genuine transactions. That trade-off between missed fraud and customer friction is a business decision, and the threshold can be moved to suit it.
- The simplest model, class-weighted Logistic Regression, performed best on this data.

### Risk score regressor (0–100)

The dataset includes a `Fraud_Risk_Score` column. A regressor learns to predict it from transaction features so that new transactions can receive a score.

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| **LightGBM (selected)** | **5.13** | **6.90** | **0.801** |
| Gradient Boosting | 5.13 | 6.91 | 0.800 |
| XGBoost | 5.16 | 6.93 | 0.799 |
| Random Forest | 5.32 | 7.10 | 0.789 |

### Suspicious transaction rule

A transaction is flagged as suspicious if **any** of these is true:
- predicted risk score ≥ 60
- fraud probability ≥ 0.50
- location mismatch **and** distance from home > 150 km **and** 2+ failed attempts in the last 24h

Thresholds and rule weights are stored in `models/threshold_config.json`.

---

## Feature Engineering

| Feature | Logic | Why it helps |
| :--- | :--- | :--- |
| `is_night_transaction` | 1 if hour is 00:00–05:59 | Fraud is nearly twice as common at night |
| `amount_vs_avg_ratio` | amount ÷ customer's average amount | Flags spending far above a customer's normal |
| `velocity_score` | transactions in last 24h + failed attempts in last 24h | Captures bursts of activity and card testing |
| `day_of_week` | from transaction timestamp | Weekly patterns |
| `Customer_Risk_Profile_Ord` | Low = 0, Medium = 1, High = 2 | Keeps the natural order of risk levels |

Merchant category, device type, payment method, home city, and transaction city are one-hot encoded, giving **55 features** in total.

---

## Streamlit App

The app (`streamlit_app.py`) has 5 pages:

1. **Dashboard** — KPI cards and charts of fraud by merchant, hour, device, location mismatch, and customer risk profile, with global filters.
2. **Transaction Check** — enter a transaction and get a fraud probability, a 0–100 risk gauge, and the main reasons behind the score.
3. **Batch Upload** — upload a CSV, score every row, and download the results.
4. **Transaction Explorer** — search, filter, and page through all 25,000 stored transactions.
5. **Model Insights** — model comparison, metrics, and feature importances.

Transactions are stored in a SQLite database (`backend/transactions.db`). If the database is missing when the app starts, it is created automatically.

---

## Tech Stack

| Area | Tools |
| :--- | :--- |
| Data processing | Python, pandas, NumPy, PyArrow (Parquet), openpyxl |
| Analysis & charts | Matplotlib, Seaborn, Plotly |
| Machine learning | scikit-learn, LightGBM, XGBoost, joblib |
| Storage | SQLite |
| App & deployment | Streamlit, Streamlit Community Cloud |

---

## Project Structure

```
├── streamlit_app.py                                 # Streamlit dashboard (5 pages)
├── train_pipeline.py                                # EDA charts, feature engineering, model training & evaluation
├── seed_database.py                                 # Builds backend/transactions.db from the dataset
├── test_phase1_gate.py                              # Checks model artifacts load and make predictions
├── make_notebook.py                                 # Generates notebooks/model_training.ipynb
├── credit_card_fraud_transaction_risk_cleaned.xlsx  # Cleaned source dataset
├── transactions.parquet                             # Same dataset in Parquet format (used for training)
├── requirements.txt
├── DEPLOY.md                                        # Streamlit Cloud deployment guide
├── .streamlit/config.toml                           # App theme
├── assets/neumorphism.css                           # Custom app styling
├── backend/
│   └── transactions.db                              # SQLite database (25,000 transactions)
├── models/
│   ├── model_fraud_classifier.pkl                   # Logistic Regression classifier
│   ├── model_risk_score.pkl                         # LightGBM risk score regressor
│   ├── scaler.pkl                                   # Fitted StandardScaler
│   ├── encoders.pkl                                 # Category encodings
│   ├── feature_columns.json                         # The 55 model features
│   ├── feature_importances.json
│   ├── metrics_summary.json                         # All model metrics
│   └── threshold_config.json                        # Suspicious-transaction rules
└── notebooks/
    ├── model_training.ipynb
    ├── model_card.md
    └── eda_outputs/                                 # 9 EDA charts
```

---

## Run It Locally

Requires Python 3.11+.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain models and regenerate EDA charts
python train_pipeline.py

# 4. Check that the model artifacts load and predict
python test_phase1_gate.py

# 5. (Optional) Rebuild the SQLite database
python seed_database.py

# 6. Launch the app
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501.

---

## Limitations & Next Steps

- **Threshold tuning:** the classifier uses the default 0.5 cutoff. Choosing a threshold from the precision–recall curve and a cost of missed fraud vs false alarms would improve precision.
- **Validation:** results come from a single random split. Cross-validation and a time-based split (train on older transactions, test on newer ones) would give a more realistic estimate.
- **Explainability:** adding SHAP values would explain individual predictions.
- **Data:** the dataset is synthetic, so real-world performance would differ.

---

## Author

<div align="center">

### 🛡️ Built by **MOHAMMED SHAFIULLA**

[![GitHub](https://img.shields.io/badge/GitHub-mdshafi--786-181717?style=for-the-badge&logo=github)](https://github.com/mdshafi-786)
[![Live App](https://img.shields.io/badge/Streamlit-FraudShield_AI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://credit-card-fraud-sheild-ai.streamlit.app/)

*End-to-end data pipeline, ML modeling, interactive dashboard, and cloud deployment.*

</div>
