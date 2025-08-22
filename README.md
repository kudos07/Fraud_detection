# 🕵️ Financial Fraud Detection
A complete end-to-end project on detecting fraudulent financial transactions.
This notebook demonstrates EDA, preprocessing, multiple models, evaluation, and explainability — designed as a portfolio case study.

## 📌 Problem
Financial fraud is a global issue. According to Juniper Research (2022), payment fraud is projected to exceed $343 billion between 2023–2027.
The challenge is to detect rare fraudulent transactions with high recall and minimal false positives.

## 📊 Dataset
- Synthetic dataset of mobile money transactions over a simulated 30-day period.
- Transaction types: CASH-IN, CASH-OUT, PAYMENT, TRANSFER, DEBIT.
- Includes origin/destination accounts, amounts, and balances.
- Label: isFraud (0 = legitimate, 1 = fraud).

## 🔎 Approach
1. EDA
2. Preprocessing: One-Hot + Frequency Encoding
3. Splitting: time-aware or stratified
4. Models: Logistic Regression, Random Forest, XGBoost, CatBoost, LightGBM
5. Evaluation: PR-AUC, ROC-AUC, threshold tuning
6. Extras: Calibration, SHAP, artifacts

## 📈 Results (your run)
| Model              | ROC-AUC  | PR-AUC  | Threshold* | Min Cost  |
|--------------------|----------|---------|------------|-----------|
| XGBoost            | 0.999846 | 0.966256| 0.232600   | 23,300.0  |
| CatBoost           | 0.999649 | 0.956878| 0.016977   | 23,300.0  |
| RandomForest       | 0.997993 | 0.942634| 0.014000   | 32,250.0  |
| LogisticRegression | 0.961399 | 0.532200| 0.915796   | 293,875.0 |
| LightGBM           | 0.979719 | 0.386943| 0.088688   | 53,095.0  |

## 🚀 Installation & Usage
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook fraud_detection_portfolio_full.ipynb

## 🛠️ Tech Stack
Python (Pandas, NumPy, Scikit-learn, Seaborn, Matplotlib), XGBoost / LightGBM / CatBoost, SHAP, Jupyter Notebook.

## 📂 Repository Structure
fraud-detection/
│
├── fraud_detection_portfolio_full.ipynb   # Main notebook
├── artifacts/                             # Saved metrics & models
├── requirements.txt                       # Python dependencies
└── README.md                              # Project documentation

## ✨ Portfolio Summary
- Problem: Detect rare fraud with high recall and minimal false positives.
- Approach: Smart encodings, time-aware split, multiple models, PR-AUC focus, cost-based thresholding, SHAP explanations.
- Impact: Achieved PR-AUC up to 0.966 (XGBoost) with a cost-optimal threshold of 0.2326.

## 📜 License
This project is for educational & portfolio purposes only.
Data used is synthetic and not tied to any real individuals.
