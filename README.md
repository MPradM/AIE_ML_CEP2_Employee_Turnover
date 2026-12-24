# Employee Turnover Analytics (`AIE_ML_CEP2_Employee_Turnover`)

[![GitHub](https://img.shields.io/badge/GitHub-MPradM-181717?logo=github)](https://github.com/MPradM/AIE_ML_CEP2_Employee_Turnover.git)
![Framework](https://img.shields.io/badge/Standards-CRISP--DM%20%7C%20TDSP-0A66C2)
![ML](https://img.shields.io/badge/Models-LogReg%20%7C%20RF%20%7C%20GBC%20%2B%20SMOTE-2E7D32)

End-to-end people-analytics and workforce-retention capstone predicting employee attrition on `ETA_Data.csv`, built around **CRISP-DM** domain framing and **Microsoft TDSP** repository hygiene.

- **Repository:** `https://github.com/MPradM/AIE_ML_CEP2_Employee_Turnover.git`
- **Author:** Pradipta M. (`MPradM`)
- **Dataset:** `ETA_Data.csv` (14,999 rows × 10 columns, 0 missing values, 3,008 exact duplicate rows, 23.81% attrition: 11,428 stayed / 3,571 left)[cite: 1, 5, 18]

---

## Executive Summary & Key Findings

- **Data Quality & Exit Cohorts (`01_eda_exit_clustering.ipynb`):** Confirmed zero nulls across all 10 columns, identified `satisfaction_level` as the strongest negative linear correlate with `left` and `time_spend_company` as the leading positive numeric signal, surfaced workload regimes at `number_project` = 2 and 6–7, fitted `K = 3` K-Means exit cohorts on departing employees (`left == 1`), and exported `data/interim/01_eda_anchor.json`[cite: 1, 2, 18].
- **Leakage-Safe Modeling (`02_smote_CV_modeling.ipynb`):** One-hot encoded `sales` and `salary` (`drop_first=True`, `dtype=int`) into 18 features, applied a stratified 80:20 split (`random_state=123`; 11,999 train / 3,000 test), and evaluated Logistic Regression, Random Forest, and Gradient Boosting using 5-fold `StratifiedKFold` CV with `SMOTE` nested inside `imblearn.pipeline.Pipeline`[cite: 5, 18].
- **Metric Rationale (Recall vs. Precision):** **Recall** on `left = 1` is prioritized over Precision so impending departures are surfaced early, while Precision is tracked alongside it to bound HR retention spend[cite: 5, 18].
- **Four-Zone Risk Bucketing (`03_retention_risk_zones.ipynb`):** Scored the 3,000 held-out test records with the persisted `RandomForest` pipeline (`0.00e+00` max parity difference against `test_turnover_predictions.parquet`) and mapped them into four operational retention zones[cite: 6, 8, 9, 14, 18]:

| Risk Zone | Threshold | Test Employees | Share | Actual Left Rate | Avg Satisfaction | Primary HR Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Safe Zone (Green) | `< 0.20` | 2,150 | 71.67% | 0.47% | 0.68 | Maintain & develop; career progression, recognition, mentoring |
| Low-Risk Zone (Yellow) | `0.20 - 0.60` | 142 | 4.73% | 4.23% | 0.48 | Preventive check-ins; 1:1s, workload balancing (3–5 projects) |
| Medium-Risk Zone (Orange) | `0.60 - 0.90` | 54 | 1.80% | 88.89% | 0.58 | Targeted intervention; burnout/under-utilization audit, spot bonuses |
| High-Risk Zone (Red) | `>= 0.90` | 654 | 21.80% | 99.39% | 0.43 | Executive action; HRBP review, equity/pay refresh, role redesign[cite: 8, 9, 14, 18] |

---

## Model Benchmark Summary (`outputs/tables/02_model_comparison.csv`)

| Model | 5-Fold OOF ROC-AUC | Test ROC-AUC | Test Recall (`left=1`) | Test Precision (`left=1`) | Confusion Matrix (`TN, FP, FN, TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** | **0.9915** | **0.9954** | **0.9790** | **0.9681** | `2263, 23, 15, 699` |
| GradientBoosting | 0.9877 | 0.9847 | 0.9384 | 0.9103 | `2220, 66, 44, 670` |
| LogisticRegression | 0.8284 | 0.8269 | 0.8081 | 0.5048 | `1720, 566, 137, 577`[cite: 5, 18] |

> **Caveats:** Exact duplicate rows audited in Notebook 1 remain in `ETA_Data.csv` for grading parity, so `0.9954` test ROC-AUC may be optimistic relative to a deduplicated split. Brief Step 7.2 describes High-Risk (Red) as `> 90%`, while the scoring pipeline uses `>= 0.90` so exact `0.90` predictions remain bucketed[cite: 1, 5, 14, 18].

---

## Repository Architecture (TDSP)

```text
CEP2_Employee_Turnover_Analytics/
├── data/
│   ├── interim/          # 01_eda_anchor.json
│   ├── processed/        # 02_modeling_anchor.json, 03_retention_anchor.json, scored exports
│   └── raw/              # ETA_Data.csv (gitignored)
├── models/               # Serialized .joblib SMOTE-CV pipelines & best_turnover_model.joblib (gitignored)
├── notebooks/
│   ├── 01_eda_exit_clustering.ipynb
│   ├── 02_smote_CV_modeling.ipynb
│   └── 03_retention_risk_zones.ipynb
├── outputs/
│   ├── figures/          # EDA, K-Means, ROC curve & risk-zone PNG charts
│   ├── reports/          # Assessment/summary exports
│   └── tables/           # Schema audit, crosstab, K-Means, model comparison & zone CSVs
├── src/
│   ├── __init__.py
│   ├── clustering.py
│   ├── evaluation.py
│   └── preprocessing.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Reproducibility & Execution Order

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt


1. Run `notebooks/01_eda_exit_clustering.ipynb` to generate `data/interim/01_eda_anchor.json` and baseline EDA tables/figures
2. Run `notebooks/02_smote_CV_modeling.ipynb` to train the SMOTE 5-fold CV pipelines, save `models/best_turnover_model.joblib`, and export `data/processed/02_modeling_anchor.json'
3. Run `notebooks/03_retention_risk_zones.ipynb` to score test probabilities, build the four retention risk zones, and export `data/processed/03_retention_anchor.json`