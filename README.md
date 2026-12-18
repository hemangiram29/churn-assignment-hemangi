# Telco Customer Churn Prediction

**Author:** Hemangi  
**Start Time:** 2026-12-18 14:06 IST  
**Python Version:** 3.10+ (tested on Python 3.12.3)

---

## Plain-English Overview (What This Project Does)

A telecom company has **7,043 past customer records**, and about **1 in 4 customers (`26.54%`)** canceled their service (**Churn**). Keeping an existing customer is much cheaper than acquiring a new one.

This project reads historical customer records, learns which patterns indicate a customer is likely to cancel, saves the trained prediction pipeline, and gives any customer a **churn risk score between `0.0` (safe) and `1.0` (high risk)** via `predict_churn(customer)`. A retention team can use this score to call the highest-risk customers first.

---

## End-to-End Project Flow

```mermaid
flowchart LR
    A["1. Raw CSV Data<br/>(7,043 customers, 21 columns)"] --> B["2. Explore Data<br/>src/explore.py"]
    B --> C["3. Clean & Prepare Features<br/>src/preprocessing.py"]
    C --> D["4. Train & Compare 3 Models<br/>src/train.py"]
    D --> E["5. Save Best Pipeline & Metrics<br/>models/churn_model.joblib + metrics.json"]
    E --> F["6. Predict Risk for Any Customer<br/>src/predict.py -> predict_churn()"]
```

### How Each Step Works (File by File)

| File | Role | Plain-English Summary |
| --- | --- | --- |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Input Dataset | Spreadsheet of `7,043` past customers, their plans, bills, and whether they churned (`Yes`/`No`). |
| `src/explore.py` | Step 1: Data Exploration | Checks data shape, missing/blank values, churn percentage, and risky segments (`run_eda()`). |
| `src/preprocessing.py` | Step 2: Cleaning & Prep | Drops `customerID`, fixes blank `TotalCharges`, scales numbers, and converts text categories to `0`/`1` flags inside a `ColumnTransformer`. |
| `src/train.py` | Step 3: Train & Select Model | Splits `80%` train / `20%` test, weights churners (`2.7686x`), compares 3 models, and saves the best pipeline + metrics (`train_and_evaluate()`). |
| `src/predict.py` | Step 4: Inference API Helper | Loads the saved pipeline (cached with `@lru_cache`) and returns a `0.0`–`1.0` probability for one customer dictionary (`predict_churn()`). |
| `models/churn_model.joblib` | Saved Model Artifact | Trained scikit-learn `Pipeline` (`preprocessor` + `Random Forest`). |
| `models/metrics.json` | Evaluation Report | Test metrics, confusion matrices, and top 5 churn-driving features for all 3 models. |
| `main.py` | One-Click Runner | Runs EDA → training/evaluation → sample high-risk vs. low-risk prediction checks end-to-end. |

---

## Project Structure

```text
churn-assignment-hemangi/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── churn_model.joblib       # Saved best scikit-learn Pipeline (preprocessor + model)
│   └── metrics.json             # Evaluation metrics and top features
├── src/
│   ├── __init__.py
│   ├── explore.py               # Task 1: EDA (types, missingness, class balance, segments)
│   ├── preprocessing.py         # Task 2: Stateless cleaning & leak-free ColumnTransformer
│   ├── train.py                 # Tasks 2–4: Train/test split, models, imbalance, evaluation
│   └── predict.py               # Task 5: predict_churn(customer: dict) -> float
├── main.py                      # End-to-end runner
├── requirements.txt
└── README.md
```

---

## How to Install, Run, and Verify

### 1. Fresh Machine Setup

```bash
# 1. Go to the project folder
cd churn-assignment-hemangi

# 2. Create and activate a virtual environment (Python 3.10+)
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

*(If `.venv` is already created, simply run `source .venv/bin/activate`.)*

### 2. Run the Full Pipeline (End-to-End)

```bash
python main.py
```

This single command runs:
1. `run_eda()` — inspects the dataset and prints churn patterns.
2. `train_and_evaluate()` — trains Logistic Regression, Random Forest, and LightGBM, evaluates all 3 on the 20% test set, and saves `models/churn_model.joblib` and `models/metrics.json`.
3. `predict_churn()` — verifies predictions on a built-in high-risk sample and low-risk sample.

### 3. Run Individual Modules (Optional)

```bash
# Run only Exploratory Data Analysis
python -m src.explore

# Run only Model Training & Evaluation
python -m src.train
```

### 4. Using `predict_churn(customer: dict) -> float`

```python
from src.predict import predict_churn

customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 179.0,
}

probability = predict_churn(customer)
print(probability)  # 0.8861
```

You can also test edge-case inputs directly from the terminal (for example blank `" "` `TotalCharges`, omitted fields, or unseen categories):

```bash
python -c 'from src.predict import predict_churn; print(predict_churn({"tenure": 0, "Contract": "Month-to-month", "TotalCharges": " ", "PaymentMethod": "Crypto"}))'
```

### 5. Verification Checklist (Expected Healthy Output)
When `python main.py` succeeds, confirm:
- Dataset loads with `7043 rows, 21 columns` and detects `TotalCharges: 11 missing/blank values`.
- Best model is selected as **`Random Forest (balanced)`** with **`ROC-AUC=0.8440`**.
- Both `models/churn_model.joblib` and `models/metrics.json` are generated/updated.
- Sample inference prints **`High-risk customer churn probability: 0.8861`** and **`Low-risk customer churn probability:  0.0416`**.

---

## Key Findings for a Non-Technical Manager

About 1 in 4 customers (**26.5%**) in our dataset canceled their service, which costs more than winning back existing users. Customers on **month-to-month contracts** are by far the highest risk—over **42%** leave compared to fewer than **3%** on two-year contracts. Newer customers (under ~18 months), **Fiber optic** internet subscribers, and **electronic check** payers also cancel at roughly double the average rate. Customers without add-on protections like **Online Security** leave much more often as well. Using our prediction model, the retention team can rank customers by churn probability each week and focus their limited call slots on the highest-risk month-to-month accounts rather than calling blindly.

---

## Data Exploration Highlights (`src/explore.py`)

- **Size & Target Balance:** `7,043` customers, `21` columns (`5,174` `No` = `73.46%`, `1,869` `Yes` = `26.54%`).
- **Missing / Malformed Data:** `TotalCharges` loaded as text because `11` rows contain blank whitespace (`" "`) — all corresponding to new customers with `tenure = 0` and `Churn = No`.
- **Strongest Risk Segments:**
  - `Contract`: Month-to-month (`42.7%`) vs One year (`11.3%`) vs Two year (`2.8%`)
  - `InternetService`: Fiber optic (`41.9%`) vs DSL (`19.0%`) vs No internet (`7.4%`)
  - `PaymentMethod`: Electronic check (`45.3%`) vs Mailed check (`19.1%`) vs Bank transfer (`16.7%`) vs Credit card (`15.2%`)
  - Average tenure: `18.0` months for churners vs `37.6` months for retained customers.

---

## Preprocessing, Leakage Prevention & Imbalance Strategy (`src/preprocessing.py`)

- **Explicit Feature Schema:** Separates predictors into `4` `NUMERIC_COLUMNS` (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`) and `15` `CATEGORICAL_COLUMNS`, dropping `customerID` and mapping `Churn` (`Yes`/`No` → `1`/`0`).
- **No Data Leakage:** `clean_features_dataframe()` performs strictly stateless row-level coercion (turning blank `" "` strings into `NaN`), and `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` runs **before** any imputation, scaling, or encoding. `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` are bundled inside a scikit-learn `ColumnTransformer` within each `Pipeline` and fitted **only** on `X_train` (`n=5,634`).
- **Identical Training & Inference Path:** `predict_churn()` converts the incoming `customer` dictionary via `customer_dict_to_dataframe()` and passes it through the saved `Pipeline`, guaranteeing identical preprocessing in production.
- **Handling Class Imbalance:** Because churners make up only `26.54%` of rows (`neg/pos = 2.7686`), training uses cost-sensitive weighting (`class_weight="balanced"` for Logistic Regression, `class_weight="balanced_subsample"` for Random Forest, and `scale_pos_weight=2.7686` for LightGBM) instead of SMOTE/oversampling so training rows remain real customer records.

---

## Model Evaluation Results (Held-Out Test Set, `n=1,409`)

| Model | Precision | Recall | F1 Score | ROC-AUC | Accuracy | Confusion Matrix (`TN / FP / FN / TP`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Logistic Regression (balanced)** (baseline) | 0.5043 | 0.7834 | 0.6136 | 0.8413 | 0.7381 | `747 / 288 / 81 / 293` |
| **Random Forest (balanced)** *(selected)* | 0.5278 | 0.7861 | **0.6316** | **0.8440** | **0.7566** | `772 / 263 / 80 / 294` |
| **LightGBM (weighted)** | 0.5157 | **0.7888** | 0.6237 | 0.8407 | 0.7473 | `758 / 277 / 79 / 295` |

### Why Accuracy Is Misleading & Which Metric Matters Most
- Because `73.46%` of customers do not churn, a trivial model that predicts `"No"` for every customer achieves **73.5% accuracy** while catching **0%** of churning customers.
- For a retention team with **limited weekly call capacity**, **ROC-AUC** and **Recall** matter most (alongside Precision at the chosen call budget):
  - **ROC-AUC (`0.8440`):** Measures how well the model ranks true churners above non-churners so the team can call the top-probability customers first.
  - **Recall (`0.7861`):** Out of `374` actual churners in the test set (`TP=294`, `FN=80`), the model catches `78.6%` (`294`), minimizing missed cancellations.
  - **Precision (`0.5278`):** Out of `557` flagged customers (`TP=294`, `FP=263`), `52.8%` actually churned.

### Top 5 Features Driving Churn (Random Forest Importance)

1. `Contract_Month-to-month` (`0.1553`)
2. `tenure` (`0.1185`)
3. `TotalCharges` (`0.0877`)
4. `Contract_Two year` (`0.0751`)
5. `OnlineSecurity_No` (`0.0748`)

---

## Plain-English Glossary of ML Terms Used

- **`ColumnTransformer` / `Pipeline`:** Bundles data cleaning + prediction into one object so training and live predictions always run the exact same steps.
- **Imputation (`SimpleImputer`):** Fills missing values (median for numbers, most frequent value for categories) using only training-set rules.
- **Scaling (`StandardScaler`):** Puts numeric columns (like `tenure` `0–72` and `TotalCharges` `0–8,000+`) on a comparable scale.
- **One-Hot Encoding (`OneHotEncoder`):** Converts text options (such as `"Month-to-month"` or `"Fiber optic"`) into `0`/`1` indicator columns.
- **Data Leakage:** When test-set information accidentally influences training steps; prevented here by splitting before fitting the `Pipeline`.
- **Confusion Matrix (`TN / FP / FN / TP`):** `TN` = correctly predicted Stay, `FP` = predicted Churn but Stayed, `FN` = missed Churner, `TP` = correctly caught Churner.

---

## Assumptions Made

1. `TotalCharges` blank strings (`" "`) represent missing numeric values for `tenure = 0` customers; coercing them to `NaN` and imputing with the **training-set median** inside `Pipeline` preserves leak-free handling for any unseen blank values at inference time.
2. Customers are treated as independent snapshots (no temporal/cohort split column exists in the CSV, so a stratified random 80/20 split is used).
3. All `19` predictor columns (excluding `customerID` and `Churn`) are expected when `predict_churn(customer)` is called; any omitted keys default cleanly via the trained pipeline's imputers.

---

## What I Would Do Next

1. **Threshold & Call-Capacity Optimization:** Tune the probability cutoff (or rank top-$K$ weekly customers) based on actual call capacity, retention offer cost, and customer lifetime value (CLV).
2. **Probability Calibration & Cross-Validation:** Use `StratifiedKFold` hyperparameter tuning plus `CalibratedClassifierCV` (since class weighting shifts raw probabilities upward).
3. **Feature Engineering & Monitoring:** Add behavioral ratios (`MonthlyCharges / (tenure + 1)`, count of active add-on services) and add unit tests + drift monitoring before production deployment.

---

## AI Usage Note

1. **AI Tools Used:** Antigravity AI coding assistant.
2. **What It Was Used For:** Structuring the modular codebase (`src/explore.py`, `src/preprocessing.py`, `src/train.py`, `src/predict.py`), drafting the scikit-learn `ColumnTransformer` + `Pipeline` scaffolding, documenting the end-to-end workflow and evaluation tables in `README.md`, and writing verification checks.
3. **What I Changed / Rejected and Why:**
   - **Replaced `xgboost` with `lightgbm` in `requirements.txt` and `src/train.py`:** The initial suggestion included `xgboost`, which pulled a ~206 MB CUDA (`nvidia-nccl-cu13`) wheel and failed mid-unpack during environment setup. Switching to `lightgbm` eliminated unnecessary GPU bloat and ensured fast, reliable installation on a fresh CPU machine.
   - **Enforced explicit column lists (`NUMERIC_COLUMNS` / `CATEGORICAL_COLUMNS`) instead of `select_dtypes`:** In newer `pandas` (`3.x`), string/numeric inference can vary across raw vs single-row inference dicts (`TotalCharges` as `" "` vs `float`), so explicit coercion in `clean_features_dataframe()` guarantees identical column alignment during training and `predict_churn()`.
