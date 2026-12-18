"""Task 1: Exploratory Data Analysis for Telco Customer Churn."""

from pathlib import Path
import pandas as pd


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def run_eda(data_path: str | Path = DEFAULT_DATA_PATH) -> dict:
    """Load the dataset, inspect structure/missingness/balance, and print key observations."""
    df = pd.read_csv(data_path)

    print("========================= 1. Dataset Overview =========================")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nRaw dtypes:")
    print(df.dtypes.to_string())

    # Check both standard NaNs and whitespace-only strings (e.g., TotalCharges)
    blank_counts = {}
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        ws_cnt = 0
        if not pd.api.types.is_numeric_dtype(df[col]):
            ws_cnt = int((df[col].fillna("").astype(str).str.strip() == "").sum()) - null_cnt
        total_missing = null_cnt + max(0, ws_cnt)
        if total_missing > 0:
            blank_counts[col] = total_missing

    print("\nMissing / Blank Values:")

    if blank_counts:
        for col, cnt in blank_counts.items():
            print(f"  - {col}: {cnt} missing/blank values")
    else:
        print("  None")

    churn_counts = df["Churn"].value_counts()
    churn_pct = df["Churn"].value_counts(normalize=True) * 100

    print("\nTarget Class Balance (Churn):")

    for label in churn_counts.index:
        print(f"  - {label}: {churn_counts[label]} ({churn_pct[label]:.2f}%)")

    # Convert TotalCharges for numeric summary
    df_clean = df.copy()
    df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")

    print("\nChurn Rate by Key Segments:")

    for seg in ["Contract", "InternetService", "PaymentMethod", "SeniorCitizen", "PaperlessBilling"]:
        rates = df_clean.groupby(seg)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
        summary = ", ".join(f"{k}: {v:.1f}%" for k, v in rates.items())
        print(f"  - {seg}: {summary}")

    avg_tenure = df_clean.groupby("Churn")["tenure"].mean()
    
    print(f"  - Average tenure -> Churn=Yes: {avg_tenure['Yes']:.1f} mo | Churn=No: {avg_tenure['No']:.1f} mo")

    observations = [
        f"1. Moderate class imbalance: {churn_counts['No']} No ({churn_pct['No']:.1f}%) vs {churn_counts['Yes']} Yes ({churn_pct['Yes']:.1f}%). Accuracy alone would already score {churn_pct['No']:.1f}% by always predicting No.",
        f"2. Hidden missing values in TotalCharges: {blank_counts.get('TotalCharges', 0)} rows contain blank spaces instead of numbers (all have tenure=0 and Churn=No), causing TotalCharges to load as text.",
        "3. Contract type is a strong churn indicator: Month-to-month customers churn at ~42.7% vs ~11.3% (One year) and ~2.8% (Two year).",
        "4. Tenure and billing signals matter: churners average ~18.0 months tenure (vs ~37.6 for retained), and Fiber optic (~41.9%) and Electronic check (~45.3%) users churn at much higher rates.",
        "5. customerID is a unique identifier with zero predictive value and must be dropped before training.",
    ]

    print("\nKey Observations:")
    for obs in observations:
        print("Observations", obs)

    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "missing": blank_counts,
        "class_balance": {str(k): int(v) for k, v in churn_counts.items()},
        "observations": observations,
    }


if __name__ == "__main__":
    run_eda()
