import pandas as pd
import numpy as np
from pathlib import Path

# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "expanded_processed"
    / "AAPL_features.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "research"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "research_relationship_results.csv"

# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change"
]

TARGET = "Future_Return_5"
THRESHOLD = 0.20
PURGE_GAP = 5

# -------------------------------------------------
# LOAD AND VALIDATE DATA
# -------------------------------------------------

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    required_columns = ["Date"] + FEATURES + [TARGET]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    numeric_data = df[FEATURES + [TARGET]].to_numpy(dtype=float)

    if not np.isfinite(numeric_data).all():
        raise ValueError("Dataset contains missing or infinite numeric values.")

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    return df

# -------------------------------------------------
# CALCULATE RELATIONSHIPS
# -------------------------------------------------

def calculate_correlations(df):
    return {
        feature: df[feature].corr(df[TARGET])
        for feature in FEATURES
    }

# -------------------------------------------------
# COMPARE TWO PERIODS
# -------------------------------------------------

def compare_periods(df):

    midpoint = len(df) // 2

    earlier_period = df.iloc[:midpoint - PURGE_GAP]
    later_period = df.iloc[midpoint:]

    if len(earlier_period) < 30 or len(later_period) < 30:
        raise ValueError("Insufficient observations in comparison periods.")

    earlier_corr = calculate_correlations(earlier_period)
    later_corr = calculate_correlations(later_period)

    results = []

    for feature in FEATURES:

        first = earlier_corr[feature]
        second = later_corr[feature]

        change = abs(second - first)

        results.append({
            "Feature": feature,
            "Earlier_Correlation": first,
            "Later_Correlation": second,
            "Relationship_Change": change,
            "Warning": (
                "RELATIONSHIP SHIFT DETECTED"
                if change >= THRESHOLD
                else "Stable"
            )
        })

    return pd.DataFrame(results), earlier_period, later_period

# -------------------------------------------------
# MAIN
# -------------------------------------------------

def main():

    print("Loading expanded SIGNOVA dataset...")

    df = load_data()

    results, earlier, later = compare_periods(df)

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nSIGNOVA Research Relationship Monitoring")
    print("=" * 60)

    print(f"Total observations: {len(df)}")
    print(f"Earlier period observations: {len(earlier)}")
    print(f"Purged observations: {PURGE_GAP}")
    print(f"Later period observations: {len(later)}")

    print(f"\nEarlier period: {earlier['Date'].min().date()} to "
          f"{earlier['Date'].max().date()}")

    print(f"Later period: {later['Date'].min().date()} to "
          f"{later['Date'].max().date()}")

    print("\nRelationship results:")
    print(results.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()