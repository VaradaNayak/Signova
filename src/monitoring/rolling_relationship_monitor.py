import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
RESULTS_DIR = ROOT / "results" / "research"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "rolling_relationship_results.csv"

# Configuration
FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change"
]

TARGET = "Future_Return_5"
WINDOW_SIZE = 252
STEP_SIZE = 21


def main():

    print("Loading expanded dataset...")

    df = pd.read_csv(DATA_FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    required = FEATURES + [TARGET]

    if df[required].isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Infinite values detected.")

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    results = []

    print("Running rolling relationship monitoring...")

    for end in range(WINDOW_SIZE, len(df) + 1, STEP_SIZE):

        start = end - WINDOW_SIZE
        window = df.iloc[start:end]

        for feature in FEATURES:

            correlation = window[feature].corr(window[TARGET])

            results.append({
                "Window_Start": window["Date"].iloc[0],
                "Window_End": window["Date"].iloc[-1],
                "Feature": feature,
                "Correlation": correlation
            })

    results_df = pd.DataFrame(results)
    # Account for five-day future-return target maturity
    results_df["Signal_Available_Date"] = (
        pd.to_datetime(results_df["Window_End"])
        .map(
            lambda date: df.loc[
                df["Date"] >= date, "Date"
            ].iloc[5]
            if len(df.loc[df["Date"] >= date]) > 5
            else pd.NaT
        )
    )
    # Compare each window with the previous window
    results_df["Previous_Correlation"] = (
        results_df.groupby("Feature")["Correlation"].shift(1)
    )

    results_df["Correlation_Change"] = (
        results_df["Correlation"] -
        results_df["Previous_Correlation"]
    )

    results_df["Absolute_Change"] = (
        results_df["Correlation_Change"].abs()
    )

    # Preliminary monitoring threshold
    results_df["Warning"] = np.where(
        results_df["Absolute_Change"] >= 0.20,
        "RELATIONSHIP SHIFT",
        "Stable"
    )

    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\nROLLING RELATIONSHIP MONITORING")
    print("=" * 55)
    print(f"Dataset observations: {len(df)}")
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Step size: {STEP_SIZE}")
    print(f"Windows analyzed: {results_df['Window_Start'].nunique()}")
    print(f"Features monitored: {len(FEATURES)}")

    print("\nWarnings by feature:")
    print(
        results_df.groupby("Feature")["Warning"]
        .value_counts()
        .to_string()
    )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()