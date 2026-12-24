import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
RESULTS_DIR = ROOT / "results" / "research"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "research_performance_results.csv"

# Configuration
FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change"
]

TARGET = "Future_Return_5"

INITIAL_TRAIN_SIZE = 252
PURGE_GAP = 5
REFIT_INTERVAL = 21
ROLLING_WINDOW = 21


def main():

    print("Loading expanded dataset...")

    df = pd.read_csv(DATA_FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(
        df[FEATURES + [TARGET]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Infinite values detected.")

    results = []
    model = None

    print("Running optimized purged walk-forward monitoring...")

    for i in range(INITIAL_TRAIN_SIZE + PURGE_GAP, len(df)):

        # Refit once every 21 trading observations
        if (
            model is None
            or (i - INITIAL_TRAIN_SIZE - PURGE_GAP) % REFIT_INTERVAL == 0
        ):

            train_end = i - PURGE_GAP
            train_data = df.iloc[:train_end]

            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=1
            )

            model.fit(
                train_data[FEATURES],
                train_data[TARGET]
            )

        test_data = df.iloc[i:i + 1]

        prediction = model.predict(
            test_data[FEATURES]
        )[0]

        actual = test_data[TARGET].iloc[0]

        results.append({
            "Date": test_data["Date"].iloc[0],
            "Actual_Return": actual,
            "Predicted_Return": prediction,
            "Absolute_Error": abs(actual - prediction)
        })

    results = pd.DataFrame(results)

    # Calculate when each prediction error becomes observable
    date_to_index = {
        date: index
        for index, date in enumerate(df["Date"])
    }

    def get_availability_date(date):
        index = date_to_index[date]
        available_index = index + PURGE_GAP

        if available_index >= len(df):
            return pd.NaT

        return df.loc[available_index, "Date"]

    results["Performance_Error_Available_Date"] = (
        results["Date"].map(get_availability_date)
    )

    # Calculate rolling MAE
    results["Rolling_MAE"] = (
        results["Absolute_Error"]
        .rolling(ROLLING_WINDOW)
        .mean()
    )

    baseline_mae = results["Rolling_MAE"].dropna().iloc[0]
    threshold = baseline_mae * 1.5

    results["Performance_Threshold"] = threshold

    results["Performance_Warning"] = np.where(
        results["Rolling_MAE"] >= threshold,
        "PERFORMANCE DEGRADATION",
        "Normal"
    )

    results.to_csv(OUTPUT_FILE, index=False)

    warnings = results[
        results["Performance_Warning"] == "PERFORMANCE DEGRADATION"
    ]

    print("\nSIGNOVA RESEARCH PERFORMANCE RESULTS")
    print("=" * 55)
    print(f"Dataset observations: {len(df)}")
    print(f"Walk-forward predictions: {len(results)}")
    print(f"Model refit interval: {REFIT_INTERVAL}")
    print(f"Rolling MAE window: {ROLLING_WINDOW}")
    print(f"Initial rolling MAE: {baseline_mae:.6f}")
    print(f"Degradation threshold: {threshold:.6f}")
    print(f"Warning observations: {len(warnings)}")

    if not warnings.empty:
        print("\nFirst five warning dates:")
        print(
            warnings[
                ["Date", "Performance_Error_Available_Date", "Rolling_MAE"]
            ].head().to_string(index=False)
        )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()