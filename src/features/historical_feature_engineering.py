import pandas as pd
import numpy as np
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "expanded_processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "expanded_processed"
)


# -------------------------------------------------
# FEATURE ENGINEERING
# -------------------------------------------------

def create_features(symbol):
    """
    Create market-based features for the historical
    SIGNOVA dataset.

    The target is the 5-day future return.
    """

    input_path = (
        INPUT_DIR /
        f"{symbol}_processed.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {input_path}"
        )

    print("=" * 55)
    print("SIGNOVA HISTORICAL FEATURE ENGINEERING")
    print("=" * 55)

    df = pd.read_csv(input_path)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    print(f"\nInput rows: {len(df)}")

    # -------------------------------------------------
    # 1. DAILY RETURN
    # -------------------------------------------------

    df["Daily_Return"] = (
        df["Close"].pct_change()
    )

    # -------------------------------------------------
    # 2. MOMENTUM (5 DAYS)
    # -------------------------------------------------

    df["Momentum_5"] = (
        df["Close"].pct_change(5)
    )

    # -------------------------------------------------
    # 3. VOLATILITY (10 DAYS)
    # -------------------------------------------------

    df["Volatility_10"] = (
        df["Daily_Return"]
        .rolling(window=10)
        .std()
    )

    # -------------------------------------------------
    # 4. MOVING AVERAGE
    # -------------------------------------------------

    df["MA_10"] = (
        df["Close"]
        .rolling(window=10)
        .mean()
    )

    # -------------------------------------------------
    # 5. PRICE RELATIVE TO MOVING AVERAGE
    # -------------------------------------------------

    df["Price_to_MA10"] = (
        df["Close"] / df["MA_10"] - 1
    )

    # -------------------------------------------------
    # 6. VOLUME CHANGE
    # -------------------------------------------------

    df["Volume_Change"] = (
        df["Volume"].pct_change()
    )

    # -------------------------------------------------
    # 7. TARGET: FUTURE 5-DAY RETURN
    # -------------------------------------------------

    df["Future_Return_5"] = (
        df["Close"]
        .shift(-5)
        / df["Close"]
        - 1
    )

    # -------------------------------------------------
    # CLEAN FEATURE DATASET
    # -------------------------------------------------

    feature_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return",
        "Momentum_5",
        "Volatility_10",
        "MA_10",
        "Price_to_MA10",
        "Volume_Change",
        "Future_Return_5"
    ]

    feature_df = df[feature_columns].copy()

    # Remove rows created by rolling windows and target shift
    rows_before = len(feature_df)

    feature_df = feature_df.dropna().reset_index(
        drop=True
    )

    rows_removed = rows_before - len(feature_df)

    print(f"Rows removed due to feature windows/target: {rows_removed}")
    print(f"Final feature rows: {len(feature_df)}")

    return feature_df


# -------------------------------------------------
# SAVE FEATURES
# -------------------------------------------------

def save_features(df, symbol):

    output_path = (
        OUTPUT_DIR /
        f"{symbol}_features.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nFeature dataset saved successfully!")
    print(f"Location: {output_path}")

    print("\nFeatures created:")
    print([
        "Daily_Return",
        "Momentum_5",
        "Volatility_10",
        "MA_10",
        "Price_to_MA10",
        "Volume_Change",
        "Future_Return_5"
    ])


# -------------------------------------------------
# RUN FEATURE ENGINEERING
# -------------------------------------------------

if __name__ == "__main__":

    SYMBOL = "AAPL"

    features_df = create_features(SYMBOL)

    save_features(
        features_df,
        SYMBOL
    )

    print(
        "\nSIGNOVA historical feature "
        "engineering completed successfully!"
    )