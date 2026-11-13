import pandas as pd
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


# -------------------------------------------------
# LOAD PROCESSED DATA
# -------------------------------------------------

def load_processed_data(filename):
    """Load cleaned stock data."""

    file_path = PROCESSED_DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    return df


# -------------------------------------------------
# CREATE FINANCIAL FEATURES
# -------------------------------------------------

def create_features(df):
    """
    Create market-based predictor variables for SIGNOVA.
    """

    df = df.copy()

    # 1. Daily Return
    df["Daily_Return"] = df["Close"].pct_change()

    # 2. Momentum: return over the previous 5 trading days
    df["Momentum_5"] = df["Close"].pct_change(periods=5)

    # 3. Rolling Volatility of daily returns
    df["Volatility_10"] = (
        df["Daily_Return"]
        .rolling(window=10)
        .std()
    )

    # 4. Moving Average
    df["MA_10"] = (
        df["Close"]
        .rolling(window=10)
        .mean()
    )

    # 5. Distance of current price from moving average
    df["Price_to_MA10"] = (
        (df["Close"] - df["MA_10"])
        / df["MA_10"]
    )

    # 6. Volume change
    df["Volume_Change"] = df["Volume"].pct_change()

    # 7. Future Return (our initial prediction target)
    df["Future_Return_5"] = (
        df["Close"].shift(-5)
        / df["Close"] - 1
    )

    # Remove rows created with missing values
    # due to rolling windows and future target calculation
    df = df.dropna().reset_index(drop=True)

    return df


# -------------------------------------------------
# SAVE FEATURE DATA
# -------------------------------------------------

def save_feature_data(df, filename):
    """Save the dataset with engineered features."""

    file_path = PROCESSED_DATA_DIR / filename
    df.to_csv(file_path, index=False)

    print("\nFeature dataset saved successfully!")
    print(f"Location: {file_path}")
    print(f"Rows after feature engineering: {len(df)}")

    return file_path


# -------------------------------------------------
# RUN FEATURE ENGINEERING
# -------------------------------------------------

if __name__ == "__main__":

    INPUT_FILE = "AAPL_processed.csv"
    OUTPUT_FILE = "AAPL_features.csv"

    # Load
    stock_df = load_processed_data(INPUT_FILE)

    print("SIGNOVA Feature Engineering")
    print("=" * 40)
    print(f"Input rows: {len(stock_df)}")

    # Create features
    feature_df = create_features(stock_df)

    # Save
    save_feature_data(feature_df, OUTPUT_FILE)

    print("\nCreated features:")
    print([
        "Daily_Return",
        "Momentum_5",
        "Volatility_10",
        "MA_10",
        "Price_to_MA10",
        "Volume_Change",
        "Future_Return_5"
    ])

    print("\nFirst 5 rows:")
    print(feature_df.head())

    print("\nSIGNOVA feature engineering completed successfully!")