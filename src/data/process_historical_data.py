import pandas as pd
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "expanded_raw"
PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "expanded_processed"
)

PROCESSED_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# -------------------------------------------------
# LOAD AND PROCESS DATA
# -------------------------------------------------

def process_historical_data(symbol):
    """
    Load, validate, and clean historical stock data.

    The original raw data is never modified.
    """

    input_path = (
        RAW_DATA_DIR /
        f"{symbol}_historical.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Historical data not found: {input_path}"
        )

    print(f"\nProcessing {symbol} historical data...")

    df = pd.read_csv(input_path)

    # Convert Date to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort chronologically
    df = df.sort_values("Date").reset_index(drop=True)

    # Remove exact duplicates if any
    duplicates_before = df.duplicated().sum()
    df = df.drop_duplicates().copy()

    # Remove rows with missing required values
    required_columns = [
        "Date", "Open", "High",
        "Low", "Close", "Volume"
    ]

    missing_before = df[
        required_columns
    ].isnull().sum().sum()

    df = df.dropna(
        subset=required_columns
    ).copy()

    # Basic validity check
    price_columns = [
        "Open", "High",
        "Low", "Close"
    ]

    invalid_price_rows = (
        df[price_columns] <= 0
    ).any(axis=1)

    df = df[
        ~invalid_price_rows
    ].copy()

    # Final chronological order
    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    print(f"Original rows: {len(pd.read_csv(input_path))}")
    print(f"Duplicates removed: {duplicates_before}")
    print(f"Missing values found: {missing_before}")
    print(
        "Invalid price rows removed: "
        f"{invalid_price_rows.sum()}"
    )
    print(f"Final clean rows: {len(df)}")

    return df


# -------------------------------------------------
# SAVE PROCESSED DATA
# -------------------------------------------------

def save_processed_data(df, symbol):

    output_path = (
        PROCESSED_DATA_DIR /
        f"{symbol}_processed.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nProcessed data saved successfully!")
    print(f"Location: {output_path}")


# -------------------------------------------------
# RUN PIPELINE
# -------------------------------------------------

if __name__ == "__main__":

    SYMBOL = "AAPL"

    processed_df = process_historical_data(
        SYMBOL
    )

    save_processed_data(
        processed_df,
        SYMBOL
    )

    print(
        "\nSIGNOVA historical processing "
        "completed successfully!"
    )