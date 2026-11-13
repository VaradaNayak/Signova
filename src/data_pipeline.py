import pandas as pd
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

def load_stock_data(filename):
    """Load a stock CSV file from the raw data folder."""

    file_path = RAW_DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    print("\nDataset loaded successfully!")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    return df


# -------------------------------------------------
# DATA QUALITY CHECKS
# -------------------------------------------------

def inspect_data(df):
    """Check the basic quality of the dataset."""

    print("\n" + "=" * 40)
    print("SIGNOVA DATA QUALITY REPORT")
    print("=" * 40)

    print("\nMissing values:")
    print(df.isnull().sum())

    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    print("\nData types:")
    print(df.dtypes)


# -------------------------------------------------
# CLEAN DATA
# -------------------------------------------------

def clean_stock_data(df):
    """Clean and standardize stock market data."""

    df = df.copy()

    # Ensure Date is a proper datetime value
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Remove rows with missing values
    df = df.dropna()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Sort chronologically
    df = df.sort_values("Date").reset_index(drop=True)

    print("\nData cleaning complete!")
    print(f"Clean rows: {len(df)}")

    return df


# -------------------------------------------------
# SAVE PROCESSED DATA
# -------------------------------------------------

def save_processed_data(df, filename):
    """Save cleaned data to the processed data folder."""

    file_path = PROCESSED_DATA_DIR / filename

    df.to_csv(file_path, index=False)

    print(f"\nProcessed data saved to:")
    print(file_path)


# -------------------------------------------------
# RUN PIPELINE
# -------------------------------------------------

if __name__ == "__main__":

    INPUT_FILE = "AAPL_daily.csv"
    OUTPUT_FILE = "AAPL_processed.csv"

    # 1. Load
    stock_df = load_stock_data(INPUT_FILE)

    # 2. Inspect
    inspect_data(stock_df)

    # 3. Clean
    clean_df = clean_stock_data(stock_df)

    # 4. Save
    save_processed_data(clean_df, OUTPUT_FILE)

    print("\nSIGNOVA data pipeline completed successfully!")