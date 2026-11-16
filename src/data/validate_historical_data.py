import pandas as pd
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "expanded_raw"
    / "AAPL_historical.csv"
)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

def load_data():
    """Load the historical dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    return df


# -------------------------------------------------
# VALIDATE DATA
# -------------------------------------------------

def validate_data(df):
    """Perform basic data-quality checks."""

    print("=" * 55)
    print("SIGNOVA HISTORICAL DATA VALIDATION")
    print("=" * 55)

    print(f"\nTotal rows: {len(df)}")

    print("\nDate range:")
    print(f"Start: {df['Date'].min().date()}")
    print(f"End  : {df['Date'].max().date()}")

    print("\nMissing values:")
    print(df.isnull().sum())

    print(
        f"\nDuplicate rows: "
        f"{df.duplicated().sum()}"
    )

    print("\nData types:")
    print(df.dtypes)

    # Check chronological ordering
    is_sorted = df["Date"].is_monotonic_increasing

    print(
        f"\nChronologically sorted: "
        f"{is_sorted}"
    )

    # Check for invalid price values
    price_columns = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    invalid_prices = (
        df[price_columns] <= 0
    ).any().any()

    print(
        f"Invalid/non-positive prices: "
        f"{invalid_prices}"
    )

    print("\nValidation complete!")


# -------------------------------------------------
# RUN VALIDATION
# -------------------------------------------------

if __name__ == "__main__":

    data = load_data()

    validate_data(data)