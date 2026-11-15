import pandas as pd
import yfinance as yf
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPANDED_RAW_DIR = PROJECT_ROOT / "data" / "expanded_raw"

EXPANDED_RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# -------------------------------------------------
# DOWNLOAD HISTORICAL STOCK DATA
# -------------------------------------------------

def fetch_historical_data(
    symbol,
    start_date="2015-01-01",
    end_date=None
):
    """
    Download historical daily stock data.

    Parameters:
        symbol: Stock ticker symbol.
        start_date: Beginning of the data period.
        end_date: Optional ending date.

    Returns:
        A cleaned DataFrame containing historical OHLCV data.
    """

    print(f"\nFetching historical data for {symbol}...")

    df = yf.download(
        symbol,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False
    )

    if df.empty:
        raise RuntimeError(
            f"No data was downloaded for {symbol}."
        )

    # yfinance may return multi-level columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Convert Date index into a normal column
    df.reset_index(inplace=True)

    # Keep the columns required by our pipeline
    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    df = df[
        [
            column for column in required_columns
            if column in df.columns
        ]
    ]

    # Ensure chronological order
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    return df


# -------------------------------------------------
# SAVE DATA
# -------------------------------------------------

def save_historical_data(
    df,
    symbol
):
    """Save downloaded data separately from prototype data."""

    output_path = (
        EXPANDED_RAW_DIR /
        f"{symbol}_historical.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nData saved successfully!")
    print(f"Location: {output_path}")
    print(f"Rows: {len(df)}")

    print("\nDate range:")
    print(
        f"{df['Date'].min().date()}"
        f" to "
        f"{df['Date'].max().date()}"
    )


# -------------------------------------------------
# RUN DATA COLLECTION
# -------------------------------------------------

if __name__ == "__main__":

    # Start with AAPL
    SYMBOL = "AAPL"

    historical_df = fetch_historical_data(
        symbol=SYMBOL,
        start_date="2015-01-01"
    )

    save_historical_data(
        historical_df,
        SYMBOL
    )

    print(
        "\nSIGNOVA historical data "
        "collection completed successfully!"
    )