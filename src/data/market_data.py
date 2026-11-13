import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# LOAD API KEY
# -------------------------------------------------

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")

if not API_KEY:
    raise ValueError(
        "Alpha Vantage API key not found. "
        "Check your .env file."
    )


# -------------------------------------------------
# FETCH DAILY STOCK DATA
# -------------------------------------------------

def fetch_stock_data(symbol, outputsize="full"):
    """
    Fetch historical daily stock data from Alpha Vantage.

    Parameters:
        symbol (str): Stock ticker symbol, e.g. AAPL
        outputsize (str): 'compact' or 'full'
    """

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": outputsize,
        "apikey": API_KEY,
    }

    print(f"Fetching data for {symbol}...")

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    # Check for API errors / limits
    if "Error Message" in data:
        raise ValueError(data["Error Message"])

    if "Note" in data:
        raise RuntimeError(
            "Alpha Vantage API limit reached:\n"
            + data["Note"]
        )

    if "Information" in data:
        raise RuntimeError(data["Information"])

    time_series = data.get("Time Series (Daily)")

    if not time_series:
        raise ValueError(
            "No daily time-series data received from the API."
        )

    # Convert API response to DataFrame
    df = pd.DataFrame.from_dict(
        time_series,
        orient="index"
    )

    # Clean column names
    df.columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    # Convert index to Date column
    df.index.name = "Date"
    df = df.reset_index()

    # Convert data types
    df["Date"] = pd.to_datetime(df["Date"])

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    df[numeric_columns] = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Sort chronologically
    df = df.sort_values("Date").reset_index(drop=True)

    return df


# -------------------------------------------------
# SAVE RAW DATA
# -------------------------------------------------

def save_raw_data(df, symbol):
    """
    Save downloaded raw data inside data/raw.
    """

    filename = f"{symbol}_daily.csv"
    file_path = RAW_DATA_DIR / filename

    df.to_csv(file_path, index=False)

    print(f"\nData saved successfully!")
    print(f"Location: {file_path}")
    print(f"Rows: {len(df)}")

    return file_path


# -------------------------------------------------
# RUN
# -------------------------------------------------

if __name__ == "__main__":

    # Our first US stock
    SYMBOL = "AAPL"

    stock_df = fetch_stock_data(
        symbol=SYMBOL,
        outputsize="compact"
    )

    save_raw_data(stock_df, SYMBOL)

    print("\nFirst 5 rows:")
    print(stock_df.head())

    print("\nSIGNOVA market data collection complete!")