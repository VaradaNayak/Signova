from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
RESULTS = ROOT / "results" / "research"

PERFORMANCE_FILE = RESULTS / "research_performance_results.csv"


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    market = pd.read_csv(DATA_FILE)
    performance = pd.read_csv(PERFORMANCE_FILE)

    market["Date"] = pd.to_datetime(market["Date"])
    performance["Date"] = pd.to_datetime(performance["Date"])
    performance["Performance_Error_Available_Date"] = pd.to_datetime(
        performance["Performance_Error_Available_Date"]
    )

    market["Volatility_10"] = pd.to_numeric(
        market["Volatility_10"], errors="coerce"
    )

    performance["Absolute_Error"] = pd.to_numeric(
        performance["Absolute_Error"], errors="coerce"
    )

    # Merge using prediction date: volatility must be known at prediction time.
    merged = performance.merge(
        market[["Date", "Volatility_10"]],
        on="Date",
        how="left",
        validate="many_to_one"
    )

    merged = merged.dropna(
        subset=["Volatility_10", "Absolute_Error"]
    ).copy()

    if merged.empty:
        raise ValueError("No observations remained after merging volatility.")

    # Historical expanding quantiles, shifted by one row.
    # Each date is classified using volatility observations available
    # before that date, rather than future observations.
    market_vol = (
        market[["Date", "Volatility_10"]]
        .dropna()
        .sort_values("Date")
        .drop_duplicates("Date")
        .copy()
    )

    market_vol["Historical_33"] = (
        market_vol["Volatility_10"]
        .expanding(min_periods=252)
        .quantile(0.33)
        .shift(1)
    )

    market_vol["Historical_67"] = (
        market_vol["Volatility_10"]
        .expanding(min_periods=252)
        .quantile(0.67)
        .shift(1)
    )

    merged = merged.merge(
        market_vol[["Date", "Historical_33", "Historical_67"]],
        on="Date",
        how="left",
        validate="many_to_one"
    )

    # Exclude the initial period where there is insufficient history
    # to calculate historical regime boundaries.
    merged = merged.dropna(
        subset=["Historical_33", "Historical_67"]
    ).copy()

    merged["Volatility_Regime"] = np.select(
        [
            merged["Volatility_10"] <= merged["Historical_33"],
            merged["Volatility_10"] >= merged["Historical_67"]
        ],
        [
            "Low",
            "High"
        ],
        default="Medium"
    )

    merged["Is_Performance_Warning"] = (
        merged["Performance_Warning"].astype(str).str.contains(
            "PERFORMANCE DEGRADATION",
            case=False,
            na=False
        )
    )

    # Regime-level summary
    summary = (
        merged.groupby("Volatility_Regime")
        .agg(
            Observations=("Absolute_Error", "size"),
            Mean_Absolute_Error=("Absolute_Error", "mean"),
            Median_Absolute_Error=("Absolute_Error", "median"),
            Maximum_Absolute_Error=("Absolute_Error", "max"),
            Warning_Observations=("Is_Performance_Warning", "sum")
        )
        .reset_index()
    )

    summary["Warning_Rate"] = (
        summary["Warning_Observations"] / summary["Observations"]
    )

    summary["Warning_Rate_Percent"] = summary["Warning_Rate"] * 100

    # Year-by-regime view
    merged["Year"] = merged["Date"].dt.year

    yearly = (
        merged.groupby(["Year", "Volatility_Regime"])
        .agg(
            Observations=("Absolute_Error", "size"),
            Mean_Absolute_Error=("Absolute_Error", "mean"),
            Warning_Observations=("Is_Performance_Warning", "sum")
        )
        .reset_index()
    )

    yearly["Warning_Rate"] = (
        yearly["Warning_Observations"] / yearly["Observations"]
    )

    # Save outputs
    merged_path = RESULTS / "performance_volatility_regime_observations.csv"
    summary_path = RESULTS / "performance_volatility_regime_summary.csv"
    yearly_path = RESULTS / "performance_volatility_regime_yearly.csv"

    merged.to_csv(merged_path, index=False)
    summary.to_csv(summary_path, index=False)
    yearly.to_csv(yearly_path, index=False)

    print("\nPERFORMANCE DEGRADATION BY VOLATILITY REGIME")
    print("-" * 60)

    print("\nOverall regime summary:")
    print(summary.round(5).to_string(index=False))

    print("\nYear-by-regime summary:")
    print(yearly.round(5).to_string(index=False))

    print("\nSaved:")
    print(merged_path)
    print(summary_path)
    print(yearly_path)

    print(
        "\nMethod note: volatility regimes use expanding historical "
        "33rd and 67th percentiles, shifted by one observation. "
        "The first 252 observations are excluded because historical "
        "regime boundaries are not yet available."
    )


if __name__ == "__main__":
    main()