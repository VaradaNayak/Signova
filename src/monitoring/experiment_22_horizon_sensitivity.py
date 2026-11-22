from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
PERFORMANCE_FILE = ROOT / "results" / "research" / "research_performance_results.csv"
RELATIONSHIP_FILE = ROOT / "results" / "research" / "rolling_relationship_results.csv"
OUT_DIR = ROOT / "results" / "research" / "experiments_22_24"

DATE_COL = "Date"
VOL_COL = "Volatility_10"
TARGET_EVENT_FLAG = "Performance_Warning"
MIN_HISTORY = 252
DEFAULT_PERCENTILE = 67
HORIZONS = [21, 42, 63, 126]
PERCENTILES = [60, 67, 75, 80, 85, 90, 95]


def ensure_inputs():
    missing = [str(p) for p in [DATA_FILE, PERFORMANCE_FILE] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required input file(s) not found:\n" + "\n".join(missing) +
            "\nRun the earlier SIGNOVA data and monitoring experiments first."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_dates(series):
    return pd.to_datetime(series, errors="coerce").dt.normalize()


def load_performance_events():
    df = pd.read_csv(PERFORMANCE_FILE)
    required = {"Performance_Error_Available_Date", TARGET_EVENT_FLAG}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{PERFORMANCE_FILE.name} is missing columns: {sorted(missing)}")
    df["Event_Date"] = parse_dates(df["Performance_Error_Available_Date"])
    df = df.dropna(subset=["Event_Date"]).sort_values("Event_Date").reset_index(drop=True)
    flag = df[TARGET_EVENT_FLAG].astype(str).str.upper().str.strip()
    df["Is_Warning"] = flag.isin(
        ["TRUE", "1", "YES", "Y", "PERFORMANCE DEGRADATION"]
    ) | flag.str.contains("DEGRADATION", na=False)
    events = []
    active = []
    for row in df.itertuples(index=False):
        if bool(row.Is_Warning):
            active.append(row.Event_Date)
        elif active:
            events.append({
                "Event_ID": len(events) + 1,
                "Event_Start": active[0],
                "Event_End": active[-1],
                "Warning_Observations": len(active),
            })
            active = []
    if active:
        events.append({
            "Event_ID": len(events) + 1,
            "Event_Start": active[0],
            "Event_End": active[-1],
            "Warning_Observations": len(active),
        })
    return pd.DataFrame(events, columns=[
        "Event_ID", "Event_Start", "Event_End", "Warning_Observations"
    ])


def load_relationship_alerts():
    if not RELATIONSHIP_FILE.exists():
        return pd.DataFrame(columns=["Alert_Date", "Alert_Type"])
    df = pd.read_csv(RELATIONSHIP_FILE)
    required = {"Signal_Available_Date", "Warning"}
    if not required.issubset(df.columns):
        raise ValueError(f"{RELATIONSHIP_FILE.name} must contain {sorted(required)}")
    warning = df["Warning"].astype(str).str.upper().str.strip()
    mask = warning.isin(["TRUE", "1", "YES", "Y", "WARNING", "SHIFT"]) | warning.str.contains(
        "WARNING|SHIFT", na=False
    )
    alerts = pd.DataFrame({
        "Alert_Date": parse_dates(df.loc[mask, "Signal_Available_Date"]),
        "Alert_Type": "Relationship",
    }).dropna().drop_duplicates()
    return alerts.sort_values("Alert_Date").reset_index(drop=True)


def load_volatility_data():
    df = pd.read_csv(DATA_FILE)
    required = {DATE_COL, VOL_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{DATA_FILE.name} is missing columns: {sorted(missing)}")
    df[DATE_COL] = parse_dates(df[DATE_COL])
    df[VOL_COL] = pd.to_numeric(df[VOL_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, VOL_COL]).sort_values(DATE_COL).reset_index(drop=True)
    return df


def volatility_onsets(df, percentile=DEFAULT_PERCENTILE, min_history=MIN_HISTORY):
    """One alert on each transition into high volatility, using only prior observations."""
    history = df[VOL_COL].shift(1)
    expanding_threshold = history.expanding(min_periods=min_history).quantile(percentile / 100.0)
    is_high = df[VOL_COL] > expanding_threshold
    onset = is_high & ~is_high.shift(1, fill_value=False)
    result = pd.DataFrame({
        "Alert_Date": df.loc[onset, DATE_COL].values,
        "Alert_Type": f"Volatility_P{percentile}",
        "Threshold_Percentile": percentile,
    })
    return result.dropna(subset=["Alert_Date"]).sort_values("Alert_Date").reset_index(drop=True)


def match_alerts_to_events(alerts, events, horizon_days):
    """Greedy chronological one-alert-to-one-event matching; each event used at most once."""
    alerts = alerts.copy()
    events = events.copy()
    if alerts.empty or events.empty:
        return pd.DataFrame(columns=[
            "Alert_Date", "Alert_Type", "Event_ID", "Event_Start", "Lead_Days"
        ])
    alerts["Alert_Date"] = parse_dates(alerts["Alert_Date"])
    events["Event_Start"] = parse_dates(events["Event_Start"])
    alerts = alerts.dropna(subset=["Alert_Date"]).sort_values("Alert_Date")
    events = events.dropna(subset=["Event_Start"]).sort_values("Event_Start")
    used = set()
    matches = []
    for alert in alerts.itertuples(index=False):
        candidates = events[
            (events["Event_Start"] >= alert.Alert_Date) &
            (events["Event_Start"] <= alert.Alert_Date + pd.Timedelta(days=horizon_days)) &
            (~events["Event_ID"].isin(used))
        ]
        if not candidates.empty:
            event = candidates.iloc[0]
            used.add(event["Event_ID"])
            matches.append({
                "Alert_Date": alert.Alert_Date,
                "Alert_Type": getattr(alert, "Alert_Type", "Unknown"),
                "Event_ID": event["Event_ID"],
                "Event_Start": event["Event_Start"],
                "Lead_Days": (event["Event_Start"] - alert.Alert_Date).days,
            })
    return pd.DataFrame(matches, columns=[
        "Alert_Date", "Alert_Type", "Event_ID", "Event_Start", "Lead_Days"
    ])


def evaluate_strategy(name, alerts, events, horizon_days, observation_days=None):
    alerts = alerts.copy()
    if not alerts.empty:
        alerts["Alert_Date"] = parse_dates(alerts["Alert_Date"])
        alerts = alerts.dropna(subset=["Alert_Date"]).drop_duplicates(subset=["Alert_Date"])
    matches = match_alerts_to_events(alerts, events, horizon_days)
    n_alerts = len(alerts)
    n_events = len(events)
    n_matched = len(matches)
    return {
        "Strategy": name,
        "Horizon_Days": horizon_days,
        "Alerts": n_alerts,
        "Matched_Alerts": n_matched,
        "Unmatched_Alerts": n_alerts - n_matched,
        "Alert_Precision": n_matched / n_alerts if n_alerts else 0.0,
        "Events_Detected": matches["Event_ID"].nunique() if n_matched else 0,
        "Total_Events": n_events,
        "Event_Coverage": matches["Event_ID"].nunique() / n_events if n_events else 0.0,
        "Mean_Lead_Days": matches["Lead_Days"].mean() if n_matched else np.nan,
        "Observation_Days": observation_days if observation_days is not None else np.nan,
        "Alerts_Per_100_Observations": (
            100 * n_alerts / observation_days
            if observation_days is not None and observation_days > 0 else np.nan
        ),
    }, matches


def main_inputs():
    ensure_inputs()
    return load_volatility_data(), load_performance_events(), load_relationship_alerts()


def write_csv(df, filename):
    path = OUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Experiment 22: early-warning horizon sensitivity.")
    parser.add_argument("--percentile", type=int, default=67, help="Historical volatility percentile (default: 67).")
    args = parser.parse_args()
    if args.percentile not in range(1, 100):
        raise ValueError("--percentile must be between 1 and 99.")

    data, events, relationship = main_inputs()
    vol = volatility_onsets(data, args.percentile)
    strategies = {
        "Relationship only": relationship,
        f"Volatility onset P{args.percentile}": vol,
        "Combined union": pd.concat([relationship, vol], ignore_index=True)
            .drop_duplicates(subset=["Alert_Date"]).sort_values("Alert_Date"),
    }

    summaries, all_matches, all_alerts = [], [], []
    for name, alerts in strategies.items():
        tagged = alerts.copy()
        tagged["Strategy"] = name
        all_alerts.append(tagged)
        for horizon in HORIZONS:
            summary, matches = evaluate_strategy(name, alerts, events, horizon)
            summaries.append(summary)
            if not matches.empty:
                matches["Strategy"] = name
                matches["Horizon_Days"] = horizon
                all_matches.append(matches)

    write_csv(pd.DataFrame(summaries), "experiment_22_horizon_sensitivity.csv")
    write_csv(pd.concat(all_alerts, ignore_index=True) if all_alerts else pd.DataFrame(),
              "experiment_22_alerts.csv")
    write_csv(pd.concat(all_matches, ignore_index=True) if all_matches else pd.DataFrame(),
              "experiment_22_event_matches.csv")
    print("\\nExperiment 22 complete. Primary comparison: 63-day horizon.")
    print(pd.DataFrame(summaries).query("Horizon_Days == 63").to_string(index=False))


if __name__ == "__main__":
    main()
