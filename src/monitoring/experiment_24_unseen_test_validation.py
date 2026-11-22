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
    parser = argparse.ArgumentParser(
        description="Experiment 24: development-selected volatility threshold, evaluated chronologically."
    )
    parser.add_argument("--split-date", default="2023-08-28",
                        help="First date of unseen test period (default: 2023-08-28).")
    parser.add_argument("--horizon", type=int, default=63,
                        help="Primary alert-to-event matching horizon in calendar days (default: 63).")
    parser.add_argument("--max-alert-rate", type=float, default=5.0,
                        help="Maximum development alerts per 100 observations (default: 5).")
    args = parser.parse_args()

    split_date = pd.Timestamp(args.split_date).normalize()
    if args.horizon < 1:
        raise ValueError("--horizon must be positive.")

    data, all_events, relationship = main_inputs()
    data = data.copy()
    data["Date"] = parse_dates(data["Date"])
    last_dev_alert_date = split_date - pd.Timedelta(days=args.horizon)

    # Development alerts must have a complete forward outcome window before the split.
    dev_data = data[data["Date"] < split_date].copy()
    test_data = data[data["Date"] >= split_date].copy()
    dev_observation_days = int((dev_data["Date"] <= last_dev_alert_date).sum())
    test_observation_days = len(test_data)

    dev_events = all_events[all_events["Event_Start"] < split_date].copy()
    test_events = all_events[all_events["Event_Start"] >= split_date].copy()

    candidates = []
    for percentile in PERCENTILES:
        full_alerts = volatility_onsets(data, percentile)
        dev_alerts = full_alerts[
            (full_alerts["Alert_Date"] < split_date) &
            (full_alerts["Alert_Date"] <= last_dev_alert_date)
        ].copy()
        dev_summary, _ = evaluate_strategy(
            f"P{percentile}", dev_alerts, dev_events, args.horizon,
            observation_days=dev_observation_days
        )
        dev_summary["Threshold_Percentile"] = percentile
        candidates.append(dev_summary)

    candidate_df = pd.DataFrame(candidates)
    eligible = candidate_df[
        candidate_df["Alerts_Per_100_Observations"] <= args.max_alert_rate
    ].copy()

    # Pre-registered selection rule: maximize development event coverage,
    # then precision, then prefer the higher percentile (fewer alerts).
    if not eligible.empty:
        selected = eligible.sort_values(
            ["Event_Coverage", "Alert_Precision", "Threshold_Percentile"],
            ascending=[False, False, False]
        ).iloc[0]
        selection_note = "Selected among thresholds meeting the development alert-rate cap."
    else:
        selected = candidate_df.sort_values(
            ["Alerts_Per_100_Observations", "Event_Coverage", "Alert_Precision"],
            ascending=[True, False, False]
        ).iloc[0]
        selection_note = (
            "No threshold met the development alert-rate cap; selected the lowest-alert-rate "
            "threshold, with coverage and precision as tie-breakers."
        )

    chosen_percentile = int(selected["Threshold_Percentile"])
    test_alerts = volatility_onsets(data, chosen_percentile)
    test_alerts = test_alerts[test_alerts["Alert_Date"] >= split_date].copy()
    test_summary, test_matches = evaluate_strategy(
        f"Selected volatility P{chosen_percentile}",
        test_alerts, test_events, args.horizon,
        observation_days=test_observation_days
    )

    # Relationship-only test baseline is included for context, not used for threshold selection.
    rel_test = relationship[relationship["Alert_Date"] >= split_date].copy()
    rel_summary, rel_matches = evaluate_strategy(
        "Relationship only baseline", rel_test, test_events, args.horizon,
        observation_days=test_observation_days
    )

    # Also report the combined test strategy without re-tuning.
    combined_test = pd.concat([test_alerts, rel_test], ignore_index=True)
    combined_test = combined_test.drop_duplicates(subset=["Alert_Date"]).sort_values("Alert_Date")
    combined_summary, combined_matches = evaluate_strategy(
        "Combined selected volatility + relationship",
        combined_test, test_events, args.horizon,
        observation_days=test_observation_days
    )

    candidate_df["Selected"] = candidate_df["Threshold_Percentile"] == chosen_percentile
    write_csv(candidate_df, "experiment_24_development_threshold_selection.csv")
    test_results = pd.DataFrame([test_summary, rel_summary, combined_summary])
    write_csv(test_results, "experiment_24_unseen_test_results.csv")

    match_frames = []
    for strategy, frame in [
        ("Selected volatility", test_matches),
        ("Relationship baseline", rel_matches),
        ("Combined", combined_matches),
    ]:
        if not frame.empty:
            frame = frame.copy()
            frame["Strategy"] = strategy
            match_frames.append(frame)
    write_csv(pd.concat(match_frames, ignore_index=True) if match_frames else pd.DataFrame(),
              "experiment_24_unseen_test_matches.csv")

    selected_info = pd.DataFrame([{
        "Split_Date": split_date.date(),
        "Last_Eligible_Development_Alert_Date": last_dev_alert_date.date(),
        "Selected_Percentile": chosen_percentile,
        "Matching_Horizon_Days": args.horizon,
        "Development_Max_Alert_Rate_Per_100": args.max_alert_rate,
        "Selection_Rule": selection_note,
        "Development_Events": len(dev_events),
        "Unseen_Test_Events": len(test_events),
        "Development_Observations_Used": dev_observation_days,
        "Unseen_Test_Observations": test_observation_days,
    }])
    write_csv(selected_info, "experiment_24_selection_notes.csv")

    print("\\nExperiment 24 complete.")
    print(f"Selected threshold: historical {chosen_percentile}th percentile")
    print(selection_note)
    print("\\nUnseen-test results:")
    print(test_results.to_string(index=False))
    print("\\nImportant: the test results were not used to select the threshold.")


if __name__ == "__main__":
    main()
