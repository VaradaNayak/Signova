from pathlib import Path
import argparse
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
PERFORMANCE_FILE = ROOT / "results" / "research" / "research_performance_results.csv"
OUT_DIR = ROOT / "results" / "research" / "development_cooldown_check"

PERCENTILE = 85  # Frozen from Experiment 24 development selection.
MIN_HISTORY = 252
COOLDOWNS = [0, 7, 14, 21]
DEFAULT_SPLIT = "2023-08-28"
HORIZON_DAYS = 63
MIN_LEAD_DAYS = 1


def parse_dates(values):
    return pd.to_datetime(values, errors="coerce").dt.normalize()


def load_inputs():
    for path in (DATA_FILE, PERFORMANCE_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")
    data = pd.read_csv(DATA_FILE)
    perf = pd.read_csv(PERFORMANCE_FILE)

    if not {"Date", "Volatility_10"}.issubset(data.columns):
        raise ValueError("AAPL_features.csv must contain Date and Volatility_10.")
    if not {"Performance_Error_Available_Date", "Performance_Warning"}.issubset(perf.columns):
        raise ValueError(
            "Performance results must contain Performance_Error_Available_Date "
            "and Performance_Warning."
        )

    data["Date"] = parse_dates(data["Date"])
    data["Volatility_10"] = pd.to_numeric(data["Volatility_10"], errors="coerce")
    data = data.dropna(subset=["Date", "Volatility_10"]).sort_values("Date").reset_index(drop=True)

    perf["Event_Date"] = parse_dates(perf["Performance_Error_Available_Date"])
    perf = perf.dropna(subset=["Event_Date"]).sort_values("Event_Date").reset_index(drop=True)
    flag = perf["Performance_Warning"].astype(str).str.upper().str.strip()
    perf["Is_Warning"] = (
        flag.isin(["TRUE", "1", "YES", "Y", "PERFORMANCE DEGRADATION"])
        | flag.str.contains("DEGRADATION", na=False)
    )

    # Primary event definition: consecutive warning observations.
    events, active = [], []
    for row in perf[["Event_Date", "Is_Warning"]].itertuples(index=False):
        if row.Is_Warning:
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
    events = pd.DataFrame(events, columns=[
        "Event_ID", "Event_Start", "Event_End", "Warning_Observations"
    ])
    return data, events


def generate_p85_onsets(data):
    # Strictly past-only threshold: current observation excluded.
    prior = data["Volatility_10"].shift(1)
    threshold = prior.expanding(min_periods=MIN_HISTORY).quantile(PERCENTILE / 100)
    high = data["Volatility_10"] > threshold
    onset = high & ~high.shift(1, fill_value=False)
    return pd.DataFrame({
        "Alert_Date": data.loc[onset, "Date"].values
    }).dropna().sort_values("Alert_Date").reset_index(drop=True)


def apply_cooldown(alerts, cooldown_days):
    kept = []
    last_kept = None
    for date in alerts.sort_values("Alert_Date")["Alert_Date"]:
        if last_kept is None or (date - last_kept).days > cooldown_days:
            kept.append(date)
            last_kept = date
    return pd.DataFrame({"Alert_Date": kept})


def evaluate(alerts, events):
    # First alert assigned to an event is primary; later alerts for that event
    # are redundant. Alerts with no eligible future event are false alerts.
    primary_events = set()
    rows = []

    for date in alerts.sort_values("Alert_Date")["Alert_Date"]:
        eligible = events[
            (events["Event_Start"] >= date + pd.Timedelta(days=MIN_LEAD_DAYS))
            & (events["Event_Start"] <= date + pd.Timedelta(days=HORIZON_DAYS))
        ].sort_values("Event_Start")

        if eligible.empty:
            rows.append({
                "Alert_Date": date, "Classification": "False alert",
                "Event_ID": np.nan, "Event_Start": pd.NaT, "Lead_Days": np.nan
            })
            continue

        event = eligible.iloc[0]
        event_id = int(event["Event_ID"])
        lead = (event["Event_Start"] - date).days
        if event_id in primary_events:
            label = "Redundant alert"
        else:
            label = "Primary detection"
            primary_events.add(event_id)

        rows.append({
            "Alert_Date": date, "Classification": label,
            "Event_ID": event_id, "Event_Start": event["Event_Start"],
            "Lead_Days": lead
        })

    details = pd.DataFrame(rows, columns=[
        "Alert_Date", "Classification", "Event_ID", "Event_Start", "Lead_Days"
    ])
    n = len(details)
    primary = int((details["Classification"] == "Primary detection").sum()) if n else 0
    redundant = int((details["Classification"] == "Redundant alert").sum()) if n else 0
    false = int((details["Classification"] == "False alert").sum()) if n else 0
    event_count = len(events)
    summary = {
        "Threshold_Percentile": PERCENTILE,
        "Cooldown_Days": None,
        "Alerts": n,
        "Primary_Detections": primary,
        "Redundant_Alerts": redundant,
        "False_Alerts": false,
        "Primary_Detection_Ratio": primary / n if n else 0.0,
        "Event_Coverage": len(primary_events) / event_count if event_count else 0.0,
        "Events_Detected": len(primary_events),
        "Total_Events": event_count,
        "Mean_Primary_Lead_Days": (
            details.loc[details["Classification"] == "Primary detection", "Lead_Days"].mean()
            if primary else np.nan
        ),
    }
    return summary, details


def main():
    parser = argparse.ArgumentParser(
        description="Select alert cooldown using development data only, with P85 fixed."
    )
    parser.add_argument("--split-date", default=DEFAULT_SPLIT)
    args = parser.parse_args()
    split = pd.Timestamp(args.split_date).normalize()
    cutoff = split - pd.Timedelta(days=HORIZON_DAYS)

    data, all_events = load_inputs()
    raw_alerts = generate_p85_onsets(data)

    # Use only development alerts whose full 63-day outcome horizon ends before split.
    dev_alerts = raw_alerts[
        (raw_alerts["Alert_Date"] < split)
        & (raw_alerts["Alert_Date"] <= cutoff)
    ].copy()
    dev_events = all_events[all_events["Event_Start"] < split].copy()

    if dev_alerts.empty or dev_events.empty:
        raise ValueError("Development period has no eligible alerts or performance events.")

    summaries, detail_frames, kept_frames = [], [], []
    for cooldown in COOLDOWNS:
        kept = apply_cooldown(dev_alerts, cooldown)
        summary, details = evaluate(kept, dev_events)
        summary["Cooldown_Days"] = cooldown
        summary["Split_Date"] = split.date()
        summary["Last_Eligible_Alert_Date"] = cutoff.date()
        summary["Raw_Development_Alerts"] = len(dev_alerts)
        summary["Suppressed_Alerts"] = len(dev_alerts) - len(kept)
        summaries.append(summary)

        if not details.empty:
            details["Cooldown_Days"] = cooldown
            detail_frames.append(details)
        if not kept.empty:
            kept = kept.copy()
            kept["Cooldown_Days"] = cooldown
            kept_frames.append(kept)

    summary_df = pd.DataFrame(summaries)

    # Predefined selection rule:
    # 1) maximize event coverage; 2) minimize false alerts;
    # 3) prefer the shorter cooldown to preserve responsiveness.
    ranked = summary_df.sort_values(
        ["Event_Coverage", "False_Alerts", "Cooldown_Days"],
        ascending=[False, True, True]
    ).reset_index(drop=True)
    selected_cooldown = int(ranked.iloc[0]["Cooldown_Days"])
    summary_df["Selected"] = summary_df["Cooldown_Days"] == selected_cooldown

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_DIR / "development_cooldown_summary.csv", index=False)
    pd.concat(detail_frames, ignore_index=True).to_csv(
        OUT_DIR / "development_cooldown_alert_classification.csv", index=False
    )
    pd.concat(kept_frames, ignore_index=True).to_csv(
        OUT_DIR / "development_cooldown_retained_alerts.csv", index=False
    )
    pd.DataFrame([{
        "Selected_Threshold_Percentile": PERCENTILE,
        "Selected_Cooldown_Days": selected_cooldown,
        "Split_Date": split.date(),
        "Development_Alert_Cutoff": cutoff.date(),
        "Matching_Horizon_Days": HORIZON_DAYS,
        "Minimum_Lead_Days": MIN_LEAD_DAYS,
        "Selection_Rule": (
            "Maximize development event coverage; then minimize false alerts; "
            "then prefer shorter cooldown."
        ),
        "Development_Events": len(dev_events),
        "Eligible_Development_Alerts_Before_Cooldown": len(dev_alerts),
        "Warning": "Cooldown selected using development data only; unseen test data not used."
    }]).to_csv(OUT_DIR / "development_cooldown_selection.csv", index=False)

    print(f"Saved outputs to: {OUT_DIR}")
    print(f"\nSelected development cooldown: {selected_cooldown} days")
    print("\nDevelopment-only comparison:")
    print(summary_df[[
        "Cooldown_Days", "Alerts", "Primary_Detections", "Redundant_Alerts",
        "False_Alerts", "Primary_Detection_Ratio", "Event_Coverage",
        "Mean_Primary_Lead_Days", "Selected"
    ]].to_string(index=False))
    print("\nNo unseen-test observations were used to select the cooldown.")


if __name__ == "__main__":
    main()
