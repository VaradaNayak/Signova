from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/expanded_processed/AAPL_features.csv"
PERF = ROOT / "results/research/research_performance_results.csv"
OUT = ROOT / "results/research/experiment_25"
PERCENTILES = [80, 85, 90]
COOLDOWNS = [0, 7, 14, 21]
MIN_HISTORY = 252


def dates(s):
    return pd.to_datetime(s, errors="coerce").dt.normalize()


def load_data():
    for p in (DATA, PERF):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input: {p}")
    x = pd.read_csv(DATA)
    p = pd.read_csv(PERF)
    if not {"Date", "Volatility_10"}.issubset(x.columns):
        raise ValueError("AAPL_features.csv needs Date and Volatility_10.")
    if not {"Performance_Error_Available_Date", "Performance_Warning"}.issubset(p.columns):
        raise ValueError("Performance results need Performance_Error_Available_Date and Performance_Warning.")
    x["Date"] = dates(x["Date"])
    x["Volatility_10"] = pd.to_numeric(x["Volatility_10"], errors="coerce")
    x = x.dropna(subset=["Date", "Volatility_10"]).sort_values("Date").reset_index(drop=True)
    p["Event_Date"] = dates(p["Performance_Error_Available_Date"])
    p = p.dropna(subset=["Event_Date"]).sort_values("Event_Date").reset_index(drop=True)
    f = p["Performance_Warning"].astype(str).str.upper().str.strip()
    p["Warn"] = f.isin(["TRUE", "1", "YES", "Y", "PERFORMANCE DEGRADATION"]) | f.str.contains("DEGRADATION", na=False)

    # Consecutive warning observations define one event.
    events, run = [], []
    for r in p[["Event_Date", "Warn"]].itertuples(index=False):
        if r.Warn:
            run.append(r.Event_Date)
        elif run:
            events.append({"Event_ID": len(events)+1, "Event_Start": run[0], "Event_End": run[-1]})
            run = []
    if run:
        events.append({"Event_ID": len(events)+1, "Event_Start": run[0], "Event_End": run[-1]})
    return x, pd.DataFrame(events, columns=["Event_ID", "Event_Start", "Event_End"])


def alerts_for(x, q):
    # Past-only expanding percentile: today's observation is excluded.
    hist = x["Volatility_10"].shift(1)
    threshold = hist.expanding(min_periods=MIN_HISTORY).quantile(q / 100)
    high = x["Volatility_10"] > threshold
    onset = high & ~high.shift(1, fill_value=False)
    return pd.DataFrame({"Alert_Date": x.loc[onset, "Date"].values})


def cooldown_filter(alerts, days):
    kept, last = [], None
    for d in alerts.sort_values("Alert_Date")["Alert_Date"]:
        if last is None or (d-last).days > days:
            kept.append(d)
            last = d
    return pd.DataFrame({"Alert_Date": kept})


def classify(alerts, events, horizon, min_lead):
    # One primary alert per event; subsequent alerts for that event are redundant.
    primary_event_dates = {}
    rows = []
    for d in alerts.sort_values("Alert_Date")["Alert_Date"]:
        eligible = events[
            (events.Event_Start >= d + pd.Timedelta(days=min_lead)) &
            (events.Event_Start <= d + pd.Timedelta(days=horizon))
        ].sort_values("Event_Start")
        if eligible.empty:
            rows.append([d, "False alert", np.nan, pd.NaT, np.nan])
            continue
        e = eligible.iloc[0]
        eid = int(e.Event_ID)
        lead = (e.Event_Start-d).days
        label = "Primary detection" if eid not in primary_event_dates else "Redundant alert"
        if eid not in primary_event_dates:
            primary_event_dates[eid] = d
        rows.append([d, label, eid, e.Event_Start, lead])
    detail = pd.DataFrame(rows, columns=["Alert_Date", "Classification", "Event_ID", "Event_Start", "Lead_Days"])
    n = len(detail)
    prim = int((detail.Classification == "Primary detection").sum()) if n else 0
    red = int((detail.Classification == "Redundant alert").sum()) if n else 0
    false = int((detail.Classification == "False alert").sum()) if n else 0
    total_events = len(events)
    summary = {
        "Alerts_After_Cooldown": n,
        "Primary_Detections": prim,
        "Redundant_Alerts": red,
        "False_Alerts": false,
        "Primary_Detection_Ratio": prim/n if n else 0,
        "False_Alert_Ratio": false/n if n else 0,
        "Redundant_Alert_Ratio": red/n if n else 0,
        "Events_Detected": len(primary_event_dates),
        "Total_Events": total_events,
        "Event_Coverage": len(primary_event_dates)/total_events if total_events else 0,
        "Mean_Primary_Lead_Days": detail.loc[detail.Classification == "Primary detection", "Lead_Days"].mean() if prim else np.nan,
        "Median_Primary_Lead_Days": detail.loc[detail.Classification == "Primary detection", "Lead_Days"].median() if prim else np.nan,
    }
    return summary, detail


def main():
    ap = argparse.ArgumentParser(description="Experiment 25: matching and alert-persistence robustness.")
    ap.add_argument("--split-date", default="2023-08-28")
    ap.add_argument("--horizon", type=int, default=63)
    ap.add_argument("--min-lead", type=int, default=1)
    args = ap.parse_args()
    if args.horizon < 1 or not 1 <= args.min_lead <= args.horizon:
        raise ValueError("Require horizon >= min-lead >= 1.")
    split = pd.Timestamp(args.split_date).normalize()
    x, all_events = load_data()
    test_x = x[x.Date >= split]
    events = all_events[all_events.Event_Start >= split].copy()
    if test_x.empty:
        raise ValueError("No feature rows in the test period.")

    summaries, details, raw_alerts, cooldown_alerts = [], [], [], []
    for q in PERCENTILES:
        raw = alerts_for(x, q)
        raw = raw[raw.Alert_Date >= split].copy()
        if not raw.empty:
            raw["Threshold_Percentile"] = q
            raw_alerts.append(raw)
        for cd in COOLDOWNS:
            kept = cooldown_filter(raw, cd)
            s, d = classify(kept, events, args.horizon, args.min_lead)
            s.update({
                "Threshold_Percentile": q, "Cooldown_Days": cd,
                "Split_Date": split.date(), "Horizon_Days": args.horizon,
                "Minimum_Lead_Days": args.min_lead, "Test_Observations": len(test_x),
                "Test_Events": len(events), "Raw_Test_Alerts": len(raw),
                "Suppressed_By_Cooldown": len(raw)-len(kept)
            })
            summaries.append(s)
            if not d.empty:
                d["Threshold_Percentile"] = q
                d["Cooldown_Days"] = cd
                details.append(d)
            if not kept.empty:
                k = kept.copy()
                k["Threshold_Percentile"] = q
                k["Cooldown_Days"] = cd
                cooldown_alerts.append(k)

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "experiment_25_summary.csv": pd.DataFrame(summaries),
        "experiment_25_alert_classification.csv": pd.concat(details, ignore_index=True) if details else pd.DataFrame(),
        "experiment_25_raw_test_alerts.csv": pd.concat(raw_alerts, ignore_index=True) if raw_alerts else pd.DataFrame(),
        "experiment_25_cooldown_alerts.csv": pd.concat(cooldown_alerts, ignore_index=True) if cooldown_alerts else pd.DataFrame(),
    }
    for name, df in outputs.items():
        df.to_csv(OUT/name, index=False)
        print(f"Saved: {OUT/name}")
    print("\nExperiment 25 complete. Same previously used test period; this is robustness analysis, not a new independent test.")
    print(pd.DataFrame(summaries)[[
        "Threshold_Percentile", "Cooldown_Days", "Raw_Test_Alerts", "Alerts_After_Cooldown",
        "Primary_Detections", "Redundant_Alerts", "False_Alerts",
        "Primary_Detection_Ratio", "Event_Coverage", "Mean_Primary_Lead_Days"
    ]].to_string(index=False))
    print("\nP85 remains the previously selected candidate. P80/P90 are sensitivity comparisons only.")


if __name__ == "__main__":
    main()
