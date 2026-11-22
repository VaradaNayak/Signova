from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RELATIONSHIP_FILE = ROOT / "results/research/rolling_relationship_results.csv"
PERFORMANCE_FILE = ROOT / "results/research/research_performance_results.csv"
OUTPUT_DIR = ROOT / "results/research"

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30]
HORIZONS = [21, 42, 63, 126]


def load_data():
    relationship = pd.read_csv(RELATIONSHIP_FILE)
    performance = pd.read_csv(PERFORMANCE_FILE)

    relationship["Signal_Available_Date"] = pd.to_datetime(
        relationship["Signal_Available_Date"]
    )
    performance["Performance_Error_Available_Date"] = pd.to_datetime(
        performance["Performance_Error_Available_Date"]
    )

    relationship["Absolute_Change"] = pd.to_numeric(
        relationship["Absolute_Change"], errors="coerce"
    )

    performance = performance.sort_values(
        "Performance_Error_Available_Date"
    ).reset_index(drop=True)

    performance["Is_Warning"] = (
        performance["Performance_Warning"]
        .astype(str)
        .str.contains("PERFORMANCE DEGRADATION", case=False, na=False)
    )

    return relationship, performance


def build_events(performance):
    positions = performance.index[performance["Is_Warning"]].tolist()

    if not positions:
        return pd.DataFrame(columns=[
            "Event_ID", "Performance_Event_Start",
            "Performance_Event_End", "Warning_Observations"
        ])

    groups = []
    current = [positions[0]]

    for position in positions[1:]:
        if position == current[-1] + 1:
            current.append(position)
        else:
            groups.append(current)
            current = [position]

    groups.append(current)

    rows = []
    for event_id, group in enumerate(groups, start=1):
        rows.append({
            "Event_ID": event_id,
            "Performance_Event_Start": performance.loc[
                group[0], "Performance_Error_Available_Date"
            ],
            "Performance_Event_End": performance.loc[
                group[-1], "Performance_Error_Available_Date"
            ],
            "Warning_Observations": len(group)
        })

    return pd.DataFrame(rows)


def evaluate_threshold(warnings, events, threshold, horizon):
    eligible_warnings = warnings[
        warnings["Absolute_Change"] >= threshold
    ].sort_values("Signal_Available_Date").reset_index(drop=True)

    # One-to-one chronological matching:
    # each relationship warning and each performance event can be
    # matched at most once.
    used_events = set()
    matched = []

    for warning_id, warning in eligible_warnings.iterrows():
        warning_date = warning["Signal_Available_Date"]

        candidates = events[
            (events["Performance_Event_Start"] > warning_date)
            & (
                events["Performance_Event_Start"]
                <= warning_date + pd.Timedelta(days=horizon)
            )
            & (~events["Event_ID"].isin(used_events))
        ].sort_values("Performance_Event_Start")

        if candidates.empty:
            continue

        event = candidates.iloc[0]
        used_events.add(event["Event_ID"])

        matched.append({
            "Threshold": threshold,
            "Horizon_Days": horizon,
            "Relationship_Warning_ID": warning_id + 1,
            "Feature": warning["Feature"],
            "Relationship_Warning_Date": warning_date,
            "Performance_Event_ID": event["Event_ID"],
            "Performance_Event_Start": event["Performance_Event_Start"],
            "Lead_Days": (
                event["Performance_Event_Start"] - warning_date
            ).days
        })

    matches = pd.DataFrame(matched)

    warning_count = len(eligible_warnings)
    event_count = len(events)
    matched_count = len(matches)

    return {
        "Threshold": threshold,
        "Horizon_Days": horizon,
        "Relationship_Warnings": warning_count,
        "Matched_Warnings": matched_count,
        "Unmatched_Warnings": warning_count - matched_count,
        "Warning_Match_Rate": (
            matched_count / warning_count if warning_count else 0
        ),
        "Performance_Events": event_count,
        "Matched_Performance_Events": matched_count,
        "Unmatched_Performance_Events": event_count - matched_count,
        "Event_Coverage": (
            matched_count / event_count if event_count else 0
        ),
        "Mean_Lead_Days": (
            matches["Lead_Days"].mean() if not matches.empty else None
        ),
        "Median_Lead_Days": (
            matches["Lead_Days"].median() if not matches.empty else None
        )
    }, matches


def main():
    relationship, performance = load_data()
    events = build_events(performance)

    print("\nBASELINE DATA")
    print("------------------------------")
    print("Relationship monitoring rows:", len(relationship))
    print("Performance warning observations:", int(performance["Is_Warning"].sum()))
    print("Performance warning episodes:", len(events))

    summaries = []
    match_tables = []

    for threshold in THRESHOLDS:
        for horizon in HORIZONS:
            summary, matches = evaluate_threshold(
                relationship, events, threshold, horizon
            )
            summaries.append(summary)

            if not matches.empty:
                match_tables.append(matches)

    summary_df = pd.DataFrame(summaries)

    matches_df = (
        pd.concat(match_tables, ignore_index=True)
        if match_tables
        else pd.DataFrame()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUTPUT_DIR / "relationship_threshold_summary.csv"
    matches_path = OUTPUT_DIR / "relationship_threshold_matches.csv"

    summary_df.to_csv(summary_path, index=False)
    matches_df.to_csv(matches_path, index=False)

    print("\nTHRESHOLD SENSITIVITY RESULTS")
    print("------------------------------")
    print(summary_df.to_string(index=False))

    print("\nMATCH DETAILS")
    print("------------------------------")
    if matches_df.empty:
        print("No matches found.")
    else:
        print(matches_df.to_string(index=False))

    print("\nSaved:")
    print(summary_path)
    print(matches_path)


if __name__ == "__main__":
    main()