from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "research"

RELATIONSHIP_FILE = RESULTS / "rolling_relationship_results.csv"
PERFORMANCE_FILE = RESULTS / "research_performance_results.csv"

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

    return relationship, performance


def build_performance_episodes(performance):
    performance = performance.sort_values(
        "Performance_Error_Available_Date"
    ).copy()

    warning_col = "Performance_Warning"

    if warning_col not in performance.columns:
        raise ValueError(f"Missing column: {warning_col}")

    is_warning = performance[warning_col].astype(str).str.contains(
        "PERFORMANCE DEGRADATION",
        case=False,
        na=False
    )

    warning_rows = performance.loc[is_warning].copy()

    if warning_rows.empty:
        return pd.DataFrame(
            columns=["Event_ID", "Event_Start", "Event_End", "Observations"]
        )

    warning_rows = warning_rows.sort_values(
        "Performance_Error_Available_Date"
    )

    warning_rows["_new_episode"] = (
        warning_rows["Performance_Error_Available_Date"]
        .diff()
        .dt.days
        .gt(10)
    )

    warning_rows["_episode"] = warning_rows["_new_episode"].cumsum()

    episodes = (
        warning_rows.groupby("_episode")
        .agg(
            Event_Start=("Performance_Error_Available_Date", "min"),
            Event_End=("Performance_Error_Available_Date", "max"),
            Observations=("Performance_Error_Available_Date", "size")
        )
        .reset_index(drop=True)
    )

    episodes.insert(
        0,
        "Event_ID",
        range(1, len(episodes) + 1)
    )

    return episodes


def match_warnings(warnings, events, horizon):
    """
    Chronological one-to-one matching.

    A relationship warning matches the earliest still-unmatched
    performance episode beginning after the warning and within
    the specified calendar-day horizon.
    """
    warnings = warnings.sort_values(
        "Signal_Available_Date"
    ).copy()

    events = events.sort_values("Event_Start").copy()

    matched_event_ids = set()
    matches = []

    for _, warning in warnings.iterrows():
        warning_date = warning["Signal_Available_Date"]

        eligible = events[
            (~events["Event_ID"].isin(matched_event_ids))
            & (events["Event_Start"] >= warning_date)
            & (
                events["Event_Start"]
                <= warning_date + pd.Timedelta(days=horizon)
            )
        ]

        if eligible.empty:
            continue

        event = eligible.iloc[0]
        matched_event_ids.add(event["Event_ID"])

        matches.append({
            "Feature": warning["Feature"],
            "Warning_Date": warning_date,
            "Absolute_Change": warning["Absolute_Change"],
            "Event_ID": event["Event_ID"],
            "Event_Start": event["Event_Start"],
            "Lead_Time_Days": (
                event["Event_Start"] - warning_date
            ).days,
            "Horizon_Days": horizon
        })

    return pd.DataFrame(matches)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    relationship, performance = load_data()
    events = build_performance_episodes(performance)

    print("\nRELATIONSHIP FALSE-ALARM ANALYSIS")
    print("-" * 55)
    print(f"Relationship monitoring rows: {len(relationship)}")
    print(f"Performance degradation episodes: {len(events)}")

    summaries = []
    all_matches = []

    for threshold in THRESHOLDS:
        warnings = relationship[
            relationship["Absolute_Change"] >= threshold
        ].copy()

        for horizon in HORIZONS:
            matches = match_warnings(warnings, events, horizon)

            matched_warning_count = len(matches)
            matched_event_count = matches["Event_ID"].nunique() if not matches.empty else 0

            warning_count = len(warnings)
            event_count = len(events)

            unmatched_warnings = warning_count - matched_warning_count

            warning_precision = (
                matched_warning_count / warning_count
                if warning_count else np.nan
            )

            unmatched_rate = (
                unmatched_warnings / warning_count
                if warning_count else np.nan
            )

            event_coverage = (
                matched_event_count / event_count
                if event_count else np.nan
            )

            summaries.append({
                "Threshold": threshold,
                "Horizon_Days": horizon,
                "Relationship_Warnings": warning_count,
                "Matched_Warnings": matched_warning_count,
                "Unmatched_Warnings": unmatched_warnings,
                "Warning_Precision": warning_precision,
                "Unmatched_Warning_Rate": unmatched_rate,
                "Performance_Events": event_count,
                "Matched_Events": matched_event_count,
                "Event_Coverage": event_coverage,
                "Mean_Lead_Time_Days": (
                    matches["Lead_Time_Days"].mean()
                    if not matches.empty else np.nan
                )
            })

            if not matches.empty:
                matches["Threshold"] = threshold
                all_matches.append(matches)

    summary_df = pd.DataFrame(summaries)

    summary_path = RESULTS / "relationship_false_alarm_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    if all_matches:
        matches_df = pd.concat(all_matches, ignore_index=True)
    else:
        matches_df = pd.DataFrame()

    matches_path = RESULTS / "relationship_false_alarm_matches.csv"
    matches_df.to_csv(matches_path, index=False)

    print("\nSUMMARY")
    print(summary_df.round(4).to_string(index=False))

    print("\nSaved:")
    print(summary_path)
    print(matches_path)

    print(
        "\nInterpretation note: an unmatched warning means no unmatched "
        "performance episode began within the chosen horizon. This is an "
        "operational false-alarm definition, not an independently verified "
        "statistical false positive."
    )


if __name__ == "__main__":
    main()