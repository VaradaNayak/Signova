from pathlib import Path

import pandas as pd


# ============================================================
# PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RELATIONSHIP_FILE = (
    PROJECT_ROOT
    / "results"
    / "research"
    / "rolling_relationship_results.csv"
)

PERFORMANCE_FILE = (
    PROJECT_ROOT
    / "results"
    / "research"
    / "research_performance_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "research"

HORIZONS = [21, 42, 63, 126]

WARNING_LABEL = "PERFORMANCE DEGRADATION"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    relationship = pd.read_csv(RELATIONSHIP_FILE)

    performance = pd.read_csv(PERFORMANCE_FILE)

    relationship["Signal_Available_Date"] = pd.to_datetime(
        relationship["Signal_Available_Date"]
    )

    performance["Performance_Error_Available_Date"] = pd.to_datetime(
        performance["Performance_Error_Available_Date"]
    )

    performance = performance.sort_values(
        "Performance_Error_Available_Date"
    ).reset_index(drop=True)

    relationship = relationship[
        relationship["Warning"]
        .astype(str)
        .str.contains("SHIFT", case=False, na=False)
    ].copy()

    performance["Is_Performance_Warning"] = (
        performance["Performance_Warning"]
        .astype(str)
        .str.contains(WARNING_LABEL, case=False, na=False)
    )

    relationship = relationship.dropna(
        subset=["Signal_Available_Date"]
    ).sort_values("Signal_Available_Date").reset_index(drop=True)

    return relationship, performance


# ============================================================
# GROUP CONSECUTIVE PERFORMANCE WARNINGS INTO EPISODES
# ============================================================

def identify_performance_events(performance):

    warning_positions = performance.index[
        performance["Is_Performance_Warning"]
    ].tolist()

    events = []

    if not warning_positions:
        return pd.DataFrame(
            columns=[
                "Event_ID",
                "Performance_Event_Start",
                "Performance_Event_End",
                "Warning_Observations",
            ]
        )

    groups = []
    current_group = [warning_positions[0]]

    for position in warning_positions[1:]:

        previous_position = current_group[-1]

        if position == previous_position + 1:
            current_group.append(position)

        else:
            groups.append(current_group)
            current_group = [position]

    groups.append(current_group)

    for event_id, group in enumerate(groups, start=1):

        event_start = performance.loc[
            group[0],
            "Performance_Error_Available_Date"
        ]

        event_end = performance.loc[
            group[-1],
            "Performance_Error_Available_Date"
        ]

        events.append({
            "Event_ID": event_id,
            "Performance_Event_Start": event_start,
            "Performance_Event_End": event_end,
            "Warning_Observations": len(group),
        })

    return pd.DataFrame(events)


# ============================================================
# MATCH RELATIONSHIP WARNINGS TO PERFORMANCE EVENTS
# ============================================================

def match_warnings(relationship, events, horizon):

    matches = []

    matched_relationship_indices = set()
    matched_event_ids = set()

    for relationship_index, warning in relationship.iterrows():

        warning_date = warning["Signal_Available_Date"]

        eligible_events = events[
            (events["Performance_Event_Start"] > warning_date)
            & (
                events["Performance_Event_Start"]
                <= warning_date + pd.Timedelta(days=horizon)
            )
            & (
                ~events["Event_ID"].isin(matched_event_ids)
            )
        ]

        if eligible_events.empty:
            continue

        # Match to the first eligible future performance event.
        event = eligible_events.iloc[0]

        lead_days = (
            event["Performance_Event_Start"] - warning_date
        ).days

        matches.append({
            "Relationship_Warning_ID": relationship_index + 1,
            "Feature": warning["Feature"],
            "Relationship_Warning_Date": warning_date,
            "Performance_Event_ID": event["Event_ID"],
            "Performance_Event_Start": event["Performance_Event_Start"],
            "Lead_Days": lead_days,
            "Horizon_Days": horizon,
        })

        matched_relationship_indices.add(relationship_index)
        matched_event_ids.add(event["Event_ID"])

    matches_df = pd.DataFrame(matches)

    return (
        matches_df,
        matched_relationship_indices,
        matched_event_ids,
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\nLOADING RESEARCH DATA...")

    relationship, performance = load_data()

    events = identify_performance_events(performance)

    print("\nDATA SUMMARY")
    print("------------------------------")
    print(
        "Relationship warnings:",
        len(relationship)
    )
    print(
        "Performance warning observations:",
        int(performance["Is_Performance_Warning"].sum())
    )
    print(
        "Performance warning episodes:",
        len(events)
    )

    all_summaries = []
    all_matches = []

    # --------------------------------------------------------
    # TEST EACH WARNING HORIZON
    # --------------------------------------------------------

    for horizon in HORIZONS:

        matches, matched_relationships, matched_events = (
            match_warnings(
                relationship,
                events,
                horizon
            )
        )

        unmatched_relationships = (
            len(relationship) - len(matched_relationships)
        )

        unmatched_events = (
            len(events) - len(matched_events)
        )

        relationship_match_rate = (
            len(matched_relationships) / len(relationship)
            if len(relationship) > 0
            else 0
        )

        event_coverage = (
            len(matched_events) / len(events)
            if len(events) > 0
            else 0
        )

        mean_lead = (
            matches["Lead_Days"].mean()
            if not matches.empty
            else float("nan")
        )

        median_lead = (
            matches["Lead_Days"].median()
            if not matches.empty
            else float("nan")
        )

        all_summaries.append({
            "Warning_Horizon_Days": horizon,
            "Relationship_Warnings": len(relationship),
            "Matched_Relationship_Warnings": len(
                matched_relationships
            ),
            "Unmatched_Relationship_Warnings": (
                unmatched_relationships
            ),
            "Relationship_Warning_Match_Rate": (
                relationship_match_rate
            ),
            "Performance_Events": len(events),
            "Matched_Performance_Events": len(matched_events),
            "Unmatched_Performance_Events": unmatched_events,
            "Performance_Event_Coverage": event_coverage,
            "Mean_Lead_Days": mean_lead,
            "Median_Lead_Days": median_lead,
        })

        if not matches.empty:
            all_matches.append(matches)

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_summaries)

    print("\nWARNING ALIGNMENT SUMMARY")
    print("------------------------------")

    print(
        summary_df.to_string(index=False)
    )

    if all_matches:

        matches_df = pd.concat(
            all_matches,
            ignore_index=True
        )

    else:

        matches_df = pd.DataFrame(
            columns=[
                "Relationship_Warning_ID",
                "Feature",
                "Relationship_Warning_Date",
                "Performance_Event_ID",
                "Performance_Event_Start",
                "Lead_Days",
                "Horizon_Days",
            ]
        )

    print("\nVALID WARNING MATCHES")
    print("------------------------------")

    if matches_df.empty:
        print("No valid matches found.")

    else:
        print(
            matches_df.to_string(index=False)
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_df.to_csv(
        OUTPUT_DIR / "strict_warning_alignment_summary.csv",
        index=False
    )

    matches_df.to_csv(
        OUTPUT_DIR / "strict_warning_alignment_matches.csv",
        index=False
    )

    events.to_csv(
        OUTPUT_DIR / "performance_warning_events.csv",
        index=False
    )

    print("\nRESULTS SAVED")
    print("------------------------------")

    print(
        OUTPUT_DIR / "strict_warning_alignment_summary.csv"
    )

    print(
        OUTPUT_DIR / "strict_warning_alignment_matches.csv"
    )

    print(
        OUTPUT_DIR / "performance_warning_events.csv"
    )


if __name__ == "__main__":
    main()