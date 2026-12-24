from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "research"

RELATIONSHIP_FILE = RESULTS / "rolling_relationship_results.csv"
PERFORMANCE_FILE = RESULTS / "research_performance_results.csv"

CANDIDATE_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30]
HORIZON_DAYS = 63
MAX_WARNING_RATE = 0.05
TRAIN_FRACTION = 0.70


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


def build_events(performance):
    performance = performance.sort_values(
        "Performance_Error_Available_Date"
    ).copy()

    warning_mask = performance["Performance_Warning"].astype(str).str.contains(
        "PERFORMANCE DEGRADATION",
        case=False,
        na=False
    )

    warning_rows = performance.loc[warning_mask].copy()

    if warning_rows.empty:
        return pd.DataFrame(
            columns=["Event_ID", "Event_Start", "Event_End", "Observations"]
        )

    warning_rows["_new_episode"] = (
        warning_rows["Performance_Error_Available_Date"]
        .diff()
        .dt.days
        .gt(10)
    )

    warning_rows["_episode"] = warning_rows["_new_episode"].cumsum()

    events = (
        warning_rows.groupby("_episode")
        .agg(
            Event_Start=("Performance_Error_Available_Date", "min"),
            Event_End=("Performance_Error_Available_Date", "max"),
            Observations=("Performance_Error_Available_Date", "size")
        )
        .reset_index(drop=True)
    )

    events.insert(0, "Event_ID", range(1, len(events) + 1))

    return events


def evaluate_threshold(relationship, events, threshold, horizon):
    warnings = relationship[
        relationship["Absolute_Change"] >= threshold
    ].sort_values("Signal_Available_Date").copy()

    events = events.sort_values("Event_Start").copy()

    matched_event_ids = set()
    matched_warning_count = 0
    matched_events = 0
    lead_times = []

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

        matched_warning_count += 1
        matched_events += 1

        lead_times.append(
            (event["Event_Start"] - warning_date).days
        )

    warning_count = len(warnings)
    event_count = len(events)

    return {
        "Threshold": threshold,
        "Warnings": warning_count,
        "Matched_Warnings": matched_warning_count,
        "Unmatched_Warnings": warning_count - matched_warning_count,
        "Warning_Rate": (
            warning_count / len(relationship)
            if len(relationship) else np.nan
        ),
        "Event_Coverage": (
            matched_events / event_count
            if event_count else np.nan
        ),
        "Mean_Lead_Time_Days": (
            np.mean(lead_times) if lead_times else np.nan
        )
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    relationship, performance = load_data()
    events = build_events(performance)

    relationship_dates = sorted(
        relationship["Signal_Available_Date"].dropna().unique()
    )

    if len(relationship_dates) < 10:
        raise ValueError("Not enough monitoring dates for chronological split.")

    split_index = int(len(relationship_dates) * TRAIN_FRACTION)
    split_date = pd.Timestamp(relationship_dates[split_index])

    development_relationship = relationship[
        relationship["Signal_Available_Date"] < split_date
    ].copy()

    test_relationship = relationship[
        relationship["Signal_Available_Date"] >= split_date
    ].copy()

    # Events are assigned according to their start date.
    development_events = events[
        events["Event_Start"] < split_date
    ].copy()

    test_events = events[
        events["Event_Start"] >= split_date
    ].copy()

    print("\nCHRONOLOGICAL THRESHOLD VALIDATION")
    print("-" * 60)
    print(f"Development period ends before: {split_date.date()}")
    print(f"Development relationship rows: {len(development_relationship)}")
    print(f"Test relationship rows: {len(test_relationship)}")
    print(f"Development events: {len(development_events)}")
    print(f"Test events: {len(test_events)}")

    # DEVELOPMENT: compare candidate thresholds.
    development_results = []

    for threshold in CANDIDATE_THRESHOLDS:
        result = evaluate_threshold(
            development_relationship,
            development_events,
            threshold,
            HORIZON_DAYS
        )
        development_results.append(result)

    development_df = pd.DataFrame(development_results)

    # Select the threshold with the highest event coverage, subject to
    # a warning-rate ceiling. Tie-break using fewer warnings.
    eligible = development_df[
        development_df["Warning_Rate"] <= MAX_WARNING_RATE
    ].copy()

    if eligible.empty:
        selected_threshold = 0.20
        selection_note = (
            "No candidate met the warning-rate constraint; "
            "the pre-specified fallback threshold 0.20 was used."
        )
    else:
        eligible = eligible.sort_values(
            ["Event_Coverage", "Warnings"],
            ascending=[False, True]
        )

        selected_threshold = float(
            eligible.iloc[0]["Threshold"]
        )

        selection_note = (
            "Selected using development-period event coverage "
            "subject to the warning-rate constraint."
        )

    # TEST: freeze threshold and evaluate only on unseen later period.
    test_thresholds = sorted(
        set([selected_threshold, 0.10, 0.20])
    )

    test_results = []

    for threshold in test_thresholds:
        result = evaluate_threshold(
            test_relationship,
            test_events,
            threshold,
            HORIZON_DAYS
        )
        result["Evaluation"] = (
            "Selected_Threshold"
            if threshold == selected_threshold
            else "Reference_Threshold"
        )
        test_results.append(result)

    test_df = pd.DataFrame(test_results)

    development_path = RESULTS / "relationship_threshold_development.csv"
    test_path = RESULTS / "relationship_threshold_unseen_test.csv"
    selection_path = RESULTS / "relationship_threshold_selection.txt"

    development_df.to_csv(development_path, index=False)
    test_df.to_csv(test_path, index=False)

    with open(selection_path, "w", encoding="utf-8") as file:
        file.write("RELATIONSHIP THRESHOLD SELECTION\n")
        file.write(f"Split date: {split_date.date()}\n")
        file.write(f"Selected threshold: {selected_threshold}\n")
        file.write(f"Evaluation horizon: {HORIZON_DAYS} calendar days\n")
        file.write(f"Maximum warning rate: {MAX_WARNING_RATE}\n")
        file.write(selection_note + "\n")

    print("\nDEVELOPMENT RESULTS")
    print(development_df.round(4).to_string(index=False))

    print(f"\nSelected threshold: {selected_threshold}")
    print(selection_note)

    print("\nUNSEEN TEST RESULTS")
    print(test_df.round(4).to_string(index=False))

    print("\nSaved:")
    print(development_path)
    print(test_path)
    print(selection_path)

    print(
        "\nValidation caution: this is a chronological holdout, "
        "but the monitoring windows overlap and the performance-event "
        "definition is based on the same monitoring dataset. Results "
        "should be treated as preliminary evidence, not proof of "
        "general predictive validity."
    )


if __name__ == "__main__":
    main()