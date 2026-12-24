
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# SIGNOVA — STAGE 7B V4
# Strict episode-level evaluation
#
# Reads existing Stage 7B timeline only.
# Does not regenerate datasets, rerun models, or alter thresholds.
# Does not overwrite V1, V2, V3, or previous audit outputs.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "results"
    / "controlled_experiments"
    / "stage7B"
    / "stage7B_detection_timeline.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "controlled_experiments"
    / "stage7B_v4_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_COL = "Scenario"
SEED_COL = "Seed"
OBS_COL = "Observation"
CHANGE_POINT_COL = "Ground_Truth_Change_Point"

REL_COL = "Relationship_Alert"
PERF_COL = "Performance_Alert"
COMBINED_COL = "Combined_Alert"

STRUCTURAL_SCENARIOS = {
    "C1_gradual_weakening",
    "C2_disappearance",
    "C3_reversal",
}

NUISANCE_SCENARIO = "C4_nuisance_variation"
STABLE_SCENARIO = "C0_stable"


def convert_to_bool(series):
    """Safely convert CSV boolean representations to bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).ne(0)

    values = series.astype(str).str.strip().str.lower()

    return values.isin({
        "true", "1", "yes", "y"
    })


def extract_episodes(group, alert_column):
    """
    Return consecutive alert episodes.

    A missing observation number breaks an episode.
    Each episode has an inclusive start and end.
    """
    active = group.loc[
        group[alert_column],
        OBS_COL
    ].astype(int).sort_values().tolist()

    if not active:
        return []

    episodes = []

    start = active[0]
    previous = active[0]

    for observation in active[1:]:
        if observation != previous + 1:
            episodes.append({
                "start": start,
                "end": previous,
                "length": previous - start + 1,
            })

            start = observation

        previous = observation

    episodes.append({
        "start": start,
        "end": previous,
        "length": previous - start + 1,
    })

    return episodes


def classify_episodes(episodes, change_point):
    """
    Strict episode classification:

    PRE_CHANGE:
        Episode ends before the change point.

    ACTIVE_AT_CHANGE:
        Episode begins before and reaches/passes the change point.

    NEW_POST_CHANGE:
        Episode begins at or after the change point.
    """
    pre_change = []
    active_at_change = []
    new_post_change = []

    for episode in episodes:
        if episode["end"] < change_point:
            pre_change.append(episode)

        elif episode["start"] < change_point <= episode["end"]:
            active_at_change.append(episode)

        else:
            new_post_change.append(episode)

    return pre_change, active_at_change, new_post_change


def first_episode_start(episodes):
    if not episodes:
        return np.nan

    return min(ep["start"] for ep in episodes)


def evaluate_one_strategy(
    group,
    scenario,
    change_point,
    strategy,
    alert_column,
):
    episodes = extract_episodes(group, alert_column)

    result = {
        "Scenario": scenario,
        "Seed": int(group[SEED_COL].iloc[0]),
        "Strategy": strategy,
        "Change_Point": change_point,
        "Total_Episodes": len(episodes),
        "Pre_Change_False_Alarm_Episodes": np.nan,
        "Preexisting_At_Change_Episodes": np.nan,
        "New_Post_Change_Episodes": np.nan,
        "Detection": np.nan,
        "First_New_Detection_Observation": np.nan,
        "Detection_Delay": np.nan,
        "Preexisting_Warning_Lead": np.nan,
        "Pre_Change_Monitored_Observations": np.nan,
        "Post_Change_Monitored_Observations": np.nan,
        "Pre_Change_Alert_Observations": np.nan,
        "Post_Change_Alert_Observations": np.nan,
        "False_Alarms_Per_1000_Pre_Change_Observations": np.nan,
        "Post_Change_Alert_Rate": np.nan,
        "Nuisance_New_Post_Change_Episodes": np.nan,
        "Nuisance_Alerts_Per_1000_Post_Change_Observations": np.nan,
    }

    observations = group[OBS_COL].astype(int)
    alerts = group[alert_column].astype(bool)

    # --------------------------------------------------------
    # C0: stable scenario
    # Every alert episode is a false alarm.
    # --------------------------------------------------------
    if scenario == STABLE_SCENARIO:
        monitored_count = len(group)
        alert_count = int(alerts.sum())

        result.update({
            "Pre_Change_False_Alarm_Episodes": len(episodes),
            "Pre_Change_Monitored_Observations": monitored_count,
            "Pre_Change_Alert_Observations": alert_count,
            "False_Alarms_Per_1000_Pre_Change_Observations": (
                len(episodes) / monitored_count * 1000
                if monitored_count else np.nan
            ),
        })

        return result

    pre_mask = observations < change_point
    post_mask = observations >= change_point

    pre_count = int(pre_mask.sum())
    post_count = int(post_mask.sum())

    pre_alert_count = int(alerts[pre_mask].sum())
    post_alert_count = int(alerts[post_mask].sum())

    pre_episodes, crossing_episodes, post_episodes = (
        classify_episodes(episodes, change_point)
    )

    pre_false_rate = (
        len(pre_episodes) / pre_count * 1000
        if pre_count else np.nan
    )

    post_alert_rate = (
        post_alert_count / post_count
        if post_count else np.nan
    )

    result.update({
        "Pre_Change_False_Alarm_Episodes": len(pre_episodes),
        "Preexisting_At_Change_Episodes": len(crossing_episodes),
        "New_Post_Change_Episodes": len(post_episodes),
        "Pre_Change_Monitored_Observations": pre_count,
        "Post_Change_Monitored_Observations": post_count,
        "Pre_Change_Alert_Observations": pre_alert_count,
        "Post_Change_Alert_Observations": post_alert_count,
        "False_Alarms_Per_1000_Pre_Change_Observations": pre_false_rate,
        "Post_Change_Alert_Rate": post_alert_rate,
    })

    # A crossing episode is deliberately NOT counted as a
    # strict new post-change detection.
    if scenario in STRUCTURAL_SCENARIOS:
        detected = len(post_episodes) > 0

        first_detection = first_episode_start(post_episodes)

        delay = (
            first_detection - change_point
            if detected else np.nan
        )

        # Descriptive only. This is not counted as detection.
        preexisting_lead = (
            change_point - min(
                ep["start"] for ep in crossing_episodes
            )
            if crossing_episodes else np.nan
        )

        result.update({
            "Detection": int(detected),
            "First_New_Detection_Observation": first_detection,
            "Detection_Delay": delay,
            "Preexisting_Warning_Lead": preexisting_lead,
        })

    # C4: no structural failure exists.
    # New post-change episodes are nuisance alerts.
    elif scenario == NUISANCE_SCENARIO:
        nuisance_episodes = len(post_episodes)

        result.update({
            "Nuisance_New_Post_Change_Episodes": nuisance_episodes,
            "Nuisance_Alerts_Per_1000_Post_Change_Observations": (
                nuisance_episodes / post_count * 1000
                if post_count else np.nan
            ),
        })

    return result


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stage 7B timeline not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        SCENARIO_COL,
        SEED_COL,
        OBS_COL,
        CHANGE_POINT_COL,
        REL_COL,
        PERF_COL,
        COMBINED_COL,
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Convert alert columns consistently.
    for column in [REL_COL, PERF_COL, COMBINED_COL]:
        df[column] = convert_to_bool(df[column])

    # Validate the original combined column against the
    # required OR definition before evaluating.
    expected_combined = df[REL_COL] | df[PERF_COL]

    combined_mismatches = int(
        (df[COMBINED_COL] != expected_combined).sum()
    )

    print(
        "Existing Combined_Alert disagreements with "
        f"Relationship OR Performance: {combined_mismatches}"
    )

    if combined_mismatches:
        raise ValueError(
            "Combined_Alert is not equal to Relationship OR "
            "Performance. Resolve this before evaluation."
        )

    results = []

    for (scenario, seed), group in df.groupby(
        [SCENARIO_COL, SEED_COL]
    ):
        group = group.sort_values(OBS_COL).reset_index(drop=True)

        change_points = (
            group[CHANGE_POINT_COL].dropna().unique()
        )

        if len(change_points) != 1:
            raise ValueError(
                f"Unexpected change points for {scenario}, "
                f"seed {seed}: {change_points}"
            )

        change_point = int(change_points[0])

        # Relationship and Performance are evaluated separately.
        for strategy, alert_column in [
            ("Relationship", REL_COL),
            ("Performance", PERF_COL),
        ]:
            results.append(
                evaluate_one_strategy(
                    group,
                    scenario,
                    change_point,
                    strategy,
                    alert_column,
                )
            )

        # Combined is the OR of both detectors.
        combined_result = evaluate_one_strategy(
            group,
            scenario,
            change_point,
            "Combined",
            COMBINED_COL,
        )

        # Strict combined detection:
        # A new post-change episode from either component
        # counts as a combined-system detection.
        #
        # This avoids missing a component's new alert merely
        # because the other component kept the OR signal active.
        if scenario in STRUCTURAL_SCENARIOS:
            component_results = [
                row for row in results
                if row["Scenario"] == scenario
                and row["Seed"] == int(seed)
                and row["Strategy"] in {
                    "Relationship", "Performance"
                }
            ]

            detected_components = [
                row for row in component_results
                if row["Detection"] == 1
            ]

            combined_detected = len(detected_components) > 0

            if combined_detected:
                first_detection = min(
                    row["First_New_Detection_Observation"]
                    for row in detected_components
                )

                combined_delay = first_detection - change_point
            else:
                first_detection = np.nan
                combined_delay = np.nan

            combined_result.update({
                "Detection": int(combined_detected),
                "First_New_Detection_Observation": first_detection,
                "Detection_Delay": combined_delay,
            })

        results.append(combined_result)

    dataset_results = pd.DataFrame(results)

    # --------------------------------------------------------
    # Scenario summary across seeds
    # --------------------------------------------------------
    summary_metrics = [
        "Total_Episodes",
        "Pre_Change_False_Alarm_Episodes",
        "Preexisting_At_Change_Episodes",
        "New_Post_Change_Episodes",
        "Detection",
        "Detection_Delay",
        "Preexisting_Warning_Lead",
        "Pre_Change_Monitored_Observations",
        "Post_Change_Monitored_Observations",
        "Pre_Change_Alert_Observations",
        "Post_Change_Alert_Observations",
        "False_Alarms_Per_1000_Pre_Change_Observations",
        "Post_Change_Alert_Rate",
        "Nuisance_New_Post_Change_Episodes",
        "Nuisance_Alerts_Per_1000_Post_Change_Observations",
    ]

    summary = (
        dataset_results
        .groupby(["Scenario", "Strategy"])[summary_metrics]
        .mean()
        .reset_index()
    )

    # --------------------------------------------------------
    # Combined detection invariant
    # --------------------------------------------------------
    invariant_rows = []

    structural_results = dataset_results[
        dataset_results["Scenario"].isin(
            STRUCTURAL_SCENARIOS
        )
    ]

    for (scenario, seed), group in structural_results.groupby(
        ["Scenario", "Seed"]
    ):
        values = group.set_index("Strategy")["Detection"]

        relationship = int(values["Relationship"])
        performance = int(values["Performance"])
        combined = int(values["Combined"])

        passed = (
            combined == int(
                relationship == 1 or performance == 1
            )
        )

        invariant_rows.append({
            "Scenario": scenario,
            "Seed": seed,
            "Relationship_Detection": relationship,
            "Performance_Detection": performance,
            "Combined_Detection": combined,
            "Invariant_Passed": passed,
        })

    invariant_report = pd.DataFrame(invariant_rows)

    # --------------------------------------------------------
    # Save new outputs only
    # --------------------------------------------------------
    dataset_file = (
        OUTPUT_DIR / "stage7B_v4_dataset_results.csv"
    )

    summary_file = (
        OUTPUT_DIR / "stage7B_v4_scenario_summary.csv"
    )

    invariant_file = (
        OUTPUT_DIR / "stage7B_v4_combined_invariant.csv"
    )

    dataset_results.to_csv(dataset_file, index=False)
    summary.to_csv(summary_file, index=False)
    invariant_report.to_csv(invariant_file, index=False)

    print("\nSTAGE 7B V4 — STRICT EVALUATION COMPLETE")
    print("=" * 65)

    print("Input rows:", len(df))
    print("Dataset-strategy results:", len(dataset_results))
    print("Scenarios:", sorted(df[SCENARIO_COL].unique()))
    print("Seeds:", sorted(df[SEED_COL].unique()))

    print("\nSCENARIO SUMMARY")
    print(summary.to_string(index=False))

    print("\nCOMBINED DETECTION INVARIANT")
    print(invariant_report.to_string(index=False))

    if not invariant_report.empty:
        print(
            "\nAll combined invariant checks passed:",
            bool(invariant_report["Invariant_Passed"].all())
        )

    print("\nOUTPUT FILES")
    print(dataset_file)
    print(summary_file)
    print(invariant_file)


if __name__ == "__main__":
    main()
