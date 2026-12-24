
from pathlib import Path
import pandas as pd
import numpy as np

# ---------------------------------------------------------
# STAGE 7B V3 — CORRECTED EPISODE-LEVEL EVALUATION
# Reads existing Stage 7B timelines.
# Does NOT rerun models or modify previous results.
# ---------------------------------------------------------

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
    / "stage7B_v3_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_COL = "Scenario"
SEED_COL = "Seed"
OBS_COL = "Observation"
CHANGE_POINT_COL = "Ground_Truth_Change_Point"

COLUMN_CANDIDATES = {
    "relationship": [
        "Relationship_Alert",
        "Relationship_Warning",
        "Relationship_Flag",
    ],
    "performance": [
        "Performance_Alert",
        "Performance_Warning",
        "Performance_Flag",
    ],
    "combined": [
        "Combined_Alert",
        "Combined_Warning",
        "Combined_Flag",
    ],
}


def find_column(df, candidates, required=True):
    for name in candidates:
        if name in df.columns:
            return name

    if required:
        raise ValueError(
            f"Could not find any of these columns: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def to_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0)

    values = series.astype(str).str.strip().str.lower()
    return values.isin(["true", "1", "yes", "y"])


def extract_episodes(observations, alerts):
    """
    Groups consecutive alert observations into episodes.
    A gap in observation numbers starts a new episode.
    """
    data = pd.DataFrame({
        "Observation": observations.to_numpy(),
        "Alert": alerts.to_numpy(),
    }).sort_values("Observation")

    active = data[data["Alert"]].copy()

    if active.empty:
        return []

    active["New_Episode"] = (
        active["Observation"].diff().ne(1)
    )

    active["Episode_ID"] = (
        active["New_Episode"].cumsum()
    )

    episodes = []

    for _, group in active.groupby("Episode_ID"):
        episodes.append({
            "start": int(group["Observation"].min()),
            "end": int(group["Observation"].max()),
            "length": int(len(group)),
        })

    return episodes


def evaluate_strategy(
    observations,
    alerts,
    change_point,
    scenario,
):
    observations = observations.astype(int)
    alerts = alerts.astype(bool)

    episodes = extract_episodes(observations, alerts)

    is_stable_scenario = scenario == "C0_stable"
    is_nuisance_scenario = scenario == "C4_nuisance_variation"

    if is_stable_scenario:
        monitored_stable = observations
        stable_alerts = alerts

        return {
            "Detection": np.nan,
            "Detection_Start": np.nan,
            "Signed_Detection_Timing": np.nan,
            "Lead_Time": np.nan,
            "Detection_Delay": np.nan,
            "False_Alarm_Episodes": len(episodes),
            "Stable_Monitored_Observations": len(monitored_stable),
            "Stable_Alert_Observations": int(stable_alerts.sum()),
            "Post_Change_Alert_Observations": np.nan,
            "Post_Change_Monitored_Observations": np.nan,
            "Post_Change_Alert_Rate": np.nan,
            "Nuisance_Episodes": np.nan,
            "Nuisance_Episodes_Per_1000": np.nan,
            "False_Alarms_Per_1000_Stable_Observations": (
                len(episodes) / len(monitored_stable) * 1000
                if len(monitored_stable) else np.nan
            ),
            "Stable_Alert_Observation_Rate": (
                stable_alerts.mean()
                if len(stable_alerts) else np.nan
            ),
            "Total_Episodes": len(episodes),
        }

    pre_mask = observations < change_point
    post_mask = observations >= change_point

    stable_observations = observations[pre_mask]
    stable_alerts = alerts[pre_mask]

    post_observations = observations[post_mask]
    post_alerts = alerts[post_mask]

    # Episodes ending before the change point are false alarms.
    false_episodes = [
        ep for ep in episodes
        if ep["end"] < change_point
    ]

    # Episodes reaching or occurring after the change point.
    post_episodes = [
        ep for ep in episodes
        if ep["end"] >= change_point
    ]

    # The first episode reaching the change point is the first
    # detected event. If it started before the change point,
    # signed timing is negative and represents an early warning.
    first_detection = (
        min(post_episodes, key=lambda ep: ep["start"])
        if post_episodes else None
    )

    detected = first_detection is not None

    if detected:
        signed_timing = (
            first_detection["start"] - change_point
        )
        lead_time = max(0, -signed_timing)
        detection_delay = max(0, signed_timing)
        detection_start = first_detection["start"]
    else:
        signed_timing = np.nan
        lead_time = np.nan
        detection_delay = np.nan
        detection_start = np.nan

    if is_nuisance_scenario:
        # C4 has no genuine structural failure.
        # Every episode reaching the nuisance-shift period
        # is counted as a nuisance alert episode.
        nuisance_episodes = len(post_episodes)

        nuisance_rate = (
            nuisance_episodes / len(post_observations) * 1000
            if len(post_observations) else np.nan
        )

        return {
            "Detection": np.nan,
            "Detection_Start": np.nan,
            "Signed_Detection_Timing": np.nan,
            "Lead_Time": np.nan,
            "Detection_Delay": np.nan,
            "False_Alarm_Episodes": len(false_episodes),
            "Stable_Monitored_Observations": len(stable_observations),
            "Stable_Alert_Observations": int(stable_alerts.sum()),
            "Post_Change_Alert_Observations": int(post_alerts.sum()),
            "Post_Change_Monitored_Observations": len(post_observations),
            "Post_Change_Alert_Rate": (
                post_alerts.mean() if len(post_alerts) else np.nan
            ),
            "Nuisance_Episodes": nuisance_episodes,
            "Nuisance_Episodes_Per_1000": nuisance_rate,
            "False_Alarms_Per_1000_Stable_Observations": (
                len(false_episodes) / len(stable_observations) * 1000
                if len(stable_observations) else np.nan
            ),
            "Stable_Alert_Observation_Rate": (
                stable_alerts.mean() if len(stable_alerts) else np.nan
            ),
            "Total_Episodes": len(episodes),
        }

    return {
        "Detection": int(detected),
        "Detection_Start": detection_start,
        "Signed_Detection_Timing": signed_timing,
        "Lead_Time": lead_time,
        "Detection_Delay": detection_delay,
        "False_Alarm_Episodes": len(false_episodes),
        "Stable_Monitored_Observations": len(stable_observations),
        "Stable_Alert_Observations": int(stable_alerts.sum()),
        "Post_Change_Alert_Observations": int(post_alerts.sum()),
        "Post_Change_Monitored_Observations": len(post_observations),
        "Post_Change_Alert_Rate": (
            post_alerts.mean() if len(post_alerts) else np.nan
        ),
        "Nuisance_Episodes": np.nan,
        "Nuisance_Episodes_Per_1000": np.nan,
        "False_Alarms_Per_1000_Stable_Observations": (
            len(false_episodes) / len(stable_observations) * 1000
            if len(stable_observations) else np.nan
        ),
        "Stable_Alert_Observation_Rate": (
            stable_alerts.mean() if len(stable_alerts) else np.nan
        ),
        "Total_Episodes": len(episodes),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input timeline not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        SCENARIO_COL,
        SEED_COL,
        OBS_COL,
        CHANGE_POINT_COL,
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    relationship_col = find_column(
        df, COLUMN_CANDIDATES["relationship"]
    )
    performance_col = find_column(
        df, COLUMN_CANDIDATES["performance"]
    )
    combined_col = find_column(
        df, COLUMN_CANDIDATES["combined"], required=False
    )

    df[relationship_col] = to_bool(df[relationship_col])
    df[performance_col] = to_bool(df[performance_col])

    # Construct the union directly to guarantee that combined
    # means Relationship OR Performance.
    df["Combined_Corrected_Alert"] = (
        df[relationship_col] | df[performance_col]
    )

    if combined_col is not None:
        df[combined_col] = to_bool(df[combined_col])

        mismatch_count = int(
            (
                df[combined_col]
                != df["Combined_Corrected_Alert"]
            ).sum()
        )

        print(
            "Existing combined-alert disagreements with "
            f"Relationship OR Performance: {mismatch_count}"
        )

    strategies = {
        "Relationship": relationship_col,
        "Performance": performance_col,
        "Combined": "Combined_Corrected_Alert",
    }

    results = []

    for (scenario, seed), group in df.groupby(
        [SCENARIO_COL, SEED_COL]
    ):
        group = group.sort_values(OBS_COL).reset_index(drop=True)

        change_points = group[CHANGE_POINT_COL].dropna().unique()

        if len(change_points) != 1:
            raise ValueError(
                f"Expected one change point for {scenario}, "
                f"seed {seed}; found {change_points}"
            )

        change_point = int(change_points[0])

        for strategy, alert_col in strategies.items():
            metrics = evaluate_strategy(
                observations=group[OBS_COL],
                alerts=group[alert_col],
                change_point=change_point,
                scenario=scenario,
            )

            results.append({
                "Scenario": scenario,
                "Seed": seed,
                "Strategy": strategy,
                "Change_Point": change_point,
                **metrics,
            })

    dataset_results = pd.DataFrame(results)

    # Scenario-level means across seeds.
    numeric_columns = [
        col for col in dataset_results.select_dtypes(
            include=[np.number]
        ).columns
        if col not in ["Seed", "Change_Point"]
    ]

    scenario_summary = (
        dataset_results
        .groupby(["Scenario", "Strategy"])[numeric_columns]
        .mean()
        .reset_index()
    )

    # Detection-rate invariant:
    # Combined OR must be at least as high as either component.
    structural = dataset_results[
        dataset_results["Scenario"].isin([
            "C1_gradual_weakening",
            "C2_disappearance",
            "C3_reversal",
        ])
    ]

    invariant_rows = []

    for (scenario, seed), group in structural.groupby(
        ["Scenario", "Seed"]
    ):
        values = group.set_index("Strategy")["Detection"]

        relationship = values["Relationship"]
        performance = values["Performance"]
        combined = values["Combined"]

        passed = (
            combined >= relationship
            and combined >= performance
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

    dataset_file = OUTPUT_DIR / "stage7B_v3_dataset_results.csv"
    summary_file = OUTPUT_DIR / "stage7B_v3_scenario_summary.csv"
    invariant_file = OUTPUT_DIR / "stage7B_v3_combined_invariant.csv"

    dataset_results.to_csv(dataset_file, index=False)
    scenario_summary.to_csv(summary_file, index=False)
    invariant_report.to_csv(invariant_file, index=False)

    print("\nSTAGE 7B V3 EVALUATION COMPLETE")
    print("--------------------------------")
    print(f"Input rows: {len(df)}")
    print(f"Dataset-strategy results: {len(dataset_results)}")
    print(f"Output folder: {OUTPUT_DIR}")

    print("\nSCENARIO SUMMARY")
    print(
        scenario_summary[
            [
                "Scenario",
                "Strategy",
                "Detection",
                "Signed_Detection_Timing",
                "Lead_Time",
                "Detection_Delay",
                "False_Alarm_Episodes",
                "False_Alarms_Per_1000_Stable_Observations",
                "Post_Change_Alert_Rate",
                "Nuisance_Episodes",
                "Nuisance_Episodes_Per_1000",
            ]
        ].to_string(index=False)
    )

    print("\nCOMBINED DETECTION INVARIANT")
    if invariant_report.empty:
        print("No structural scenarios found for invariant check.")
    else:
        print(invariant_report.to_string(index=False))
        print(
            "\nAll invariant checks passed:",
            bool(invariant_report["Invariant_Passed"].all())
        )

    print("\nSaved:")
    print(dataset_file)
    print(summary_file)
    print(invariant_file)


if __name__ == "__main__":
    main()
