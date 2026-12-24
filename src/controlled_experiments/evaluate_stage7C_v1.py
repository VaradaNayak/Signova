from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# SIGNOVA — STAGE 7C V4 EVALUATION
# Uses the same strict episode-level rules as Stage 7B V4.
# Reads Stage 7C timeline only; does not rerun detectors.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "results" / "controlled_experiments" / "stage7C" / "stage7C_detection_timeline.csv"
OUTPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7C_v1_evaluation"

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
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).ne(0)
    return series.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y"}
    )


def extract_episodes(group, alert_column):
    active = (
        group.loc[group[alert_column], OBS_COL]
        .astype(int)
        .sort_values()
        .tolist()
    )
    if not active:
        return []

    episodes = []
    start = previous = active[0]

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
    pre, crossing, post = [], [], []
    for episode in episodes:
        if episode["end"] < change_point:
            pre.append(episode)
        elif episode["start"] < change_point <= episode["end"]:
            crossing.append(episode)
        else:
            post.append(episode)
    return pre, crossing, post


def evaluate_one(group, scenario, change_point, strategy, alert_column):
    episodes = extract_episodes(group, alert_column)
    observations = group[OBS_COL].astype(int)
    alerts = group[alert_column].astype(bool)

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
        "Mean_Episode_Length": (
            float(np.mean([episode["length"] for episode in episodes]))
            if episodes else 0.0
        ),
        "Longest_Episode": (
            max(episode["length"] for episode in episodes) if episodes else 0
        ),
    }

    if scenario == STABLE_SCENARIO:
        monitored = len(group)
        result.update({
            "Pre_Change_False_Alarm_Episodes": len(episodes),
            "Pre_Change_Monitored_Observations": monitored,
            "Pre_Change_Alert_Observations": int(alerts.sum()),
            "False_Alarms_Per_1000_Pre_Change_Observations": (
                len(episodes) / monitored * 1000 if monitored else np.nan
            ),
        })
        return result

    pre_mask = observations < change_point
    post_mask = observations >= change_point
    pre_count = int(pre_mask.sum())
    post_count = int(post_mask.sum())
    pre_alert_count = int(alerts[pre_mask].sum())
    post_alert_count = int(alerts[post_mask].sum())

    pre_episodes, crossing_episodes, post_episodes = classify_episodes(
        episodes, change_point
    )

    result.update({
        "Pre_Change_False_Alarm_Episodes": len(pre_episodes),
        "Preexisting_At_Change_Episodes": len(crossing_episodes),
        "New_Post_Change_Episodes": len(post_episodes),
        "Pre_Change_Monitored_Observations": pre_count,
        "Post_Change_Monitored_Observations": post_count,
        "Pre_Change_Alert_Observations": pre_alert_count,
        "Post_Change_Alert_Observations": post_alert_count,
        "False_Alarms_Per_1000_Pre_Change_Observations": (
            len(pre_episodes) / pre_count * 1000 if pre_count else np.nan
        ),
        "Post_Change_Alert_Rate": (
            post_alert_count / post_count if post_count else np.nan
        ),
    })

    if scenario in STRUCTURAL_SCENARIOS:
        detected = len(post_episodes) > 0
        first_detection = (
            min(ep["start"] for ep in post_episodes) if detected else np.nan
        )
        result.update({
            "Detection": int(detected),
            "First_New_Detection_Observation": first_detection,
            "Detection_Delay": (
                first_detection - change_point if detected else np.nan
            ),
            "Preexisting_Warning_Lead": (
                change_point - min(ep["start"] for ep in crossing_episodes)
                if crossing_episodes else np.nan
            ),
        })
    elif scenario == NUISANCE_SCENARIO:
        result.update({
            "Nuisance_New_Post_Change_Episodes": len(post_episodes),
            "Nuisance_Alerts_Per_1000_Post_Change_Observations": (
                len(post_episodes) / post_count * 1000 if post_count else np.nan
            ),
        })

    return result


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Stage 7C timeline not found: {INPUT_FILE}")

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Evaluation output already exists: {OUTPUT_DIR}. "
            "Move/rename it manually; nothing was overwritten."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    required = [
        SCENARIO_COL, SEED_COL, OBS_COL, CHANGE_POINT_COL,
        REL_COL, PERF_COL, COMBINED_COL,
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for column in [REL_COL, PERF_COL, COMBINED_COL]:
        df[column] = convert_to_bool(df[column])

    expected = df[REL_COL] | df[PERF_COL]
    mismatches = int((df[COMBINED_COL] != expected).sum())
    print("Combined OR disagreements:", mismatches)
    if mismatches:
        raise ValueError("Combined_Alert must equal Relationship OR Performance")

    results = []
    for (scenario, seed), group in df.groupby([SCENARIO_COL, SEED_COL]):
        group = group.sort_values(OBS_COL).reset_index(drop=True)
        change_points = group[CHANGE_POINT_COL].dropna().unique()
        if len(change_points) != 1:
            raise ValueError(
                f"Unexpected change points for {scenario}, seed {seed}: {change_points}"
            )
        cp = int(change_points[0])

        for strategy, column in [
            ("Relationship", REL_COL),
            ("Performance", PERF_COL),
            ("Combined", COMBINED_COL),
        ]:
            results.append(evaluate_one(group, scenario, cp, strategy, column))

        if scenario in STRUCTURAL_SCENARIOS:
            component_rows = [
                row for row in results
                if row["Scenario"] == scenario
                and row["Seed"] == int(seed)
                and row["Strategy"] in {"Relationship", "Performance"}
            ]
            detected_rows = [row for row in component_rows if row["Detection"] == 1]
            combined = next(
                row for row in results[::-1]
                if row["Scenario"] == scenario
                and row["Seed"] == int(seed)
                and row["Strategy"] == "Combined"
            )
            detected = bool(detected_rows)
            first = (
                min(row["First_New_Detection_Observation"] for row in detected_rows)
                if detected else np.nan
            )
            combined.update({
                "Detection": int(detected),
                "First_New_Detection_Observation": first,
                "Detection_Delay": first - cp if detected else np.nan,
            })

    dataset_results = pd.DataFrame(results)

    metric_columns = [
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
        "Mean_Episode_Length",
        "Longest_Episode",
    ]
    summary = (
        dataset_results.groupby(["Scenario", "Strategy"])[metric_columns]
        .mean()
        .reset_index()
    )

    invariant_rows = []
    structural = dataset_results[
        dataset_results["Scenario"].isin(STRUCTURAL_SCENARIOS)
    ]
    for (scenario, seed), group in structural.groupby(["Scenario", "Seed"]):
        values = group.set_index("Strategy")["Detection"]
        relationship = int(values["Relationship"])
        performance = int(values["Performance"])
        combined = int(values["Combined"])
        invariant_rows.append({
            "Scenario": scenario,
            "Seed": seed,
            "Relationship_Detection": relationship,
            "Performance_Detection": performance,
            "Combined_Detection": combined,
            "Invariant_Passed": combined == int(
                relationship == 1 or performance == 1
            ),
        })
    invariant = pd.DataFrame(invariant_rows)

    dataset_results.to_csv(
        OUTPUT_DIR / "stage7C_v1_dataset_results.csv", index=False
    )
    summary.to_csv(
        OUTPUT_DIR / "stage7C_v1_scenario_summary.csv", index=False
    )
    invariant.to_csv(
        OUTPUT_DIR / "stage7C_v1_combined_invariant.csv", index=False
    )

    print("\nSTAGE 7C STRICT EVALUATION COMPLETE")
    print("\nSCENARIO SUMMARY")
    print(summary.to_string(index=False))
    print("\nCOMBINED DETECTION INVARIANT")
    print(invariant.to_string(index=False))
    print("\nAll invariant checks passed:", bool(invariant["Invariant_Passed"].all()))
    print("\nOutputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
