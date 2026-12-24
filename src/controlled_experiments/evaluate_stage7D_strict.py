from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# SIGNOVA — STAGE 7D STRICT EPISODE-BASED EVALUATION
#
# Reads Stage 7D multi-model detection timeline.
# Does not modify Stage 7D experiment outputs.
# Applies the strict episode classification used conceptually
# in the earlier Stage 7B V4 evaluation.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7D_multimodel"
TIMELINE_PATH = INPUT_DIR / "stage7D_detection_timeline.csv"

OUTPUT_DIR = (
    ROOT / "results" / "controlled_experiments" / "stage7D_strict_evaluation"
)

STRATEGIES = {
    "Relationship": "Relationship_Alert",
    "Performance": "Performance_Alert",
    "Combined": "Combined_Alert",
}

REQUIRED_COLUMNS = [
    "Observation",
    "Mature_Target_Through",
    "Model",
    "Scenario",
    "Seed",
    "Ground_Truth_Change_Point",
    "Relationship_Alert",
    "Performance_Alert",
    "Combined_Alert",
]


def as_bool(series):
    """Safely interpret CSV booleans."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    ).fillna(False).astype(bool)


def extract_episodes(group, alert_column):
    """Extract consecutive alert episodes from one dataset timeline."""
    ordered = group.sort_values("Observation").reset_index(drop=True)
    flags = as_bool(ordered[alert_column]).to_numpy()
    observations = ordered["Observation"].to_numpy(dtype=int)

    episodes = []
    start_idx = None

    for i, active in enumerate(flags):
        if active and start_idx is None:
            start_idx = i

        is_last = i == len(flags) - 1
        if start_idx is not None and (not active or is_last):
            end_idx = i if active and is_last else i - 1
            start_obs = int(observations[start_idx])
            end_obs = int(observations[end_idx])
            episodes.append({
                "Start_Observation": start_obs,
                "End_Observation": end_obs,
                "Duration_Observations": end_obs - start_obs + 1,
            })
            start_idx = None

    return episodes


def classify_episodes(episodes, change_point):
    """Classify episodes relative to the known synthetic change point."""
    classified = []

    for episode in episodes:
        start = episode["Start_Observation"]
        end = episode["End_Observation"]

        if change_point < 0:
            category = "stable_false_alarm"
        elif end < change_point:
            category = "pre_change_false_alarm"
        elif start < change_point <= end:
            category = "crossing_preexisting"
        else:
            category = "new_post_change"

        classified.append({**episode, "Episode_Class": category})

    return classified


def evaluate_one(group, model, scenario, seed, strategy, alert_column):
    ordered = group.sort_values("Observation").reset_index(drop=True)
    change_point = int(ordered["Ground_Truth_Change_Point"].iloc[0])

    episodes = extract_episodes(ordered, alert_column)
    episodes = classify_episodes(episodes, change_point)

    if change_point < 0:
        pre_mask = np.ones(len(ordered), dtype=bool)
        post_mask = np.zeros(len(ordered), dtype=bool)
    else:
        obs = ordered["Observation"].to_numpy(dtype=int)
        pre_mask = obs < change_point
        post_mask = obs >= change_point

    flags = as_bool(ordered[alert_column]).to_numpy()

    pre_observations = int(pre_mask.sum())
    post_observations = int(post_mask.sum())
    pre_alert_observations = int(np.sum(flags & pre_mask))
    post_alert_observations = int(np.sum(flags & post_mask))

    pre_episodes = [
        e for e in episodes
        if e["Episode_Class"] in (
            "stable_false_alarm", "pre_change_false_alarm"
        )
    ]
    crossing_episodes = [
        e for e in episodes
        if e["Episode_Class"] == "crossing_preexisting"
    ]
    new_post_episodes = [
        e for e in episodes
        if e["Episode_Class"] == "new_post_change"
    ]

    # Only new episodes beginning at/after the change point count
    # as strict detections in C1-C3. Crossing episodes are not detections.
    if scenario == "C0_stable":
        detection = np.nan
        detection_delay = np.nan
        preexisting_warning_lead = np.nan
        nuisance_new_post_episodes = np.nan
    elif scenario == "C4_nuisance_variation":
        detection = np.nan
        detection_delay = np.nan
        preexisting_warning_lead = np.nan
        nuisance_new_post_episodes = len(new_post_episodes)
    else:
        detection = int(len(new_post_episodes) > 0)
        detection_delay = (
            min(e["Start_Observation"] for e in new_post_episodes) - change_point
            if new_post_episodes else np.nan
        )
        preexisting_warning_lead = (
            change_point - min(e["Start_Observation"] for e in crossing_episodes)
            if crossing_episodes else np.nan
        )
        nuisance_new_post_episodes = np.nan

    all_durations = [e["Duration_Observations"] for e in episodes]

    row = {
        "Scenario": scenario,
        "Model": model,
        "Seed": seed,
        "Strategy": strategy,
        "Change_Point": change_point,
        "Total_Episodes": len(episodes),
        "Pre_Change_False_Alarm_Episodes": len(pre_episodes),
        "Preexisting_At_Change_Episodes": len(crossing_episodes),
        "New_Post_Change_Episodes": len(new_post_episodes),
        "Detection": detection,
        "Detection_Delay": detection_delay,
        "Preexisting_Warning_Lead": preexisting_warning_lead,
        "Pre_Change_Monitored_Observations": pre_observations,
        "Post_Change_Monitored_Observations": post_observations,
        "Pre_Change_Alert_Observations": pre_alert_observations,
        "Post_Change_Alert_Observations": post_alert_observations,
        "False_Alarms_Per_1000_Pre_Change_Observations": (
            1000.0 * len(pre_episodes) / pre_observations
            if pre_observations else np.nan
        ),
        "Post_Change_Alert_Rate": (
            post_alert_observations / post_observations
            if post_observations else np.nan
        ),
        "Nuisance_New_Post_Change_Episodes": nuisance_new_post_episodes,
        "Nuisance_Alerts_Per_1000_Post_Change_Observations": (
            1000.0 * len(new_post_episodes) / post_observations
            if scenario == "C4_nuisance_variation" and post_observations
            else np.nan
        ),
        "Mean_Episode_Length": (
            float(np.mean(all_durations)) if all_durations else 0.0
        ),
        "Longest_Episode": max(all_durations) if all_durations else 0,
    }

    episode_rows = []
    for number, episode in enumerate(episodes, start=1):
        episode_rows.append({
            "Scenario": scenario,
            "Model": model,
            "Seed": seed,
            "Strategy": strategy,
            "Episode_Number": number,
            "Change_Point": change_point,
            **episode,
        })

    return row, episode_rows


def main():
    if not TIMELINE_PATH.exists():
        raise FileNotFoundError(
            f"Stage 7D timeline not found: {TIMELINE_PATH}"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    timeline = pd.read_csv(TIMELINE_PATH)
    missing = [c for c in REQUIRED_COLUMNS if c not in timeline.columns]
    if missing:
        raise ValueError(f"Timeline is missing required columns: {missing}")

    for column in STRATEGIES.values():
        timeline[column] = as_bool(timeline[column])

    dataset_keys = ["Scenario", "Model", "Seed"]
    grouped = timeline.groupby(dataset_keys, sort=True)

    dataset_rows = []
    episode_rows = []

    total_datasets = grouped.ngroups
    print("=" * 72)
    print("SIGNOVA — STAGE 7D STRICT EPISODE-BASED EVALUATION")
    print("=" * 72)
    print(f"Dataset/model timelines: {total_datasets}")
    print("C0 episodes: stable false alarms")
    print("C1-C3: only new post-change episodes count as detections")
    print("Crossing episodes are preexisting warnings, not detections")
    print("C4 new post-change episodes: nuisance alerts")
    print()

    for index, ((scenario, model, seed), group) in enumerate(
        grouped, start=1
    ):
        print(
            f"[{index}/{total_datasets}] {scenario} | {model} | seed {seed}"
        )
        for strategy, alert_column in STRATEGIES.items():
            row, episodes = evaluate_one(
                group, model, scenario, int(seed), strategy, alert_column
            )
            dataset_rows.append(row)
            episode_rows.extend(episodes)

    dataset_results = pd.DataFrame(dataset_rows)
    episode_details = pd.DataFrame(episode_rows)

    # --------------------------------------------------------
    # COMBINED DETECTION INVARIANT
    # For C1-C3, Combined strict detection must equal OR of
    # Relationship and Performance strict detections.
    # --------------------------------------------------------

    invariant_rows = []
    for (scenario, model, seed), subset in dataset_results.groupby(
        ["Scenario", "Model", "Seed"], sort=True
    ):
        if scenario not in (
            "C1_gradual_weakening",
            "C2_disappearance",
            "C3_reversal",
        ):
            continue

        lookup = dict(zip(subset["Strategy"], subset["Detection"]))
        rel = bool(lookup["Relationship"])
        perf = bool(lookup["Performance"])
        combined = bool(lookup["Combined"])
        passed = combined == (rel or perf)

        invariant_rows.append({
            "Scenario": scenario,
            "Model": model,
            "Seed": int(seed),
            "Relationship_Detection": int(rel),
            "Performance_Detection": int(perf),
            "Combined_Detection": int(combined),
            "Invariant_Passed": passed,
        })

    invariant = pd.DataFrame(invariant_rows)
    all_invariants_passed = (
        bool(invariant["Invariant_Passed"].all())
        if not invariant.empty else False
    )

    scenario_summary = (
        dataset_results.groupby(
            ["Scenario", "Model", "Strategy"], as_index=False
        )
        .agg(
            Total_Episodes=("Total_Episodes", "mean"),
            Pre_Change_False_Alarm_Episodes=(
                "Pre_Change_False_Alarm_Episodes", "mean"
            ),
            Preexisting_At_Change_Episodes=(
                "Preexisting_At_Change_Episodes", "mean"
            ),
            New_Post_Change_Episodes=("New_Post_Change_Episodes", "mean"),
            Detection=("Detection", "mean"),
            Detection_Delay=("Detection_Delay", "mean"),
            Preexisting_Warning_Lead=("Preexisting_Warning_Lead", "mean"),
            Pre_Change_Monitored_Observations=(
                "Pre_Change_Monitored_Observations", "mean"
            ),
            Post_Change_Monitored_Observations=(
                "Post_Change_Monitored_Observations", "mean"
            ),
            Pre_Change_Alert_Observations=(
                "Pre_Change_Alert_Observations", "mean"
            ),
            Post_Change_Alert_Observations=(
                "Post_Change_Alert_Observations", "mean"
            ),
            False_Alarms_Per_1000_Pre_Change_Observations=(
                "False_Alarms_Per_1000_Pre_Change_Observations", "mean"
            ),
            Post_Change_Alert_Rate=("Post_Change_Alert_Rate", "mean"),
            Nuisance_New_Post_Change_Episodes=(
                "Nuisance_New_Post_Change_Episodes", "mean"
            ),
            Nuisance_Alerts_Per_1000_Post_Change_Observations=(
                "Nuisance_Alerts_Per_1000_Post_Change_Observations", "mean"
            ),
            Mean_Episode_Length=("Mean_Episode_Length", "mean"),
            Longest_Episode=("Longest_Episode", "mean"),
        )
    )

    # Create output only after all evaluation and invariants complete.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    dataset_results.to_csv(
        OUTPUT_DIR / "stage7D_strict_dataset_results.csv", index=False
    )
    scenario_summary.to_csv(
        OUTPUT_DIR / "stage7D_strict_scenario_summary.csv", index=False
    )
    episode_details.to_csv(
        OUTPUT_DIR / "stage7D_strict_episode_details.csv", index=False
    )
    invariant.to_csv(
        OUTPUT_DIR / "stage7D_combined_invariant.csv", index=False
    )

    config = [
        "SIGNOVA Stage 7D — Strict Episode-Based Evaluation",
        f"Input timeline: {TIMELINE_PATH}",
        "Episodes are consecutive true alert observations.",
        "C0: all episodes are stable false alarms.",
        "C1-C3: pre-change, crossing, and new post-change episodes are separated.",
        "Only new post-change episodes count as strict detections.",
        "Crossing episodes are reported as preexisting warnings, not detections.",
        "C4: new post-change episodes are nuisance alerts, not detections.",
        "Combined detection invariant: Combined = Relationship OR Performance.",
        "This evaluator does not modify Stage 7D experiment outputs.",
        "Interpret results as controlled single-primary-predictor benchmark results.",
    ]
    (OUTPUT_DIR / "stage7D_strict_evaluation_configuration.txt").write_text(
        "\n".join(config), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("STAGE 7D STRICT EVALUATION COMPLETE")
    print("=" * 72)
    print("\nSCENARIO SUMMARY")
    print(scenario_summary.to_string(index=False))
    print("\nCOMBINED DETECTION INVARIANT")
    print(invariant.to_string(index=False))
    print(f"\nAll invariant checks passed: {all_invariants_passed}")
    print("\nOutputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
