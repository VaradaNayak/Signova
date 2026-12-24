
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

BASELINE_FILE = (
    ROOT / "results" / "controlled_experiments"
    / "stage7D_strict_evaluation_v2"
    / "stage7D_v2_strict_episode_details.csv"
)

CARM_FILE = (
    ROOT / "results" / "controlled_experiments"
    / "stage7D_carm_hac"
    / "carm_hac_detection_timeline.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "controlled_experiments"
    / "stage7D_carm_comparison"
)

STRATEGIES = {
    "Relationship": "Relationship_Alert",
    "Performance": "Performance_Alert",
    "Combined": "Combined_Alert",
}


def extract_carm_episodes(timeline):
    rows = []

    keys = ["Scenario", "Model", "Seed"]

    for (scenario, model, seed), group in timeline.groupby(keys):
        group = group.sort_values("Observation").reset_index(drop=True)

        change_point = int(group["Ground_Truth_Change_Point"].iloc[0])

        for strategy, column in STRATEGIES.items():
            active = group[column].astype(bool).to_numpy()
            observations = group["Observation"].to_numpy()

            starts = []
            ends = []

            start = None

            for i, value in enumerate(active):
                if value and start is None:
                    start = i

                if start is not None and (
                    not value or i == len(active) - 1
                ):
                    end = i - 1 if not value else i
                    starts.append(int(observations[start]))
                    ends.append(int(observations[end]))
                    start = None

            for number, (episode_start, episode_end) in enumerate(
                zip(starts, ends), start=1
            ):
                if change_point < 0:
                    episode_class = "stable_false_alarm"
                elif episode_end < change_point:
                    episode_class = "pre_change_false_alarm"
                elif episode_start < change_point <= episode_end:
                    episode_class = "crossing_preexisting"
                elif scenario == "C4_nuisance_variation":
                    episode_class = "nuisance_post_change"
                else:
                    episode_class = "detected_post_change"

                rows.append({
                    "Scenario": scenario,
                    "Model": model,
                    "Seed": seed,
                    "Strategy": strategy,
                    "Episode_Number": number,
                    "Start_Observation": episode_start,
                    "End_Observation": episode_end,
                    "Duration_Observations":
                        episode_end - episode_start + 1,
                    "Change_Point": change_point,
                    "Episode_Class": episode_class,
                })

    return pd.DataFrame(rows)


def main():
    if not BASELINE_FILE.exists():
        raise FileNotFoundError(BASELINE_FILE)

    if not CARM_FILE.exists():
        raise FileNotFoundError(CARM_FILE)

    baseline = pd.read_csv(BASELINE_FILE)
    timeline = pd.read_csv(CARM_FILE)

    print("Original episode classes:")# Normalize baseline labels to match CARM terminology.
    baseline["Episode_Class"] = baseline.apply(
    lambda row: (
        "detected_post_change"
        if row["Scenario"] in [
            "C1_gradual_weakening",
            "C2_disappearance",
            "C3_reversal"
        ] and row["Episode_Class"] == "new_post_change"
        else "nuisance_post_change"
        if row["Scenario"] == "C4_nuisance_variation"
        and row["Episode_Class"] == "new_post_change"
        else row["Episode_Class"]
    ),
    axis=1
)
    print(baseline["Episode_Class"].value_counts().to_string())


    baseline_counts = (
        baseline.groupby(
            ["Scenario", "Model", "Seed", "Strategy", "Episode_Class"]
        )
        .size()
        .reset_index(name="Baseline_Episodes")
    )

    carm_episodes = extract_carm_episodes(timeline)

    carm_counts = (
        carm_episodes.groupby(
            ["Scenario", "Model", "Seed", "Strategy", "Episode_Class"]
        )
        .size()
        .reset_index(name="CARM_Episodes")
    )

    comparison = baseline_counts.merge(
        carm_counts,
        on=[
            "Scenario", "Model", "Seed",
            "Strategy", "Episode_Class"
        ],
        how="outer"
    ).fillna(0)

    comparison["Baseline_Episodes"] = (
        comparison["Baseline_Episodes"].astype(int)
    )
    comparison["CARM_Episodes"] = (
        comparison["CARM_Episodes"].astype(int)
    )

    comparison["Episode_Change"] = (
        comparison["CARM_Episodes"]
        - comparison["Baseline_Episodes"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline_counts.to_csv(
        OUTPUT_DIR / "baseline_episode_counts.csv", index=False
    )
    carm_episodes.to_csv(
        OUTPUT_DIR / "carm_episode_details.csv", index=False
    )
    comparison.to_csv(
        OUTPUT_DIR / "baseline_vs_carm_episodes.csv", index=False
    )

    scenario_summary = (
        comparison.groupby(
            ["Scenario", "Strategy", "Episode_Class"],
            as_index=False
        )
        .agg(
            Baseline_Episodes=("Baseline_Episodes", "sum"),
            CARM_Episodes=("CARM_Episodes", "sum"),
            Episode_Change=("Episode_Change", "sum"),
        )
    )

    scenario_summary.to_csv(
        OUTPUT_DIR / "scenario_episode_comparison.csv",
        index=False
    )

    print("\nSCENARIO-LEVEL EPISODE COMPARISON")
    print(scenario_summary.to_string(index=False))

    print("\nCARM EPISODE CLASS COUNTS")
    print(
        carm_episodes.groupby(
            ["Scenario", "Strategy", "Episode_Class"]
        ).size().to_string()
    )

    print("\nSaved comparison files to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
