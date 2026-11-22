
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B" / "stage7B_detection_timeline.csv"
)

OUTPUT = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B" / "stage7B_episode_audit.csv"
)

STRATEGIES = {
    "Relationship_Only": "Relationship_Alert",
    "Performance_Only": "Performance_Alert",
    "Combined": "Combined_Alert",
}


def extract_episodes(group, alert_column):

    group = group.sort_values("Observation").reset_index(drop=True)

    flags = (
        group[alert_column]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
        .to_numpy()
    )

    starts = np.where(flags & ~np.r_[False, flags[:-1]])[0]
    ends = np.where(flags & ~np.r_[flags[1:], False])[0]

    episodes = []

    for start, end in zip(starts, ends):

        episodes.append({
            "Episode_Start": int(group.loc[start, "Observation"]),
            "Episode_End": int(group.loc[end, "Observation"]),
            "Duration_Observations": int(end - start + 1),
        })

    return episodes


def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT)

    required = [
        "Scenario",
        "Seed",
        "Observation",
        "Ground_Truth_Change_Point",
        *STRATEGIES.values(),
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    dataset_rows = []
    episode_rows = []

    for (scenario, seed), group in df.groupby(
        ["Scenario", "Seed"]
    ):

        group = group.sort_values("Observation").reset_index(drop=True)

        change_point = int(
            group["Ground_Truth_Change_Point"].iloc[0]
        )

        for strategy, column in STRATEGIES.items():

            episodes = extract_episodes(group, column)

            pre = []
            post = []

            for episode in episodes:

                episode["Scenario"] = scenario
                episode["Seed"] = int(seed)
                episode["Strategy"] = strategy

                if change_point < 0:
                    episode["Period"] = "Stable"
                    pre.append(episode)

                elif episode["Episode_Start"] < change_point:
                    episode["Period"] = "Before_Change"
                    pre.append(episode)

                else:
                    episode["Period"] = (
                        "After_Change"
                    )
                    post.append(episode)

                episode_rows.append(episode)

            if change_point < 0:
                stable_observations = len(group)
                pre_observations = len(group)
                post_observations = 0
                false_episodes = len(pre)
                nuisance_episodes = 0
                first_detection = None

            else:
                pre_observations = int(
                    (group["Observation"] < change_point).sum()
                )

                post_observations = int(
                    (group["Observation"] >= change_point).sum()
                )

                stable_observations = pre_observations

                false_episodes = len(pre)

                nuisance_episodes = (
                    len(post) if scenario == "C4_nuisance_variation"
                    else 0
                )

                first_detection = (
                    post[0]["Episode_Start"]
                    if post else None
                )

            detection_delay = (
                first_detection - change_point
                if first_detection is not None
                and change_point >= 0
                else np.nan
            )

            dataset_rows.append({

                "Scenario": scenario,
                "Seed": int(seed),
                "Strategy": strategy,

                "Total_Episodes": len(episodes),

                "Before_Change_Episodes": len(pre),
                "After_Change_Episodes": len(post),

                "False_Alarm_Episodes": false_episodes,

                "False_Alarm_Episodes_Per_1000_Stable_Observations": (
                    false_episodes / stable_observations * 1000
                    if stable_observations else np.nan
                ),

                "C4_Nuisance_Episodes": nuisance_episodes,

                "C4_Nuisance_Episodes_Per_1000_Post_Change_Observations": (
                    nuisance_episodes / post_observations * 1000
                    if scenario == "C4_nuisance_variation"
                    and post_observations else np.nan
                ),

                "Detected": first_detection is not None,

                "First_Detection_Observation": first_detection,

                "Detection_Delay_Observations": detection_delay,

            })

    results = pd.DataFrame(dataset_rows)
    episodes = pd.DataFrame(episode_rows)

    results.to_csv(OUTPUT, index=False)

    if not episodes.empty:
        episodes.to_csv(
            OUTPUT.with_name("stage7B_episode_details.csv"),
            index=False
        )

    summary = (
        results.groupby(
            ["Scenario", "Strategy"],
            as_index=False
        )
        .agg(
            Dataset_Count=("Seed", "count"),
            Mean_Total_Episodes=("Total_Episodes", "mean"),
            Mean_False_Alarm_Episodes=(
                "False_Alarm_Episodes", "mean"
            ),
            Mean_False_Alarm_Rate=(
                "False_Alarm_Episodes_Per_1000_Stable_Observations",
                "mean"
            ),
            Detection_Rate=("Detected", "mean"),
            Mean_Detection_Delay=(
                "Detection_Delay_Observations", "mean"
            ),
            Mean_C4_Nuisance_Episodes=(
                "C4_Nuisance_Episodes", "mean"
            ),
            Mean_C4_Nuisance_Rate=(
                "C4_Nuisance_Episodes_Per_1000_Post_Change_Observations",
                "mean"
            ),
        )
    )

    print("\nSTAGE 7B — EPISODE-BASED AUDIT")
    print("=" * 90)
    print(summary.to_string(index=False))

    print("\nDetailed dataset results:")
    print(results.to_string(index=False))

    print(f"\nSaved: {OUTPUT}")
    print(
        "Saved: "
        + str(OUTPUT.with_name("stage7B_episode_details.csv"))
    )


if __name__ == "__main__":
    main()
