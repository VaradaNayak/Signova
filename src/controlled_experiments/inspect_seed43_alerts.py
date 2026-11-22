
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B" / "stage7B_detection_timeline.csv"
)

df = pd.read_csv(FILE)

scenarios = [
    "C1_gradual_weakening",
    "C2_disappearance",
    "C3_reversal",
]

alert_columns = [
    "Relationship_Alert",
    "Performance_Alert",
    "Combined_Alert",
]


def extract_episodes(group, column):
    active = group[
        group[column].fillna(False).astype(bool)
    ]["Observation"].astype(int).tolist()

    if not active:
        return []

    episodes = []
    start = previous = active[0]

    for obs in active[1:]:
        if obs != previous + 1:
            episodes.append((start, previous))
            start = obs

        previous = obs

    episodes.append((start, previous))
    return episodes


for scenario in scenarios:
    group = df[
        (df["Scenario"] == scenario)
        & (df["Seed"] == 43)
    ].sort_values("Observation")

    cp = int(group["Ground_Truth_Change_Point"].iloc[0])

    print("\n" + "=" * 65)
    print(scenario, "| Change point:", cp)

    for column in alert_columns:
        episodes = extract_episodes(group, column)

        print(f"\n{column}")

        if not episodes:
            print("No episodes")
            continue

        for i, (start, end) in enumerate(episodes, start=1):
            classification = (
                "PRE-CHANGE"
                if end < cp
                else "CROSSES CHANGE"
                if start < cp <= end
                else "POST-CHANGE"
            )

            print(
                f"Episode {i}: {start} - {end} "
                f"| Length: {end - start + 1} "
                f"| {classification}"
            )
