from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "results/research/research_performance_results.csv"
OUTPUT_DIR = ROOT / "results/research"


def main():
    df = pd.read_csv(INPUT_FILE)

    df["Performance_Error_Available_Date"] = pd.to_datetime(
        df["Performance_Error_Available_Date"]
    )

    df = df.sort_values(
        "Performance_Error_Available_Date"
    ).reset_index(drop=True)

    df["Is_Warning"] = (
        df["Performance_Warning"]
        .astype(str)
        .str.contains("PERFORMANCE DEGRADATION", case=False, na=False)
    )

    df["Year"] = df["Performance_Error_Available_Date"].dt.year

    # Group consecutive warning observations into episodes.
    positions = df.index[df["Is_Warning"]].tolist()

    episodes = []
    current = []

    for position in positions:
        if not current or position == current[-1] + 1:
            current.append(position)
        else:
            episodes.append(current)
            current = [position]

    if current:
        episodes.append(current)

    event_rows = []

    for event_id, group in enumerate(episodes, start=1):
        start = df.loc[group[0], "Performance_Error_Available_Date"]
        end = df.loc[group[-1], "Performance_Error_Available_Date"]

        event_rows.append({
            "Event_ID": event_id,
            "Start_Date": start,
            "End_Date": end,
            "Warning_Observations": len(group),
            "Duration_Calendar_Days": (end - start).days + 1,
            "Mean_Rolling_MAE": df.loc[group, "Rolling_MAE"].mean(),
            "Maximum_Rolling_MAE": df.loc[group, "Rolling_MAE"].max(),
            "Threshold": df.loc[group, "Performance_Threshold"].mean()
        })

    events = pd.DataFrame(event_rows)

    yearly = (
        df.groupby("Year")
        .agg(
            Total_Observations=("Is_Warning", "size"),
            Warning_Observations=("Is_Warning", "sum"),
            Mean_Rolling_MAE=("Rolling_MAE", "mean"),
            Maximum_Rolling_MAE=("Rolling_MAE", "max")
        )
        .reset_index()
    )

    yearly["Warning_Rate"] = (
        yearly["Warning_Observations"]
        / yearly["Total_Observations"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    events_path = OUTPUT_DIR / "performance_degradation_episodes.csv"
    yearly_path = OUTPUT_DIR / "performance_degradation_yearly.csv"

    events.to_csv(events_path, index=False)
    yearly.to_csv(yearly_path, index=False)

    print("\nPERFORMANCE DEGRADATION SUMMARY")
    print("------------------------------")
    print("Total observations:", len(df))
    print("Warning observations:", int(df["Is_Warning"].sum()))
    print("Warning episodes:", len(events))

    if not events.empty:
        print("\nEPISODE DETAILS")
        print(events.to_string(index=False))

    print("\nYEARLY ANALYSIS")
    print(yearly.to_string(index=False))

    print("\nSaved:")
    print(events_path)
    print(yearly_path)


if __name__ == "__main__":
    main()