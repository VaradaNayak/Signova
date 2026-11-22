from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "results/research/rolling_relationship_results.csv"
OUTPUT_DIR = ROOT / "results/research"

THRESHOLD = 0.20


def main():
    df = pd.read_csv(INPUT_FILE)

    df["Window_End"] = pd.to_datetime(df["Window_End"])
    df["Signal_Available_Date"] = pd.to_datetime(
        df["Signal_Available_Date"]
    )

    df["Absolute_Change"] = pd.to_numeric(
        df["Absolute_Change"], errors="coerce"
    )

    df["Is_Warning"] = (
        df["Absolute_Change"] >= THRESHOLD
    )

    df = df.sort_values(
        ["Feature", "Window_End"]
    ).reset_index(drop=True)

    results = []

    for feature, group in df.groupby("Feature"):
        group = group.copy().reset_index(drop=True)

        positions = group.index[group["Is_Warning"]].tolist()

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

        warning_rows = group[group["Is_Warning"]]

        results.append({
            "Feature": feature,
            "Monitoring_Windows": len(group),
            "Warning_Windows": len(warning_rows),
            "Warning_Rate": (
                len(warning_rows) / len(group) if len(group) else 0
            ),
            "Warning_Episodes": len(episodes),
            "Longest_Consecutive_Warning_Windows": (
                max(map(len, episodes)) if episodes else 0
            ),
            "Mean_Absolute_Correlation_Change": (
                warning_rows["Absolute_Change"].mean()
                if not warning_rows.empty else None
            )
        })

    result_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "relationship_warning_stability.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    print("\nRELATIONSHIP WARNING STABILITY")
    print("------------------------------")
    print(result_df.to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()