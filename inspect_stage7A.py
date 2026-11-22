
from pathlib import Path
import pandas as pd

folder = Path("results/controlled_experiments/stage7A_v3")

for file in sorted(folder.glob("*.csv")):
    df = pd.read_csv(file)

    print("\nFILE:", file.name)
    print("Rows:", len(df))
    print("Scenario:", df["Scenario"].iloc[0])
    print("Seed:", df["Seed"].iloc[0])
    print("Coefficients:", sorted(df["Ground_Truth_Coefficient"].unique()))
    print("Change points:", sorted(df["Ground_Truth_Change_Point"].unique()))
    print("Changed rows:", int(df["Ground_Truth_Change"].sum()))
