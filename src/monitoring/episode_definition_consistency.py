from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/research/research_performance_results.csv"
OUT = ROOT / "results/research"
DATE = "Performance_Error_Available_Date"
LABEL = "PERFORMANCE DEGRADATION"

def main():
    if not SRC.exists():
        raise FileNotFoundError(SRC)
    d = pd.read_csv(SRC)
    required = {DATE, "Performance_Warning"}
    if not required.issubset(d.columns):
        raise ValueError(f"Missing columns: {sorted(required-set(d.columns))}")
    d[DATE] = pd.to_datetime(d[DATE], errors="coerce")
    d = d.dropna(subset=[DATE]).sort_values(DATE).reset_index(drop=True)
    if d[DATE].duplicated().any():
        raise ValueError("Duplicate performance-availability dates found.")
    d["warning"] = d["Performance_Warning"].astype(str).str.upper().str.strip().eq(LABEL)
    w = d[d.warning].copy()
    rules = {"consecutive_rows": None, "calendar_gap_5d": 5,
             "calendar_gap_10d": 10, "calendar_gap_21d": 21}
    summaries, details = [], []
    for name, gap_limit in rules.items():
        groups, current = [], []
        prev_pos, prev_date = None, None
        for pos, row in w.iterrows():
            date = row[DATE]
            split = bool(current) and (
                (pos != prev_pos + 1) if gap_limit is None
                else (date - prev_date).days > gap_limit
            )
            if split:
                groups.append(current)
                current = []
            current.append(row)
            prev_pos, prev_date = pos, date
        if current:
            groups.append(current)
        durations = []
        for n, group in enumerate(groups, 1):
            dates = [x[DATE] for x in group]
            duration = (max(dates)-min(dates)).days + 1
            durations.append(duration)
            details.append({
                "Definition": name, "Episode_Number": n,
                "Start_Date": min(dates), "End_Date": max(dates),
                "Duration_Calendar_Days": duration,
                "Warning_Observations": len(group)
            })
        summaries.append({
            "Definition": name, "Maximum_Gap_Days": gap_limit,
            "Episode_Count": len(groups), "Warning_Observations": len(w),
            "Mean_Duration_Days": round(sum(durations)/len(durations), 2) if durations else 0,
            "Median_Duration_Days": round(float(pd.Series(durations).median()), 2) if durations else 0,
            "Longest_Duration_Days": max(durations) if durations else 0
        })
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(summaries)
    s.to_csv(OUT/"episode_definition_comparison.csv", index=False)
    pd.DataFrame(details).to_csv(OUT/"episode_definition_details.csv", index=False)
    (OUT/"episode_definition_notes.txt").write_text(
        "Primary date: Performance_Error_Available_Date (target-maturity date).\\n"
        "Compare all grouping rules before selecting one. Do not select a rule "
        "because it produces the best warning score; predeclare and apply it "
        "consistently in all downstream analyses.\\n\\n"+s.to_string(index=False),
        encoding="utf-8")
    print(s.to_string(index=False))
    print("Saved episode_definition_comparison.csv, episode_definition_details.csv and episode_definition_notes.txt")

if __name__ == "__main__":
    main()
