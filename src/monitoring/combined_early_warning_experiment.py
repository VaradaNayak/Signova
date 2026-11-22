from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/"results/research"
MARKET=ROOT/"data/expanded_processed/AAPL_features.csv"
REL=R/"rolling_relationship_results.csv"
PERF=R/"research_performance_results.csv"
HORIZON=63
MIN_HISTORY=252
PERF_DATE="Performance_Error_Available_Date"
REL_DATE="Signal_Available_Date"
LABEL="PERFORMANCE DEGRADATION"

def need(p):
    if not p.exists(): raise FileNotFoundError(p)

def relationship_alerts(rel):
    if not {REL_DATE,"Warning"}.issubset(rel.columns):
        raise ValueError("Relationship CSV needs Signal_Available_Date and Warning.")
    x=rel.copy()
    x[REL_DATE]=pd.to_datetime(x[REL_DATE],errors="coerce")
    flag=x.Warning.astype(str).str.upper().str.contains("SHIFT|WARNING|TRUE|1",regex=True)
    x=x[flag & x[REL_DATE].notna()].copy()
    x=x.rename(columns={REL_DATE:"Alert_Date"})
    x["Signal_Type"]="Relationship_Shift"
    x["Signal_Detail"]=x["Feature"].astype(str) if "Feature" in x else "Relationship shift"
    return x[["Alert_Date","Signal_Type","Signal_Detail"]]

def volatility_onsets(market):
    x=market[["Date","Volatility_10"]].copy().sort_values("Date").reset_index(drop=True)
    # At date t, quantiles are calculated only from observations strictly before t.
    x["q67"]=x.Volatility_10.expanding(min_periods=MIN_HISTORY).quantile(2/3).shift(1)
    x["high"]=x.Volatility_10.gt(x.q67) & x.q67.notna()
    onset=x.high & ~x.high.shift(1,fill_value=False)
    a=x.loc[onset,["Date"]].rename(columns={"Date":"Alert_Date"})
    a["Signal_Type"]="High_Volatility_Onset"
    a["Signal_Detail"]="Volatility crossed expanding prior-history 67th percentile"
    return a

def performance_events(perf):
    p=perf.copy()
    p[PERF_DATE]=pd.to_datetime(p[PERF_DATE],errors="coerce")
    p=p.dropna(subset=[PERF_DATE]).sort_values(PERF_DATE).reset_index(drop=True)
    p["warn"]=p.Performance_Warning.astype(str).str.upper().str.strip().eq(LABEL)
    groups=[]; current=[]
    for _,row in p.iterrows():
        if row.warn: current.append(row[PERF_DATE])
        elif current: groups.append(current); current=[]
    if current: groups.append(current)
    return [{"Event_Start":min(g),"Event_End":max(g),"Warning_Rows":len(g)} for g in groups]

def match(alerts,events):
    used=set(); rows=[]
    for _,a in alerts.sort_values("Alert_Date").iterrows():
        candidates=[(i,e) for i,e in enumerate(events) if i not in used and
                    pd.Timedelta(0)<=e["Event_Start"]-a.Alert_Date<=pd.Timedelta(days=HORIZON)]
        if candidates:
            i,e=candidates[0]; used.add(i)
            rows.append({"Alert_Date":a.Alert_Date,"Signal_Type":a.Signal_Type,
                "Signal_Detail":a.Signal_Detail,"Matched":True,
                "Matched_Event_Start":e["Event_Start"],
                "Lead_Days":(e["Event_Start"]-a.Alert_Date).days})
        else:
            rows.append({"Alert_Date":a.Alert_Date,"Signal_Type":a.Signal_Type,
                "Signal_Detail":a.Signal_Detail,"Matched":False,
                "Matched_Event_Start":pd.NaT,"Lead_Days":np.nan})
    return pd.DataFrame(rows),used

def main():
    for p in [MARKET,REL,PERF]: need(p)
    market=pd.read_csv(MARKET,parse_dates=["Date"])
    rel=pd.read_csv(REL); perf=pd.read_csv(PERF)
    if not {PERF_DATE,"Performance_Warning"}.issubset(perf.columns):
        raise ValueError("Performance CSV missing required columns.")
    r=relationship_alerts(rel)
    v=volatility_onsets(market)
    c=pd.concat([r,v],ignore_index=True).sort_values("Alert_Date").reset_index(drop=True)
    events=performance_events(perf)
    if not events: raise RuntimeError("No performance degradation events found.")
    strategies={"Relationship_Only":r,"Volatility_Onset_Only":v,"Combined_Union":c}
    summaries=[]; match_frames=[]
    for name,a in strategies.items():
        m,used=match(a,events)
        m.insert(0,"Strategy",name); match_frames.append(m)
        hit=int(m.Matched.sum()) if len(m) else 0
        lead=m.loc[m.Matched,"Lead_Days"] if len(m) else pd.Series(dtype=float)
        summaries.append({"Strategy":name,"Alerts":len(a),"Matched_Alerts":hit,
            "Unmatched_Alerts":len(a)-hit,"Alert_Precision":hit/len(a) if len(a) else 0,
            "Events_Detected":len(used),"Total_Events":len(events),
            "Event_Coverage":len(used)/len(events),
            "Mean_Lead_Days":lead.mean() if len(lead) else np.nan,
            "Forward_Horizon_Days":HORIZON})
    R.mkdir(parents=True,exist_ok=True)
    c.to_csv(R/"combined_warning_alerts.csv",index=False)
    pd.concat(match_frames,ignore_index=True).to_csv(R/"combined_warning_event_matches.csv",index=False)
    s=pd.DataFrame(summaries); s.to_csv(R/"combined_warning_summary.csv",index=False)
    print(f"Performance events (contiguous warning runs): {len(events)}")
    print(s.to_string(index=False))
    print("Saved combined_warning_alerts.csv, combined_warning_event_matches.csv and combined_warning_summary.csv")
    print("Interpretation caution: exploratory one-to-one matching, not proof of causality or forecasting skill.")

if __name__=="__main__": main()
