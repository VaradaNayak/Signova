from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/expanded_processed/AAPL_features.csv"
OUT = ROOT / "results/research"
FEATURES = ["Daily_Return","Momentum_5","Volatility_10","Price_to_MA10","Volume_Change"]
TARGET = "Future_Return_5"
INITIAL_TRAIN, TEST_SIZE, PURGE, ALPHA = 1000, 252, 5, 10.0

def score(y, p):
    return {"MAE": mean_absolute_error(y,p),
            "RMSE": mean_squared_error(y,p)**0.5,
            "R2": r2_score(y,p) if len(y)>1 else np.nan, "N":len(y)}

def main():
    if not DATA.exists(): raise FileNotFoundError(DATA)
    d = pd.read_csv(DATA, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    need = set(FEATURES+[TARGET,"Date"])
    if not need.issubset(d.columns): raise ValueError(f"Missing columns: {sorted(need-set(d.columns))}")
    if d[FEATURES+[TARGET]].isna().any().any(): raise ValueError("Missing values in model columns.")
    if d.Date.duplicated().any(): raise ValueError("Duplicate dates.")
    predictions, fold_metrics = [], []
    fold, start = 0, INITIAL_TRAIN + PURGE
    while start < len(d):
        fold += 1
        train = d.iloc[:start-PURGE]
        test = d.iloc[start:min(start+TEST_SIZE,len(d))]
        if len(test)==0: break
        model = Pipeline([("scale",StandardScaler()),("ridge",Ridge(alpha=ALPHA))])
        model.fit(train[FEATURES],train[TARGET])
        ridge = model.predict(test[FEATURES])
        mean = np.full(len(test),train[TARGET].mean())
        q1,q2 = train.Volatility_10.quantile([1/3,2/3])
        regime = np.where(test.Volatility_10<=q1,"Low",
                  np.where(test.Volatility_10<=q2,"Medium","High"))
        switch = np.where(regime=="High",mean,ridge)
        for j,(_,r) in enumerate(test.iterrows()):
            predictions.append({"Fold":fold,"Date":r.Date,"Actual_Return":r[TARGET],
                "Regime":regime[j],"Volatility_10":r.Volatility_10,
                "Ridge_Prediction":ridge[j],"Mean_Benchmark_Prediction":mean[j],
                "Switch_Prediction":switch[j],"Train_End_Date":train.Date.iloc[-1],
                "Low_Cutoff":q1,"High_Cutoff":q2})
        for reg in ["Low","Medium","High"]:
            mask=regime==reg
            if not mask.any(): continue
            for name,pred in [("Ridge",ridge),("Mean_Benchmark",mean),("Volatility_Aware_Switch",switch)]:
                fold_metrics.append({"Fold":fold,"Regime":reg,"Model":name,**score(test[TARGET].to_numpy()[mask],pred[mask])})
        print(f"Completed fold {fold}: {test.Date.iloc[0].date()} to {test.Date.iloc[-1].date()}")
        start += TEST_SIZE
    p=pd.DataFrame(predictions)
    if p.empty: raise RuntimeError("No out-of-sample predictions generated.")
    summary=[]
    for reg in ["Low","Medium","High"]:
        g=p[p.Regime==reg]
        for name,col in [("Ridge","Ridge_Prediction"),("Mean_Benchmark","Mean_Benchmark_Prediction"),("Volatility_Aware_Switch","Switch_Prediction")]:
            if len(g): summary.append({"Regime":reg,"Model":name,**score(g.Actual_Return,g[col])})
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summary).to_csv(OUT/"volatility_regime_model_comparison.csv",index=False)
    pd.DataFrame(fold_metrics).to_csv(OUT/"volatility_regime_model_fold_metrics.csv",index=False)
    p.to_csv(OUT/"volatility_regime_model_predictions.csv",index=False)
    print("\\nAggregate performance by regime:")
    print(pd.DataFrame(summary).to_string(index=False))
    print("Saved regime comparison, fold metrics and prediction-level CSVs.")

if __name__=="__main__": main()
