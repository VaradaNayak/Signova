SIGNOVA — EXPERIMENT 25
Early-Warning Matching and Persistence Robustness

Copy src\monitoring\experiment_25_matching_persistence_robustness.py into the same
folder in your SIGNOVA project.

Run from C:\Users\varna\Signova with .venv active:
python src\monitoring\experiment_25_matching_persistence_robustness.py

Optional:
python src\monitoring\experiment_25_matching_persistence_robustness.py --split-date 2023-08-28 --horizon 63 --min-lead 1

Inputs:
- data\expanded_processed\AAPL_features.csv
- results\research\research_performance_results.csv

Outputs are written to results\research\experiment_25\:
- experiment_25_summary.csv
- experiment_25_alert_classification.csv
- experiment_25_raw_test_alerts.csv
- experiment_25_cooldown_alerts.csv

Method:
- Test period starts 2023-08-28; only test-period alerts and events are evaluated.
- P80, P85 and P90 thresholds are compared. P85 remains the previously selected candidate;
  P80/P90 are sensitivity comparisons, not re-selection on the test period.
- Volatility thresholds use an expanding percentile of prior observations only (shift(1));
  a minimum of 252 prior observations is required.
- One alert is generated at the start of each high-volatility episode.
- A minimum of one calendar day of lead is required. Same-day detections do not qualify.
- Cooldowns of 0, 7, 14 and 21 calendar days keep the first alert and suppress subsequent
  alerts within the cooldown period.
- The first eligible alert for an event is a primary detection. Further eligible alerts
  for that same event are redundant. Alerts without a future event in the horizon are
  false alerts under this operational definition.
- Event episodes use consecutive Performance_Warning observations and
  Performance_Error_Available_Date.
- This is a diagnostic robustness analysis on the previously used test period, not a
  fresh independent test. Do not tune P85 from these test-period results.
