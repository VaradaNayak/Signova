import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import HTTPException
from pydantic import ValidationError

from backend import experiments as experiment_api
from backend.main import baseline, dashboard, performance, predictions, relationships
from backend.research_api import (
    datasets,
    episodes,
    evaluations,
    false_alarms,
    model_comparison,
    models,
    monitoring,
    scenarios,
    scenario_results,
)


class LegacyContractTests(unittest.TestCase):
    def test_existing_route_shapes_remain_available(self):
        expected = {
            dashboard: {"ticker", "companyName", "dataset", "modelId", "overallStatus", "warningCount", "latestPrediction", "mae", "rmse", "r2", "predictors", "activity", "updatedAt"},
            relationships: {"ticker", "period", "predictors", "updatedAt"},
            performance: {"mae", "rmse", "r2", "maeHistory", "rmseHistory", "r2History", "actual", "predicted", "evaluationSummary", "degradationIndicator"},
            predictions: {"ticker", "modelId", "predictionDate", "horizon", "predictedReturn", "algorithm", "features", "target", "history", "actual", "predicted"},
            baseline: {"evaluationPeriod", "sampleCount", "models"},
        }
        for endpoint, keys in expected.items():
            with self.subTest(endpoint=endpoint.__name__):
                self.assertTrue(keys.issubset(endpoint().keys()))

    def test_dashboard_adds_research_and_false_alarm_summaries(self):
        response = dashboard()
        self.assertEqual(response["availableModels"], ["Ridge", "Random_Forest", "Gradient_Boosting"])
        self.assertEqual(len(response["availableScenarios"]), 5)
        self.assertEqual(response["controlledDatasetCount"], 25)
        self.assertEqual(response["researchSummaryCount"], 45)
        self.assertGreaterEqual(response["detectionSummaryCount"], 0)
        self.assertEqual(response["falseAlarmSummaryCount"], 90)
        self.assertGreaterEqual(response["preChangeFalseAlarmEpisodeCount"], 0)
        self.assertGreaterEqual(response["nuisanceEpisodeCount"], 0)


class ResearchApiTests(unittest.TestCase):
    def test_catalogs_reflect_controlled_artifacts(self):
        model_catalog = models()
        self.assertEqual({item["id"] for item in model_catalog["models"]}, {"Ridge", "Random_Forest", "Gradient_Boosting"})
        scenario_catalog = scenarios()["scenarios"]
        self.assertEqual({item["id"] for item in scenario_catalog}, {"C0", "C1", "C2", "C3", "C4"})
        dataset_catalog = datasets(scenario=None, seed=None)
        self.assertEqual(dataset_catalog["total"], 25)
        self.assertEqual({item["seed"] for item in dataset_catalog["datasets"]}, {42, 43, 44, 45, 46})
        self.assertTrue(all(item["changePoint"] is None for item in dataset_catalog["datasets"] if item["scenario"] == "C0"))

    def test_model_metrics_and_strict_evaluations_are_filterable(self):
        metric_page = model_comparison(scenario="C3", model="Ridge", limit=100, offset=0)
        self.assertEqual(metric_page["total"], 5)
        self.assertIn("Evaluation_MAE", metric_page["items"][0])
        evaluation_page = evaluations(scenario="C1", model="Ridge", strategy="Combined", limit=100, offset=0)
        self.assertEqual(evaluation_page["total"], 5)
        self.assertIn("Detection_Delay", evaluation_page["items"][0])
        summary_page = scenario_results(scenario="C4", model="Gradient_Boosting", strategy="Combined", limit=100, offset=0)
        self.assertEqual(summary_page["total"], 1)

    def test_episode_false_alarm_and_monitoring_data(self):
        episode_page = episodes(scenario="C0", model="Ridge", strategy=None, limit=100, offset=0)
        self.assertGreater(episode_page["total"], 0)
        false_alarm_page = false_alarms(scenario=None, model="Ridge", strategy="Combined", limit=100, offset=0)
        self.assertEqual({item["Scenario"] for item in false_alarm_page["items"]}, {"C0_stable", "C4_nuisance_variation"})
        timeline_page = monitoring(scenario="C2", seed=42, model="Ridge", strategy="Combined", limit=20, offset=0)
        self.assertEqual(timeline_page["returned"], 20)
        self.assertTrue(all(item["Selected_Strategy"] == "Combined" for item in timeline_page["items"]))
        self.assertIn("Selected_Alert", timeline_page["items"][0])
        self.assertIsNotNone(timeline_page["monitoring"]["relationshipThreshold"])
        self.assertIsNotNone(timeline_page["monitoring"]["performanceThreshold"])

    def test_invalid_filters_return_http_422(self):
        with self.assertRaises(HTTPException) as bad_scenario:
            evaluations(scenario="C9", model=None, strategy=None, limit=100, offset=0)
        self.assertEqual(bad_scenario.exception.status_code, 422)
        with self.assertRaises(HTTPException) as wrong_false_alarm_scenario:
            false_alarms(scenario="C1", model=None, strategy=None, limit=100, offset=0)
        self.assertEqual(wrong_false_alarm_scenario.exception.status_code, 422)

    def test_experiment_executes_real_runner_and_persists_reopenable_history(self):
        original_path = experiment_api.DB_PATH
        with TemporaryDirectory() as temp_dir:
            experiment_api.DB_PATH = Path(temp_dir) / "history.sqlite3"
            try:
                request = experiment_api.ExperimentRequest(
                    model="Ridge", scenario="C0", seed=42, strategy="Combined", idempotencyKey="test-c0-ridge"
                )
                completed = experiment_api.create_experiment(request)
                self.assertEqual(completed["status"], "completed")
                self.assertGreater(len(completed["result"]["monitoring"]), 0)
                self.assertIsNotNone(completed["result"]["predictionMetrics"]["Evaluation_MAE"])
                repeated = experiment_api.create_experiment(request)
                self.assertEqual(repeated["experimentId"], completed["experimentId"])
                self.assertEqual(experiment_api.get_experiment(completed["experimentId"])["status"], "completed")
                history = experiment_api.list_experiments(model="Ridge", scenario="C0", status="completed", limit=10, offset=0)
                self.assertEqual(history["total"], 1)
            finally:
                experiment_api.DB_PATH = original_path

    def test_experiment_request_rejects_unknown_options(self):
        with self.assertRaises(ValidationError):
            experiment_api.ExperimentRequest(model="XGBoost", scenario="C9", seed=100, strategy="Everything")


if __name__ == "__main__":
    unittest.main()
