package com.signova.app.network

object ApiConstants {
    // Configure the backend once here (or via build configuration for deployment).
    const val BASE_URL = "http://10.0.2.2:5000/"
    const val REFRESH_INTERVAL_MS = 60_000L
    const val DASHBOARD = "api/dashboard"
    const val RELATIONSHIPS = "api/relationships"
    const val PERFORMANCE = "api/performance"
    const val PREDICTIONS = "api/predictions"
    const val BASELINE = "api/baseline"
    const val RESEARCH_MODELS = "api/research/models"
    const val RESEARCH_SCENARIOS = "api/research/scenarios"
    const val RESEARCH_DATASETS = "api/research/datasets"
    const val RESEARCH_MODEL_COMPARISON = "api/research/model-comparison"
    const val RESEARCH_EVALUATIONS = "api/research/evaluations"
    const val RESEARCH_SCENARIO_RESULTS = "api/research/scenario-results"
    const val RESEARCH_EPISODES = "api/research/episodes"
    const val RESEARCH_FALSE_ALARMS = "api/research/false-alarms"
    const val RESEARCH_MONITORING = "api/research/monitoring"
    const val EXPERIMENTS = "api/experiments"
}
