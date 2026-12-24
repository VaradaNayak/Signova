package com.signova.app.data.models

data class MetricValue(val value: Double? = null, val unit: String? = null, val label: String? = null)
data class SeriesPoint(val date: String, val value: Double)
data class PredictorMonitoring(
    val name: String, val status: String? = null, val currentValue: Double? = null,
    val previousValue: Double? = null, val change: Double? = null, val detectedAt: String? = null,
    val evidence: String? = null, val history: List<SeriesPoint> = emptyList()
)
data class ActivityItem(val title: String, val detail: String, val time: String)
data class DashboardResponse(
    val ticker: String? = null, val companyName: String? = null, val dataset: String? = null,
    val modelId: String? = null, val overallStatus: String? = null, val warningCount: Int? = null,
    val latestPrediction: Double? = null, val mae: Double? = null, val rmse: Double? = null,
    val r2: Double? = null, val predictors: List<PredictorMonitoring> = emptyList(),
    val activity: List<ActivityItem> = emptyList(), val updatedAt: String? = null,
    val availableModels: List<String> = emptyList(), val availableScenarios: List<ScenarioShort> = emptyList(),
    val controlledDatasetCount: Int? = null, val researchSummaryCount: Int? = null,
    val detectionSummaryCount: Int? = null, val falseAlarmSummaryCount: Int? = null,
    val preChangeFalseAlarmEpisodeCount: Int? = null, val nuisanceEpisodeCount: Int? = null
)
data class ScenarioShort(val id: String, val label: String)
data class RelationshipResponse(val ticker: String? = null, val period: String? = null, val predictors: List<PredictorMonitoring> = emptyList(), val updatedAt: String? = null)
data class PerformanceResponse(
    val mae: Double? = null, val rmse: Double? = null, val r2: Double? = null,
    val maeHistory: List<SeriesPoint> = emptyList(), val rmseHistory: List<SeriesPoint> = emptyList(),
    val r2History: List<SeriesPoint> = emptyList(), val actual: List<SeriesPoint> = emptyList(),
    val predicted: List<SeriesPoint> = emptyList(), val evaluationSummary: String? = null,
    val degradationIndicator: String? = null
)
data class PredictionRecord(val date: String, val predictedReturn: Double? = null, val actualReturn: Double? = null, val status: String? = null)
data class PredictionResponse(
    val ticker: String? = null, val modelId: String? = null, val predictionDate: String? = null,
    val horizon: String? = null, val predictedReturn: Double? = null, val algorithm: String? = null,
    val features: List<String> = emptyList(), val target: String? = null,
    val history: List<PredictionRecord> = emptyList(), val actual: List<SeriesPoint> = emptyList(),
    val predicted: List<SeriesPoint> = emptyList()
)
data class ModelComparison(val model: String, val mae: Double? = null, val rmse: Double? = null, val r2: Double? = null, val evaluationStatus: String? = null)
data class BaselineResponse(val evaluationPeriod: String? = null, val sampleCount: Int? = null, val models: List<ModelComparison> = emptyList())
