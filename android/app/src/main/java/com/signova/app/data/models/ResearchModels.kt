package com.signova.app.data.models

import com.google.gson.annotations.SerializedName

data class ResearchModel(
    val id: String,
    val label: String,
    val implementation: String,
    val hasEvaluationResults: Boolean
)
data class ResearchModelCatalog(
    val models: List<ResearchModel>,
    val features: List<String>,
    val target: String,
    val primaryRelationshipFeature: String,
    val evaluationSource: String
)
data class ResearchScenario(
    val id: String,
    val name: String,
    val label: String,
    val description: String,
    val datasetCount: Int,
    val seeds: List<Int>
)
data class ResearchScenarioCatalog(
    val stage: String,
    val rowCountPerDataset: Int,
    val features: List<String>,
    val target: String,
    val primaryFeature: String,
    val scenarios: List<ResearchScenario>
)
data class ResearchDataset(
    val id: String,
    val file: String,
    val scenario: String,
    val scenarioName: String,
    val seed: Int,
    val rows: Int,
    val changePoint: Int?
)
data class ResearchDatasetCatalog(val total: Int, val datasets: List<ResearchDataset>)

data class PagedResearchResponse<T>(
    val total: Int,
    val limit: Int,
    val offset: Int,
    val returned: Int,
    val items: List<T>
)

data class ModelEvaluation(
    @SerializedName("Dataset") val dataset: String,
    @SerializedName("Scenario") val scenario: String,
    @SerializedName("Seed") val seed: Int,
    @SerializedName("Model") val model: String,
    @SerializedName("Evaluation_Start") val evaluationStart: Int,
    @SerializedName("Evaluation_End_Exclusive") val evaluationEndExclusive: Int,
    @SerializedName("Evaluation_MAE") val mae: Double?,
    @SerializedName("Evaluation_RMSE") val rmse: Double?,
    @SerializedName("Evaluation_R2") val r2: Double?,
    @SerializedName("Training_Observations") val trainingObservations: Int
)
data class StrictEvaluation(
    @SerializedName("Scenario") val scenario: String,
    @SerializedName("Model") val model: String,
    @SerializedName("Seed") val seed: Int,
    @SerializedName("Strategy") val strategy: String,
    @SerializedName("Change_Point") val changePoint: Int?,
    @SerializedName("Total_Episodes") val totalEpisodes: Double?,
    @SerializedName("Pre_Change_False_Alarm_Episodes") val preChangeFalseAlarmEpisodes: Double?,
    @SerializedName("Preexisting_At_Change_Episodes") val preexistingAtChangeEpisodes: Double?,
    @SerializedName("New_Post_Change_Episodes") val newPostChangeEpisodes: Double?,
    @SerializedName("Detection") val detection: Double?,
    @SerializedName("Detection_Delay") val detectionDelay: Double?,
    @SerializedName("False_Alarms_Per_1000_Pre_Change_Observations") val falseAlarmsPer1000: Double?,
    @SerializedName("Post_Change_Alert_Rate") val postChangeAlertRate: Double?,
    @SerializedName("Nuisance_New_Post_Change_Episodes") val nuisanceEpisodes: Double?
)
data class ScenarioSummary(
    @SerializedName("Scenario") val scenario: String,
    @SerializedName("Model") val model: String,
    @SerializedName("Strategy") val strategy: String,
    @SerializedName("Detection") val detectionRate: Double?,
    @SerializedName("Detection_Delay") val detectionDelay: Double?,
    @SerializedName("Total_Episodes") val totalEpisodes: Double?,
    @SerializedName("Pre_Change_False_Alarm_Episodes") val preChangeFalseAlarmEpisodes: Double?,
    @SerializedName("Preexisting_At_Change_Episodes") val preexistingAtChangeEpisodes: Double?,
    @SerializedName("New_Post_Change_Episodes") val newPostChangeEpisodes: Double?,
    @SerializedName("False_Alarms_Per_1000_Pre_Change_Observations") val falseAlarmsPer1000: Double?,
    @SerializedName("Post_Change_Alert_Rate") val postChangeAlertRate: Double?,
    @SerializedName("Nuisance_New_Post_Change_Episodes") val nuisanceEpisodes: Double?
)
data class ResearchEpisode(
    @SerializedName("Scenario") val scenario: String,
    @SerializedName("Model") val model: String,
    @SerializedName("Seed") val seed: Int,
    @SerializedName("Strategy") val strategy: String,
    @SerializedName("Episode_Number") val episodeNumber: Int,
    @SerializedName("Change_Point") val changePoint: Int,
    @SerializedName("Start_Observation") val startObservation: Int,
    @SerializedName("End_Observation") val endObservation: Int,
    @SerializedName("Duration_Observations") val duration: Int,
    @SerializedName("Episode_Class") val episodeClass: String
)
data class MonitoringPoint(
    @SerializedName("Observation") val observation: Int,
    @SerializedName("Mature_Target_Through") val matureTargetThrough: Int,
    @SerializedName("Model") val model: String,
    @SerializedName("Relationship_Slope_Deviation") val relationshipSlopeDeviation: Double?,
    @SerializedName("Rolling_MAE") val rollingMae: Double?,
    @SerializedName("Relationship_Raw") val relationshipRaw: Boolean,
    @SerializedName("Performance_Raw") val performanceRaw: Boolean,
    @SerializedName("Relationship_Alert") val relationshipAlert: Boolean,
    @SerializedName("Performance_Alert") val performanceAlert: Boolean,
    @SerializedName("Combined_Alert") val combinedAlert: Boolean,
    @SerializedName("Scenario") val scenario: String,
    @SerializedName("Seed") val seed: Int,
    @SerializedName("Ground_Truth_Change_Point") val groundTruthChangePoint: Int,
    @SerializedName("Ground_Truth_Coefficient") val groundTruthCoefficient: Double?,
    @SerializedName("Ground_Truth_Change") val groundTruthChange: Boolean,
    @SerializedName("Selected_Strategy") val selectedStrategy: String? = null,
    @SerializedName("Selected_Alert") val selectedAlert: Boolean? = null
)
data class MonitoringCalibration(
    val scenario: String,
    val seed: Int,
    val model: String,
    val strategy: String,
    val changePoint: Int?,
    val baselineRelationshipSlope: Double?,
    val relationshipThreshold: Double?,
    val performanceThreshold: Double?
)
data class ResearchMonitoringResponse(
    val total: Int,
    val limit: Int,
    val offset: Int,
    val returned: Int,
    val items: List<MonitoringPoint>,
    val monitoring: MonitoringCalibration
)

data class ExperimentRequest(
    val model: String,
    val scenario: String,
    val seed: Int,
    val strategy: String,
    val idempotencyKey: String? = null
)
data class ExperimentConfiguration(
    val model: String,
    val scenario: String,
    val scenarioName: String,
    val seed: Int,
    val strategy: String,
    val dataset: String,
    val features: List<String>,
    val target: String,
    val primaryRelationshipFeature: String,
    val runner: String
)
data class ExperimentSummary(
    @SerializedName("Dataset") val dataset: String,
    @SerializedName("Scenario") val scenario: String,
    @SerializedName("Seed") val seed: Int,
    @SerializedName("Model") val model: String,
    @SerializedName("Strategy") val strategy: String,
    @SerializedName("Change_Point") val changePoint: Int,
    @SerializedName("Detected") val detected: Boolean,
    @SerializedName("Detection_Observation") val detectionObservation: Int?,
    @SerializedName("Detection_Delay_Observations") val detectionDelay: Double?,
    @SerializedName("Total_Alerts") val totalAlerts: Int,
    @SerializedName("False_Alerts_Before_Change") val falseAlertsBeforeChange: Int,
    @SerializedName("Post_Change_Alert_Rate") val postChangeAlertRate: Double?,
    @SerializedName("Relationship_Threshold") val relationshipThreshold: Double,
    @SerializedName("Performance_Threshold") val performanceThreshold: Double,
    @SerializedName("Baseline_Relationship_Slope") val baselineRelationshipSlope: Double
)
data class ExperimentPredictionMetrics(
    @SerializedName("Dataset") val dataset: String,
    @SerializedName("Scenario") val scenario: String,
    @SerializedName("Seed") val seed: Int,
    @SerializedName("Model") val model: String,
    @SerializedName("Evaluation_Start") val evaluationStart: Int,
    @SerializedName("Evaluation_End_Exclusive") val evaluationEndExclusive: Int,
    @SerializedName("Evaluation_MAE") val mae: Double,
    @SerializedName("Evaluation_RMSE") val rmse: Double,
    @SerializedName("Evaluation_R2") val r2: Double?,
    @SerializedName("Training_Observations") val trainingObservations: Int
)
data class ExperimentResult(
    val summary: ExperimentSummary,
    val predictionMetrics: ExperimentPredictionMetrics,
    val monitoring: List<MonitoringPoint>
)
data class ExperimentRecord(
    val experimentId: String,
    val configuration: ExperimentConfiguration,
    val status: String,
    val createdAt: String,
    val completedAt: String?,
    val error: String?,
    val result: ExperimentResult? = null
)
data class ExperimentHistoryResponse(
    val total: Int,
    val limit: Int,
    val offset: Int,
    val items: List<ExperimentRecord>
)
