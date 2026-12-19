package com.signova.app.network

import com.signova.app.data.models.*
import retrofit2.http.Body
import retrofit2.http.GET
import retrofit2.http.POST
import retrofit2.http.Path
import retrofit2.http.Query

interface ApiService {
    @GET(ApiConstants.DASHBOARD) suspend fun dashboard(): DashboardResponse
    @GET(ApiConstants.RELATIONSHIPS) suspend fun relationships(): RelationshipResponse
    @GET(ApiConstants.PERFORMANCE) suspend fun performance(): PerformanceResponse
    @GET(ApiConstants.PREDICTIONS) suspend fun predictions(): PredictionResponse
    @GET(ApiConstants.BASELINE) suspend fun baseline(): BaselineResponse

    @GET(ApiConstants.RESEARCH_MODELS) suspend fun researchModels(): ResearchModelCatalog
    @GET(ApiConstants.RESEARCH_SCENARIOS) suspend fun researchScenarios(): ResearchScenarioCatalog
    @GET(ApiConstants.RESEARCH_DATASETS) suspend fun researchDatasets(
        @Query("scenario") scenario: String? = null,
        @Query("seed") seed: Int? = null
    ): ResearchDatasetCatalog
    @GET(ApiConstants.RESEARCH_MODEL_COMPARISON) suspend fun modelComparison(
        @Query("scenario") scenario: String? = null,
        @Query("model") model: String? = null,
        @Query("limit") limit: Int = 100,
        @Query("offset") offset: Int = 0
    ): PagedResearchResponse<ModelEvaluation>
    @GET(ApiConstants.RESEARCH_EVALUATIONS) suspend fun researchEvaluations(
        @Query("scenario") scenario: String? = null,
        @Query("model") model: String? = null,
        @Query("strategy") strategy: String? = null,
        @Query("limit") limit: Int = 100,
        @Query("offset") offset: Int = 0
    ): PagedResearchResponse<StrictEvaluation>
    @GET(ApiConstants.RESEARCH_SCENARIO_RESULTS) suspend fun scenarioResults(
        @Query("scenario") scenario: String? = null,
        @Query("model") model: String? = null,
        @Query("strategy") strategy: String? = null,
        @Query("limit") limit: Int = 100,
        @Query("offset") offset: Int = 0
    ): PagedResearchResponse<ScenarioSummary>
    @GET(ApiConstants.RESEARCH_EPISODES) suspend fun researchEpisodes(
        @Query("scenario") scenario: String? = null,
        @Query("model") model: String? = null,
        @Query("strategy") strategy: String? = null,
        @Query("limit") limit: Int = 100,
        @Query("offset") offset: Int = 0
    ): PagedResearchResponse<ResearchEpisode>
    @GET(ApiConstants.RESEARCH_FALSE_ALARMS) suspend fun falseAlarms(
        @Query("scenario") scenario: String? = null,
        @Query("model") model: String? = null,
        @Query("strategy") strategy: String? = null,
        @Query("limit") limit: Int = 100,
        @Query("offset") offset: Int = 0
    ): PagedResearchResponse<StrictEvaluation>
    @GET(ApiConstants.RESEARCH_MONITORING) suspend fun researchMonitoring(
        @Query("scenario") scenario: String,
        @Query("seed") seed: Int,
        @Query("model") model: String,
        @Query("strategy") strategy: String = "Combined",
        @Query("limit") limit: Int = 1000,
        @Query("offset") offset: Int = 0
    ): ResearchMonitoringResponse
    @POST(ApiConstants.EXPERIMENTS) suspend fun runExperiment(@Body request: ExperimentRequest): ExperimentRecord
    @GET(ApiConstants.EXPERIMENTS) suspend fun experimentHistory(
        @Query("model") model: String? = null,
        @Query("scenario") scenario: String? = null,
        @Query("status") status: String? = null,
        @Query("limit") limit: Int = 50,
        @Query("offset") offset: Int = 0
    ): ExperimentHistoryResponse
    @GET("${ApiConstants.EXPERIMENTS}/{experiment_id}") suspend fun experiment(
        @Path("experiment_id") experimentId: String
    ): ExperimentRecord
}
