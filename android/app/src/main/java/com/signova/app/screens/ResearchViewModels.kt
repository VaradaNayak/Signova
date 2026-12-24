package com.signova.app.screens

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.signova.app.data.models.*
import com.signova.app.network.RetrofitClient
import kotlinx.coroutines.Job
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.UUID

data class ResearchHubData(
    val models: ResearchModelCatalog,
    val scenarios: ResearchScenarioCatalog,
    val datasets: ResearchDatasetCatalog
)
class ResearchHubViewModel : ScreenViewModel<ResearchHubData>({
    val api = RetrofitClient.service
    ResearchHubData(api.researchModels(), api.researchScenarios(), api.researchDatasets())
}, { it.models.models.isNotEmpty() && it.scenarios.scenarios.isNotEmpty() })

data class ScenarioExperimentCatalog(
    val models: ResearchModelCatalog,
    val scenarios: ResearchScenarioCatalog,
    val datasets: ResearchDatasetCatalog
)
data class ExperimentExecutionState(
    val running: Boolean = false,
    val record: ExperimentRecord? = null,
    val error: String? = null
)

class ScenarioExperimentsViewModel : ViewModel() {
    private val api by lazy { RetrofitClient.service }
    private val mutableCatalog = MutableStateFlow<LoadState<ScenarioExperimentCatalog>>(LoadState.Loading)
    val catalog: StateFlow<LoadState<ScenarioExperimentCatalog>> = mutableCatalog.asStateFlow()
    private val mutableExecution = MutableStateFlow(ExperimentExecutionState())
    val execution: StateFlow<ExperimentExecutionState> = mutableExecution.asStateFlow()
    private var catalogJob: Job? = null
    private var executionJob: Job? = null

    fun refresh() {
        if (catalogJob?.isActive == true) return
        catalogJob = viewModelScope.launch {
            mutableCatalog.value = LoadState.Loading
            try {
                mutableCatalog.value = LoadState.Success(
                    ScenarioExperimentCatalog(api.researchModels(), api.researchScenarios(), api.researchDatasets()),
                    fetchedAt = java.text.SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", java.util.Locale.US).format(java.util.Date())
                )
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                mutableCatalog.value = LoadState.Error(error.message ?: "Research catalogs could not be loaded", error is java.io.IOException)
            }
        }
    }

    fun run(model: String, scenario: String, seed: Int, strategy: String) {
        if (executionJob?.isActive == true) return
        val previous = mutableExecution.value.record
        mutableExecution.value = ExperimentExecutionState(running = true, record = previous)
        executionJob = viewModelScope.launch {
            try {
                val result = api.runExperiment(ExperimentRequest(model, scenario, seed, strategy, UUID.randomUUID().toString()))
                mutableExecution.value = ExperimentExecutionState(record = result)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                mutableExecution.value = ExperimentExecutionState(
                    record = previous,
                    error = error.message ?: "The experiment failed. Retry after checking the backend."
                )
            }
        }
    }
}

data class EarlyWarningData(
    val summaries: PagedResearchResponse<ScenarioSummary>,
    val episodes: PagedResearchResponse<ResearchEpisode>,
    val models: ResearchModelCatalog,
    val scenarios: ResearchScenarioCatalog,
    val datasets: ResearchDatasetCatalog,
    val selection: MonitorSelection,
    val relationshipTrace: ResearchMonitoringResponse,
    val performanceTrace: ResearchMonitoringResponse,
    val combinedTrace: ResearchMonitoringResponse
)

class EarlyWarningViewModel : ViewModel() {
    private val api by lazy { RetrofitClient.service }
    private val mutable = MutableStateFlow<LoadState<EarlyWarningData>>(LoadState.Loading)
    val state: StateFlow<LoadState<EarlyWarningData>> = mutable.asStateFlow()
    private var request: Job? = null
    private var catalogs: Triple<ResearchModelCatalog, ResearchScenarioCatalog, ResearchDatasetCatalog>? = null
    private var selection = MonitorSelection("C1", 42, "Ridge", "Combined")

    fun refresh() = load()

    fun select(next: MonitorSelection) {
        if (selection == next) return
        selection = next
        load()
    }

    private fun load() {
        request?.cancel()
        request = viewModelScope.launch {
            val previous = mutable.value
            mutable.value = LoadState.Loading
            try {
                val catalogData = catalogs ?: Triple(api.researchModels(), api.researchScenarios(), api.researchDatasets()).also { catalogs = it }
                val (models, scenarios, datasets) = catalogData
                val seeds = datasets.datasets.filter { it.scenario == selection.scenario }.map { it.seed }.distinct().sorted()
                if (seeds.isNotEmpty() && selection.seed !in seeds) selection = selection.copy(seed = seeds.first())
                val summaries = api.scenarioResults(scenario = selection.scenario, model = selection.model, limit = 500)
                val episodes = api.researchEpisodes(scenario = selection.scenario, model = selection.model, limit = 500)
                val relationship = api.researchMonitoring(selection.scenario, selection.seed, selection.model, "Relationship", limit = 3000)
                val performance = api.researchMonitoring(selection.scenario, selection.seed, selection.model, "Performance", limit = 3000)
                val combined = api.researchMonitoring(selection.scenario, selection.seed, selection.model, "Combined", limit = 3000)
                mutable.value = LoadState.Success(
                    EarlyWarningData(summaries, episodes, models, scenarios, datasets, selection, relationship, performance, combined),
                    fetchedAt = java.text.SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", java.util.Locale.US).format(java.util.Date())
                )
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                val unavailable = error is java.io.IOException
                val message = error.message ?: "Early-warning artifacts could not be loaded"
                mutable.value = if (previous is LoadState.Success) LoadState.Error(message, unavailable, previous.data) else LoadState.Error(message, unavailable)
            }
        }
    }
}

data class FalseAlarmData(
    val results: PagedResearchResponse<StrictEvaluation>,
    val stableEpisodes: PagedResearchResponse<ResearchEpisode>,
    val nuisanceEpisodes: PagedResearchResponse<ResearchEpisode>
)
class FalseAlarmViewModel : ScreenViewModel<FalseAlarmData>({
    val api = RetrofitClient.service
    FalseAlarmData(api.falseAlarms(limit = 500), api.researchEpisodes(scenario = "C0", limit = 500), api.researchEpisodes(scenario = "C4", limit = 500))
}, { it.results.items.isNotEmpty() || it.stableEpisodes.items.isNotEmpty() || it.nuisanceEpisodes.items.isNotEmpty() })

data class ResearchResultsData(
    val modelMetrics: PagedResearchResponse<ModelEvaluation>,
    val scenarioResults: PagedResearchResponse<ScenarioSummary>
)
class ResearchResultsViewModel : ScreenViewModel<ResearchResultsData>({
    val api = RetrofitClient.service
    ResearchResultsData(api.modelComparison(limit = 500), api.scenarioResults(limit = 500))
}, { it.modelMetrics.items.isNotEmpty() || it.scenarioResults.items.isNotEmpty() })

class ExperimentHistoryViewModel : ScreenViewModel<ExperimentHistoryResponse>({
    RetrofitClient.service.experimentHistory(limit = 100)
}, { it.items.isNotEmpty() })

class ExperimentDetailViewModel : ViewModel() {
    private val mutable = MutableStateFlow<LoadState<ExperimentRecord>>(LoadState.Empty)
    val state: StateFlow<LoadState<ExperimentRecord>> = mutable.asStateFlow()
    private var detailJob: Job? = null
    private var selectedId: String? = null

    fun open(experimentId: String) {
        if (selectedId == experimentId && detailJob?.isActive == true) return
        selectedId = experimentId
        detailJob?.cancel()
        detailJob = viewModelScope.launch {
            mutable.value = LoadState.Loading
            try {
                mutable.value = LoadState.Success(RetrofitClient.service.experiment(experimentId))
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                mutable.value = LoadState.Error(error.message ?: "Saved experiment results could not be loaded", error is java.io.IOException)
            }
        }
    }

    fun close() {
        detailJob?.cancel()
        selectedId = null
        mutable.value = LoadState.Empty
    }

    fun retry() { selectedId?.let(::open) }
}

data class MonitorSelection(val scenario: String, val seed: Int, val model: String, val strategy: String)

data class ResearchMonitorData(
    val monitoring: ResearchMonitoringResponse,
    val episodes: PagedResearchResponse<ResearchEpisode>,
    val models: ResearchModelCatalog,
    val scenarios: ResearchScenarioCatalog,
    val datasets: ResearchDatasetCatalog,
    val selection: MonitorSelection
)

abstract class ResearchMonitorViewModel(private val initialStrategy: String) : ViewModel() {
    private val api by lazy { RetrofitClient.service }
    private val mutable = MutableStateFlow<LoadState<ResearchMonitorData>>(LoadState.Loading)
    val state: StateFlow<LoadState<ResearchMonitorData>> = mutable.asStateFlow()
    private var request: Job? = null
    private var catalogs: Triple<ResearchModelCatalog, ResearchScenarioCatalog, ResearchDatasetCatalog>? = null
    private var selection = MonitorSelection("C1", 42, "Ridge", initialStrategy)

    fun refresh() = load()

    fun select(next: MonitorSelection) {
        if (selection == next) return
        selection = next
        load()
    }

    private fun load() {
        if (request?.isActive == true) request?.cancel()
        request = viewModelScope.launch {
            val previous = mutable.value
            mutable.value = LoadState.Loading
            try {
                val catalogData = catalogs ?: Triple(api.researchModels(), api.researchScenarios(), api.researchDatasets()).also { catalogs = it }
                val (models, scenarios, datasets) = catalogData
                val matchingSeeds = datasets.datasets.filter { it.scenario == selection.scenario }.map { it.seed }.distinct().sorted()
                if (matchingSeeds.isNotEmpty() && selection.seed !in matchingSeeds) {
                    selection = selection.copy(seed = matchingSeeds.first())
                }
                val monitoring = api.researchMonitoring(selection.scenario, selection.seed, selection.model, selection.strategy, limit = 3000)
                val episodes = api.researchEpisodes(selection.scenario, selection.model, selection.strategy, limit = 100)
                mutable.value = LoadState.Success(
                    ResearchMonitorData(monitoring, episodes, models, scenarios, datasets.copy(datasets = datasets.datasets.filter { it.scenario == selection.scenario }), selection),
                    fetchedAt = java.text.SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", java.util.Locale.US).format(java.util.Date())
                )
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                val unavailable = error is java.io.IOException
                val message = error.message ?: "Controlled monitoring data could not be loaded"
                mutable.value = if (previous is LoadState.Success) {
                    LoadState.Error(message, unavailable, previous.data)
                } else {
                    LoadState.Error(message, unavailable)
                }
            }
        }
    }
}

class RelationshipResearchViewModel : ResearchMonitorViewModel("Relationship")
class PerformanceResearchViewModel : ResearchMonitorViewModel("Performance")
