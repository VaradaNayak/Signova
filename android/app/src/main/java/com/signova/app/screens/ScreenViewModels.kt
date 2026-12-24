package com.signova.app.screens

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.signova.app.data.models.*
import com.signova.app.data.repository.*
import com.signova.app.network.RetrofitClient
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.io.IOException
import retrofit2.HttpException

sealed interface LoadState<out T> {
    data object Loading : LoadState<Nothing>
    data class Success<T>(val data: T) : LoadState<T>
    data object Empty : LoadState<Nothing>
    data class Error(val message: String, val unavailable: Boolean = false) : LoadState<Nothing>
}

abstract class ScreenViewModel<T>(private val loader: suspend () -> T, private val hasData: (T) -> Boolean = { true }) : ViewModel() {
    private val mutable = MutableStateFlow<LoadState<T>>(LoadState.Loading)
    val state: StateFlow<LoadState<T>> = mutable.asStateFlow()
    init { refresh() }
    fun refresh() { viewModelScope.launch {
        mutable.value = LoadState.Loading
        try {
            val result = loader()
            mutable.value = if (hasData(result)) LoadState.Success(result) else LoadState.Empty
        } catch (e: Exception) {
            val unavailable = e is IOException || (e is HttpException && e.code() >= 500)
            mutable.value = LoadState.Error(e.message ?: if (unavailable) "The monitoring service could not be reached." else "The service returned an error.", unavailable)
        }
    } }
}

private val api by lazy { RetrofitClient.service }
private fun dashboardRepo(): DashboardRepository = if (DataMode.DEMO_MODE) DemoDashboardRepository() else ApiDashboardRepository(api)
private fun relationshipRepo(): RelationshipRepository = if (DataMode.DEMO_MODE) DemoRelationshipRepository() else ApiRelationshipRepository(api)
private fun performanceRepo(): PerformanceRepository = if (DataMode.DEMO_MODE) DemoPerformanceRepository() else ApiPerformanceRepository(api)
private fun predictionRepo(): PredictionRepository = if (DataMode.DEMO_MODE) DemoPredictionRepository() else ApiPredictionRepository(api)
private fun comparisonRepo(): ComparisonRepository = if (DataMode.DEMO_MODE) DemoComparisonRepository() else ApiComparisonRepository(api)

class DashboardViewModel : ScreenViewModel<DashboardResponse>(dashboardRepo()::load, { d -> d.predictors.isNotEmpty() || d.activity.isNotEmpty() || d.mae != null || d.latestPrediction != null })
class RelationshipViewModel : ScreenViewModel<RelationshipResponse>(relationshipRepo()::load, { it.predictors.isNotEmpty() })
class PerformanceViewModel : ScreenViewModel<PerformanceResponse>(performanceRepo()::load, { it.mae != null || it.rmse != null || it.actual.isNotEmpty() || it.maeHistory.isNotEmpty() })
class PredictionsViewModel : ScreenViewModel<PredictionResponse>(predictionRepo()::load, { it.predictedReturn != null || it.history.isNotEmpty() || it.actual.isNotEmpty() })
class ComparisonViewModel : ScreenViewModel<BaselineResponse>(comparisonRepo()::load, { it.models.isNotEmpty() })
