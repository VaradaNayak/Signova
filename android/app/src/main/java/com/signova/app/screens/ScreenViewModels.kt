package com.signova.app.screens

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.signova.app.data.models.*
import com.signova.app.data.repository.*
import com.signova.app.network.RetrofitClient
import com.signova.app.network.ApiConstants
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import retrofit2.HttpException

sealed interface LoadState<out T> {
    data object Loading : LoadState<Nothing>
    data class Success<T>(val data: T, val refreshError: String? = null, val fetchedAt: String? = null, val refreshing: Boolean = false) : LoadState<T>
    data object Empty : LoadState<Nothing>
    data class Error<T>(val message: String, val unavailable: Boolean = false, val data: T? = null) : LoadState<T>
}

abstract class ScreenViewModel<T>(private val loader: suspend () -> T, private val hasData: (T) -> Boolean = { true }) : ViewModel() {
    private val mutable = MutableStateFlow<LoadState<T>>(LoadState.Loading)
    val state: StateFlow<LoadState<T>> = mutable.asStateFlow()
    private var request: Job? = null

    fun refresh() {
        if (request?.isActive == true) return
        val previous = mutable.value
        if (previous is LoadState.Success) {
            mutable.value = previous.copy(refreshError = null, refreshing = true)
        }
        request = viewModelScope.launch {
            try {
                val result = loader()
                mutable.value = if (hasData(result)) LoadState.Success(result, fetchedAt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US).format(Date())) else LoadState.Empty
            } catch (e: Exception) {
                val unavailable = e is IOException || (e is HttpException && e.code() >= 500)
                val message = e.message ?: if (unavailable) "The monitoring service could not be reached." else "The service returned an error."
                val previous = mutable.value
                mutable.value = when (previous) {
                    is LoadState.Success -> LoadState.Success(previous.data, refreshError = message, fetchedAt = previous.fetchedAt)
                    is LoadState.Error -> LoadState.Error(message, unavailable, previous.data)
                    else -> LoadState.Error(message, unavailable)
                }
            }
        }
    }
}

private val api by lazy { RetrofitClient.service }
private fun dashboardRepo(): DashboardRepository = ApiDashboardRepository(api)
private fun relationshipRepo(): RelationshipRepository = ApiRelationshipRepository(api)
private fun performanceRepo(): PerformanceRepository = ApiPerformanceRepository(api)
private fun predictionRepo(): PredictionRepository = ApiPredictionRepository(api)
private fun comparisonRepo(): ComparisonRepository = ApiComparisonRepository(api)

class DashboardViewModel : ScreenViewModel<DashboardResponse>(dashboardRepo()::load, { d -> d.predictors.isNotEmpty() || d.activity.isNotEmpty() || d.mae != null || d.latestPrediction != null })
class RelationshipViewModel : ScreenViewModel<RelationshipResponse>(relationshipRepo()::load, { it.predictors.isNotEmpty() })
class PerformanceViewModel : ScreenViewModel<PerformanceResponse>(performanceRepo()::load, { it.mae != null || it.rmse != null || it.actual.isNotEmpty() || it.maeHistory.isNotEmpty() })
class PredictionsViewModel : ScreenViewModel<PredictionResponse>(predictionRepo()::load, { it.predictedReturn != null || it.history.isNotEmpty() || it.actual.isNotEmpty() })
data class ModelComparisonData(
    val baseline: BaselineResponse,
    val controlledMetrics: PagedResearchResponse<ModelEvaluation>
)

class ComparisonViewModel : ScreenViewModel<ModelComparisonData>({
    ModelComparisonData(api.baseline(), api.modelComparison(limit = 500))
}, { it.baseline.models.isNotEmpty() || it.controlledMetrics.items.isNotEmpty() })
