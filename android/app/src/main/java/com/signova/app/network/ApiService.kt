package com.signova.app.network

import com.signova.app.data.models.*
import retrofit2.http.GET

interface ApiService {
    @GET(ApiConstants.DASHBOARD) suspend fun dashboard(): DashboardResponse
    @GET(ApiConstants.RELATIONSHIPS) suspend fun relationships(): RelationshipResponse
    @GET(ApiConstants.PERFORMANCE) suspend fun performance(): PerformanceResponse
    @GET(ApiConstants.PREDICTIONS) suspend fun predictions(): PredictionResponse
    @GET(ApiConstants.BASELINE) suspend fun baseline(): BaselineResponse
}
