package com.signova.app.data.repository

import com.signova.app.data.models.*
import com.signova.app.network.ApiService

interface DashboardRepository { suspend fun load(): DashboardResponse }
interface RelationshipRepository { suspend fun load(): RelationshipResponse }
interface PerformanceRepository { suspend fun load(): PerformanceResponse }
interface PredictionRepository { suspend fun load(): PredictionResponse }
interface ComparisonRepository { suspend fun load(): BaselineResponse }

class ApiDashboardRepository(private val api: ApiService) : DashboardRepository { override suspend fun load() = api.dashboard() }
class ApiRelationshipRepository(private val api: ApiService) : RelationshipRepository { override suspend fun load() = api.relationships() }
class ApiPerformanceRepository(private val api: ApiService) : PerformanceRepository { override suspend fun load() = api.performance() }
class ApiPredictionRepository(private val api: ApiService) : PredictionRepository { override suspend fun load() = api.predictions() }
class ApiComparisonRepository(private val api: ApiService) : ComparisonRepository { override suspend fun load() = api.baseline() }
