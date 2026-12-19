package com.signova.app.data.models

import com.google.gson.Gson
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ResearchModelsSerializationTest {
    private val gson = Gson()

    @Test
    fun strictDatasetEvaluationAcceptsNumericDetectionAndFractionalEpisodeCounts() {
        val result = gson.fromJson(
            """{
                "Scenario":"C1_gradual_weakening",
                "Model":"Ridge",
                "Seed":42,
                "Strategy":"Combined",
                "Change_Point":1782,
                "Total_Episodes":5.4,
                "Pre_Change_False_Alarm_Episodes":2.2,
                "Preexisting_At_Change_Episodes":1.0,
                "New_Post_Change_Episodes":1.0,
                "Detection":1.0,
                "Detection_Delay":123.4,
                "False_Alarms_Per_1000_Pre_Change_Observations":3.1,
                "Post_Change_Alert_Rate":0.8,
                "Nuisance_New_Post_Change_Episodes":null
            }""",
            StrictEvaluation::class.java
        )

        assertEquals(1.0, result.detection!!, 0.0)
        assertEquals(5.4, result.totalEpisodes!!, 0.0)
        assertEquals(123.4, result.detectionDelay!!, 0.0)
    }

    @Test
    fun scenarioSummaryPreservesAverageDetectionRateAndNullStableScenarioValues() {
        val detected = gson.fromJson(
            """{
                "Scenario":"C1_gradual_weakening",
                "Model":"Gradient_Boosting",
                "Strategy":"Relationship",
                "Detection":0.8,
                "Detection_Delay":295.4,
                "Total_Episodes":6.0,
                "Pre_Change_False_Alarm_Episodes":1.0,
                "Preexisting_At_Change_Episodes":0.0,
                "New_Post_Change_Episodes":1.0,
                "False_Alarms_Per_1000_Pre_Change_Observations":1.0,
                "Post_Change_Alert_Rate":0.4,
                "Nuisance_New_Post_Change_Episodes":null
            }""",
            ScenarioSummary::class.java
        )
        val stable = gson.fromJson(
            """{"Scenario":"C0_stable","Model":"Ridge","Strategy":"Combined","Detection":null,"Detection_Delay":null,"Total_Episodes":5.6,"Pre_Change_False_Alarm_Episodes":5.6}""",
            ScenarioSummary::class.java
        )

        assertEquals(0.8, detected.detectionRate!!, 0.0)
        assertEquals(295.4, detected.detectionDelay!!, 0.0)
        assertEquals(5.6, stable.totalEpisodes!!, 0.0)
        assertEquals(null, stable.detectionRate)
    }

    @Test
    fun monitoringTimelineAcceptsActualBooleanDetectorOutputs() {
        val point = gson.fromJson(
            """{
                "Observation":1336,
                "Mature_Target_Through":1340,
                "Model":"Ridge",
                "Relationship_Slope_Deviation":0.012,
                "Rolling_MAE":0.051,
                "Relationship_Raw":true,
                "Performance_Raw":false,
                "Relationship_Alert":true,
                "Performance_Alert":false,
                "Combined_Alert":true,
                "Scenario":"C1_gradual_weakening",
                "Seed":42,
                "Ground_Truth_Change_Point":1782,
                "Ground_Truth_Coefficient":0.02,
                "Ground_Truth_Change":false,
                "Selected_Strategy":"Relationship",
                "Selected_Alert":true
            }""",
            MonitoringPoint::class.java
        )

        assertEquals(1336, point.observation)
        assertTrue(point.relationshipAlert)
        assertFalse(point.performanceAlert)
        assertTrue(point.selectedAlert!!)
    }
}
