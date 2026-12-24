package com.signova.app.util

import com.signova.app.data.models.ActivityItem
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AlertActivityFilterTest {
    @Test
    fun keepsBackendWarningEventsAndOmitsNonAlertActivity() {
        assertTrue(AlertActivityFilter.isAlert(ActivityItem("Relationship warning", "Backend detail", "2026-12-10")))
        assertTrue(AlertActivityFilter.isAlert(ActivityItem("Performance degradation warning", "Backend detail", "2026-12-10")))
        assertFalse(AlertActivityFilter.isAlert(ActivityItem("Out-of-sample prediction", "Backend detail", "2026-12-10")))
    }
}
