package com.signova.app.util

import com.signova.app.data.models.ActivityItem

/** The dashboard feed also contains non-alert activity, such as historical predictions. */
object AlertActivityFilter {
    fun isAlert(activity: ActivityItem): Boolean =
        activity.title.contains("warning", ignoreCase = true) ||
            activity.title.contains("alert", ignoreCase = true)
}
