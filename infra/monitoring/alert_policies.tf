locals {
  # The web servers load and serve generations, so the snapshot load policies
  # watch the service revisions. Everything else the job does: it is the only
  # process that fetches feeds, draws plots on a schedule, and writes the
  # archive, so the feed, plot, archive, and run policies watch the job.
  cloud_run_resource_filter     = "resource.type = \"cloud_run_revision\""
  cloud_run_job_resource_filter = "resource.type = \"cloud_run_job\""
  paging_alert_labels = {
    managed_by = "terraform"
    mode       = "paging"
  }
  # A policy not yet promoted opens incidents and notifies nobody
  # (README.md "Promoting an alert policy").
  shadow_alert_labels = {
    managed_by = "terraform"
    mode       = "shadow"
  }

  # What each policy asks of the operator, carried by its notification: the
  # subject leads with the urgency so an inbox triages itself, and the body
  # ends with what to do. The wording is alert_responses.json, which the
  # table in MONITORING.md "Responding to alerts" repeats for a reader and
  # tests/test_alert_responses.py holds to it, so the notification, this
  # module, and the document cannot disagree.
  alert_response = jsondecode(file("${path.module}/alert_responses.json"))
  alert_subject  = { for key, response in local.alert_response : key => "[${response.urgency}] ${response.title}" }
  alert_guidance = { for key, response in local.alert_response : key => "**${response.urgency}.** ${response.action}\n\nPlaybook: infra/MONITORING.md, \"Responding to alerts\"." }
}

resource "google_monitoring_alert_policy" "live_feed_update_latency" {
  display_name          = "[Terraform] Live feed update latency"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "WARNING"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.live_feed_update_latency
    mime_type = "text/markdown"
    content = join("\n\n", [
      "At least three live temperature updates for the same location took longer than 45 seconds within 30 minutes. Individual slow requests remain in logs and the dashboard without paging. Check feed_update logs for repeated provider timeouts or slow responses.",
      local.alert_guidance.live_feed_update_latency,
    ])
  }

  conditions {
    display_name = "At least 3 live feed updates over 45s in 30m"
    condition_threshold {
      filter          = "metric.type = \"${local.metric_prefix}/${google_logging_metric.slow_live_feed_updates.name}\" AND ${local.cloud_run_job_resource_filter}"
      comparison      = "COMPARISON_GT"
      threshold_value = 2
      duration        = "0s"
      aggregations {
        alignment_period     = "1800s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
        group_by_fields      = ["metric.label.location"]
      }
      trigger {
        count = 1
      }
    }
  }
  alert_strategy {
    auto_close = "1800s"
  }
}

resource "google_monitoring_alert_policy" "live_plot_availability_latency" {
  display_name          = "[Terraform] Live plot availability latency"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "WARNING"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.live_plot_availability_latency
    mime_type = "text/markdown"
    content = join("\n\n", [
      "A live temperature plot succeeded but took longer than 120 seconds from submission to harvest. The duration includes queueing in the process pool on purpose: it is how long the plot took to become available. The first run after a deploy redraws every plot at once and queues live plots for about 80 seconds, which stays under this threshold; anything over it means the pool is starved. A plot that failed, including one abandoned after the hard timeout, is reported by the plot generation failure policy instead.",
      local.alert_guidance.live_plot_availability_latency,
    ])
  }

  # Matches the events rather than the duration distribution, whose doubling
  # buckets round a percentile up to the next bucket edge (a 33-second fetch
  # reads as 65 seconds); the event carries the exact duration_ms.
  conditions {
    display_name = "Live plot availability over 120s"

    condition_matched_log {
      filter = "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"${var.job_name}\" AND jsonPayload.operation=\"plot_generation\" AND jsonPayload.feed=\"live_temps\" AND jsonPayload.outcome=\"success\" AND jsonPayload.duration_ms > 120000"

      label_extractors = {
        location = "EXTRACT(jsonPayload.location)"
      }
    }
  }

  # A log-matching condition notifies per matching entry, rate-limited to one
  # notification an hour, and the incident closes on its own once no entry
  # has matched for a while.
  alert_strategy {
    auto_close = "1800s"

    notification_rate_limit {
      period = "3600s"
    }
  }
}

resource "google_monitoring_alert_policy" "repeated_feed_failures" {
  display_name          = "[Terraform] Repeated feed failures"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "ERROR"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.repeated_feed_failures
    mime_type = "text/markdown"
    content = join("\n\n", [
      "At least three unexpected failures for the same feed and location within 100 minutes. A failing ten-minute feed is attempted every run of the ten-minute job; a three-hour or daily feed is attempted on its first five failing runs, then every third run, and the window is wide enough to hold three of those, so the incident stays open while the feed keeps failing. Expected station-unavailable outcomes are excluded. The incident names the location and feed; that feed's feed_update events say why the fetch failed (MONITORING.md \"Log queries\").",
      local.alert_guidance.repeated_feed_failures,
    ])
  }

  # A failing ten-minute feed is attempted on every ten-minute run, one
  # failure per run. A three-hour or daily feed is attempted on its first five
  # failing runs and then every third run, as the retry ladder outgrows the
  # cadence, so its failures arrive thirty minutes apart late in a streak. The
  # window is a hundred minutes so it holds at least three failures for either
  # pattern as it slides; a shorter window holds one or two of the sparse
  # pattern and the incident closes while the feed is still down. The count
  # threshold, not the window, decides when the incident first opens: the
  # third failure (MONITORING.md, "Terraform policies").
  conditions {
    display_name = "At least 3 feed failures in 100m"

    condition_threshold {
      filter          = "metric.type = \"${local.metric_prefix}/${google_logging_metric.feed_updates.name}\" AND ${local.cloud_run_job_resource_filter} AND metric.label.outcome = \"failed\""
      comparison      = "COMPARISON_GT"
      threshold_value = 2
      duration        = "0s"

      aggregations {
        alignment_period     = "6000s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
        group_by_fields      = ["metric.label.location", "metric.label.feed"]
      }

      trigger {
        count = 1
      }
    }
  }

  # A recovered feed stops producing failed samples, so the series goes
  # absent and the incident would otherwise stay open.
  alert_strategy {
    auto_close = "1800s"
  }
}

resource "google_monitoring_alert_policy" "plot_generation_failure" {
  display_name          = "[Terraform] Plot generation failure"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "ERROR"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.plot_generation_failure
    mime_type = "text/markdown"
    content = join("\n\n", [
      "a plot generation completed with a failed outcome.",
      local.alert_guidance.plot_generation_failure,
    ])
  }

  conditions {
    display_name = "Any plot generation failure"

    condition_threshold {
      filter          = "metric.type = \"${local.metric_prefix}/${google_logging_metric.plot_generations.name}\" AND ${local.cloud_run_job_resource_filter} AND metric.label.outcome = \"failed\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "0s"

      aggregations {
        alignment_period     = "300s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
        group_by_fields      = ["metric.label.location", "metric.label.feed"]
      }

      trigger {
        count = 1
      }
    }
  }
}

resource "google_monitoring_alert_policy" "snapshot_load_lag" {
  display_name          = "[Terraform] Snapshot load lag"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "WARNING"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.snapshot_load_lag
    mime_type = "text/markdown"
    content = join("\n\n", [
      "A web server loaded a generation more than 1800 seconds after it was published, three job cadences; the ordinary lag is under a minute and a deploy's first load is about ten minutes. This catches an instance whose refresh path is stuck, not a job that stopped publishing, which the capture job heartbeat catches.",
      local.alert_guidance.snapshot_load_lag,
    ])
  }

  # Matches the load events rather than the lag distribution, whose doubling
  # buckets round a percentile up to the next bucket edge (an 1,100-second
  # lag reads as 2,048); the event carries the exact age_seconds.
  conditions {
    display_name = "Snapshot load lag over 1800s"

    condition_matched_log {
      filter = "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${var.service_name}\" AND jsonPayload.operation=\"load\" AND jsonPayload.age_seconds > 1800"
    }
  }

  # A log-matching condition notifies per matching entry, rate-limited to one
  # notification an hour, and the incident closes on its own once no entry
  # has matched for a while.
  alert_strategy {
    auto_close = "1800s"

    notification_rate_limit {
      period = "3600s"
    }
  }
}

resource "google_monitoring_alert_policy" "snapshot_load_failures" {
  display_name          = "[Terraform] Snapshot load failures"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "WARNING"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.snapshot_load_failures
    mime_type = "text/markdown"
    content = join("\n\n", [
      "the web service logged three or more failed bundle loads within fifteen minutes. A single failure retries a check interval later and the instance keeps serving its loaded generation; repeated failures mean an instance cannot read the store at all. The load lag policy catches slowness, this catches inability.",
      local.alert_guidance.snapshot_load_failures,
    ])
  }

  conditions {
    display_name = "At least 3 failed snapshot loads in 15m"

    condition_threshold {
      filter          = "metric.type = \"${local.metric_prefix}/${google_logging_metric.snapshot_loads.name}\" AND ${local.cloud_run_resource_filter} AND metric.label.outcome = \"failed\""
      comparison      = "COMPARISON_GT"
      threshold_value = 2
      duration        = "0s"

      aggregations {
        alignment_period     = "900s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
      }

      trigger {
        count = 1
      }
    }
  }
}

resource "google_monitoring_alert_policy" "capture_job_heartbeat" {
  display_name          = "[Terraform] Capture job heartbeat"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "CRITICAL"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.capture_job_heartbeat
    mime_type = "text/markdown"
    content = join("\n\n", [
      "The ten-minute capture job reported no success or partial run summary for 30 minutes, which is three missed runs. A partial run still proves the job executed. The web servers serve only what this job publishes, so the site is now aging silently: check the job's executions in Cloud Run and its run summaries in the logs (MONITORING.md). The condition evaluates only once the run counter has data.",
      local.alert_guidance.capture_job_heartbeat,
    ])
  }

  conditions {
    display_name = "No successful or partial capture run in 30m"

    condition_absent {
      filter   = "metric.type = \"${local.metric_prefix}/${google_logging_metric.updater_runs.name}\" AND ${local.cloud_run_job_resource_filter} AND metric.label.outcome = one_of(\"success\", \"partial\")"
      duration = "1800s"

      aggregations {
        alignment_period     = "600s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
      }

      trigger {
        count = 1
      }
    }
  }
}

# The heartbeat proves the job runs, not that it publishes: a run whose
# publish fails or is skipped still reports success or partial. This watches
# the generation itself, so a store or publish fault that leaves the site
# serving an aging generation opens an incident.
resource "google_monitoring_alert_policy" "snapshot_publish_heartbeat" {
  display_name          = "[Terraform] [Shadow] Snapshot publish heartbeat"
  combiner              = "OR"
  enabled               = true
  notification_channels = []
  severity              = "CRITICAL"
  user_labels           = local.shadow_alert_labels

  documentation {
    subject   = local.alert_subject.snapshot_publish_heartbeat
    mime_type = "text/markdown"
    content = join("\n\n", [
      "The ten-minute capture job published no generation, and found none it could leave unchanged, for 30 minutes, which is three runs. The window is the capture job heartbeat's: one failed publish, such as a promotion conflict with an overlapping run, recovers on the next run and does not open an incident, and three in a row do. The web servers keep serving the last generation they loaded, so the site is aging silently. When the heartbeat is open too the job is not running at all; otherwise the runs' publish events say why nothing was published (MONITORING.md \"Log queries\"). The condition evaluates only once the publish counter has data.",
      local.alert_guidance.snapshot_publish_heartbeat,
    ])
  }

  conditions {
    display_name = "No published or unchanged snapshot in 30m"

    condition_absent {
      filter   = "metric.type = \"${local.metric_prefix}/${google_logging_metric.snapshot_publishes.name}\" AND ${local.cloud_run_job_resource_filter} AND metric.label.outcome = one_of(\"success\", \"unchanged\")"
      duration = "1800s"

      aggregations {
        alignment_period     = "600s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
      }

      trigger {
        count = 1
      }
    }
  }
}

resource "google_monitoring_alert_policy" "archive_merge_failures" {
  display_name          = "[Terraform] Archive merge failures"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "WARNING"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.archive_merge_failures
    mime_type = "text/markdown"
    content = join("\n\n", [
      "an archive partition merge completed with a failed outcome in the last hour. A conflicting equally recent claim is self-recovering; repeated failures mean the store or the merge path is broken.",
      local.alert_guidance.archive_merge_failures,
    ])
  }

  conditions {
    display_name = "Any failed archive merge in 1h"

    condition_threshold {
      filter          = "metric.type = \"${local.metric_prefix}/${google_logging_metric.archive_merges.name}\" AND ${local.cloud_run_job_resource_filter} AND metric.label.outcome = \"failed\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "0s"

      aggregations {
        alignment_period     = "3600s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
        group_by_fields      = ["metric.label.source"]
      }

      trigger {
        count = 1
      }
    }
  }
}

# The job decides freshness from each feed's own interval plus the health
# buffer, the rule /api/status applies, and says so on the freshness event:
# outcome "stale" means the served frame is older than that feed allows,
# whatever the cause. So there is one policy and no threshold here; a new
# feed or a changed interval changes what pages without touching monitoring.
resource "google_monitoring_alert_policy" "snapshot_feed_stale" {
  display_name          = "[Terraform] Snapshot feed stale"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "WARNING"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.snapshot_feed_stale
    mime_type = "text/markdown"
    content = join("\n\n", [
      "The published snapshot is serving a feed's frame older than that feed's interval plus fifteen minutes, so the feed is being carried forward instead of refreshed. The matched log entry names the location, the feed, and the exact age; the run's feed update events for that feed say why the fetch failed.",
      local.alert_guidance.snapshot_feed_stale,
    ])
  }

  conditions {
    display_name = "Snapshot feed stale"

    condition_matched_log {
      filter = "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"${var.job_name}\" AND jsonPayload.component=\"snapshot\" AND jsonPayload.operation=\"freshness\" AND jsonPayload.outcome=\"stale\""

      label_extractors = {
        location = "EXTRACT(jsonPayload.location)"
        feed     = "EXTRACT(jsonPayload.feed)"
      }
    }
  }

  # A log-matching condition notifies per matching entry, and the limit is
  # per location and feed, so a feed going stale notifies at once and then at
  # most every twelve hours: a stale feed is carried data, which nobody can
  # act on hourly, and the feed failure policy reports the cause. The
  # incident closes on its own once no entry has matched for a while.
  alert_strategy {
    auto_close = "1800s"

    notification_rate_limit {
      period = "43200s"
    }
  }
}

# The application logs ERROR only for a defect or an exhausted critical
# operation (ARCHITECTURE.md "Logging"), so any application ERROR is worth a
# page: it is the catch-all for failures no specific policy anticipated. Cloud
# Run's request logs also carry ERROR for every 5xx response; those are
# excluded here and covered by the request 5xx policy below. A feed's failed
# update is excluded too, with every line that restates it (a client's error
# about a provider's answer, a feed's error validating a fetch, and the cycle
# error naming the feed): the repeated feed failures policy owns those, one
# incident per location and feed, so a provider outage or format change does
# not hold this policy open and bury a defect. A failed plot is excluded for
# the same reason: the plot generation failure policy owns it, and one event
# should open one incident.
resource "google_monitoring_alert_policy" "application_errors" {
  display_name          = "[Terraform] Application error"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "ERROR"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.application_errors
    mime_type = "text/markdown"
    content = join("\n\n", [
      "The web service or the capture job logged an ERROR other than a feed's failed update, which the repeated feed failures policy reports, or a failed plot, which the plot generation failure policy reports. The application reserves ERROR for a defect or an exhausted critical operation. The matched entry carries the message; the labels name the component, location, and feed when the entry has them. One notification an hour; the incident closes on its own once the errors stop.",
      local.alert_guidance.application_errors,
    ])
  }

  conditions {
    display_name = "Any application ERROR"

    condition_matched_log {
      filter = "((resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${var.service_name}\") OR (resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"${var.job_name}\")) AND severity>=ERROR AND NOT logName:\"run.googleapis.com%2Frequests\" AND NOT logName:\"cloudaudit.googleapis.com\" AND NOT (jsonPayload.outcome=\"failed\" AND ((jsonPayload.component=\"updater\" AND jsonPayload.feed:*) OR jsonPayload.component=\"client\")) AND NOT (jsonPayload.component=\"plot\" AND jsonPayload.operation=\"plot_generation\" AND jsonPayload.outcome=\"failed\")"

      label_extractors = {
        component = "EXTRACT(jsonPayload.component)"
        location  = "EXTRACT(jsonPayload.location)"
        feed      = "EXTRACT(jsonPayload.feed)"
      }
    }
  }

  alert_strategy {
    auto_close = "1800s"

    notification_rate_limit {
      period = "3600s"
    }
  }
}

# Cloud Run counts every response by class; a 5xx other than 503 is an
# unexpected failure to serve. 503 is the deliberate answer for a location or
# a feed with no data, which the freshness and load policies cover.
resource "google_monitoring_alert_policy" "request_5xx" {
  display_name          = "[Terraform] Request 5xx"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "ERROR"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.request_5xx
    mime_type = "text/markdown"
    content = join("\n\n", [
      "The web service answered a request with a 5xx status other than 503 in the last minute. Read the request log for the revision (MONITORING.md \"Log queries\") to find the URL and the traceback.",
      local.alert_guidance.request_5xx,
    ])
  }

  conditions {
    display_name = "Any 5xx other than 503 in 1m"

    condition_threshold {
      filter          = "metric.type = \"run.googleapis.com/request_count\" AND ${local.cloud_run_resource_filter} AND resource.labels.service_name = \"${var.service_name}\" AND metric.labels.response_code_class = \"5xx\" AND metric.labels.response_code != \"503\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "0s"

      aggregations {
        alignment_period     = "60s"
        per_series_aligner   = "ALIGN_DELTA"
        cross_series_reducer = "REDUCE_SUM"
        group_by_fields      = ["metric.labels.response_code"]
      }

      trigger {
        count = 1
      }
    }
  }

  alert_strategy {
    auto_close = "1800s"
  }
}

# Every configured historical year exists in the archive since the backfill and
# the live feed writes the current one every run, so the historical feed's
# archive read should serve every year it was configured to. Anything less is
# a defect somewhere: an unreadable object, a deleted one, or a configured
# range that outran the archive. The read event says which years and why.
resource "google_monitoring_alert_policy" "archive_read_gap" {
  display_name          = "[Terraform] Archive read gap"
  combiner              = "OR"
  enabled               = true
  notification_channels = var.notification_channel_ids
  severity              = "WARNING"
  user_labels           = local.paging_alert_labels

  documentation {
    subject   = local.alert_subject.archive_read_gap
    mime_type = "text/markdown"
    content = join("\n\n", [
      "A historical temperature refresh served fewer years than it was configured to. The matched entry names the location and the years that were absent from the archive or could not be read; the plots show them as gaps. Check the archive objects for that source (DATA_PIPELINE.md \"The archive\").",
      local.alert_guidance.archive_read_gap,
    ])
  }

  conditions {
    display_name = "Historical archive read not complete"

    condition_matched_log {
      filter = "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"${var.job_name}\" AND jsonPayload.component=\"archive\" AND jsonPayload.operation=\"hydrate\" AND jsonPayload.outcome!=\"success\""

      label_extractors = {
        location = "EXTRACT(jsonPayload.location)"
        outcome  = "EXTRACT(jsonPayload.outcome)"
      }
    }
  }

  alert_strategy {
    auto_close = "1800s"

    notification_rate_limit {
      period = "3600s"
    }
  }
}
