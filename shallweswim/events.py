"""The structured log event values that monitoring matches.

Each unit of pipeline work emits one completion event named by `component`
and `operation`, with an `outcome` from a short set (ARCHITECTURE.md
"Logging"). The log-based metrics and alert policies under infra/monitoring
filter on exact values of those fields, so every value a filter names is a
constant here and the emit sites use the constant.
tests/test_log_event_contract.py fails when a filter names a value this
module lacks, or a field that `logging_utils.STRUCTURED_FIELDS` would drop.
Values no filter names may stay literals at their emit site.
"""

COMPONENT_ARCHIVE = "archive"
COMPONENT_CLIENT = "client"
COMPONENT_PLOT = "plot"
COMPONENT_SNAPSHOT = "snapshot"
COMPONENT_UPDATER = "updater"

OPERATION_FEED_UPDATE = "feed_update"
OPERATION_FRESHNESS = "freshness"
OPERATION_GC = "gc"
OPERATION_HYDRATE = "hydrate"
OPERATION_LOAD = "load"
OPERATION_MERGE = "merge"
OPERATION_PLOT_GENERATION = "plot_generation"
OPERATION_PUBLISH = "publish"
OPERATION_RUN = "run"

OUTCOME_FAILED = "failed"
OUTCOME_PARTIAL = "partial"
OUTCOME_SUCCESS = "success"
OUTCOME_UNCHANGED = "unchanged"

# The per-feed freshness event's outcomes, judged from the entry the manifest
# publishes: the run's own entry is published (success); the manifest keeps a
# current fetched entry unchanged, because the feed was not due or a newer
# publisher's fetch was kept over this run's fetch or failure (held); the
# manifest carries the last published entry of a failed or unreached feed
# forward, or a failing base entry (carried); or the feed is configured with
# nothing to serve (absent). A carried feed whose served frame is
# older than its own interval plus the health buffer, the rule /api/status
# applies, is stale instead; the verdict is the job's, from the feed's own
# interval, so the one alert policy on it needs no thresholds.
FRESHNESS_SUCCESS = OUTCOME_SUCCESS
FRESHNESS_HELD = "held"
FRESHNESS_CARRIED = "carried"
FRESHNESS_STALE = "stale"
FRESHNESS_ABSENT = "absent"
