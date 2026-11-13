# Monitoring

The reference deployment's monitoring on Google Cloud: the metrics, alert
policies, dashboard, uptime check, and log queries built on the
application's events. ARCHITECTURE.md "Logging" owns the events' shape and
fields, DATA_PIPELINE.md owns what the pipeline's events mean, and this
document owns what is built on them. [monitoring/README.md](monitoring/README.md)
says how to apply the Terraform that creates them; [README.md](README.md) is
the deployment itself.

## Shape

Application code writes structured events to stdout. Cloud Logging turns the
events into log-based metrics by extraction rules that Terraform owns. Cloud
Monitoring evaluates alert policies over those metrics and draws the
dashboard. An external uptime check probes the site. Nothing in the
application calls a monitoring API, carries a provider SDK, or exports
telemetry itself.

Why: the job is a bounded process that exits within a minute, and the web
servers scale to zero. Neither can be scraped, and an in-process exporter
would have to flush before exit or lose its batch. Events on stdout survive
both, cost the application nothing, and keep the application portable: the
same events feed a different backend's extraction rules.

Four questions are kept separate, and each has its own signal:

| Question | Signal |
| --- | --- |
| Can users reach the site? | the uptime check on `/api/healthy` |
| Is the job running? | the capture run heartbeat |
| Is a coherent generation being published and loaded? | publish, freshness, and load events |
| Is each feed current enough for its purpose? | per-feed age thresholds |

## Events

Both manifests set `SHALLWESWIM_LOG_FORMAT=json`, so each process emits one
JSON object per line with `severity`, `message`, `logger`, `source`, and the
approved structured fields listed in ARCHITECTURE.md "Logging", which also
states the severity meanings and why no field is unbounded. Under that
format the web server disables Uvicorn access logs, because Cloud Run writes
its own request log for every request under `httpRequest`.

One completion event per unit of work, with `component` and `operation`
naming it and `outcome` from a short set. DATA_PIPELINE.md defines what each
pipeline event means; this table is the map from event to metric.

| Event | Emitted by | Outcomes | Fields beyond the pair | Metrics |
| --- | --- | --- | --- | --- |
| `updater` / `feed_update` | every feed update attempt (`core/feeds.py`), in the job and the local entry point | `success`, `unavailable`, `failed` | `location`, `feed`, `provider`, `duration_ms`, `record_count` on success | `feed_updates`, `feed_update_duration_ms`, `feed_records` |
| `plot` / `plot_generation` | each plot harvested from the process pool (`core/manager.py`) | `success`, `failed` | `location`, `feed`, `duration_ms` as submit-to-harvest latency, which includes queueing and CPU starvation | `plot_generations`, `plot_availability_latency_ms` |
| `archive` / `merge` | each partition merge (`archive/merge.py`) | `success`, `unchanged`, `failed` | `source_identity`, `duration_ms`, `attempt_count`, `incoming_count`, `new_count`, `overlap_count`, `revised_count`, `record_count` | `archive_merges`, `archive_merge_duration_ms`, `archive_merge_new_rows`, `archive_merge_revised_rows` |
| `archive` / `hydrate` | the historical feed after reading its years from the archive (`core/feeds.py`), once per refresh | `success` (every configured year served), `partial`, `failed` (none) | `location`, `feed`, `record_count` as rows read; the message names the years absent or unreadable | none; the archive read gap policy matches the event |
| `updater` / `run` | the job's run summary (`update.py`) | `success`, `partial`, `failed` | `duration_ms`, `record_count`, `new_count`, `revised_count`, `run_id` | `updater_runs`, `updater_run_duration_ms` |
| `updater` / `backfill` | the backfill walk's summary (`update.py`) | `success`, `partial`, `failed` | as `run` | none, deliberately: a hand-run walk must not look like a scheduled run |
| `snapshot` / `publish` | each publish attempt (`snapshot/publish.py`) | `success`, `unchanged`, `skipped`, `failed` | `generation_id`, `duration_ms`, `record_count` as objects written, `run_id` | `snapshot_publishes`, `snapshot_publish_duration_ms` |
| `snapshot` / `freshness` | one per location and configured feed per publish | `success`, `held` (not due, entry fetched), `carried` (failed, unreached, or held with a failing entry), `stale` (carried past the feed's own interval plus the health buffer), `absent` | `location`, `feed`, `age_seconds` (none when absent) | `snapshot_feed_age_seconds` |
| `snapshot` / `gc` | the sweep after each publish (`snapshot/gc.py`) | `success`, `blocked` (an unparsable manifest, including one a newer schema version wrote, kept every object; logged at ERROR naming it, and it repeats every run until the manifest is removed; an older schema version's manifest never blocks), `deferred` (the current pointer names an older schema version's manifest, which a previous build may still serve, so no object was deleted; logged at WARNING, and it lasts until the new version promotes a generation), `failed` | `duration_ms`, `record_count` as objects deleted (on GCS it can fall short when a retried delete finds the object already gone), `skipped_count` as deletion candidates the store refused because they changed after the listing (a concurrent publisher's touch, or any metadata change made outside this code; a candidate already gone is not counted) | `snapshot_gcs` |
| `snapshot` / `load` | each web server load that does work (`snapshot/refresh.py`) | `success`, `failed` | `generation_id` (on failure, the generation being loaded, or the one still served if the pointer read failed), `duration_ms`, `record_count` as objects read, `age_seconds` as publication-to-load lag | `snapshot_loads`, `snapshot_load_duration_ms`, `snapshot_load_lag_seconds` |

`/api/status` reports per-feed health for a person reading it and is not a
metric source: a scraped status would describe one instance's loaded copy,
while the events describe the job's and every instance's work.

## Metrics

Nineteen log-based metrics, all named `shallweswim_<name>` under
`logging.googleapis.com/user`, all `DELTA`, defined in
`infra/monitoring/logging_metrics.tf`. Every filter first restricts to the
Cloud Run service `shallweswim` or the Cloud Run job `shallweswim-capture`,
then to the event's `component` and `operation`. Distributions use twenty
doubling buckets from one (durations, ages) or twelve quadrupling buckets
from one (row counts).

| Metric | Event | Kind, unit | Value | Labels |
| --- | --- | --- | --- | --- |
| `feed_updates` | feed_update | counter | one per event | location, feed, provider, outcome |
| `slow_live_feed_updates` | job live_temps feed_update above 45 s | counter | one per event | location |
| `feed_update_duration_ms` | feed_update | distribution, ms | `duration_ms` | location, feed, provider, outcome |
| `feed_records` | feed_update with outcome success | distribution, records | `record_count` | location, feed, provider |
| `plot_generations` | plot_generation | counter | one per event | location, feed, outcome |
| `plot_availability_latency_ms` | plot_generation | distribution, ms | `duration_ms` | location, feed, outcome |
| `archive_merges` | merge | counter | one per event | source, outcome |
| `archive_merge_duration_ms` | merge | distribution, ms | `duration_ms` | source, outcome |
| `archive_merge_new_rows` | merge | distribution, records | `new_count` | source |
| `archive_merge_revised_rows` | merge | distribution, records | `revised_count` | source |
| `updater_runs` | run | counter | one per event | outcome |
| `updater_run_duration_ms` | run | distribution, ms | `duration_ms` | outcome |
| `snapshot_publishes` | publish | counter | one per event | outcome |
| `snapshot_publish_duration_ms` | publish | distribution, ms | `duration_ms` | outcome |
| `snapshot_feed_age_seconds` | freshness | distribution, s | `age_seconds` | location, feed, outcome |
| `snapshot_gcs` | gc | counter | one per event | outcome |
| `snapshot_loads` | load | counter | one per event | outcome |
| `snapshot_load_duration_ms` | load | distribution, ms | `duration_ms` | outcome |
| `snapshot_load_lag_seconds` | load | distribution, s | `age_seconds` | outcome |

Two facts about log-based metrics shape everything built on them. Samples
exist only for log entries written after the metric was created; nothing is
backfilled. And a label's description is immutable: changing it replaces the
metric and erases its history, which is why `snapshot_feed_age_seconds`
still describes its outcome label as "success or carried" although the
outcome set gained `held`, and `snapshot_gcs` still describes its outcome
label as "success or failed" although the outcome set gained `blocked` and
`deferred`.

## Alert policies

The policies below concern the application, all Terraform's, in
`monitoring/alert_policies.tf` and `monitoring/uptime.tf`. Every one
notifies the project's channels (`mode=paging`) except a policy still in
shadow, which the table marks: it opens incidents and notifies nobody
(`mode=shadow`, `[Shadow]` in its display name).

Why the promoted ones page: each threshold was first run for forty hours of
the ten-minute cadence with no channel attached, and none fired except the
load lag policy on a load while the job was paused for a deploy, which was a
real gap. A page that turns out to be an operator's own deploy is acceptable,
because it is easy to attribute; a policy that pages nobody catches nothing. A new policy starts
without channels and is promoted the same way (monitoring/README.md).

The channels are created in the console and referenced by id from the
operator's environment, so no address is in the repository.

### Terraform policies

| Policy | Resource | Condition | Severity |
| --- | --- | --- | --- |
| Capture job heartbeat | job | no `updater_runs` sample with outcome `success` or `partial` for 30 minutes, three missed runs; a partial run still proves the job ran | CRITICAL |
| Snapshot publish heartbeat (shadow) | job | no `snapshot_publishes` sample with outcome `success` or `unchanged` for 30 minutes, three runs; the heartbeat's window, so one failed publish that the next run recovers opens nothing. It catches a job that runs but publishes nothing, which the run heartbeat cannot see, since a run whose publish fails still reports success or partial | CRITICAL |
| Archive merge failures | job | any `archive_merges` with outcome `failed` in a one-hour window, per source | WARNING |
| Snapshot feed stale | job | a freshness event with outcome `stale`: the job's own verdict that a carried frame is older than that feed's interval plus fifteen minutes, so no threshold lives here; one notification when a location's feed goes stale, then at most every twelve hours, because carried data is not something to act on hourly | WARNING |
| Snapshot load lag | service | a load event with `age_seconds` above 1800, three cadences; catches an instance whose refresh path is stuck, not a job that stopped publishing | WARNING |
| Snapshot load failures | service | more than two `snapshot_loads` with outcome `failed` in fifteen minutes; one failure retries a check interval later, repeated ones mean the instance cannot read the store | WARNING |
| Repeated feed failures | job | more than two `feed_updates` with outcome `failed` in a hundred minutes, per location and feed; `unavailable` is excluded. A failing ten-minute feed is attempted every run, so the window holds nine or ten failures while it keeps failing. A failing three-hour or daily feed is attempted on its first five failing runs and then every third run (DATA_PIPELINE.md, "The serving cycle"), so late in a streak its failures arrive thirty minutes apart and the window still holds three; the policy opens on the third failure either way, and stays open while the feed is down. One incident per location and feed, so a second failing feed notifies separately, and the notification subject names both | ERROR |
| Plot generation failure | job | any `plot_generations` with outcome `failed` in five minutes | ERROR |
| Live feed update latency | job | at least three `live_temps` updates with `duration_ms` above 45 s within thirty minutes, per location | WARNING |
| Live plot availability latency | job | a successful `live_temps` plot event with `duration_ms` above 120 s, so a failed or abandoned plot pages only through plot generation failure; the duration is submission to collection and includes queueing in the process pool on purpose, and the first run after a deploy queues live plots for about 80 s behind every historical plot | WARNING |
| Application error | service and job | any application log entry at ERROR or above, request logs and Cloud Audit logs excluded (a denied or failed administrative call against the service or the job is written at ERROR on the same resource but is not the application's), and a feed's failed update excluded with every entry that restates it (every ERROR a client logs, a feed's ERROR while fetching or validating, and the cycle error naming the feed, each tagged as ARCHITECTURE.md "Logging" describes), which the repeated feed failures policy owns, and a failed plot event excluded, which the plot generation failure policy owns; the client ERRORs include two catch-alls that also catch defects in our own code, the `except Exception` blocks around processing after a successful fetch (NDBC, NWIS, CO-OPS) and `request_with_retry`'s "non-retryable error" block around the whole request, so such a defect pages through the repeated feed failures policy instead; the application logs ERROR only for a defect or an exhausted critical operation, so this is the catch-all for failures no other policy anticipated; one notification an hour | ERROR |
| Request 5xx | service | any response in a minute with a `5xx` status other than `503`, from Cloud Run's request count; `503` is the deliberate no-data answer | ERROR |
| Homepage uptime failure | uptime check | the uptime check below fails for five minutes, with missing data counted as failure | CRITICAL |
| Archive read gap | job | a historical refresh's archive read event with any outcome but `success`: a configured year was absent from the archive or could not be read, so the plots have a gap they should not | WARNING |

Freshness has no threshold in monitoring: the job decides it from each
feed's own interval plus fifteen minutes, the rule `/api/status` applies,
and says `stale` on the event, so a new feed or a changed interval changes
what pages without a monitoring change. The load lag and plot latency
policies match exact log values; the live
feed latency policy counts exact over-45-second events by location over
thirty minutes, so an isolated successful retry does not page. Individual
slow updates remain in logs and the duration dashboard. None uses a
distribution percentile for alerting: the
distributions' buckets double in size, and a percentile of one rounds a value
up to the next bucket edge, so a normal 10,800-second historical hold read as
about 16,000 seconds and paged on every hold. The events carry the exact
values, so the comparisons are exact; the distributions stay for the
dashboard, where the rounding is visible but harmless. The counters are
exact and their policies use them. The two heartbeats are absence
conditions, and an absence condition evaluates only a metric that has
produced data, so their silence means nothing until `updater_runs` and
`snapshot_publishes` have samples.

Only the two snapshot load policies watch the service resource, because
loading is the web servers' work. Everything else is the job's: it is the
only process that fetches feeds, draws scheduled plots, and writes the
archive, so the feed, plot, archive, and run policies watch the job resource.

## Responding to alerts

Most notifications describe a provider's outage, which nobody here can fix,
and a few describe a fault in the deployment, which only the operator can.
The policy that fired says which, so the first question is always which
policy, not how many emails.

Why the split is reliable: a feed's failed update is reported only by the
repeated feed failures policy, and a failed plot only by the plot generation
failure policy, so the application error policy fires only for an error that
is neither, and the uptime, heartbeat, and request policies watch things no
provider can break.

### Triage

1. Read the latest run summary ([Log queries](#log-queries)). "28 of 29
   feeds published; snapshot publish success" is one feed down and everything
   else served. A missing summary or a failed publish is the deployment.
2. Read the failing feed's `feed_update` event: it names the location, the
   feed, the provider, and the error.
3. Request the URL in that error by hand. A timeout, a refused connection,
   or a `5xx` is the provider's outage. A `4xx`, a changed format, or a
   validation error is a change this code has to follow.

### What each policy asks of the operator

Every notification carries its own answer. The subject leads with the
urgency and names the location and feed where the policy has them, as in
`[Wait] Feed stale: nyc tides`, and the body ends with what to do.

The wording has one source, `monitoring/alert_responses.json`: Terraform
builds each policy's subject and body from it, and
`tests/test_alert_responses.py` fails when this table, the file, and the
policies in the module stop agreeing. Change the file and this table
together.

| Policy | Urgency | What to do |
| --- | --- | --- |
| Homepage uptime failure | Act now | Check the service's status and serving revision, then its request log. Revert the last deploy if it started there. |
| Capture job heartbeat | Act now | Check the job's executions and whether its scheduler job is paused, then run the job by hand to see the failure. |
| Snapshot publish heartbeat | Act now | Read the latest run summaries and their publish events; a failed publish names its error. If the capture job heartbeat is open too, the job is not running; follow that policy instead. |
| Request 5xx | Act today | Read the request log for the URL and traceback. This is a defect. |
| Application error | Act today | Read the matched entry and fix the defect it names. A feed's failed update and a failed plot never reach this policy. |
| Plot generation failure | Act today | Read the plot event. The last good plot stays up; a failure that repeats for one location is a defect in that plot's data handling. |
| Snapshot load failures | Act today | Check the service identity's access to the bucket and that the published pointer exists. Instances keep serving the generation they have. |
| Snapshot load lag | Act today if it repeats | One after a deploy or a cold start is expected. Repeats mean the refresh path is stuck; a new revision clears it. |
| Archive merge failures | Act when it repeats | A single failure against an equally recent claim recovers on the next run. Repeats mean the store or the merge path is broken. |
| Archive read gap | Act this week | Check the archive objects for that source. The plots show the year as a gap until it is restored. |
| Repeated feed failures | Wait, then check once | Request the URL in the feed's error by hand. A timeout, refused connection, or 5xx is the provider's outage and needs nothing; a 4xx, a changed format, or a validation error is a code change. The incident closes on its own after the feed recovers; for a three-hour or daily feed it can also close while the feed is still failing, because the job then attempts it only every third run, so check the feed's latest feed_update before calling it recovered. |
| Snapshot feed stale | Wait | Nothing while the provider is down: the site is serving the feed's last good frame. Act only if the outage outlasts the carried predictions. |
| Live feed update latency | Wait | Nothing unless it lasts days; the fetches are succeeding. Then look at the provider's response times. |
| Live plot availability latency | Wait once | A single run is noise. Every run means the process pool is starved, which is a defect. A plot that failed or was abandoned is reported by plot generation failure instead. |

### A provider outage

The expected one: a single provider stops answering. One feed fails on every
run, the job reports a partial run, every other location is served on time,
and the affected location keeps its last good frame, marked stale.

Notifications: one from repeated feed failures at the third failed run,
naming the location and feed; one from snapshot feed stale when the frame
ages past its interval, then at most every twelve hours; and one resolution
when the feed recovers. Nothing else should fire. An application error
arriving alongside is a separate problem and deserves its own look.

Nothing needs doing while the provider is down, with three exceptions:

- **The carried frame runs out.** Predictions are fetched for a few days
  ahead, so a tide or current feed down for longer than that has nothing
  left to show. Live temperature is stale as soon as it is carried.
- **The error is not the provider's.** Triage step 3 says so, and then it
  is a code change, not a wait.
- **Several providers fail at once.** Unrelated providers do not go down
  together; suspect the deployment's network or a dependency instead.

A provider that stays down for days is a decision about the location's
source, which is a configuration change (NEW_LOCATION.md), not an incident.

## Dashboard

One dashboard, "Shall We Swim Operations [Terraform]", fifteen tiles from
`infra/monitoring/dashboard.tf`:

| Tiles | What they show |
| --- | --- |
| Feed updates per 5 minutes by outcome; feed update duration p95 by feed; published feed record count p50 by feed | the job's feed events |
| Plot completions per 5 minutes by outcome; plot availability latency p95 by feed | the job's plot events |
| Capture runs per hour by outcome; snapshot publishes per hour by outcome; snapshot collections per hour by outcome | the job's run, publish, and sweep counters |
| Archive merges per hour by outcome; archive merge duration p95 by source per hour | the merge counter and duration |
| New observations per hour by source (estimated); revised observations per hour by source (estimated) | the row-count distributions, summed with the Monitoring Query Language's `sum_from`, because the plain widget cannot sum a distribution; the totals are histogram estimates, and the exact counts are in the merge events |
| Snapshot feed age max by feed per hour | the freshness distribution, the signal that a feed is stuck on carried data |
| Snapshot loads per hour by outcome; snapshot load lag p99 per hour | the web servers' load events |

Request volume, latency, response classes, and instance counts are Cloud
Run's own metrics and are read in its console, not on this dashboard.

## Uptime check

"shallweswim API Healthy Uptime Check" requests
`http://shallweswim.today/api/healthy?uptime` every 60 seconds from Google's
static-IP checkers with a 30-second timeout, sends `X-HealthCheck: uptime`,
and accepts any `2xx`. The request is plain HTTP, so each probe appears twice
in the request log: the redirect and the HTTPS request that follows it. Its
user agent is `GoogleStackdriverMonitoring-UptimeChecks`, which the queries
below filter on. The check and its policy are in `monitoring/uptime.tf`;
the check was imported from the console so it kept its id and history.

`/api/healthy` (alias `/api/health`) answers 200 while the instance has a
loaded generation in which any location has data, and 503 otherwise, so one
station outage never fails the check and an instance whose startup load
failed fails it until an elected request loads a generation.

## Log queries

Use `gcloud` with the credentials from `.env` (`CLOUDSDK_CORE_PROJECT`,
`GOOGLE_APPLICATION_CREDENTIALS`, `CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE`),
never `gcloud auth`.

Cloud Run request logs keep status, URL, latency, and user agent under
`httpRequest`; application events keep their message and structured fields
under `jsonPayload`. `textPayload` is usually empty for both. Cloud Run
reports many `4xx` responses at WARNING, so `severity>=WARNING` alone is noisy
and mostly bot scans for paths such as `/wp`, `/wordpress`, and `/api/health`.
After a deploy, filter to the latest ready revision so older revisions do not
hide current health.

Service status and the serving revision:

```bash
gcloud run services describe shallweswim \
  --region="$CLOUDSDK_RUN_REGION" \
  --format='yaml(status.url,status.conditions,status.traffic,status.latestReadyRevisionName,status.latestCreatedRevisionName)'
```

Current revision `5xx` request errors:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="shallweswim" AND resource.labels.revision_name="REVISION_NAME" AND httpRequest.status>=500' \
  --limit=50 \
  --format='table(timestamp,severity,httpRequest.status,httpRequest.requestMethod,httpRequest.requestUrl,httpRequest.latency,httpRequest.userAgent)'
```

Current revision `4xx` request warnings, often bot noise:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="shallweswim" AND resource.labels.revision_name="REVISION_NAME" AND httpRequest.status>=400 AND httpRequest.status<500' \
  --limit=30 \
  --format='table(timestamp,severity,httpRequest.status,httpRequest.requestMethod,httpRequest.requestUrl,httpRequest.latency,httpRequest.userAgent)'
```

Uptime check results:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="shallweswim" AND httpRequest.userAgent:"GoogleStackdriverMonitoring-UptimeChecks"' \
  --limit=20 \
  --format='table(timestamp,severity,httpRequest.status,httpRequest.requestMethod,httpRequest.requestUrl,httpRequest.latency,resource.labels.revision_name)'
```

A time window:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="shallweswim" AND timestamp>="2026-02-18T20:00:00Z" AND timestamp<="2026-02-18T21:00:00Z"' \
  --limit=100 \
  --format='table(timestamp,severity,httpRequest.status,httpRequest.requestUrl,jsonPayload.message,textPayload)'
```

Full JSON for errors:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="shallweswim" AND severity>=ERROR' \
  --limit=20 --format=json
```

Application events by message content:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="shallweswim" AND jsonPayload.message:"san"' \
  --limit=30 --format='table(timestamp,severity,jsonPayload.message)'
```

The job's run summaries and one execution's events:

```bash
gcloud logging read \
  'resource.type="cloud_run_job" AND resource.labels.job_name="shallweswim-capture" AND jsonPayload.operation="run"' \
  --limit=6 --format='value(timestamp,jsonPayload.outcome,jsonPayload.duration_ms,jsonPayload.message)'

gcloud logging read \
  'resource.type="cloud_run_job" AND resource.labels.job_name="shallweswim-capture" AND labels."run.googleapis.com/execution_name"="EXECUTION_NAME"' \
  --limit=100 --format='value(timestamp,severity,jsonPayload.message)'
```

Which instances loaded the current generation, and how far behind:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="shallweswim" AND jsonPayload.operation="load"' \
  --limit=20 --format='value(timestamp,jsonPayload.outcome,jsonPayload.duration_ms,jsonPayload.age_seconds,jsonPayload.message)'
```

## Applying changes

The metrics, the dashboard, the uptime check, and the alert policies are
applied from `monitoring/` with a dedicated Terraform identity;
[monitoring/README.md](monitoring/README.md) is the how-to,
including the state bucket, impersonation, the plan and apply commands, the
mock-provider test, the ten-minute wait before a new metric's policies can be
applied, and how a policy is promoted. Only the notification channels are
managed in the console.
