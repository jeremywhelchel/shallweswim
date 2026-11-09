# Data Pipeline

The job, the bundle, and the web servers. This document owns the rules for
how observations are fetched, archived, published, and served. README.md says
how to run each piece; ARCHITECTURE.md maps the code; infra/MONITORING.md owns the
metrics and alerts built on the events named here.

## Shape

Two processes, one store, and a data layer between the providers and the
site. The **job** (`shallweswim.update`) is the only process that contacts a
provider. On each run it fetches the feeds that are due, merges the
observations they return into the **archive**, builds the served frames,
draws the plots, and publishes one immutable **generation**, the bundle, into
object storage. The **web servers** (`shallweswim.web`) load the current
generation into memory and serve every request from it. There is no
database: the store holds plain content-addressed objects, and the web
servers only read them.

```text
providers
  CO-OPS, NDBC, NWIS, CSPF, Irish Lights: observations
  CO-OPS, Marine Institute, harmonic model: tide and current predictions
        │
        │ fetch, by the job only: live readings every run,
        │ the current year on the historical interval,
        │ and a one-time backfill of what a provider still holds
        ▼
┌──────────────────────────────────────┐   ┌───────────────────────────────┐
│ observations                         │   │ predictions                   │
│ raw, native cadence, with product    │   │ fetched daily, served as      │
└──────────────────┬───────────────────┘   │ fetched, never archived       │
                   │ merge                 └───────────────┬───────────────┘
                   ▼                                       │
┌──────────────────────────────────────┐                   │
│ archive                              │                   │
│ one object per source and UTC year   │                   │
│ ranked merge, never deleted          │                   │
└──────────────────┬───────────────────┘                   │
                   │ read every configured year            │
                   ▼                                       ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ served frames and plots                                                  │
│ serving index, hourly resample, validation                               │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │ publish
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ bundle: immutable generations in the store                               │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │ load, every minute
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ web servers: the loaded generation answers every request                 │
└──────────────────────────────────────────────────────────────────────────┘
```

The archive is the layer that makes the site independent of any provider's
memory. Observations flow one way into it, from the live feeds every run,
from the historical feed's top-up of the current year on its interval, and
from the one-time backfill of whatever a provider still holds, and served
history is read from it alone (see [The archive](#the-archive)). For a
provider that publishes no history, the archive is the only history there
is, and it grows from the day the location is added. Predictions are the
exception: a tide or current prediction is fetched daily and served as
fetched, because a prediction is not an observation and has no history
worth keeping.

Why: fetching, plotting, and serving used to share one process, so background
progress was tied to the lifecycle and resources of whatever instance was
answering requests, and instances disagreed about the data. Moving all fetching
into a bounded job with a shared store means one coherent dataset for every
instance, no provider latency on a request, and observations that survive a
provider taking them down.

The **local entry point** (`shallweswim.local`) runs the job's publishing
cycle on a timer inside the web app's process against a local store, so one
command still gives a working site. It composes the two halves rather than
adding a mode to either: it wraps the app's lifespan, runs the first cycle and
loads its generation before the server accepts a request (setting
`app.state.snapshot_empty_severity` to INFO first, so the app's startup on an
empty store logs that nothing is published yet rather than ERROR), then keeps
publishing on the cadence (`DEFAULT_CADENCE_MINUTES`, 10) and cancels that
task at shutdown. The web app opens no HTTP session, so the local entry point
opens the one its cycles fetch over; the pool they plot in is the app's. Its
`--historic-years N` (`LOCAL_HISTORIC_YEARS`, 10, counting the current year)
floors every historical temperature range, because a fresh local store has an
empty archive and the configured ranges reach back decades, so every year
before the floor would only be read and reported as a gap.

### Store locators

Every store comes from `archive/store.py`'s `object_store(locator)`:

| Locator | Store |
| --- | --- |
| a bare name, such as `my-archive-bucket` | a GCS bucket |
| anything containing `/`, such as `./local-store` | a directory on disk |
| the literal `memory` | one in-process store |

The `ObjectStore` protocol is `read`, `exists`, `compare_and_swap`,
`list(prefix)` returning each key with its last update time and an opaque
token, `touch(key)`, which advances an existing object's update time and token
without changing its content, `delete(key)`, which an absent key satisfies,
and `delete_if_unchanged(key, token)`, which deletes only while the object
still has the token a listing reported. A touch and a conditional delete of
the same key are atomic with respect to each other: GCS uses the object's
`updated` time, a metadata patch, and generation and metageneration
preconditions; a directory uses the file's modification time and inode under
the key's lock. All three stores answer them identically, so a locator kind is
never a code path.

Three environment variables carry locators:

| Variable | Who sets it | Access |
| --- | --- | --- |
| `SHALLWESWIM_ARCHIVE_BUCKET` | the job | writes the archive and the bundle; required by the job, which fetches only in order to archive |
| `SHALLWESWIM_ARCHIVE_READ_BUCKET` | the job, local development | reads the archive the historical feed serves from; the job defaults it to the archive bucket on a capture-only run |
| `SHALLWESWIM_SNAPSHOT_READ_BUCKET` | the web servers | reads `published/`; required, because a web process with no store has nothing to serve |

The local entry point sets all three to one locator in its own process,
unconditionally, so a local run can never reach the operator's bucket. In the
reference deployment the job identity holds `roles/storage.objectUser` on the
archive bucket and the web runtime and local operator identities hold
`roles/storage.objectViewer`; the local operator opens itself an expiring
write window for a backfill or a repair. infra/README.md "Identities"
defines each identity and what it may do.

## The job's cycle

One run is bounded: it starts, does one cycle, and exits. Production runs it
every ten minutes (`JOB_CADENCE`) with `SHALLWESWIM_SNAPSHOT_PUBLISH=1`.

### Schedule restoration

The current generation's manifest is the job's persisted feed schedule. Before
a location's cycle, `restore_schedule` gives each feed the lifecycle state
(ARCHITECTURE.md section 6, "Feed Lifecycle") that `feed_state.restored_state`
derives from the manifest entry naming the same `source_identity`:

- A feed the manifest does not describe, or describes from a different
  source, stays unfetched and fetches as a fresh feed does.
- A `fetched` entry is due at its next fetch time, but never
  later than the frame's fetch time plus the feed's current interval, so a
  changed interval takes effect on the next run rather than after the old one
  elapses. Due before the next run starts (now plus the cadence), it stays
  unfetched and fetches now; due later, it is **held**: it is not fetched, and
  the new manifest keeps its entry and its plots exactly as published. An
  entry with no next fetch time from a feed with no interval is held for good.
- A `failing` entry restores as held failing (`HeldFailing`), with its failure
  count and last error, so its next failure climbs the retry ladder rather
  than restarting it. Its due time has no interval ceiling, because the ladder
  already caps it. Due
  before the next run starts, it fetches now; due later, it is **held** like a
  fetched entry that is not due: the run does not attempt it, and the new
  manifest keeps its entry byte for byte.

`--full-history` skips restoration, so every feed fetches. So does a current
manifest an older schema version wrote ("What a manifest carries").

Why: a fresh feed is always due, so without restoration a bounded run would
refetch everything every ten minutes. With it each feed keeps its own
interval whatever the cadence is, and a feed due just after a run would
otherwise wait a whole cadence past its interval.

| Feed | Interval (`EXPIRATION_PERIODS`) |
| --- | --- |
| live temperature | 10 minutes |
| historical temperature | 3 hours |
| tide predictions | 24 hours |
| current predictions | 24 hours |
| observed currents | 10 minutes, the live temperature interval: a reading, not a prediction |

### The serving cycle

Locations run concurrently, each in its own `LocationDataManager`:
`update_once()` updates the feeds that are due, and
`wait_for_plots()` awaits the plots it submitted to the process pool, bounded
by `PLOT_HARD_TIMEOUT` (300 s). Each location collects its own plots as soon
as its own feeds finish, so a provider that holds one location up delays only
that location's plots. A feed whose update raises has already logged
the failure at ERROR and scheduled its retry; the cycle re-enters and updates
the feeds after it, one re-entry per feed at most.

A failed fetch schedules the next attempt through the shared retry ladder
(`FEED_RETRY_INTERVALS`: 1, 2, 5, 10, 20, 30 minutes), indexed by the feed's
consecutive failure count; a step longer than the feed's own interval is cut
to the interval. The count is restored from the manifest, so the ladder climbs
across runs, and the job can act on a step only at a run: restoration
attempts a feed whose retry falls due before the next run starts. With the
ten-minute cadence that makes the attempt pattern depend on the interval:

- A ten-minute feed (live temperature, observed currents) has every step cut
  to ten minutes, so it is attempted on every run while it fails.
- A longer feed (historical temperature, predictions) is attempted on each of
  its first five failing runs, because the 1, 2, 5, and 10 minute steps all
  fall due before the next run. The 20-minute step then skips one run and the
  30-minute step two, so from the fifth failure on it is attempted every third
  run (runs 1 to 5, 7, 10, 13, and so on, which
  `tests/test_update_job.py` pins). A due feed the cycle never reaches, because a defect stopped the
cycle before it, is **unreached**: its entry is carried unchanged, but it
counts as unpublished and its freshness warns (see
[Carry-forward](#carry-forward)).

### Capture

When a temperature feed or an observational currents feed fetches
successfully, its raw client frame is merged into the archive (see
[The archive](#the-archive)) before the feed's serving frame is derived.
Prediction feeds, tides and NOAA current predictions, never enter the
archive. Archive failures are logged as failed merge events and change neither
the feed's success nor its schedule.

The historical temperature feed's refresh is a top-up capture followed by
a read of every configured year from the archive, so that the archive is the only source of served history (see
[Reading from the archive](#reading-from-the-archive)). On its interval the feed fetches the current year
from the provider and merges it into the archive, as a capture only; it then
builds its served frame from the archive. A provider that offers no history is
not a special case: its archive begins with its live feed's first capture and
its history grows from there.

### Publishing and the sweep

After the cycle the job builds every location's snapshot, publishes one
generation (see [The bundle](#the-bundle)), and then sweeps superseded
generations (see [Garbage collection](#garbage-collection-and-retention)). A
publishing run requires `SHALLWESWIM_ARCHIVE_READ_BUCKET` as well, because a
generation carries the full historical range, which is read from the archive.
Publication and the sweep each log their own event and isolate their own
failures: the run's outcome and exit code belong to the capture cycle.

### The capture-only run

Without `SHALLWESWIM_SNAPSHOT_PUBLISH=1` a run fetches only the archivable
feeds, live temperatures, historical temperatures, and observational currents,
once each, and archives what they return. It fetches no predictions, draws no
plots, and publishes nothing. The historical feed's top-up fetches the current
year; it still serves from the archive, so the run sets
`SHALLWESWIM_ARCHIVE_READ_BUCKET` to the archive bucket when the environment
does not, and `--full-history` widens the range it serves rather than what it
fetches. Locations run concurrently and each location's feeds run in
sequence.

### Run summary

Each run ends with one structured event, `component=updater`
`operation=run`, whose `outcome` is `success` when every attempted feed holds
data afterwards, `partial` when only some do, and `failed` when none do. A
held feed counts as published, because the generation it was restored from
keeps serving its frame and its own schedule says that frame is current. An
unreached feed counts as unpublished, so a run a defect stopped is `partial`
or `failed`, never `success`. The event carries `duration_ms`, `record_count`
(served rows), `new_count` and `revised_count` (archive rows), and `run_id`,
which is the platform's execution name when it provides one. A publishing run
names the publish outcome in its message. Exit code is 0 for `success` and
`partial`, 1 for `failed` or a run that raised.

The summary is logged before the plot process pool shuts down, and the
shutdown cancels queued work. A plot worker abandoned after
`PLOT_HARD_TIMEOUT` keeps running and the shutdown waits for it, so the
platform's task timeout may kill the process there; the summary of a run that
published is already in the log, and the heartbeat does not read it as a run
that never happened. There is no cycle timeout of its own.

## The bundle

A generation is an immutable manifest referencing immutable content-addressed
objects, written into the store under `published/`:

| Key | Content |
| --- | --- |
| `published/objects/sha256-<digest>.parquet` | one served feed frame |
| `published/objects/sha256-<digest>.svg` | one plot |
| `published/manifests/<generation_id>.json` | one generation's manifest |
| `published/current.json` | the pointer naming the current manifest |

Objects are named by their content, so writing one is create-only and an
identical key already present is reuse, which touches the existing object
(see [Garbage collection](#garbage-collection-and-retention)). Objects are
written first, the
manifest second, and the pointer last, replaced conditionally against the
version the publisher read when publication began, so a reader sees either the
whole previous generation or the whole new one, and two publishers cannot move
the pointer backward. A manifest whose locations equal the current manifest's
is not written at all: the publish outcome is `unchanged`, but only after
each object the run serialized is checked with one metadata request
(concurrently; carried objects were checked at assembly, see
[Carry-forward](#carry-forward)). If one is missing, removed outside the
protocol, a WARNING names the keys and the run publishes through the normal
path instead, so the write recreates the object and a new generation is
promoted conditionally (infra/README.md "Repairing a missing published
object"). The check runs only on that path, which a run rarely takes, since
live temperatures change nearly every run. A run in which no location holds
data publishes nothing and reports `skipped`.

The generation id is `<published_at to the second, UTC>-<run_id>`, sortable
and unique across publishers starting in the same second.

### What a manifest carries

A manifest has a `schema_version` (`SCHEMA_VERSION`, 2), the generation id,
`published_at`, the previous generation id, and one entry per location. A
location entry has one `FeedObject` per served feed and one `PlotObject` per
plot:

| Feed object field | Meaning |
| --- | --- |
| `key`, `size_bytes` | the Parquet object, checked on load |
| `source_identity` | the feed's `citation_key` |
| `fetch_timestamp` | when the served frame was fetched |
| `next_fetch_after`, `expiration_seconds` | the feed's schedule, restored by the next run |
| `record_count` | rows in the served frame |
| `state` | `fetched` or `failing`, the discriminator restoration matches on |
| `consecutive_failures`, `last_error` | on a `failing` entry only, and required there: the failed attempts since the last success (at least one) and the last failure's message |
| `timezone` | the location's timezone |
| `historical` | the historical feed's year diagnostics, when it is one |

A plot object carries its key, size, the feed it was drawn from, and the
`fetch_timestamp` of the frame it was drawn from, which states which feed
state the plot shows. The manager's plot job records that frame at submit
time, so a plot drawn before the feed's latest refresh carries the older
timestamp.

A feed entry is a `fetched` entry when the feed's last attempt succeeded and a
`failing` entry when it failed, serving the last good frame; the model is a
discriminated union, so a fetched entry carrying failure fields, or an entry
with no `state`, does not parse. A failed feed's carried entry becomes
`failing` whatever the base entry was (see "Carry-forward").

Every reader learns a manifest's version first, from the header fields every
version carries (`schema_version`, `generation_id`, `published_at`), before
the strict parse (`SnapshotStore.read_manifest`). A change to the manifest
contract bumps `SCHEMA_VERSION`; a unit test holds a manifest covering every
entry state and optional field to a golden JSON file per version
(`tests/data/manifest_v<N>.json`), so a wire shape change arriving through a
reused API type or a new feed or plot name fails until the version is bumped
and a new golden recorded; a version's golden never changes.
This build reads only version 2. A manifest of an older version than a build
reads is superseded (`SupersededManifest`), not migrated, and nothing reads
its entries.

- The job restores no schedule from it, so every feed fetches as on an empty
  store, and publishes with no base generation, so nothing is carried forward;
  each logs a WARNING. The new generation still names it as previous.
- A web server treats a pointer naming it as no generation published: with
  nothing loaded it has nothing to serve, at the severity of a missing
  pointer, and over a loaded generation it keeps serving that one.
- The sweep collects it by the same age rule as any generation, and it
  protects none of its objects, except that while the current pointer names
  it the sweep deletes no object at all (see "Garbage collection and
  retention").

A manifest a newer version wrote, or one that does not parse at all, is an
error for every reader: the job's run fails, a web load fails, and the sweep
blocks. A build therefore cannot read what a build that writes a version it
does not read publishes, which is why a schema change follows the next
section.

### Changing the manifest schema

A change to the manifest contract keeps every deployed build, and every build
rollback could return to, able to read every retained generation. It ships as
two builds, each deployed by the ordinary deploy:

1. A reader build accepts the current version and the next one in every
   reader (schedule restoration and carry-forward in the job, the web load,
   and the sweep's reachability), translating each into the same in-memory
   states, and still writes the current version. Its reader tests parse a
   hand-written fixture of the next version's manifest; the golden for the
   version it writes stays as it is.
2. Once the reader build is serving and publishing, a writer build raises
   `SCHEMA_VERSION` and writes the next version, recording its golden
   (`tests/data/manifest_v<N>.json`) from the wire-shape manifest
   `tests/test_snapshot_model.py` serializes; that golden and the reader
   build's fixture describe the same shape. The reader build reads what the
   writer build writes, so carry-forward continues across the change and
   rolling back is routing traffic to the reader build's revision, plus the
   job's image when the writer is at fault.
3. The previous version's reader is removed only when no retained generation
   has that version (`RETAINED_GENERATION_AGE`, see "Garbage collection and
   retention") and the reader build is no longer a rollback target. Until
   then the objects and the reader build's image are both kept.

A hard cutover, a build whose readers accept only the new version so that
older generations are superseded as above, is the exception and needs a
stated reason why the two builds cannot work. It costs one run with no
carry-forward and no restored schedule, cold-start failures of the old
service between promotion and the new revision, and a store rebuild for
rollback; the reference deployment's order for it and that rollback are in
[infra/README.md](infra/README.md#deploying-a-manifest-schema-change). Both
halves of the two builds are required: a build that only adds a reader for
the previous version still writes a format the build before it cannot read,
so rollback would again need the store rebuilt. A change confined to the
in-memory model needs no schema change at all; it gets an adapter at the
load boundary (ARCHITECTURE.md "Typing").

### Carry-forward

Every configured feed of every enabled location is reported. Assembly
resolves each feed against the base generation, the one current when
publication began. Because the job's task timeout (1200 s) is longer than its
cadence (600 s), a run that started later may have published that generation
while this run was still fetching, so the base can hold newer data than the
run itself, and the rules below never let a late run regress a feed. One
comparison recurs in them: a `failing` base entry records a **later failure**
than the run's own when its `consecutive_failures` is greater, or equal with
a later `next_fetch_after` (failures only climb the retry ladder; a missing
retry time is never later).

- A feed this run **fetched**, whose entry has a frame from this process,
  keeps the base entry for the same source instead when the base entry's
  `fetch_timestamp` is later than its own. On equal timestamps its own entry
  is published, except that a `failing` own entry yields to a `failing` base
  entry that records a later failure; a `fetched` own entry always wins a
  tie, because this run's success is the more recent observation.
- A **held** feed, one the run did not attempt because it is not due
  (including a restored failing feed whose next retry is not due), keeps the
  base entry byte for byte, failure fields included.
- An **unreached** feed, one due that the run did not attempt because a
  defect stopped the cycle before it, also keeps the base entry byte for
  byte, failure fields included: the run learned nothing about it, so it must
  not erase a recorded error. Unlike a held feed it counts as unpublished in
  the run summary and its freshness is `carried` or `stale`.
- `feed_state.run_result` is the one classification of fetched, held,
  unreached, and failed, judged at the instant the cycle began, after
  schedule restoration: snapshot building and the run summary match on it,
  and the freshness events read the hold record (`FeedHold.result`) snapshot
  building wrote. Restoration holds only a feed due after the next run
  starts, so none is due at that instant; judged at the cycle's end, a cycle
  that outlasted the cadence would turn a held feed unreached.
- A **failed** feed, one whose attempt this run failed with no frame in this
  process, keeps the base entry published for the same source. When that
  entry is `fetched` and its `fetch_timestamp` is later than the failure's
  time (`FeedFailure.failed_at`, the instant the attempt failed), a newer
  publisher fetched the feed after this run failed, and the entry is kept
  unchanged. When that entry is `failing` and records a later failure, a
  newer publisher failed further up the ladder, and it is kept unchanged too.
  Otherwise the object, its fetch timestamp, and its record count stay,
  while the entry becomes `failing` and the failure count, last error, and
  next retry become the feed's own. The count is authoritative, restored
  from the base entry and advanced by this run's failure. A transient
  provider failure never drops last-known-good data from a generation.
- A **plot** follows its feed's chosen entry. When the entry is the base
  generation's (as is, or with this run's failure fields), the plot is the
  base generation's or none, because this run's plot was drawn from an older
  frame than the one served. When the entry is this run's, the plot is this
  run's, or the base generation's when this run produced none (a worker that
  did not finish in time), whose `feed_fetch_timestamp` says it shows an
  older frame. A plot never outlives its feed.
- Nothing is carried for a feed the base generation lacks or published from a
  different source, and a feed or location no longer configured is absent.

Carried objects are referenced by key, never reread or rewritten, so a
repeatedly failing feed publishes a manifest and no object, and an object
this run serialized that assembly set aside for a newer base entry is not
written at all. Each carried key is checked first with one metadata request
to the store (about thirty a run, issued concurrently),
because a generation naming a missing object fails every load, and every
later generation would inherit the key while the feed stays held or failing.
A feed whose base object is missing has no base: it is resolved as if the
base generation lacked it, so a held or failed feed is absent and its plots
go with it, and a WARNING names the location, feed, and key. A missing plot
object is not carried, with the same WARNING. A store error during the check
fails the publish like any other store error.

### Freshness events

After assembly, whether or not the generation is promoted, the job logs one
`component=snapshot` `operation=freshness` event per location and configured
feed with `outcome` `success` (fetched), `held` (not due, as carry-forward
classifies it, with a `fetched` entry, or fetched or failed this run but
published on a newer publisher's `fetched` entry), `carried` (attempted and
failed,
unreached, or held with a `failing` entry, a restored failing feed waiting on
its ladder retry), `stale`, or `absent` and the served frame's
`age_seconds`. A held failing feed still counts as published in the run
summary, but its source failed when last attempted, so between ladder
retries its freshness says so on every run rather than only on the runs
that retry it. Every feed is classified from the entry assembly published:
`success` only when that entry is this run's own; a fetched or failed feed
published on a newer publisher's `fetched` entry is `held`, since its frame is
current, with the stale rule still applied; one published on a `failing`
base entry is `carried`. A carried feed becomes `stale`
once its age passes its own interval plus `HEALTH_CHECK_BUFFER`, the rule
`/api/status` applies, so the verdict comes from the feed's own interval and
the one alert policy on it needs no thresholds. Fetched and held are INFO;
carried, stale, and absent are WARNING. A feed stuck on carried data
therefore shows a growing age even while nothing else changes.

### Publish events

Publication logs one `component=snapshot` `operation=publish` event with
`outcome` `success`, `unchanged`, `skipped`, or `failed`, the generation id,
`record_count` as the objects written, `duration_ms`, and `run_id`. A
promotion conflict, the pointer having moved since the publisher started, is
`failed` and the run keeps its own outcome.

## The web servers

A web server serves only the generation it has loaded. It fetches nothing,
opens no client session, and runs no serving cycle. Its serving state
(`snapshot/refresh.py`) is one explicit value: `Empty` until a load succeeds,
then `Loaded`, which carries the generation, its per-location managers, and
when this instance loaded it. Its lifespan builds the store on a worker
thread, runs one startup load bounded by `INITIAL_LOAD_TIMEOUT_SECONDS` (20),
and starts whether or not that load succeeded. A failed or timed-out startup
load, or a store with no `published/current.json`, is ERROR, because the
instance then has nothing to serve (the local entry point lowers the second to
INFO, see above); `/api/healthy` answers 503 until an
elected request loads a generation, and the platform restarts an instance
that never becomes ready. A failed refresh over a loaded generation is
WARNING.

### Elected refresh

Refresh rides on requests. An HTTP middleware runs on every request, health
checks included, so an idle instance still notices a new generation: when
`CHECK_INTERVAL_SECONDS` (60) have elapsed since the last check and no check
is in flight, that request is elected and awaits the check before its handler
runs; concurrent requests proceed immediately. The check in flight is the
state's lock, and every check is bounded, the refresh by
`REFRESH_TIMEOUT_SECONDS` (20, the startup bound, since a refresh can read a
whole generation), so a hung store read times out as a failed load and
releases the lock instead of stalling refresh for the instance's life. A check
reads `published/current.json`. If it names the loaded generation, nothing
happens above DEBUG. If it is missing, the instance keeps what it holds and
logs WARNING on every check: the pointer has vanished from under a loaded
generation, or nothing has been published yet. If it names a new one, the
instance reads that manifest and only the objects whose keys it does not
already hold, `MAX_CONCURRENT_READS` (8) at a time, checks each against the
size and key the manifest recorded, validates every frame through its feed
model, rejects a manifest a newer schema version wrote, treats one an older
version wrote as no generation ("What a manifest carries"), builds the
read-only per-location managers, and swaps in the new `Loaded` with one
assignment, so a request running during the swap finishes on the generation it
started with. A failed or timed-out check schedules the next one a full
interval later. The web server never lists manifests and never deletes
anything.

Each load that does work logs one `component=snapshot` `operation=load` event
with `outcome` `success` or `failed`, the generation id, `duration_ms`,
`record_count` as objects read, and `age_seconds` as the lag between
publication and this instance picking the generation up. On success the
generation id is the one loaded. On failure it is the generation the pointer
named when the pointer was read before the failure, and otherwise, when the
pointer read itself failed, the generation still served (null when none is);
the message says which. The event carries the platform's instance identity,
which is how "is every instance loading the bundle" is answered.

### Serving

`SnapshotLocationManager` (`snapshot/manager.py`) is built per location from
the manifest entry, the restored frames, and the plot bytes. It is immutable:
the derived tide and current prediction frames are computed once at
construction, and a new generation constructs new managers. It and
`LocationDataManager` both satisfy `core/serving.py`'s `LocationServing`
protocol, which the API routes are typed against, and the query functions
read any `FeedData`, so bundle-served data answers every route exactly as
fetched data did. Its status applies the feed scheduling and health rules to
the manifest's timestamps: a feed is expired past its interval and unhealthy
past the interval plus `HEALTH_CHECK_BUFFER` (15 minutes).

Routes resolve the location's manager from `app.state.snapshot` on every
request, so the generation an elected request loads is served by the next
one. A location the generation does not carry, or one whose manager holds no
data, answers 503. `/api/healthy` (alias `/api/health`) answers 200 while any
location has data and 503 otherwise. `/api/status` reports the per-feed status
and, on each location, `generation_id`, `published_at`, and `loaded_at`, the
same for every location of one response; `/api/locations` reports `has_data`
for the locations the generation carries.

The only per-request work that is not a lookup is the on-demand tide and
current detail plot (`/api/{location}/plots/current_tide` and `/plots/tide`),
drawn and rendered to SVG bytes in the web server's process pool from the
loaded frames, so the event loop only relays bytes. A render not finished
after `PLOT_TIMEOUT` (30 s), or whose request is cancelled, is cancelled: one
still queued in the pool is dropped, so an overload drains, and one already
running is abandoned, not awaited, as the manager abandons a plot job. The
request gets a 503, and a running worker finishes in its pool slot with its
result discarded.

### Freshness of what is served

Every reading the conditions endpoint returns says how current it is,
decided by the server so that every client shows the same thing, and the
page changes how it presents a reading as it ages. Carry-forward keeps a
feed's last frame in the bundle without limit, so without this a reading
weeks old renders exactly like one minutes old, with only its timestamp to
tell them apart.

Observations, the live temperature and the observed currents, carry their
observation time, as they do now, plus a `freshness` of `fresh`, `stale`, or
`old`, and their age in seconds. The observation time and the value are
always present: an old reading is still the last known reading. The latest
reading is the last row that holds a value; providers leave blank rows at
the tail of a series, and those are skipped. A live temperature feed with
no value in any row is absent from the conditions response, as a feed with
no data is, rather than a reading with no number. The age is
measured from the observation time, not from the fetch, so a source that
keeps answering with the same last reading ages like one that stopped
answering. The thresholds are two named constants next to the feed
intervals, the same for both observation feeds:

| Feed | `fresh` until | `stale` until | then `old` |
| --- | --- | --- | --- |
| live temperature | 2 hours | 24 hours | |
| observed currents | 2 hours | 24 hours | |

The fresh threshold is deliberately looser than the fetch interval: a
healthy NDBC buoy reports hourly and posts with a lag, so its latest
reading is routinely thirty to ninety minutes old.

The page and the embed render the three states differently, wording the
age from the server's `age_seconds` without clock arithmetic of their own.
`fresh` is as before: the value as the current condition, with its station
and observation time. `stale` keeps that headline and leads the secondary
line with the age, "Last reading 3 hours ago at The Battery, NY as of ...".
`old` changes the headline to "The last reading was" with the value in a
muted colour, and the secondary line gives the age and the observation time
and says no newer reading is available. An absent prediction reads as
"There's no tide or current prediction for this time." in place of the water
movement description. The historical plots are never marked: they are
history by nature, and a missing recent stretch shows as the line ending.

Predictions, tides and predicted currents, are not old, they are present or
absent. A prediction is answered only when the requested time, now or the
planner's time, lies inside the fetched window, the first through the last
predicted instant the served frame holds; outside it the condition is
absent. An instant inside the window whose predicted current has no value
(a multi-station mean where every station lacks it) is absent too, never
read as slack. The tide state estimate and the legacy chart, both derived from the
tide predictions, stop at that window too.

Why: observations degrade with age and predictions do not, which is why
they get different rules; the thresholds are two constants in one place
rather than in the frontend; and the decision is the server's, one field
per condition, so the page and every embed do no clock arithmetic of their
own. The job's stale verdict is a different question, whether the pipeline
is delivering, and keeps measuring the fetch age.

## The archive

The archive keeps every observation a provider has returned, at the provider's
native cadence, unfiltered: the frame arrives as the client returned it,
indexed by timezone-aware UTC instants, before the serving conversion and
before configured outlier removal, so both folds of a daylight-saving fall-back
hour are archived as the distinct instants they are.

### Layout and schema

One Parquet object per source, measurement, and UTC year:

```text
archive/<measurement>/<provider>/<station>/<year>.parquet
```

`<measurement>` is `temperature` or `currents`; provider and station are the
two segments of the feed's `citation_key`, percent-encoded, which is the
source identity everywhere in the pipeline. Every row has five columns:

| Column | Meaning |
| --- | --- |
| `observed_at` | timezone-aware UTC instant, unique within a partition |
| `value` | float in the canonical unit |
| `unit` | `F` for temperature, `kt` for currents |
| `retrieved_at` | timezone-aware UTC instant the fetch happened |
| `product` | the provider product the fetch returned, null in older objects |

Schema evolution is additive: a change is a nullable column or a new path
prefix, objects are never rewritten for a schema change, and every read goes
through `read_observations`, which fills columns absent from older objects
before validating against `ObservationModel`. Contract tests pin the columns,
dtypes, units, and UTC semantics, and a golden list pins every configured
`citation_key` used as a source identity.

### Merge semantics

A capture merges each UTC year of the incoming frame into its partition with
`compare_and_swap`, retrying up to five times with exponential backoff on a
version conflict. Rows are matched on `observed_at`, and every row records the
provider product it came from, which the merge ranks before it compares
retrieval times:

| Incoming row | Result |
| --- | --- |
| key absent from the partition | **new**: added |
| same value as stored | **overlap**: partition unchanged, stored row kept whole |
| different value, higher-ranked product | **revised**: replaces the stored row, whichever was fetched first |
| different value, lower-ranked product | **overlap**: the stored row already supersedes it |
| different value, equal rank, retrieved later than stored | **revised**: a provider revising its own reading |
| different value, equal rank, retrieved earlier than stored | **overlap**: the stored row already supersedes it |
| different value, equal rank, same `retrieved_at` | integrity error: equally authoritative rows disagree |

The ranks are one named table in the archive module, per provider: NDBC's
quality-controlled yearly and monthly files (`ndbc:files`) above its realtime
file (`ndbc:realtime`); CO-OPS hourly (`coops:h`) and six-minute
(`coops:6-min`) equal, since the hourly product is the on-the-hour six-minute
sample; every single-product provider is its one product (`nwis`, `cspf`,
`irish-lights`). A row whose product the table does not name, including one
archived before the column existed, ranks below every product, so one backfill
or top-up with a known product supersedes it. Ranking applies only within one
source identity: the merge never combines two stations or two providers.

A merge with nothing new or revised leaves the partition byte-identical, so
re-archiving a year already held changes nothing. Merges from the scheduled
job and a backfill run interleave safely through the conditional write.

Why: with served history coming from the archive, the merge rule is the
serving rule, and "later retrieval wins" across products would let fetch
timing decide what the site shows. Ranking makes that choice a stated fact
about each provider. In practice the only revisions seen since the cutover
are one provider firming up its latest reading each run, which the
within-product rule keeps.

### Merge events

Each merge logs one `component=archive` `operation=merge` event with
`source_identity`, `outcome` (`success`, `unchanged`, or `failed`),
`duration_ms`, `record_count` (the partition after the merge),
`attempt_count`, `incoming_count`, `new_count`, `overlap_count`, and
`revised_count`. A capture's new and revised counts sum into the run summary.

### What the archive holds

Every observation a provider still serves is in the archive, at the
provider's native cadence, with the provider's own value. Checking that
means fetching what each live source returns right now and looking for each
of those rows in the archived year: the rows are there and the values agree,
and the only rows a fetch finds that the archive lacks are ones the provider
published after the last capture run, which the next run merges. The
partitions carry no duplicate instants and no null values, so the merge's
key rule holds across every year the backfill wrote. How far back each
source goes is its `start_year` in the location config.

### Reading from the archive

Served history comes from the archive alone. Providers feed the archive three
ways, the live feed's capture every run, the historical feed's top-up capture
of the current year on its interval, and the one-time backfill; nothing else
reaches the served frame. The historical feed's refresh is therefore: run the
top-up capture, with its failure isolated exactly as any capture failure is;
read every year of the configured range from the archive, the current year
included, so the served current year carries the live feed's readings from the
last run rather than waiting for the three-hourly fetch; combine what the
archive holds. A year the archive lacks, or whose read fails, is a gap in the
frame and the plot, never a failure of the feed, which fails only when the
archive holds nothing in the range. The feed's year diagnostics report the
years the archive holds and the years it lacks; "fetched" and "failed" years
describe the top-up capture. The read bucket is therefore required wherever
the historical feed runs, which the job and the local entry point both ensure.

Each year is read `ARCHIVE_HYDRATION_CONCURRENCY` (8) reads at a time. A
historical year is a station-local year while partitions are UTC years, so
the read takes the year's partition and the next one and keeps the rows
inside the local year. The rows then follow exactly the provider path: serving
index, resample to hourly keeping the first reading of each hour, validation.
The archive assumes no cadence, so a year holding six-minute rows, hourly
rows, or both serves identically. Years read from the archive are never captured back.

Why: the archive is the layer between this service and the providers'
raw data, and for some sources it will be the only durable record there
is. Serving history from it, rather than from the provider with the
archive as a side effect, makes every source the same, makes the served
frame agree with the archive by construction, and turns a provider outage
or a missing year into a gap rather than a blank plot. The two-path shape
it replaces dates from when the archive was unproven and serving was kept
independent of it on purpose; that reason ended with validation and the
backfill.

## Garbage collection and retention

Objects are content-addressed, so a generation published minutes ago may
reference an object written days ago; age alone cannot decide what is
deletable. Each publishing run therefore marks and sweeps once, after
publication and whatever publication's outcome:

- The generation the current pointer names is kept whatever its age, and so
  is every generation published inside `RETAINED_GENERATION_AGE` (24 hours),
  the rollback window and the window a slow instance could still be loading
  from. The manifests of older generations are deleted. The pointer never is.
- An object is deleted only when no retained manifest references it and it
  was last written or touched more than `OBJECT_SAFETY_AGE` (1 hour) ago,
  and the deletion is conditional on the token the sweep's object listing
  reported. A candidate the store refuses is kept and counted as skipped.
- A publisher in another process (an overlapping job run, or the local entry
  point and the job on one store) can reference an object no manifest in the
  sweep's listing names. An object it writes is new, so the safety age keeps
  it. An object it reuses is touched before it writes its manifest: a touch
  before the sweep lists objects makes the object new by the safety age, and
  a touch after it changes the token, so the conditional delete is refused.
  An object deleted before the touch lands is written again. An object it
  carries from its base generation is referenced by that generation's
  manifest, which stays current until the publisher's conditional promotion
  succeeds. A publisher whose promotion fails leaves a manifest nothing
  loads; it is retained by its publication time like any manifest, so it
  protects its carried objects by the ordinary retention rule. Once the
  publisher's manifest exists, the object is referenced and every later
  sweep keeps it.
- That guarantee has three preconditions. The sweep measures ages from an
  instant no later than the start of its object listing. A publisher writes
  its manifest within `OBJECT_SAFETY_AGE` of its first touch: the job's
  1200-second task timeout bounds this for the job, but the local entry
  point and a manual `python -m shallweswim.update` have no timeout, so they
  must not pause for an hour between touching and writing the manifest. And
  every publisher's clock agrees with the store's to well under an hour.
- A refused delete is not always a publisher: any metadata change made to an
  object outside this code also changes its token. That only makes the sweep
  more conservative: the object is refused, and a later sweep collects it.
- A manifest the sweep cannot parse is retained, and because its references
  are then unknown, every object is kept. It will not parse on a later sweep
  either, so object deletion stays blocked until someone removes it; a
  manifest a newer schema version wrote is unparsable here too. The sweep
  reports outcome `blocked` and logs at ERROR naming the manifest.
- A manifest an older schema version wrote is superseded and does not block.
  The sweep reads only its header, keeps or deletes it by the rules above,
  and lets it protect none of its objects: those stay protected by
  `OBJECT_SAFETY_AGE` and by every parsable retained manifest that
  references them, including a current-version generation that reuses one,
  so only objects nothing but superseded generations references become
  collectable.
- While the current pointer names a superseded manifest, which is the state
  after a new version's first run fails to publish, the previous build may
  still be serving it, so the sweep deletes expired manifests as usual but no
  object at all. It reports outcome `deferred` and logs at WARNING naming the
  manifest; the first run of the new version that promotes ends it.
- The sweep deletes nothing it did not list in the same run and never touches
  `archive/`.

It logs one `component=snapshot` `operation=gc` event with `outcome`
`success`, `blocked`, `deferred`, or `failed`, the objects deleted as
`record_count`, and the candidates the store refused because they changed
since the listing as `skipped_count` (a candidate already gone is in
neither count), and returns rather than raising. On GCS a delete retried
after a lost response is reported as already gone, so `record_count` can
fall short of the objects actually removed. A store error other than a
refused condition is `failed`. The local entry point's cycle sweeps too, so a
store directory does not grow without bound.

The archive itself is never deleted or rewritten by anything in the pipeline.

## Freshness budget

Worst-case age of a live temperature reading on the site:

```text
provider publication lag        ~5 minutes
+ one job cadence               10 minutes (the feed's interval equals it and
                                 due-before-next-run fetches it every run)
+ job run and publication       about a minute
+ web check interval            up to 60 seconds
```

About seventeen minutes, against a health rule that calls a live feed
unhealthy after its interval plus the fifteen-minute buffer. Historical
temperature refreshes every three hours and the predictions daily, each on
its own interval through schedule restoration, so the job cadence sets only
how soon a due feed is noticed, not how often a feed is fetched.

## Failure semantics

- One upstream station unavailable, or a station that has stopped returning
  observations, is a WARNING: the feed carries forward, the generation keeps
  serving its last frame, and the archive keeps what was collected.
- A transient provider status (`429`, `5xx`, connection or timeout) is retried
  inside the client; a failure that survives the retries is a feed failure and
  follows the ladder. A `403` fails fast everywhere except the backfill walk.
- A job crash from an application defect, a generation older than the
  freshness threshold, a failed publication or promotion, a web server that
  cannot load any generation, and unexpected `500`s are the page-worthy
  conditions; infra/MONITORING.md owns the policies.
- Health reports service health and data freshness separately, so one missing
  upstream series is never total application failure.
- Overlapping job executions are safe. Cloud Scheduler does not prevent them,
  and the 1200-second task timeout exceeds the 600-second cadence, so a slow
  run can publish after a run that started later. Promotion is conditional on
  the pointer version read when publication began, so no publisher moves the
  pointer past a generation it did not read, and assembly keeps the newer of
  the base entry and the run's own result per feed (see "Carry-forward"), so
  the late run never replaces a newer fetch with an older one. Merges are
  conditional writes. One run's sweep never deletes an object another run's
  promoted generation references, provided that run writes its manifest
  within `OBJECT_SAFETY_AGE` of its first touch and its clock agrees with the
  store's (see "Garbage collection and retention").
- Rollback of a bad deploy that keeps the schema version is routing traffic
  to the previous revision. The store needs no change, and the job keeps
  publishing throughout. Rollback across a writer build of a schema change
  is the same traffic change, because the reader build reads both versions
  (see "Changing the manifest schema"); rollback across a hard cutover needs
  the store repaired
  ([infra/README.md](infra/README.md#deploying-a-manifest-schema-change)).

## Deep history

The archive holds everything each provider still offers, and the served range
follows it.

### What the providers hold

| Location | Source | Holds from |
| --- | --- | --- |
| bos | NDBC 44013 | 1984 |
| san | CO-OPS 9410230 | 1993 hourly; six-minute from 1993-10 |
| sea | CO-OPS 9446484 | 1996 hourly; six-minute from 1996-07 |
| nyc | CO-OPS 8518750 | 1997 hourly; six-minute from 1998-01 |
| dov | CSPF Sandettie | 2004-06 |
| sfo | NDBC 46237 | 2007-07 |
| aus | NWIS 08155500 | 2007-10 (fifteen-minute readings) |
| pbi | CO-OPS 8722670 | 2010 hourly; six-minute from 2010-07 |
| chi | NDBC 45198 | 2021 |
| cor | Irish Lights 992501100 | 2024-05 |
| sdf | NWIS currents 03292494 | 2013-11 |

Every provider signals an empty year cleanly, and each client raises
`StationUnavailableError` for it. CO-OPS's hourly and six-minute products
cover different ranges: hourly reaches further back at every station and is
complete across stretches where six-minute is empty, so neither covers the
other. NDBC yearly files before 2007 use three older layouts (two-digit years
through 1998, four-digit years without minutes through 2004, minutes from
2005) and may gain a column mid-file; the client reads all of them.

### The backfill command

`python -m shallweswim.update --backfill-from [YEAR] [--location CODE ...]`
archives every year a source still holds. It is capture-only: it publishes
nothing and reads nothing back, and it is rejected together with
`--full-history` or the publish variable. `YEAR` is the floor of the walk and
defaults to `BACKFILL_FLOOR_YEAR` (1900); the floor only bounds a source that
really reaches that far back.

- Each selected location's historical temperature source walks every year
  from the current year down to the floor, newest first, including the years
  already archived; re-archiving is an overlap. A year is fetched with the
  same one-year feed the historical feed builds. CO-OPS is fetched as both
  products per year, one hourly request and twelve six-minute months, because
  a month the station lacks would otherwise abort the year's client call.
- A year is empty when every request in it raised `StationUnavailableError`;
  an empty six-minute month inside a year with hourly data is skipped. After
  `BACKFILL_EMPTY_YEARS_STOP` (5) consecutive empty years the source stops;
  a year with data resets the count. Any other error ends the source at ERROR
  and the run is `partial`.
- Locations run one after another and requests within a source one at a
  time, `BACKFILL_REQUEST_PAUSE` (1 s) apart. CO-OPS answers a rate block with
  `403`; the walk waits `BACKFILL_BLOCK_PAUSE` (5 minutes) and retries the
  same request, up to `BACKFILL_BLOCK_RETRIES` (3) times per request, before
  ending the source. Walking every source takes roughly ninety minutes.
- The summary event is `component=updater` `operation=backfill`, so the
  capture-run metrics never count it. It reports per source the years
  archived, the years empty, and the earliest year with data, and exits 0
  whenever every walk completed.

It runs from an operator's machine against the archive bucket inside an
operator write window (infra/README.md "Identities"); the
scheduled job keeps capturing meanwhile. Backfilling is a standing step: every new location is backfilled
when it comes online (NEW_LOCATION.md).

### Served range

Each historical source's `start_year` in `config/locations.py` is the
earliest year the archive holds for it, set in a reviewed change after the
backfill; the summary's earliest year is what to set. The served hourly frame,
the bundle, and the plots then cover that range through the ordinary paths:
the job reads the years from the archive and refetches nothing. A
thirty-year station's frame is a few megabytes; the bundle is about 34 MB.

### Plots

Both historical temperature plots draw one line per year. The current year is
fully opaque; each earlier year's opacity falls linearly with its age to
`FADE_FLOOR` (0.15), reached at `FADE_YEARS` (10) and held there for older
years, so every year is drawn and the recent decade dominates. The legend
names only the years still fading, and the subtitle states the plot's full
year range. Line width, style, and colour policy are one treatment for every
location; provider gaps appear as gaps in the line. No averaging or banding
across years.

## Testing

Unit tests run over the memory store and mocked clients; nothing in them
touches a network or a bucket, and the test configuration strips the store
variables from the environment. What the suite pins:

- Serialization round trips preserve indexes, timezones, values, and missing
  data; a snapshot manager answers every route-facing query identically to a
  feed-backed manager holding the same frames.
- Publication writes objects, then the manifest, then the pointer; a
  no-change run writes nothing; concurrent publishers cannot move the pointer
  backward; generation ids stay unique in the same second.
- Carry-forward: a failed feed keeps the base entry with its own failure
  count, a held feed keeps it unchanged, a plot outlives nothing, and nothing is
  carried across a source change or for an unconfigured feed. Per feed the
  newer of the base entry and the run's result is published, including a
  failure against a newer fetched entry. A carried object missing from the
  store leaves its feed with no base, absent until its next fetch; an own
  object missing on the unchanged path is recreated by a new generation. One
  freshness event per configured feed per run.
- Loading is incremental, a failed check waits a full interval, concurrent
  requests never duplicate a check, and a request in flight during a swap
  finishes on one whole generation. The web lifespan constructs no fetching
  manager and opens no client session.
- The sweep never deletes the current generation, a retained one, an object
  a retained manifest references, an old object a concurrent publisher
  reuses whether its touch lands before the sweep's listing or after it
  (the promoted generation still loads), or anything inside the safety
  window; a failed touch fails the publish before its manifest; keeps
  every object, reporting `blocked` at ERROR, when a manifest will not parse;
  and deletes no object, reporting `deferred` at WARNING, while the current
  pointer names a superseded manifest.
- Archive contract tests pin the columns, dtypes, units, and UTC semantics;
  every read uses the normalizing reader, and an object written before the
  product column reads back with null products; a fall-back hour archives as
  two rows and serves as one; the historical top-up archives the native
  cadence frame with its product; merges classify new, overlap, and revised
  rows, rank products above retrieval time in both directions, and refuse
  equally authoritative conflicts.
- The historical feed tops the archive up with the current year, serves every
  year the archive holds, reports a year it lacks as a gap rather than a
  failure, and fails only when the archive holds nothing in the range; a
  capture-only run names the read locator itself.
- Schedule restoration fetches a feed due before the next run and holds one
  due later, and restores a failing feed's count so its retries climb the
  ladder across runs (`tests/test_feed_state.py` holds the transition table);
  the local entry point floors the historical range and the job does not.
- The backfill walks newest first, stops after five empty years, fetches both
  CO-OPS products, waits out a `403`, paces requests, runs locations in
  order, publishes nothing, and names its own operation.

Live integration tests (`--run-integration`) validate the provider clients
against the real services, separately from persistence behaviour, and build
their managers over a two-year historical range so they do not fetch decades.
