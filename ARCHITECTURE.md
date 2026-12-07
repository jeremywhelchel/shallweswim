# Architecture & Conventions

This document describes the architectural patterns, coding standards, and design decisions for the "Shall We Swim Today?" project.

**Architecture pattern**: Data aggregator (not a proxy). A scheduled job fetches data from multiple upstream APIs, processes it, and publishes one immutable generation to a shared store; the web service loads a generation into memory and serves from it. User requests never trigger external API calls, and the web service holds no provider client at all.

## 1. Architectural Patterns

### Project Structure

```text
shallweswim/
├── web.py               # Web service entry point, web UI routes, templates
├── update.py            # One-shot bounded observation capture job entry point
├── local.py             # Local entry point: job cycle plus web app, one process
├── events.py            # Structured log event values that monitoring filters match
├── archive/             # Observation schemas, conditional stores, and merge writer
├── snapshot/            # Serving snapshot model, Parquet/SVG objects, manifests, publisher, generation collector, incremental loader, read-only manager, web serving state
├── api/                 # API layer
│   ├── __init__.py      # Re-exports from routes
│   └── routes.py        # JSON API routes (delegates to core/)
├── config/              # Configuration layer
│   ├── __init__.py      # Re-exports from locations
│   └── locations.py     # Location configs, station IDs, feed settings
├── core/                # Business logic layer
│   ├── __init__.py
│   ├── manager.py       # LocationDataManager - coordinates feeds
│   ├── queries.py       # Query functions (temp, tide, current info)
│   ├── serving.py       # FeedData and LocationServing Protocols the routes and queries read through
│   ├── updater.py       # Serving cycle helpers
│   ├── feed_state.py    # Feed lifecycle states and their pure transitions
│   ├── derived.py       # FrameVersion and the derived prediction frame cache
│   ├── plot_jobs.py     # Plot job states and their pure transitions
│   └── feeds.py         # Feed classes with caching/expiration
├── clients/             # External API clients
│   ├── __init__.py      # create_api_clients() provider client-set factory
│   ├── base.py          # BaseApiClient with retry logic, error hierarchy
│   ├── coops.py         # NOAA CO-OPS (tides, currents, coastal temps)
│   ├── cspf.py          # CSPF Sandettie historical temperatures
│   ├── irish_lights.py  # Irish Lights MetOcean buoy temperatures
│   ├── marine_institute.py # Marine Institute Ireland ERDDAP
│   ├── ndbc.py          # NOAA NDBC (buoy temperatures)
│   └── nwis.py          # USGS NWIS (river temps, discharge)
├── plot.py              # Chart generation (runs in process pool)
├── plot_eligibility.py  # Enough readings to plot; shared by manager and worker, no Matplotlib
└── util.py              # Shared utilities

tests/                   # Unit and integration tests
frontend/                # React/Vite app source and frontend build tooling
templates/               # Jinja2 HTML templates
static/                  # CSS, JS, images
infra/                   # Reference deployment on Google Cloud: guide, manifests,
                         # build config, deploy script, monitoring document and Terraform
```

**Backwards compatibility**: `api/__init__.py` and `config/__init__.py` re-export from `routes.py` and `locations.py` for import compatibility.

**Subject documents**: [DATA_PIPELINE.md](DATA_PIPELINE.md) owns the job, the
bundle, the web servers, and the archive; [README.md](README.md) owns how to
run and operate them; [infra/README.md](infra/README.md) is the reference
deployment on Google Cloud and [infra/MONITORING.md](infra/MONITORING.md) its
metrics, alert policies, dashboard, and log queries. This document is the map
and the coding standards.

### Entry Points And Store Locators

Three entry points run this code:

- `shallweswim.web` is the web service: it loads published generations and
  serves from them, and fetches nothing. Production runs it.
- `shallweswim.update` is the bounded job: one capture cycle, and with
  `SHALLWESWIM_SNAPSHOT_PUBLISH=1` one published generation. It is the only
  process that contacts a provider. Production runs it on a schedule.
- `shallweswim.local` is the clone-and-run local command: it runs the job's
  publishing cycle on a timer inside the web app's process, against a local
  store, and serves that app. It composes rather than branches, so `web.py`
  holds no local mode; it runs the application object under uvicorn rather
  than the factory string, because the store lives in the process, so
  `--reload` is unsupported.

Every store the application builds comes from `archive/store.py`'s
`object_store(locator)`, so a locator kind is never a code path. The locator
kinds, the three environment variables, and which process sets which are in
[DATA_PIPELINE.md](DATA_PIPELINE.md#store-locators).

### Modular Design

- **API (`api/routes.py`)**: Contains _only_ route handlers and request validation. Delegates business logic to `core/`.
- **Frontend app (`frontend/`)**: React/Vite/TypeScript app mounted at root
  location routes.
  It consumes the FastAPI JSON API and generated OpenAPI types. It must not own
  NOAA/USGS fetching, feed orchestration, caching, plotting logic, or station
  configuration.
- **Core Manager (`core/manager.py`)**: `LocationDataManager` is the facade for all data operations per location. It coordinates multiple `Feed`s and runs one serving cycle per call to `update_once()`, which the capture job drives. Its derived prediction frames (`core/derived.py`) and plot jobs (`core/plot_jobs.py`) are explicit state too (section 5, "Current Phase Semantics" and "Plot Generation").
- **Core Queries (`core/queries.py`)**: Standalone functions for querying feed data (temperature, tide info, current predictions).
- **Core Updater (`core/updater.py`)**: `update_dataset()`, which updates one feed during the serving cycle.
- **Feeds (`core/feeds.py`)**: Encapsulates data fetching, caching, and validation. Each data source type (e.g., `CoopsTidesFeed`) is a separate class inheriting from `Feed`. A feed's lifecycle is the explicit state in `core/feed_state.py` (section 6, "Feed Lifecycle").
- **Config (`config/locations.py`)**: Location configurations, station IDs, and feed settings using Pydantic models.
- **Clients (`clients/`)**: Pure API clients. They handle HTTP requests, retries, and raw data parsing, but know nothing about the application's business logic (caching, expiration).

### Data Flow

**User requests** serve the loaded generation or derived in-memory views (no external calls):

```text
API Handler → app.state.snapshot.managers → SnapshotLocationManager → Loaded Frames / Plots → Response
```

Routes resolve the location's manager from `app.state.snapshot` on every
request rather than from a mapping captured at startup, so the generation an
elected request loads is served by the next one. A location the generation does
not carry, or one whose manager holds no data, answers 503.

**The publishing job** updates raw feeds and derived caches on intervals:

```text
Scheduled Job → Feed → ApiClient → External Service → Update Feed Cache
Scheduled Job → Derived Data Precompute → Published Generation
```

Every client returns frames indexed by timezone-aware UTC instants, as does the
local harmonic tide feed. Feeds derive the naive location-local serving index in
one step before validation, converting to the location timezone and keeping the
first reading of a repeated daylight-saving fall-back wall time. Archive capture
receives the UTC client frame itself, unconverted and unfiltered by configured
outliers, so both folds of that hour are archived as the distinct instants they
are. Composite feeds combine frames their member feeds already converted, so
that step passes a naive frame through unchanged.

The job's cycle (schedule restoration, holding, carry-forward, publication,
the sweep), the bundle's layout, the web servers' loading and refresh, the
archive's partitions, merge semantics, and the read of served history are the rules in
[DATA_PIPELINE.md](DATA_PIPELINE.md). In code: `update.py` runs the cycle,
`snapshot/` builds, publishes, loads, and serves generations
(`SnapshotLocationManager` satisfies the same `core/serving.py`
`LocationServing` protocol as `LocationDataManager`, which is what the routes
are typed against), `archive/` captures, merges, and reads years back, and
`core/backfill.py` walks a source's full history.

Keep user-facing condition endpoints on the fast path. Expensive, repeatable
work that depends only on cached feed data should run during the serving cycle
or immediately after a feed changes, not on every request. Request handlers may
perform cheap point-in-time lookups and response serialization, but should not
loop across full feed DataFrames for high-traffic or above-the-fold endpoints
such as `/api/{location}/conditions` and `/api/{location}/currents`.

Known tech debt: water-movement detail plots
(`/api/{location}/plots/current_tide` and `/api/{location}/plots/tide`) still
render Matplotlib SVGs per request in the process pool; the worker returns
the SVG bytes, and one past `PLOT_TIMEOUT` is cancelled if still queued and
abandoned like a plot job if running (see "Plot Generation"). They should eventually
cache or precompute common hourly `at` / `shift` values, while preserving
on-demand fallback behavior for less common planning times.

### Frontend App Serving And Durable HTML

The React app is built to static files in `frontend/dist` with root-relative
Vite asset paths. FastAPI serves:

- `/`, `/locations`, and configured `/{location}` routes as a thin,
  FastAPI-rendered HTML shell with `Cache-Control: no-cache, must-revalidate`
- `/assets/...` from Vite hashed assets with immutable one-year caching
- `/manifest.json` from the existing static manifest route, with `start_url`
  set to `/?source=pwa-react` for installed-app log visibility and `scope` set
  to `/`
- `/legacy/...` for the temporary Jinja-rendered experience while it remains
  available

FastAPI enables gzip compression for compressible responses larger than 1 KiB,
including HTML shells, JSON APIs, XML/text responses, and Vite CSS/JavaScript
assets. Hashed Vite assets still keep immutable one-year caching; compression is
negotiated per request with `Accept-Encoding`.

The app shell reuses `frontend/dist/index.html` so Vite-managed script and
stylesheet tags remain the source of truth. FastAPI adds route-specific
`title`, description, canonical, Open Graph, JSON alternate links, compact
`noscript` fallback content, and conservative JSON-LD before returning the
shell. This is the project's "good web citizen" layer: canonical app routes are
useful to crawlers, sharing previews, no-JavaScript clients, agents, and
archives before React loads. It is not full React SSR and does not introduce a
Node production runtime.

The durable HTML layer reads only static `LocationConfig` metadata and canonical
URL helpers. It does not make loopback HTTP calls and does not include live
condition summaries, ratings, safety guidance, or forecast claims. React remains
the primary interactive UI once JavaScript loads.

React state follows the State standard in section 2. Pages read a fetch
through one derived view, never TanStack's status flags: `useConditionsView`
returns a `ConditionsView` (`loading`, `placeholder` with the previous
planner time's data while the requested time loads, `ready` with
`refreshError`, or `failed`) and `useBootstrapView` a `BootstrapView`
(`loading`, `failed`, or `ready`), and a fetch paused while offline is
`loading`. The location page's planner and detail URL params (`planner`,
`at`, `detail`) are read only by `parsePlannerState` and written only by
`writePlannerState` in `frontend/src/lib/planner.ts`; handlers apply pure
transitions between the two. The temperature unit is owned by
`useTemperatureUnit`, which persists through `lib/preferences.ts` and follows
other tabs through the `storage` event. The location page is keyed by location
code so per-location state resets on navigation.

Local development may leave `frontend/dist` absent; app routes then return a
clear not-built response. Production/container startup passes
`--require-frontend-dist` and fails loudly if the built shell is missing.

The frontend contract is generated from FastAPI OpenAPI:

```bash
uv run python -m shallweswim.scripts.export_openapi > frontend/openapi.json
corepack pnpm@10.18.3 --dir frontend generate-api
```

API/config ownership:

- `/manifest.json` is the canonical browser install/PWA manifest. Do not mirror
  manifest fields through app bootstrap payloads.
- `/api/locations` is the public discovery endpoint for configured swim
  locations. It should remain general-purpose location metadata plus availability
  summary, not React render configuration. Canonical HTML routes advertise this
  endpoint with `rel="alternate"` links and no-JavaScript fallback links where
  relevant.
- `/api/app/bootstrap` is an app-internal React startup payload. It is still
  exported in OpenAPI so the bundled frontend can use generated types, but it is
  not a stable external-consumer API. It may intentionally duplicate selected
  static location metadata also exposed by `/api/locations` and compose it with
  app presentation configuration to avoid extra startup requests. It may include
  display labels, feature flags, water-movement planner/detail capabilities,
  trusted citation HTML, source caveats used for presentation, external resource
  links such as official water-quality information, and external embed
  configuration, but should not include dynamic condition data, manifest
  metadata, station IDs, or feed internals unless there is an explicit frontend
  need and approval.

Temperature API contract:

- Internal temperature feed data is currently normalized to Fahrenheit in the
  `water_temp` dataframe column.
- `/api/{location}/conditions` exposes explicit `water_temp_f` and
  `water_temp_c` fields for public API consumers.
- Default display unit is static location metadata exposed through
  `/api/app/bootstrap`, not dynamic condition data.
- Live and historical temperature acquisition sources are configured
  independently as `live_temp_source` and `historic_temp_source`. They may use
  different upstream services, but should represent the same physical
  measurement location unless a source-location mismatch is explicitly reviewed
  and approved.
- Temperature source citations are de-duplicated by stable source identity. If
  live and historical temperature sources differ, `/api/app/bootstrap` exposes
  separate live and historical citation fields for the frontend.

Tide source contract:

- `CoopsTidesFeed` is the normal online tide prediction source for NOAA CO-OPS
  locations. It fetches high/low events and publishes the app's standard tide
  dataframe shape. Requests use NOAA's `MLLW` datum, which keeps swimmer-facing
  tide heights in a familiar local low-water frame.
- `MarineInstituteTidesFeed` supports Irish tide prediction locations. It
  fetches Marine Institute ERDDAP high/low summary rows and publishes the same
  app-native event shape as NOAA CO-OPS. Marine Institute high/low heights are
  relative to Ordnance Datum Malin, so location configs may declare a
  `height_offset_m` to convert them into a swimmer-facing local tide-height
  frame before the app's standard feet conversion. Cork/Sandycove uses the
  Kinsale high/low station with a 2.01 m offset to align with Marine
  Institute's local LAT-style dense prediction heights.
- `LocalHarmonicTidesFeed` supports locations where a suitable external tide
  prediction API is unavailable or not appropriate for the app's lightweight
  runtime. It loads static harmonic coefficients generated by offline tooling
  and locally produces the same short high/low prediction window as CO-OPS. The
  model computes in UTC throughout, so the feed emits events indexed by
  timezone-aware UTC instants like a client frame.
  Model JSON files must declare their source datum; Dover's packaged model uses
  Environment Agency E71624 data treated as already chart-datum-style, per the
  location config comment.
- The tide dataframe's `prediction` column is in feet. NOAA CO-OPS already
  provides feet; Marine Institute and local harmonic models may be meter-native
  and must convert to feet before publishing data to the rest of the app.
- Local harmonic model derivation belongs in `shallweswim/scripts/`, not in app
  startup. The running service must not fetch large tide-gauge archives or fit
  harmonic coefficients.

### Configuration

- All static configuration is in `config/locations.py`.
- Use Pydantic models for configuration schemas (e.g., `LocationConfig`, `BaseFeedConfig`).
- Avoid hardcoding constants in logic files; move them to `config/` or module-level constants if they are "magic numbers".
- Every `LocationConfig` must explicitly set `default_temperature_unit`; do not infer it from geography or rely on hidden defaults.
- New location work should start with `NEW_LOCATION.md`. If the location needs
  a new upstream source client or feed type, use `NEW_DATA_FEED.md` first.

## 2. Coding Standards

### Generalization

- Generalize a shared mechanism through parameters only when a second use exists
  in a committed plan and the change adds no new indirection; keep domain
  bindings as named constants.

### Typing

- **Strict Typing**: All functions and methods must have type hints.
- **Pydantic**: Use Pydantic v2 models for all data structures passed between layers (especially API responses).
  - Use `model_config = ConfigDict(...)` for model configuration.
- **Pandas**: When passing DataFrames, use `pandera` models or clear docstrings to describe the expected columns.
- **State**: A lifecycle (a feed's schedule, a plot job, a loaded generation,
  a fetch in the browser) has named states, the invariants each state holds,
  and named transitions between them, never a combination of nullable
  fields, booleans, or timestamps whose meaning each reader reconstructs.
  Model the states as a union of frozen dataclasses, one per state, each
  carrying only the fields that state has, when that removes combinations
  that could otherwise be constructed and would be wrong, or when several
  consumers would otherwise each interpret the same fields. In TypeScript the
  same shape is a discriminated union on a `kind` field. A simple optional
  value, such as a reading that may be missing, and facts that vary
  independently of each other stay plain fields where that is the clearest
  representation. Transitions are pure functions of the current state, the
  event, and the clock passed as a parameter, so a transition table is
  testable without patching time. Readers of a closed union dispatch with an
  exhaustive `match` (or `switch`) that ends in `assert_never` (or a `never`
  check), never by testing which fields are `None`. The persisted form of a
  state is a separate decision from its in-memory form: it may carry the same
  discriminator when that makes restoring it a constructor call, but when
  matching the in-memory shape would change a wire format that older readers
  still need, an adapter at the boundary that translates the existing form
  into the states is the preferred design (DATA_PIPELINE.md "Changing the
  manifest schema"). The rule exists because a lifecycle spread across
  fields lets writers build combinations no state has and lets readers
  disagree about what the fields mean; it is not a rule against optional
  fields. Representation and wire format stay separate so that a local
  modeling improvement never forces a deployment cutover that a compatible
  reader would avoid.

### Asynchronous Programming

- **FastAPI**: Route handlers must be `async`.
- **I/O Bound**: All network I/O must be asynchronous (`aiohttp`).
- **CPU Bound**: Heavy computation (like plotting with Matplotlib) must be offloaded to a process pool (`app.state.process_pool`) to avoid blocking the event loop.

### Error Handling

Two error types for data availability, at different layers:

| Error | Layer | When | Result |
|-------|-------|------|--------|
| `StationUnavailableError` | Backend (`clients/`) | NOAA/USGS returns no data | Schedules retry, swallowed |
| `DataUnavailableError` | Core (`core/queries.py`) | Request for unavailable data | HTTP 503 |

- **API Layer**: Catch `DataUnavailableError` and convert to `HTTPException(503)`. Other exceptions become 500.
- **Core Layer**: `get_feed_data()` raises `DataUnavailableError` when feed data is unavailable. This centralizes the check.
- **Data Layer**: Fail fast. Use `AssertionError` for "impossible" states (e.g., missing app state).
- **Feeds**: Feeds call API clients (which handle retries internally) and expose a "healthy" status property based on data freshness.

### Logging

- Use the standard `logging` module.

- Format: `logging.info(f"[{context}] Message")` where context is often the location code or component name.

- Local runs default to human-readable logs on stderr. Hosted deployments set
  `SHALLWESWIM_LOG_FORMAT=json` to emit one structured JSON object per line on
  stdout; the container platform captures and routes that stream.

- The Uvicorn application factory configures logging in the server process so
  reload child processes use the same application format. Uvicorn access logs
  retain their own human-readable development format in console mode. JSON
  deployments disable Uvicorn access logs because the hosting platform emits
  richer native request logs; this avoids duplicate production request events.

- Application code must not use a provider logging SDK, call a monitoring
  API, or export telemetry itself; it writes events to stdout and the
  platform's extraction rules build metrics from them, so the same events
  serve any backend. Only the approved fields, `STRUCTURED_FIELDS` in
  `logging_utils.py`, may be supplied through `extra`:

  ```text
  component operation location feed provider outcome run_id generation_id
  duration_ms record_count age_seconds attempt_count incoming_count new_count
  overlap_count revised_count skipped_count source_identity observed_at
  ```

  Every one is bounded: location codes, feed names, provider families,
  source identities from the configured citation keys, and short outcome
  sets. Station identifiers from requests, URLs, exception text,
  timestamps, and generation or run ids never become fields; they stay in
  the message, so no metric label is unbounded and no secret can leak.

- Each unit of pipeline work emits one structured completion event, named by
  `component` and `operation`, with `outcome` from a short set;
  DATA_PIPELINE.md defines the pipeline's events and infra/MONITORING.md
  maps each to the metrics built on it. Every component, operation, and
  outcome value a monitoring filter matches is a constant in `events.py`,
  used at the emit site; `tests/test_log_event_contract.py` fails when the
  Terraform matches a value not there or a field not in `STRUCTURED_FIELDS`,
  and when a dict literal under `shallweswim/` has a `component`,
  `operation`, or `outcome` key whose value is a literal equal to one of
  those constants; a literal passed positionally or as a helper's argument
  is not checked. Request starts and
  provider-specific details remain DEBUG diagnostics rather than routine
  INFO events.

- An ERROR that restates a feed's failed update carries the fields that say
  so, and no `operation`, so it is counted by no metric. The shared log
  methods attach the fields: `BaseApiClient.log` gives a record at ERROR or
  above that names no `component` the fields of a provider's failed answer
  (`component=client`, `outcome=failed`, and `location` when known;
  `BaseApiClient.failure_fields`), and `Feed.log` gives one the feed's
  failure (`component=updater`, `location`, `outcome=failed`, and the same
  `feed` value its `feed_update` event carries, omitted outside an update;
  `Feed._failure_fields`), merged under any fields the call passes. Two kinds
  of client catch-all are tagged the same way though they also catch defects
  in our own code: the `except Exception` blocks around processing after a
  successful fetch (NDBC, NWIS, CO-OPS), and `request_with_retry`'s
  "non-retryable error" block, which wraps the whole request including our
  own helpers. A defect caught there is reported as the feed's failure and
  pages through the repeated feed failures policy, not the application
  error policy. A line
  that is not a feed failure names its own component: the historical
  top-up's unexpected failure, which does not fail the feed's update, is
  `component=archive`, so the application error policy still reports it.
  The job's interrupted cycle has `component=updater`, `outcome=failed`, and
  the `feed` whose failure interrupted it; a cycle error with no `feed` is a
  defect in the cycle itself. `tests/test_log_event_contract.py` fails when
  an ERROR in `shallweswim/clients/` or `core/feeds.py` bypasses the shared
  log method.

- Successful route-entry and response events rely on platform-native request
  logs rather than duplicate application INFO messages. Application logs record
  domain work, state changes, degraded availability, and failures.

## 3. Testing

- **Unit Tests**: Must run fast. Mock all external network calls using `unittest.mock` or `pytest-mock`.
- **Integration Tests**: Marked with `@pytest.mark.integration`. These hit real external APIs and are run separately.
  - Each feed (temperature, tides, currents) is validated independently per location
  - Locations with `test_required=True` (e.g., NYC): any missing or stale feed fails the test
  - Other locations: unavailable feeds are collected as skip reasons; test skips if any feed is unavailable but never blocks validation of other feeds
  - Client tests follow the same split. A provider that serves no `test_required` location (Marine Institute, Irish Lights, CSPF) wraps its live call in `skip_on_provider_outage` (`tests/helpers.py`): a timeout, a connection failure, or a `5xx` after the client's retries skips with the error as the reason, and a `429`, a `4xx`, a changed format, or a validation error still fails. CO-OPS, NDBC, and NWIS client tests fail on any error.
  - Run with: `uv run pytest -m integration --run-integration`
  - Teardown intentionally uses bounded waits for blocking external-API worker threads. Earlier unbounded cleanup caused GitHub Actions integration jobs to stall when live NOAA/USGS/NDBC calls hung. Local full-suite integration runs may finish all tests and still report unclosed socket `ResourceWarning`s during pytest teardown; preserve bounded cleanup unless CI behavior is revalidated.
- **GCS Conformance Test**: Marked with `@pytest.mark.gcs` in `tests/test_gcs_conformance.py`.
  - Runs the store protocol's touch and conditional-delete sequence against the real `GcsObjectStore` and a scratch bucket (`SHALLWESWIM_GCS_CONFORMANCE_BUCKET`), because the unit tests reach the GCS adapter only through mocks
  - The same sequence runs against `MemoryObjectStore` in the default suite
  - Run with: `SHALLWESWIM_GCS_CONFORMANCE_BUCKET=shallweswim-scratch uv run pytest --run-gcs -v tests/test_gcs_conformance.py`
- **Performance Tests**: Marked with `@pytest.mark.performance` and kept in `tests/performance/`.
  - Use deterministic in-memory feed data, not live APIs
  - Guard important user-facing request paths against accidental feed-scale DataFrame work
  - Run separately with: `uv run pytest tests/performance -v --run-performance`
  - GitHub Actions runs them on every push and pull request, plus a weekly
    schedule and manual dispatch
- **Test the consumed guarantee**: A result another layer interprets is
  tested where that layer consumes it, such as the collector's event for a
  worker's failure or a loader reading a generation a concurrent sweep
  touched, not only in the producer's unit. A change to observable output or
  an operational outcome is stated as a behavior change, with a before and
  after example and the boundary test that pins it. A golden file or a
  source-text check proves the shapes and literal forms it covers and is
  described as no more than that.
- **Fixtures**: Use `conftest.py` for shared fixtures.
- **Warnings as Errors**: Pytest treats all warnings as errors (`filterwarnings = ["error"]`).
  - New warnings fail tests immediately, forcing explicit decisions
  - Known third-party warnings are filtered with comments explaining why
  - Filtered warnings should be revisited periodically (check for upstream fixes)

## 4. Documentation

- **Current state only.** Every document in the repository describes the
  system as it is. History is `git log`. No progress logs, no dated status
  lines, no migration plans, no "implemented" markers, no design documents
  kept after the work lands. When a section stops being true, fix it or
  delete it in the same commit as the change that made it untrue.
- **One owning document per subject.** README.md is how to run and operate
  it. ARCHITECTURE.md is the map, the coding standards, and the pointers to
  the subject documents. DATA_PIPELINE.md owns the job, the bundle, and the
  web servers. infra/README.md owns the reference deployment and
  infra/MONITORING.md its metrics, alert policies, dashboard, and log
  queries. NEW_LOCATION.md and NEW_DATA_FEED.md are task guides.
  TODO.md holds open items only. A fact lives in one of these and the others
  point to it; never restate a contract in a second document.
- **Reasons stay next to rules.** A design choice gets one paragraph of why
  inside the section that states it, so a reader meets the reason with the
  rule. Alternatives considered, incidents, and cost estimates are not kept.
- **Contract before code, in place.** A change is proposed by editing the
  owning document to the intended state and marking that passage pending in
  one line. It is reviewed there, implemented, and the marker is removed in
  the commit that lands the code. Contracts never live anywhere else.
- **A design document only for an effort in flight.** An effort that spans
  more than one review-and-commit cycle and needs sequencing gets one file
  in `design/`, and TODO.md points at it. It holds what the owning documents
  cannot: the goal and the why, alternatives rejected, the slices and their
  order, the rollout and cutover plan, open questions, and the effort's
  decision log, dated status included. It never holds a contract; those go
  into the owning documents as pending passages from the start. Deleting the
  file is part of the effort's definition of done, in the commit that lands
  its last slice. An empty `design/` means nothing is in flight.
- **Portable by default; one provider under `infra/`.** The application and
  its owning documents are cloud-agnostic: they speak of an object store
  with three locator kinds, a scheduled job, and web servers, never of a
  provider. Everything about running it on one provider is the reference
  deployment under `infra/`: manifests, build configuration, deploy script,
  monitoring, and their documents. Nothing tracked carries an installation's
  identifiers: no project id, account address, bucket name, region, or
  numeric id. Documents use the environment variables the operator already
  holds (`.env.example`), and manifests take them as build substitutions.
- **Docstrings**: Use Google-style docstrings for all functions and classes.
  - **Args**: List arguments and their types.
  - **Returns**: Describe the return value.
  - **Raises**: List exceptions raised.

## 5. Station Outage Handling

External data sources (NOAA CO-OPS, NOAA NDBC, USGS NWIS, CSPF, Marine Institute Ireland, Irish Lights) may have temporary outages. The application handles these gracefully through principled error handling.

### Feed Scheduling

A failed fetch moves the feed to its failing state (section 6, "Feed
Lifecycle"), which keeps any frame it already served and schedules a retry.
Failure retries use a shared feed-level sequence (`FEED_RETRY_INTERVALS`):
**1 minute, 2 minutes, 5 minutes, 10 minutes, 20 minutes, 30 minutes**,
indexed by the consecutive failure count. If a feed has an
`expiration_interval`, the retry delay is capped at that interval so retries
never become less frequent than the feed's ordinary refresh cadence. Feeds with
`expiration_interval=None` still retry failed attempts using the same sequence;
after a successful fetch, they do not refresh automatically.

### Two Code Paths

**Background feed refresh** (populates data):

- `StationUnavailableError` → WARNING log (no alert), schedules feed-level retry
- Other `BaseClientError` → ERROR log (alert), schedules feed-level retry
- Other exceptions → ERROR log (alert), schedules feed-level retry

**API request handlers** (serves users):

- Requested location/feed/capability is not configured → 404
- No data available → 503 + WARNING log
- Partial location data available → 200 with unavailable fields set to `null`
- Stale data → Serve it (better than 503 for users)
- Missing/empty app manager state for configured locations → 500 + ERROR log
- Other exceptions → 500 + ERROR log (bug)

### Exception Classes

**Backend (`clients/base.py`)**:

- **`StationUnavailableError`**: Use ONLY for confirmed "no data" conditions

  - NDBC text files are unavailable or empty for the requested range, or no
    row carries a water temperature (the buoy's water sensor is down)
  - COOPS returns "No data was found"
  - USGS NWIS continuous-values response has no observations for the requested
    site, parameter, and time range
  - Empty DataFrame for time range

- **`*DataError`**: Unexpected data format, parsing failures

  - May indicate API changed - needs investigation

- **`RetryableClientError`**: Transient network/service issues

  - Timeouts and connection errors
  - Broken protocol responses such as chunked transfer or content decoding errors
  - Retryable HTTP statuses: `429`, `500`, `502`, `503`, `504`
  - CO-OPS `200` responses that carry a NOAA error message instead of data, as the whole body or as a prose row under a CSV header,
    other than the stable "no data" answer, which stays
    `StationUnavailableError`
  - Automatically retried by `BaseApiClient.request_with_retry()`

- **`*ApiError`**: Unexpected client/library/API failures that are not known
  transient conditions and are not confirmed no-data responses

### Client Request Wrapping

`BaseApiClient` owns shared retry and logging behavior through
`request_with_retry()`, plus small HTTP mechanics such as standard timeout
objects, retryable status checks, and retryable network/timeout error messages.
Each concrete client owns its request helper signature because CO-OPS, NDBC,
NWIS, CSPF, and Marine Institute all require different request parameters.
Do not add `_execute_request` back to the base class contract just to share a
name; pass the concrete helper into `request_with_retry()` instead.

Client request retries and feed scheduling are separate layers:

- `BaseApiClient.request_with_retry()` uses tenacity to retry transient
  HTTP/network failures inside one fetch attempt over seconds. CO-OPS also
  reports transient rejections under HTTP `200` with an error body in place of
  CSV, so its client classifies the body before parsing.
- `Feed.update()` schedules the next whole-feed attempt over minutes after the
  fetch attempt finishes. This state is visible in `/api/status`.

External request pressure is controlled at the actual HTTP boundary, not by
blocking async fanout at higher layers:

- Composite feeds may intentionally create many async tasks, such as one
  historical temperature task per year.
- Each concrete client wraps `aiohttp` calls in a provider request slot before
  opening the upstream request.
- Provider request slots are process-local semaphores keyed by upstream provider.
  They bound active HTTP requests within one app instance, while queued
  coroutines remain suspended by the event loop.
- Cloud Run instances multiply these limits. For example, two instances with an
  NWIS cap of `2` can make up to four active NWIS HTTP requests at once.
- These gates are not rate-limit accounting or cross-instance distributed locks;
  they are local backpressure so startup, refresh, and retry bursts do not
  overwhelm upstream services or the app process.
- The CO-OPS client requests `time_zone=gmt` and returns frames indexed by
  timezone-aware UTC instants, so both folds of a daylight saving fall-back hour
  and the skipped spring-forward hour are exact. Request windows stay
  station-local days: callers pass naive local dates plus the station
  `timezone`, and the client sends each window edge as the UTC instant that
  local day boundary names.
- The NDBC client returns frames indexed by timezone-aware UTC instants,
  because NDBC text products report UTC. It de-duplicates overlapping realtime,
  monthly, and yearly components on the absolute instant, keeping the first
  component that supplied one. Its request window is a span of UTC days, so the
  client takes no station `timezone`.
- The NWIS client returns frames indexed by timezone-aware UTC instants. USGS
  stamps each observation with an explicit offset, which the client normalizes
  to UTC so both folds of a fall-back hour stay distinct. Request windows stay
  station-local days: callers pass naive local dates plus the station
  `timezone`, and the client converts each edge to a UTC RFC3339 instant.
- The CSPF client is intentionally narrow: it fetches Dover/Sandettie
  historical temperature fallback data from CSPF Sandettie pages. It parses the
  embedded sea-temperature JavaScript series, normalizes Celsius to the internal
  Fahrenheit `water_temp` column, uses monthly pages as the primary source
  because they are denser than annual summaries, and falls back to annual pages
  only when monthly pages have no data. Its points carry epoch milliseconds, so
  it returns frames indexed by timezone-aware UTC instants and de-duplicates on
  the instant, keeping the value the last page supplied. Request windows stay
  station-local: callers pass naive local edges plus the station `timezone`,
  which name the local calendar year whose pages are read and trim the result.
- The Irish Lights client fetches MetOcean buoy observations for configured
  Irish temperature sources. It uses the public MetOcean endpoint constants in
  `shallweswim/clients/irish_lights.py`, converts Celsius source values to the
  internal Fahrenheit `water_temp` column, and applies source-configured
  plausible Celsius bounds before publishing rows. MetOcean reports UTC ISO
  instants, so the client returns frames indexed by timezone-aware UTC instants
  and de-duplicates on the instant, keeping the last row reported for it. Its
  request window is UTC too, so the client takes no station `timezone`.
- The Marine Institute client is currently tide-only. It keeps ERDDAP tabledap
  endpoint constants in `shallweswim/clients/marine_institute.py`, fetches the
  `IMI_TidePrediction_HighLow` summary series for configured stations such as
  `Kinsale`, and converts that source-specific shape before feeds publish
  app-native tide data. ERDDAP reports UTC ISO instants, so the client returns
  frames indexed by timezone-aware UTC instants and de-duplicates events on the
  instant. Its request window is a span of UTC days, so the client takes no
  station `timezone`.

**Core (`core/queries.py`)**:

- **`DataUnavailableError`**: Feed data requested but not currently available
  - Raised by `get_feed_data()` when `feed is None or feed._data is None`
  - Expected operational condition (station outage or startup race)
  - API routes catch this and return HTTP 503

### Current Phase Semantics

Tidal current API responses include structured fields for displays and API
consumers:

- `phase: "flood"` or `"ebb"` when the current is meaningfully moving
- `phase: "slack_before_flood"` or `"slack_before_ebb"` when absolute current
  magnitude is below `0.2` knots and the next non-slack prediction indicates
  the upcoming direction
- `phase: "slack"` when magnitude is below `0.2` knots and the next direction
  cannot be inferred
- `strength: "light"`, `"moderate"`, or `"strong"` for non-slack tidal
  predictions, based on thirds of `magnitude_pct`
- `trend: "building"`, `"easing"`, or `"steady"` for non-slack tidal
  predictions, based on the directional slope of the prediction curve
- `state_description`, a display-ready phrase such as
  `"strong ebb and building"` or `"slack before flood"`

The `direction` field remains `flooding`/`ebbing` for backwards compatibility
and directional context. For predictions it is derived from `phase` in one
place (`direction_for_phase` in `shallweswim/types.py`), never from the sign of
the row's velocity, so the two cannot disagree:

| `phase` | `direction` |
|---------|-------------|
| `flood`, `slack_before_flood` | `flooding` |
| `ebb`, `slack_before_ebb` | `ebbing` |
| `slack` | `null` |

A slack row whose small velocity points one way before an ebb therefore reports
`slack_before_ebb` with direction `ebbing`. Observations carry no direction or
phase. Internally a current condition is `CurrentInfo = PredictedCurrent |
ObservedCurrent`, each carrying only its own fields; the API response builder
dispatches on the case. Consumers that need compact display text should prefer
`phase`; consumers that need user-facing prose can use `state_description`.

`magnitude` is absolute speed in knots. `magnitude_pct` is cycle-relative: it is
normalized against the peak within the current continuous flood or ebb segment,
not against a fixed theoretical maximum. A neap and spring tide can both report
`magnitude_pct` near `1.0` while having different absolute `magnitude` values.

`range` is optional slack-to-peak context for prediction-backed current displays.
When present, `range.slack` is the relevant slack boundary for the current
segment and trend, and `range.peak` is the peak of the current continuous flood
or ebb segment. `range` is `null` for observation sources, non-tidal currents,
slack-only data, slack phases that are not associated with a non-slack segment,
or incomplete segment context.

For prediction-based current feeds, `LocationDataManager` precomputes the
derived prediction frame when the raw current feed changes, in a
`DerivedFrameCache` (`core/derived.py`). That frame contains
the segment peak-relative magnitude, direction, slope, segment peak metadata,
and adjacent slack-boundary metadata needed for current state displays. User
requests then do an `asof` lookup for the requested time instead of
recalculating those columns across the full current prediction DataFrame.
Preserve this split: derived data belongs in the background/feed-update path;
request handlers should remain cheap lookups.

Tide state follows the same derived-cache pattern. The raw tide feed currently
stores NOAA high/low prediction events (`interval=hilo`). When that feed changes,
`LocationDataManager` precomputes a minute-resolution tide-height frame from
those events for future point-in-time tide state lookups. This derived frame is
optional: if a location has no tide source, no loaded tide data, or too few
events to interpolate, the manager leaves the derived tide frame unavailable
without blocking the existing high/low tide event responses. Request handlers
must not recompute the tide curve across the full feed DataFrame.

Both derived frames use one `DerivedFrameCache`, whose state is `Empty`,
`Valid(version, value)`, or `Unavailable(version)`, keyed on the feed frame's
`FrameVersion` (its fetch timestamp and frame identity). A refresh is
compute-then-commit: the version and the value are written together only after
the derivation returns. `DataUnavailableError` commits `Unavailable` for that
version, so a frame too sparse to interpolate is not retried until the feed
changes, and a current prediction request against it raises that recorded
`DataUnavailableError` without rederiving; any other exception commits nothing and propagates, so a frame derived
from older data is never served under the new version, and the next call
derives again.

`/api/{location}/conditions` exposes this as `tides.state` when available.
`tides.past` and `tides.next` remain the high/low event lists. `tides.state` is
the point-in-time estimated tide state and may be `null` even when high/low
events are available. It includes `timestamp`, `estimated_height`, `units`,
`trend`, and `height_pct`. The timestamp uses a real Pydantic `datetime` field
so OpenAPI exposes it as `format: date-time`; existing timestamp fields still
use string models until a future coordinated cleanup.

### Client Timeouts And Provider Gates

All API clients enforce a 30-second timeout on individual requests (`REQUEST_TIMEOUT` in `clients/base.py`):

- **COOPS**: Uses aiohttp per-request timeout and a process-local request gate
  capped by `COOPS_MAX_CONCURRENT_REQUESTS` in `shallweswim/clients/coops.py`.
- **NDBC**: Uses direct aiohttp text-file requests with a process-local
  request gate capped by `NDBC_MAX_CONCURRENT_REQUESTS`. The NDBC base URL,
  path fragments, historical cutoff, and request concurrency limit are named
  constants in `shallweswim/clients/ndbc.py`; do not duplicate endpoint paths
  elsewhere.
- **NWIS**: Uses direct aiohttp requests against the modern USGS Water Data
  continuous-values endpoint with a process-local request gate capped by
  `NWIS_MAX_CONCURRENT_REQUESTS`. The base URL, path, page limit, and
  instantaneous statistic id are named constants in `shallweswim/clients/nwis.py`;
  do not duplicate endpoint paths elsewhere. The client follows USGS pagination
  links and maps empty FeatureCollections to `StationUnavailableError`. If
  `USGS_WATERDATA_API_KEY` is set, the client sends it as an `X-Api-Key` header
  on every page request; otherwise requests remain unauthenticated. Local runs
  read the variable from `.env`; Cloud Run injects it from the
  `waterdata_usgs_gov_api_key` Secret Manager secret, with runtime access scoped
  to that secret.
  `shallweswim.scripts.debug_nwis_fetch` is the operational validation tool for
  configured NWIS request counts, response statuses, retry behavior, and
  rate-limit headers. Current configured sources did not produce live pagination
  during migration validation, so pagination remains unit-tested rather than
  live-proven against production station configs.
- **Marine Institute**: Uses direct aiohttp ERDDAP requests with a process-local
  request gate capped by `MARINE_INSTITUTE_MAX_CONCURRENT_REQUESTS`. The tide
  high/low summary endpoint is a constant in
  `shallweswim/clients/marine_institute.py`.
- **Irish Lights**: Uses direct aiohttp MetOcean JSON requests with a
  process-local request gate capped by `IRISH_LIGHTS_MAX_CONCURRENT_REQUESTS`.
  The MetOcean endpoint URL, public access token, default plausible Celsius
  bounds, and concurrency limit are named constants in
  `shallweswim/clients/irish_lights.py`.

Timeouts raise `RetryableClientError` and are automatically retried by `request_with_retry()`.

### Plot Generation

Plot generation runs in a `ProcessPoolExecutor` created by `plot_pool.create()`, using a fire-and-forget pattern. Its workers start by forkserver, never by fork, because a child forked from the multi-threaded parent can inherit a lock another thread held and block on it forever; the forkserver preloads `shallweswim.plot`. The pool is sized by `SHALLWESWIM_PLOT_WORKERS`, which each Cloud Run manifest sets to its container's CPU limit because the limit is not visible inside the container; without it, by the CPUs the process may use, capped by the cgroup CPU quota, since `os.cpu_count()` reports the host's processors:

- **Submit**: Each serving cycle (`update_once()`) submits plot tasks to the pool via `loop.run_in_executor()` and returns immediately (no awaiting)
- **Collect**: The capture job then calls `wait_for_plots()`, which harvests completed futures and stores the results until none are pending or the timeout passes. The event loop is never blocked by plot generation
- **Hard timeout** (`PLOT_HARD_TIMEOUT`, 300s): A worker still running after it is abandoned. Its job becomes `Failed` and its result is discarded. A running future cannot be cancelled, so the orphaned worker keeps running until the pool ends; the publishing job logs its run summary and then kills every worker (`kill_workers()`) rather than waiting
- **Key constraint**: a `ProcessPoolExecutor` future cannot be cancelled once its worker is running; cancelling it only drops it while it is still queued. Never use `asyncio.wait_for` or `asyncio.gather` on them to bound a job — a cancelled future appears "done" while a running worker keeps going, causing task stacking. The manager therefore never cancels a plot job; the on-demand plot routes cancel a timed-out render so a queued one is dropped, and treat a running one as abandoned

Each plotted feed has one plot job, a union in `core/plot_jobs.py` held in
`LocationDataManager._plot_jobs`, keyed by feed. Every state names the feed
frame version (`FrameVersion`: fetch timestamp and frame identity, from
`core/derived.py`) the worker was given at submit time:

| State | Carries | Next |
| --- | --- | --- |
| (no job) | nothing | submit when the feed has a plottable frame |
| `Pending` | `future`, `submitted_at`, `for_version`, `last_ready` | `Ready` on a valid result; `Failed` on an exception, a malformed result, or abandonment |
| `Ready` | `plots` by plot name, `for_version` | resubmit when stale |
| `Failed` | `at`, `for_version`, `cycle`, `last_ready` | resubmit on a newer frame, or in a later cycle |

- **Stale** is derived, never stored: a `Ready` job whose `for_version` is not
  the feed's current frame version. A feed refreshed while its plot was
  pending is therefore plotted again once that plot lands.
- **Served plots**: `get_plot()` returns a `Ready` job's plots, or the
  `last_ready` a `Pending` or `Failed` job keeps, so an existing plot is served
  while it regenerates or after a failed regeneration. `get_plot_version()`
  names the frame it was drawn from, which the snapshot builder publishes as
  the plot's `feed_fetch_timestamp`.
- **Validation**: a worker's result is checked inside the per-future `try`
  (`validate_result`), so a malformed result fails its own job without
  stopping the harvest of the others.
- **Retry**: a `Failed` job is not resubmitted for the same frame within the
  `update_once()` call it failed in (`update_once()` counts its calls as
  cycles); a newer frame or the next call may resubmit. The publishing job
  runs one serving cycle per process, but `update.serve_location` re-enters
  `update_once()` after a feed failure, so within one run a failed plot can
  be resubmitted for the same frame (pending: TODO.md, "Plot retry within
  one run").
- **Too few readings** is not a state and not an error: a frame that the
  plot's own window cannot draw is not submitted, logged at DEBUG, and any
  earlier plot keeps being served under its own version until a later frame
  has enough. `plot_eligibility.py` holds the test, shared with the worker
  and free of Matplotlib so the serving process can apply it (the manager's
  `PLOT_ELIGIBILITY` maps each plotted feed to its test, which is total: a
  frame it cannot read has no readings, and the DEBUG log says how many it
  found against how many it needs): the live plot
  needs two readings inside the 48 hours ending at the latest reading, the
  historic plots need ten rows holding a water temperature. Blank rows count
  for neither. A worker that still raises, or returns a malformed result, is
  an ERROR `plot_generation` failure.

#### Feed Processing vs Plot Processing

Keep source-of-truth data cleanup in the feed layer and visualization-specific
cleanup in the plot layer:

- **Feed layer belongs to data integrity**: API client normalization,
  dataframe schema validation, unit conversion, timestamp normalization,
  configured known-bad source `outliers`, and source-specific failures. Data
  returned by feeds is the canonical data used by API responses, condition
  summaries, and future derived products.
- **Plot layer belongs to visual representation**: interpolation for readable
  lines, rolling means, gap rendering, chart-only visual artifact suppression,
  axis formatting, labels, and styling. Plot transforms must not mutate cached
  feed data or silently redefine what the API considers the measured value.
- **Promote logic out of plotting only when it becomes product data**: if a
  conditioned historical temperature series is needed outside SVG generation,
  move it into a named core/query derivation with its own contract, tests, and
  API semantics instead of reusing a private plotting helper.

This boundary is especially important for heuristic visual artifact
suppression. A configured feed outlier says "this source timestamp is known
bad." A plot artifact mask says "this point or segment would make this chart
misleading or unreadable." Those are different claims and should stay in
different layers.

#### Historical Temperature Plot Processing

Historical temperature plots are backend-rendered SVGs generated from the
`historic_temps` feed. The feed reads each configured year out of the archive,
normalizes and validates each year independently, and combines the years it
holds; the only fetch it makes is the top-up capture of the current year, which
it reads back with the rest (DATA_PIPELINE.md "Reading from the archive"). Per-year
normalization uses the same hourly resampling path as the final combined feed,
so source quirks such as duplicate local timestamps around daylight-saving
transitions are resolved before schema validation. A year the archive lacks is
a gap in the frame and the plots; a refresh that can serve nothing at all
leaves the previously published dataset and plots untouched. After combining,
the feed sorts by timestamp and resamples to hourly rows. Plot generation then
pivots the data with
`util.pivot_year()`, which moves the year into columns and normalizes every
timestamp onto leap-year calendar year 2020 so all years can be compared on one
month/day axis. The two-month plot shows ±30 days around today on that axis;
near the new year `plot.historic_monthly_plot_frame()` places the previous
December before the axis under the following year's label and the next January
after it under the preceding year's, before the smoothing and masks below, so
each line is smoothed as one series across the new year.

`plot._historic_temperature_plot_frame()` owns the visible yearly and monthly
trend-line preparation. Treat this output as **visual artifact suppression for
backend-rendered charts**, not a general-purpose cleaned temperature record.
The stages are intentionally layered because NOAA/NDBC and USGS historical
feeds can contain both missing spans and implausible isolated or short-lived
artifacts:

1. **Raw isolated spike artifact mask**: per year, suppress points whose
   residual from a centered 7-day rolling median exceeds
   `MAX_HISTORIC_TEMP_PLOT_SPIKE_RESIDUAL_F`.
2. **Short-gap interpolation**: interpolate missing spans up to
   `MAX_HISTORIC_TEMP_PLOT_GAP`; longer missing spans remain `NaN` so
   Matplotlib breaks the plotted line instead of drawing a false diagonal.
3. **24-hour smoothing**: apply the rolling mean used for the visible trend
   lines. Dense sources use the global 24-row minimum. Sparse sources may lower
   `smoothing_min_periods` through source-level plot policy overrides.
4. **Cross-year seasonal artifact mask**: compare each smoothed year to the
   same day/hour median across years and suppress points whose residual exceeds
   `MAX_HISTORIC_TEMP_PLOT_CROSS_YEAR_RESIDUAL_F`.
5. **Volatility artifact mask**: suppress smoothed windows whose 48-hour range
   exceeds `MAX_HISTORIC_TEMP_PLOT_SMOOTHED_RANGE_F`; this catches short runs
   that are not single-point spikes but still produce jagged visual artifacts.
6. **Short-segment cleanup**: after the other masks are applied, remove
   remaining visible segments shorter than `MIN_HISTORIC_TEMP_PLOT_SEGMENT`.

Historical temperature source configs may provide `historic_plot_policy`
overrides for presentation-only tuning. Defaults preserve the global dense-source
behavior. CSPF Sandettie uses a sparse-source override (`smoothing_min_periods=3`
and `min_segment=6 hours`) so recent valid monthly-page observations remain
visible without changing the global NOAA/NDBC/NWIS plot policy.

These masks affect only the rendered historical temperature plots. They do not
mutate cached feed data, live temperature readings, condition summaries, API
responses, or future modeling datasets. `generate_historic_temp_plots()` logs
per-location counts by visual artifact stage and year so threshold changes can
be tuned from production or local logs.

### Logging Guidelines

- **INFO**: expected work.
- **WARNING**: expected operational issues, such as a station that has no
  data. Visible in logs; no policy pages on it.
- **ERROR**: an unexpected issue that needs attention, a potential bug,
  provider change, or exhausted critical operation. An ERROR is visible but
  does not by itself page; which policies page is in infra/MONITORING.md.

### Health Check (`/api/healthy`, `/api/health`)

- Returns **200** if a generation is loaded and at least 1 of its locations has
  data (fresh or stale)
- Returns **503** only if no generation is loaded, or NO location in it can
  serve any data
- Used by Cloud Run for routing decisions
- Single station outages do NOT trigger 503
- An instance whose startup load failed answers **503** until an elected request
  loads a generation, because the health endpoint answers "can this instance
  serve traffic?"
- Successful health and aggregate-status probes rely on platform-native request
  logs and do not emit duplicate application INFO events. Unhealthy states and
  internal status failures remain application WARNING or ERROR events.

### Canonical Routes

- Canonical production host is `https://shallweswim.today`
- `www.shallweswim.today` redirects to the apex host with a permanent redirect
- `/`, `/locations`, and enabled `/{location}` routes serve the React app shell
- `/` points its canonical metadata at `/{DEFAULT_LOCATION_CODE}` so crawlers do
  not see `/` and the default location page as conflicting duplicates, while
  keeping `/` as an HTTP 200 entry point for returning users and the PWA
- `/robots.txt` advertises `/sitemap.xml`
- `/sitemap.xml` lists `/locations` and enabled location pages

### Monitoring (`/api/status`)

- Returns detailed status for all locations/feeds
- Shows `is_healthy`, `is_expired`, `age_seconds`,
  `consecutive_failures`, `next_fetch_after`, and
  `seconds_until_next_fetch` per feed
- Shows year-level `historic_temps` diagnostics, including required, cached,
  available, missing, fetched, and failed years
- Read by people; the alerting signals are the structured events, not this
  endpoint (infra/MONITORING.md)
- Each location also reports the generation it was served from:
  `generation_id`, `published_at`, and `loaded_at`
- The response is an empty object while no generation is loaded, which is what
  an instance that has not loaded one has to report; `/api/healthy` is the
  endpoint that calls that unhealthy.

## 6. Feed Lifecycle

Each feed has an **expiration interval** that determines how often it refreshes:

| Feed Type              | Refresh Interval | Rationale              |
| ---------------------- | ---------------- | ---------------------- |
| Tides                  | 24 hours         | Predictions are stable |
| Currents               | 24 hours         | Predictions are stable |
| Live Temperature       | 10 minutes       | Real-time observations |
| Historical Temperature | 3 hours          | Slower-changing data   |

A feed's lifecycle is one explicit value, `Feed.state`, a union of five
frozen dataclasses in `core/feed_state.py`:

| State | Carries | Due |
| --- | --- | --- |
| `Unfetched` | nothing | always: never attempted in this process |
| `Held` | `due_at`, or None | at `due_at`; never when None |
| `HeldFailing` | `failures`, `error`, `due_at` (restored, not attempted in this process) | at `due_at` |
| `Fetched` | `frame`, `fetched_at`, `due_at` or None | at `due_at`; never when None |
| `Failing` | `last_good` (a `Fetched` or None), `failures`, `error`, `exception` (this process's), `due_at`, `failed_at` | at `due_at` |

The transitions are pure functions that take the clock as a parameter:

- `after_success(state, frame, now, interval)`: from any state to `Fetched`,
  due one interval later (never, for a feed without an interval).
- `after_failure(state, error, now, interval)`: to `Failing`, keeping the
  frame of a `Fetched` or earlier `Failing` state as `last_good`, with
  `failures` one more than the previous state's, `failed_at` the failure's
  instant, and the next attempt one ladder step out (section 5, "Feed
  Scheduling").
- `is_due(state, now)`: whether `update()` attempts a fetch.
- `restored_state(entry, ...)`: the state a fresh feed adopts from its
  published manifest entry before a bounded run (DATA_PIPELINE.md, "Schedule
  restoration"), matching on the entry's `state` discriminator. A `failing`
  entry restores as `HeldFailing` with its count and error but no frame,
  whose frame stays in the store; a `fetched` entry restores as `Held` until
  it is due, or `Unfetched` when it is due before the next run.

`Feed.update()` runs the transitions, and `Feed.restore(state)` is the only
way code outside the feed sets its state. `run_result(state, now)` is the
one classification of what a run did with a feed, a `FeedRunResult`, judged
at the instant the cycle began, after restoration, so a cycle that outlasts
the cadence cannot turn a held feed unreached:

| Result | States | Manifest | Run summary | Freshness |
| --- | --- | --- | --- | --- |
| `FETCHED` | `Fetched` | its frame, or the base entry when that was fetched later | published | `success`, INFO, when its own entry is published; on a newer `fetched` base entry `held`, INFO, or `stale`, WARNING; on a `failing` base entry `carried` or `stale`, WARNING |
| `HELD` | `Held` or `HeldFailing`, not due | base entry byte for byte | published | `held`, INFO; `carried` or `stale`, WARNING, when the base entry is `failing` |
| `UNREACHED` | `Unfetched`, or `Held`/`HeldFailing` due, so a defect stopped the cycle first | base entry byte for byte | unpublished | `carried` or `stale`, WARNING |
| `FAILED` | `Failing` | its `last_good` frame, or the base entry with this run's failure fields, or the base entry unchanged when it was fetched after `failed_at` or records a later failure (DATA_PIPELINE.md "Carry-forward") | published only with a `last_good` | `success` when its own entry (with a frame) is published; on a newer publisher's `fetched` entry kept over the failure `held`, INFO, or `stale`, WARNING; else `carried` or `stale`, WARNING |

The snapshot builder and the run summary both match on it with one instant,
and the builder's hold record (`FeedHold.result`) tells the freshness events
held from unreached, so the three cannot disagree. Held and unreached share
the manifest outcome because the run learned nothing about either feed, but
only a held feed is current by its own schedule (DATA_PIPELINE.md,
"Carry-forward").

**Feed status properties**, all derived from the state:

- `has_data`: Any data exists (used by API endpoints - serve stale over 503)
- `fetch_timestamp`, `age`: When the served frame was fetched, and how long ago
- `is_expired`: Feed is due for a scheduled refresh or retry attempt
- `is_healthy`: Data within interval + 15-minute buffer (for monitoring display)
- `next_fetch_after`: Next scheduled refresh or retry attempt
- `seconds_until_next_fetch`: Countdown to the next scheduled attempt
- `consecutive_failures`, `last_error`: The failing state's count, restored
  ones included, and the last failure's message
- `historical_temp_status`: Optional diagnostics for the `historic_temps` feed,
  exposing year-cache progress without changing the public swimming data API.
  One refresh's years and frames are one value (`HydrationResult`), replaced
  whole, so its cached years always agree with its available years.

### React condition embeds

Public `/{location}/embed` routes use the same durable React HTML shell and
location validation as the dashboard, with location-specific metadata and an
embed canonical URL. The React route sits outside `AppShell` to omit navigation
and installation UI. `EmbedPage` uses bootstrap presentation metadata and
`useConditionsView` (including its periodic refresh), the saved temperature-unit
preference through `useTemperatureUnit`, the shared temperature summary (with an
optional container class for embed styling) and Windy component, and shared
formatters. The embed arranges swimming data in responsive cards
and keeps the Windy map/forecast together below them. It never fetches upstream
station data. Links to the dashboard/detail view open safely in a new tab.
The original Jinja embed remains under `/legacy/{location}/embed` for comparison.
Cross-origin framing is allowed by the app; no API CORS changes are required.
Embed presentation is scoped under `.swim-embed` in `frontend/src/styles/embed.css`,
including local palette overrides for shared components. Poppins Latin subsets
are bundled as Vite assets with their SIL Open Font License; the main dashboard
keeps its existing typography and palette. A root `:has(.swim-embed)` selector
colors the full iframe canvas only while the embed is mounted. The host supplies
the visible page heading; the embed retains a location-specific accessible main
label and document title.
