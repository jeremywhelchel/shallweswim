# TODO

## Product And UX

### Location Page Experience

- Evaluate a dedicated local swimming resources section across all locations:
  review existing guides, official advisories, and community links, and decide
  placement and content coverage before separating them from the sources area.
- Support multiple swim spots per city/region. Today the app mostly behaves as
  if one location is one city, but swimmers often choose between multiple spots
  in the same region. For example, NYC should be able to show Grimaldo's Chair
  at Brighton Beach by default while also supporting a Hudson River swim spot.
  - Decide how to model the relationship between regions and swim spots. The
    likely direction is that condition pages represent swim spots, while regions
    group those spots for navigation and display.
  - Decide how default region URLs and aliases should work. `/nyc` and
    `/api/nyc/...` should continue to work for the default NYC spot, but the
    alias/default behavior should be defined in the backend, not only in React.
  - Update the all-locations page and bottom location selector so multiple spots
    in one region are easy to browse without making the UI feel like a flat list
    of internal codes.
  - Consider whether nearby spots should share source/feed data or stay fully
    independent. Start from the product model first, then choose the simplest
    implementation that preserves correct spot-specific conditions and caveats.
- Review whether the remaining legacy Jinja pages should stay, move behind a
  narrower compatibility surface, or be removed. Keep `/legacy/...` and legacy
  embed routes as long as they serve a real compatibility need, but make that an
  explicit decision rather than permanent drift.
- The embed page renders the Windy map unconditionally, ignoring
  `features.windy`, which `LocationPage.tsx` honors. Gate `WindyEmbed` in
  `EmbedPage.tsx` on the same feature flag.

### External Embed Consumers

- Audit consumers that still use the historical legacy embed URLs (`/embed` and
  `/{location}/embed`). Either migrate them to a new supported React/embed
  surface or keep the legacy embed route intentionally.

### Water Movement Experience

- Rework the meter layout into a clearer tide/current instrument. Candidate
  improvements: combine the tide bar with last/next/following tide context,
  include relevant event times on or near the meter, make endpoint labels less
  cluttered on mobile, clarify that tide endpoints are low/high range labels
  rather than chronological order, and preserve the current compact data-dense
  mono treatment.
- Extend current `range` context to slack rows when useful. The current API only
  exposes slack-to-peak range for non-slack rows with complete segment context;
  slack phases can later be associated with the upcoming flood/ebb segment so
  the current meter can show where it is about to build.
- Refine the planner time scrubber. The current React planner uses a compact
  in-card slider with URL-backed `at` state; the final interaction should add
  clearer time ticks, stronger mobile styling, debounced updates if needed, and
  smart presets such as next slack, peak ebb, and peak flood once the backend
  exposes those timestamps.
- Move NYC local water-movement guidance into typed location config. The React
  copy pass now uses Grimaldo's-centered swimmer language, flood/ebb current
  guidance, CIBBOWS context, and wider drift bars with trend text in the
  instrument header. The remaining architecture work is to stop hardcoding NYC
  landmarks and caveats in the frontend: add typed backend config for the
  reference point, flood/ebb landmark directions, route-planning advice, and
  local caveats, NYC current source override, map credits, and harbor-chart
  source links; expose those through bootstrap or another static app-config
  contract and render them generically.
  The same pass should cover the frontend's copy of `util.MAGNITUDE_BINS`
  (`binCurrentMagnitude`), the hardcoded `/static/plots/nyc/` current-chart path
  and the tide-chart filename logic in `LocationPage.tsx`, which a second
  static-chart location would need generic.
- Preserve NYC as a derived current location if current prediction sources
  change. NYC currently estimates local swim-area current by averaging nearby
  NOAA current prediction station velocity curves. A future source upgrade
  should keep that explicit virtual-location model: build or fetch a prediction
  curve per source station, normalize them onto a common timestamped velocity
  series, blend the station curves into one location curve, and only then derive
  phase, strength, trend, slack/peak range, and API/UI state.
- Evaluate whether the tide/current detail chart should remain a backend
  Matplotlib SVG or move to a frontend-rendered chart. A frontend charting pass
  could improve responsive layout, hover/inspection, and label collision
  handling, but it is a product/architecture decision because it would move
  presentation logic and possibly chart data contracts into the React app.
- The tide/current detail plot clips the current axis at plus or minus 2.5 kt
  (`ax.set_ylim(-2.5, 2.5)` in `plot.py`), so a station with stronger currents
  would be cut off. Derive the limit from the data or from location config
  before adding such a station.
- `locationInstant` in `frontend/src/lib/planner.ts` assumes at most one
  UTC-offset change within 24 hours of a wall time; it checks the offsets a day
  either side. That holds for every configured zone, but state the assumption in
  a test or derive the offset set without it.

### Conditions And Temperature Experience

- Explore richer swimmer-focused condition summaries. The current app should
  stay deterministic, but a future version could generate a concise
  natural-language summary from water temperature, tide/current state, weather,
  and possibly webcam imagery. Treat this as a product/reliability project, not
  a small copy tweak.
- Add backend-derived temperature trend context for the app summary, such as
  `up 1.2°F in 24h`, `down 3.0°F this week`, or `near seasonal range`. Do this
  from structured historical/live temperature data rather than inferring it from
  plot images or adding filler copy in the frontend.
- Let the selected temperature unit control temperature plot primary axes. The
  current Matplotlib plots show Fahrenheit as the primary y-axis and Celsius as
  the secondary y-axis. A later pass should add a `unit=F|C` plot query
  parameter, include unit in plot cache keys, make the selected unit primary,
  keep the other unit secondary, and have the React plot URLs follow the saved
  temperature-unit preference.
- Add a lightweight water-temperature projection cone. Start with a deterministic
  forecast rather than a heavy model: build a seasonal climatology from prior
  years, calculate historical spread/quantiles by day-of-year, compare the
  current year's recent actuals to the seasonal baseline, decay that anomaly
  forward over the horizon, and widen the uncertainty cone with horizon and
  observed volatility.
- With `?at=` set, `useLocationConditions` disables its refetch interval
  (`refetchInterval: at ? false : REFRESH_INTERVAL_MS`), so a planner tab left
  open shows a stale temperature reading. Refetch on the ordinary cadence
  regardless of `at`, or label the card with its age.
- The two-month historic plot is centered on `util.utc_now().date()` in
  `plot.py` rather than the location's local date, so the window can be a day
  off around local midnight. Use the location clock.

### Installable App And Durable Web

- Decide whether to add an install-app butter bar for the launched React app.
  The local preference store already records `installPrompt.organicVisitCount`
  for this purpose; use it only as on-device UI state. The prompt should appear
  only after enough organic use, should not appear in standalone/PWA display
  mode, and should support permanent dismissal via the same local preference
  store.
- Consider richer durable app HTML only after there is a clear consumer need.
  The current FastAPI-rendered app shell already provides location-aware
  title/meta/canonical tags, JSON API discovery links, compact no-JavaScript
  fallback content, and conservative JSON-LD. Deferred work should stay narrow,
  such as adding structured condition summaries once freshness, safety language,
  and duplicate rendering ownership are explicitly designed.
- Add a proper branded social preview image for Open Graph/Twitter card
  metadata. The app currently uses the existing 512px app icon as a conservative
  fallback; replace it with a project-owned image, likely 1200x630, once final
  branding/artwork is available.

## API And Data Model

### Condition And Current API Shape

- Consider aligning point-in-time condition data under symmetric API structures,
  for example `tides.state` and `currents.state`. The existing `current` response
  is effectively current-state data already, but its top-level naming is less
  consistent with the planned tide state.
- Reassess whether `/api/{location}/currents` is still needed outside legacy
  compatibility. The React Water Movement card now uses
  `/api/{location}/conditions?at=...` as the single source for shifted tide and
  current state; if legacy pages are removed or migrated, mark the currents
  endpoint and `NavigationInfo` response model as removal candidates.
- Remove legacy currents navigation fields after the React planner fully owns
  time controls. `NavigationInfo.next_hour`, `prev_hour`, and `current_api_url`
  are deprecated compatibility/convenience fields; the planner should derive
  previous/next times and currents API URLs from local app state. Keep `shift`,
  `at`, and `plot_url` unless a later frontend pass removes the backend-rendered
  tide/current plot dependency too.
- Review whether public API `units` fields are consistently useful in tide and
  current responses. Keep them where they clarify mixed-unit locations; remove or
  normalize them where they add noise.
- `/api/{loc}/data/{feed_name}` returns 503 for a feed name that exists but is
  not configured for the location, where its docstring promises 404: `has_feed`
  accepts any known feed name, so only a misspelled name reaches the 404. Return
  404 for unconfigured feeds.

### Tide Curve Source Upgrade

Consider adding a NOAA-derived tide-height prediction curve instead of deriving
the current tide height from high/low tide events.

Current state:

- The tide feed requests NOAA CO-OPS `product=predictions` with `interval=hilo`,
  so it stores only high/low tide events.
- The tide/current plot creates an approximate tide curve by interpolating those
  high/low event heights.
- The conditions API currently exposes previous and next tide events, not a
  current predicted tide-height state.

Potential upgrade:

- Keep the existing `hilo` feed for previous/next high/low tide events.
- Add a separate tide-height prediction feed using NOAA CO-OPS
  `product=predictions` with a fixed interval such as `interval=6` or
  `interval=15`.
- Use that denser NOAA prediction series for current predicted tide height,
  rising/falling state, normalized tide height, and any tide bar/instrument UI.
- Fall back to local interpolation from high/low events if a station only
  supports high/low predictions.

Notes:

- NOAA harmonic tide prediction stations can generally provide interval
  predictions; subordinate prediction stations may only support high/low
  predictions.
- This is a data-source/modeling change and should be handled separately from
  near-term frontend polish.

### Bootstrap And Static Metadata

- Review user-facing station and location names. Some source station names, such
  as "The Battery", may be accurate data-source labels but confusing as primary
  swim-condition copy.
- An open browser tab never learns that the backend contract changed under it.
  Decide whether bootstrap should carry a contract version that the app compares
  on each conditions fetch, reloading on a mismatch.
- Location codes `all` and `api` match the code pattern (`^[a-z]{3}$`) but would
  be shadowed by the `/all` page and the `/api/` prefix. Reject reserved codes
  in the location config validator.

## Data Sources And Quality

### Validation And Conditioning

- Add stronger frame validation for feed data: missing values, valid value
  ranges, monotonic timestamps, timezone-naive internal indexes, and
  source-specific invariants where appropriate.
- Revisit the internal timestamp model for feed data. Consider storing canonical
  feed timestamps in UTC through clients, feeds, and core derivations, then
  converting to local time only at API and visualization boundaries where users
  need local context. As part of that cleanup, explicitly distinguish acceptable
  duplicate local timestamps, such as daylight-saving fall-back hours or known
  source-file overlap, from suspicious duplicate measurements that should be
  logged, audited, or rejected.
- Extract historical temperature conditioning from `plot.py` into a named core
  layer if it becomes more than plot-local presentation logic. The likely
  architecture is `feed fetch -> conditioning/derivation -> serving/plotting`:
  feeds preserve normalized source measurements and configured known-bad
  outliers; conditioning owns named derived products such as a visualization
  plot series, forecast training series, or seasonal baseline; plotting and
  serving only render or serialize those products.
- Improve historical temperature plot artifact auditability as source-specific
  plot tuning expands. The inspection script currently reports suppressed points
  by stage/year; add segment-level output with start/end, duration, min/max
  source temperature, residual range, and neighboring valid context so a
  contiguous bad tail is distinguishable from scattered isolated artifacts.
- Sort out realtime versus historical modes explicitly. Live condition serving,
  historical plot inputs, seasonal baselines, and future projection products
  should not quietly share assumptions just because they all start from
  temperature frames.
- Separate data-quality rejection from natural low-range tide conditions in
  offline harmonic tide fitting. The current Dover script can exclude days by
  row count and daily tidal span; a later modeling pass should distinguish
  sensor gaps/flatlines from valid neap-ish low-range days so the training set
  does not quietly bias toward larger tidal ranges.
- Neither side of the snapshot checks a feed's or location's identity against
  its own configuration. Publish never compares a carried plot with its feed's
  `source_identity`, and the web service never checks a loaded manifest's
  `timezone` or `source_identity` against its own config. Decide whether a
  mismatch is a load failure or a warning.
- `util.local_to_utc` resolves an ambiguous fall-back wall time to standard time
  (pytz default `is_dst=False`), while the serving index and `at=` parsing keep
  the first fold (`is_dst=True`), so freshness ages are an hour off for that
  hour each year. Make the two agree.
- Only the NDBC client drops trailing rows with no reading; CO-OPS and NWIS keep
  them and `queries.get_latest_row` tolerates them. Decide whether clients
  should drop such rows uniformly.

### Source Client Work

- Re-enable the Chicago live temperature feed (NDBC 45198,
  `live_enabled=False` since 2026-10-21) when the buoy goes back in the lake,
  usually in May. Its last 2026 report was 2026-10-19; check for current rows
  in <https://www.ndbc.noaa.gov/data/realtime2/45198.txt>. The historical yearly
  files stay enabled.
- Consider adding direct NDBC data-file availability checks to the debug script
  for configured stations and years. Prefer probing the same text files the
  runtime client consumes; avoid scraping NDBC station HTML pages unless direct
  file checks are insufficient.
- Continue reviewing the first-party async clients (CO-OPS, NDBC, NWIS) for
  small shared mechanics after provider request gates have settled. Keep this
  bounded to repeated request behavior such as timeout/error mapping, headers,
  and debug instrumentation; avoid forcing the different upstream APIs into one
  generic client abstraction.
- Investigate San Diego station availability before changing any station
  configuration. Do not change production stations without explicit approval.
- Investigate whether SDF should add USGS discharge-rate context in addition to
  the existing observed river-current feed. Parameter `72294` may support a more
  useful river-current presentation, but should be evaluated before changing the
  configured source.
- Evaluate ORSANCO as a Louisville/SDF seasonal temperature source. Its weekly
  Ohio River Water Quality Report includes a Louisville reading, and its annual
  May-October temperature workbooks provide multi-year history. A new client
  would need to account for the weekly/seasonal cadence and clearly disclose
  that readings are taken below the surface at a water-intake depth.
- Investigate an alternative Chicago temperature source for year-round coverage,
  such as the daily NOAA/NWS marine observation text product, before changing
  configured data sources.
- Decide the live temperature window semantics. `build_feeds` computes the
  live window as `utc_now() - 24h` but clients treat those edges as station-local
  calendar days, so the effective lookback is 20 to 44 hours depending on the
  UTC hour. Either define the window in local time explicitly or request an
  exact UTC interval; either changes serving data slightly.
- NDBC historical windows are UTC days, so a station's "2011" serving frame
  begins at 19:00 local on 31 December 2010 and each year ends five hours
  early; the archive read trims to the station-local year, so the
  two paths differ by the leading five hours of the first year. Express NDBC
  historical windows in station-local days like CO-OPS and NWIS.
- NDBC `_build_request_urls` still mixes a naive `datetime.now()` with UTC
  window edges when choosing which realtime/monthly files to fetch; the range
  filter is exact, so this only risks fetching one file too many or too few at
  month boundaries.
- CSPF's default live window uses server-local `datetime.today()` while the
  client interprets edges as station-local; harmless in a UTC container but
  should use the location clock.
- `summarize_dataframe` in `util.py` calls `pd.infer_freq` on any non-empty
  index, so `Feed.status` (and therefore `/api/status` and the snapshot
  builder) raises `ValueError: Need at least 3 dates` for a frame with one or
  two rows. Guard the call so short frames report no frequency.
- NWIS returns an empty body for years before a site's record begins (Austin
  2011 and 2012); the client reports it as a JSON parse error instead of
  station-unavailable, which logs at ERROR and lists the years as failed.
- `DEFAULT_HISTORIC_TEMPS_START_YEAR` (2011, in `core/manager.py`) applies when
  a historical temperature source sets no `start_year`, so a source whose record
  begins later reports `partial` forever. Derive the start from the source or
  require it explicitly.
- CO-OPS treats every error body other than the stable "no data" answer as
  transient (`clients/coops.py`), so a configuration mistake such as a bad datum
  or product looks like an outage and retries. Classify the error bodies CO-OPS
  returns for bad parameters as non-retryable.

## Operations And Infrastructure

### Monitoring And Alerting

- Decide which feeds are critical per location, NYC first, once the shadow
  alert policies are promoted and their signal is understood. Feed health is
  monitored from the job's and the web service's structured logs (feed
  updates by outcome, snapshot freshness and load lag, archive merges) on the
  dashboard and the shadow policies, so the per-feed `/api/status` fields
  (`is_healthy`, `is_expired`, `age_seconds`, `consecutive_failures`, missing
  and failed years) are not in Cloud Monitoring; add them only if the logs
  leave a gap. The app treats a location as having data if any feed works;
  per-location critical feeds should follow production data and user impact.
- Evaluate dead-link monitoring for configured source, swim-location, webcam,
  and citation URLs. Keep it separate from data-feed health so broken reference
  links do not page like production data outages.
- The snapshot load lag alert matches any load event with `age_seconds > 1800`,
  so a cold start while the capture job is stopped fires it, though its
  description says it catches a stuck refresh path and not a job that stopped
  publishing. Adjust the policy (`alert_policies.tf`) or the text there and in
  `alert_responses.json`.
- `logging_utils.STRUCTURED_FIELDS` admits ids and timestamps (`run_id`,
  `generation_id`, `observed_at`, `source_identity`) that could become unbounded
  metric labels if a log-based metric used them. Bound which fields may become
  labels.
- Client ERRORs are tagged as feed failures, including the catch-alls that
  also catch defects in our own parsing code, so such a defect pages through
  repeated feed failures rather than application error. Distinguish expected
  unavailability, upstream failure, and internal defect at typed exception
  boundaries; do not just drop the exclusions and restore duplicate pages.

### Runtime And Deployment

- Resume the GitHub continuous-deployment schedule once active development
  returns to GitHub `main`. On 2026-09-14 the Cloud Build trigger was marked
  disabled and, because a disabled trigger still runs when Cloud Scheduler
  calls its run API (it deployed an older `main` twice over a
  `infra/build_and_deploy.sh` deploy), the Cloud Scheduler job in the deployment region that
  invokes it every eight hours was paused as well. Resuming means unpausing
  the scheduler job and clearing the trigger's disabled flag. First add the
  `_REGION` substitution: the trigger carries `_ARCHIVE_BUCKET` but not
  `_REGION`, and the build fails fast when either is empty, so a resumed
  schedule would build and then fail to deploy. The command is in
  `infra/README.md` under continuous deployment.
- Evaluate Cloud Run second generation for performance, startup behavior, and
  operational simplicity. Compare with the current generation under a realistic
  startup and plotting workload before changing production.
- Profile production-like CPU and memory usage, including process-pool sizing and
  aiohttp connection behavior. Add debug visibility only if it is useful for
  operational decisions; avoid building a broad `/api/debug` surface by default.
  The plot process pools in `web.py` and `update.py` are sized by
  `os.cpu_count()`, which ignores the container's CPU quota; size them from the
  cgroup limit or a setting.
- Evaluate infrastructure-as-code for Cloud Run and related GCP resources. Keep
  credential material and project-specific secrets out of the repo, but consider
  whether service configuration, monitoring resources, and deployment topology
  should be reviewable as code.
- Evaluate multi-region deployment for international location support. If the app
  adds substantial non-US location coverage, consider whether an additional Cloud
  Run region improves latency or resilience enough to justify operational
  complexity.
- Reduce verbose logs that do not help diagnose data outages, retries, startup,
  or user-facing failures. Keep enough context for feed health and station
  debugging without making normal logs noisy.
- The Terraform state bucket (`SHALLWESWIM_TERRAFORM_STATE_BUCKET`) is not
  readable by the project owner or the local operator identity even though it
  lists under the project; find which identity or project owns it and document
  it in `infra/monitoring/README.md`. Impersonating the Terraform service
  account from the local operator identity (the `impersonate_service_account`
  backend setting plus `GOOGLE_IMPERSONATE_SERVICE_ACCOUNT` for the provider)
  reads state and plans successfully; document that as the supported way to
  run Terraform without a key file.
- Consider enabling object versioning on the archive bucket as a safety net
  against a defective merge rewriting a partition; retention would need a
  matching lifecycle rule for noncurrent versions.
- Generation GC reports `blocked` for any manifest read that raises, including a
  transient store error, which is indistinguishable from a real unparsable
  manifest (`_read_or_flag` in `snapshot/gc.py`). Separate the two outcomes so
  only a parse failure blocks object deletion at ERROR.
- At publish, a current pointer naming a missing manifest is treated as no base
  without a log (`snapshot/publish.py` matches `None` into the same branch as a
  readable manifest). Log a WARNING.
- `FilesystemObjectStore.list(prefix)` lists nothing for a prefix that is not
  a directory, while `MemoryObjectStore.list` matches by string prefix. Callers
  pass directory prefixes today; make the two agree or document the contract.
- The sweep deletes expired manifests with an unconditional `delete`. That is
  safe only because a manifest is written once and never rewritten, and
  because a publisher promotes within `RETAINED_GENERATION_AGE` of writing
  its manifest, so a manifest is never expired by age before it can become
  current; give it the listing's token if manifests ever become mutable.
- Publish returns `unchanged` without checking that the objects the current
  manifest references still exist, so an object removed outside the protocol
  (by hand) is not rewritten until an assembled manifest differs.
- Document a recovery procedure for a current generation that names a missing
  object. A later publish with the same content returns `unchanged` and never
  rewrites the object, and there is no documented way to force a republish;
  add one (in infra/README.md beside the other store repairs) and the
  mechanism it needs.
- The startup probe budget (30 s delay plus 6 probes 15 s apart, about 120 s, in
  `infra/service.yaml`) only just fits one failed snapshot load plus a retry,
  and nothing tracks cold-load time growth against the 20 s refresh timeout. Add
  a measurement or a budget test.
- The USGS API key secret is mounted on the web service in `infra/service.yaml`,
  which never calls USGS; only the capture job needs it. Remove it from the
  service manifest.

## Codebase Maintenance

### Architecture And Ownership

- Align internal domain types and external API response models. Keep Pandas
  frames at feed/derivation boundaries, but avoid leaking inconsistent ad hoc
  shapes into route handlers and generated frontend types.
- Clean up processing ownership between clients, feeds, queries, and plotting.
  Clients should stay source-specific and side-effect-light, feeds should own
  fetch/cache/validation, core queries should own derived condition semantics,
  and plotting should not become the only place where data conditioning exists.
- Clean up feed time-window constants. Several code paths still encode similar
  multi-day fetch windows directly; replace those with named policy constants or
  source-specific configuration where it clarifies behavior.
- Revisit the overloaded "interval" concept in feeds and health checks. Separate
  fetch cadence, freshness threshold, source request window, and retry behavior
  if the current naming keeps causing confusion.
- Remove defensive `hasattr` patterns and similar dynamic checks where typed
  interfaces or explicit protocols would make the boundary clearer.
- Plot retry within one run. `LocationDataManager._cycle` increments on every
  `update_once()`, and `update.serve_location` re-enters `update_once()` up to
  once per feed after a feed failure, so a plot job that failed can be
  resubmitted for the same frame within a single job run, contrary to the
  ARCHITECTURE.md "Retry" bullet's intent. Decide whether the cycle should be
  counted per run (for example, incremented by the job once per
  `serve_location`) rather than per `update_once()` call.
  The same re-entry also runs after a non-feed exception, which no retry
  schedule suppresses, so an internal error logs ERROR once per feed and
  produces no plots; decide the re-entry rule for internal errors.

### Test And Tooling Maintenance

- Add an opt-in live GCS conformance test for the snapshot store protocol,
  run against a scratch bucket only: a metadata patch (`touch`) advances an
  object's metageneration and `updated` time without changing its content,
  and a delete conditioned on the pre-touch generation and metageneration
  fails with 412. The unit tests only exercise `GcsObjectStore` through
  mocks.
- Split tide/current query and manager tests out of `tests/test_data.py` once the
  tide-state API work lands. That file is becoming a broad data-layer catch-all;
  future coverage would be easier to maintain in focused modules such as
  `tests/test_tide_queries.py`, `tests/test_current_queries.py`, and/or
  manager-specific tests.
- Expand joint frontend/backend stack coverage as React planner behavior grows.
  The first optional Python Playwright test now runs the built React app against
  real FastAPI routes with mocked data managers and verifies that URL `at` state,
  rendered tide/current bars, detail plot URL, and backend calls all agree. Add
  more cases here when new cross-stack behavior lands, such as smart presets,
  non-NYC capability behavior, predicted water temperature, and user-facing API
  error states.
- Triage existing `TODO` and `XXX` comments in the codebase. Convert durable
  work into this file, fix small stale notes inline, and remove comments that no
  longer describe real work.
- Revisit URL formatting in static config files. `ruff format` wraps some long
  configured URLs in `config/locations.py`, which makes them harder to inspect
  and copy/paste. Decide whether to use narrow `# fmt: off/on` blocks around
  URL-heavy location presentation config or adjust formatter settings if this
  becomes a broader repo-wide readability issue.
- The integration suite exits non-zero after all tests pass because aiohttp
  transports are garbage-collected with open sockets at fixture teardown,
  surfacing as `PytestUnraisableExceptionWarning` under `filterwarnings=error`.
  Close sessions and transports deterministically in the fixtures so the exit
  code reflects test results.
- Add a full-stack live check to the release routine: per-client integration
  tests passed while the CO-OPS leap-year window regression was only caught by
  `tests/test_api_integration.py`.
- The Playwright image tag in `.github/workflows/frontend.yml` and the pnpm
  version in the docs and commands are aligned only by convention (AGENTS.md
  rule 10). `tests/test_tooling_config.py` checks the Python and frontend
  Playwright pins; extend it to the image tag and the pnpm version.
- `tests/test_deployment_config.py` imports PyYAML, which `uv.lock` carries only
  as an indirect dependency. Declare it in the dev group or parse the manifests
  another way.
- `tests/test_log_event_contract.py` reads only `jsonPayload.x="v"`,
  `jsonPayload.x!="v"`, and `metric.label.outcome` terms from the Terraform.
  An interpolated value, `=~`, `one_of` on a `jsonPayload` field, or
  `metric.label.feed` would go unchecked. It also checks only that each value
  the Terraform names exists as an `events.py` constant, not that Python emits
  it.
- The emit-site check in the same test covers dict literals only. A literal
  passed positionally or as a helper's argument, such as
  `_event("success", ...)` in `snapshot/refresh.py`, is not compared with the
  `events.py` constants.
- Two corners of the publish rule in `snapshot/publish.py` need a decision.
  When a feed's own entry wins and the run produced no plot, the base plot is
  carried even if it was drawn from a different `source_identity`. In local
  mode, an own failing-with-frame entry is classified `success` and compared
  with the base by `fetch_timestamp` rather than `failed_at`.

## Location Backlog

- Keep a low-priority candidate backlog for additional swim locations. New
  locations still need reliable data sources, station approval, frontend
  capability modeling, and tests before production configuration changes.
- Domestic candidates: Lake Tahoe, Jacksonville FL, St. Pete/Clearwater, and
  other established open-water swim groups with reliable public data sources.
- Canadian candidates: Kingston, Vancouver area, and Oakville/Toronto.
- International candidates: Dover, UK and Sandycove, Ireland.
- Source remaining Dover data before enabling full condition coverage. Live
  temperature currently uses NDBC Sandettie Lightship and historical water
  temperature uses CSPF Sandettie as a same-station fallback, but tide
  predictions/observations and currents still need source approval and
  validation. Continue pursuing a more official Met Office route for Sandettie
  history if practical.
- Add tide-only detail views for locations that have tide predictions but no
  current feed. The current detail/plot experience is oriented around combined
  tide-current locations such as NYC; tide-only locations should still have a
  useful drill-down focused on tide timing and any height context we trust.
- Add diagnostic validation for Dover harmonic tide predictions against recent
  Environment Agency Dover readings. Keep this out of the runtime prediction
  path unless the live gauge quality is trusted; use it to track timing/height
  residuals, detect datum drift or source outages, and decide when the model
  should be regenerated.
- Add support needed for non-US locations before committing to international
  production coverage: non-NOAA/non-USGS data clients, Celsius-first display
  defaults where appropriate, timezone handling, source citations, and location
  capability flags that do not assume US data products.
