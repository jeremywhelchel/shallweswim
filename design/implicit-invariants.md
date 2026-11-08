# Enforcing the invariants the app relies on

## Goal

An audit of the backend, snapshot pipeline, API, frontend, and monitoring
found about fifty assumptions the code depends on but nothing checks: data
shapes a provider does not guarantee, calendar arithmetic that is only right
away from a DST edge, names that must agree across Python and Terraform, and
configuration combinations that validate but cannot work. Each either produces
wrong output today, or turns a routine change into a silent production fault.
This effort makes each one either enforced (a validator, a test, an alert) or
impossible (a representation that cannot express the bad case), following the
explicit-state standard in ARCHITECTURE.md.

Contracts go into the owning documents as the slices land; this file holds
only the sequencing and the decisions.

## Slices

1. **User-visible bugs.** Latest live reading skips trailing blank rows; an
   NDBC buoy with its sensor down is station-unavailable, not an error; the
   live temperature plot windows by time, not row count; the two-month
   historic window wraps the year; `shift=` counts real minutes and reports
   its clamped value; the planner derives slider stops from the instant and
   the backend accepts an ambiguous fall-back time as its first fold; a tide
   event at the requested minute is the last tide only; an observed current
   always has a real magnitude; `/conditions` maps data unavailability to 503.
2. **Coupling tests and monitoring.** A digest of the manifest JSON schema
   pinned to `SCHEMA_VERSION`; structured-log event names and fields exported
   from one module and asserted against every literal in the Terraform files;
   `terraform test` in CI; every `FeedName`/`PlotName` covered by the update
   tuple, expiration table, data-model map, and plot-source map; the
   notification-channel variable must be non-empty; `JOB_CADENCE` and the
   Terraform resource names asserted against the manifests; the JSON log
   formatter tested; an absence alert on successful publishes, in shadow mode.
3. **Configuration-time validators.** Location timezone must be a pytz zone;
   NWIS parameter codes are a literal set; hydration reads the partition
   before the year for locations east of UTC; `has_static_charts` requires the
   sources it assumes; every configured harmonic model loads under test.
4. **Pipeline semantics.** Carried object keys are checked at publish and a
   missing one means no base for that feed; a late run never regresses a
   feed, by carrying the newer of the base and its own result; every ERROR on
   the feed-failure path carries the feed tag the application-error policy
   excludes; on-demand plot routes render bytes in the worker; the run
   summary is logged before the pool shutdown.
5. **Frontend contract.** Naive local timestamps are formatted without the
   browser's zone; the webcam provider switch is exhaustive and the app has an
   error boundary; stored location keys are read with `Object.hasOwn`; a
   Marine Institute "no matching results" is a WARNING.

Slices 1 to 3 are independent of each other and carry no behaviour decision.
Slice 4's choices are recorded below. Findings not taken up go to TODO.md in
the final commit.

## Rollout

Each slice is one commit after unit tests, pre-commit, type check, and a
code review. Integration tests and an ownership review of the whole branch
run before the merge. The deploy is the ordinary `infra/build_and_deploy.sh`
once the branch is on `main`, followed by one Terraform apply for the publish
alert (shadow mode; promoted later under the README's promotion rule).
Nothing changes the manifest schema, so no cutover procedure applies.

## Decisions

- 2026-11-08: Ambiguous fall-back wall times in `at` resolve to the first
  fold, matching the serving index, rather than being rejected; the frontend
  alone cannot avoid producing them.
- 2026-11-08: Overlapping runs resolve per feed by the later fetch timestamp
  rather than by failing the late run; it is simpler and never regresses.
- 2026-11-08: No hard cycle timeout is added; the job's task timeout bounds a
  hung worker and cancelling mid-publish is the riskier change. The summary is
  logged before the pool wait so a kill never hides a completed publish.
- 2026-11-08: Feed-path ERRORs are tagged rather than the documentation
  relaxed, so the application-error policy keeps meaning "our bug".
- 2026-11-08: A carried object is existence-checked at publish; a missing one
  means that feed has no base rather than failing the generation.

## Status

Slices 1 and 2 landed. Slice 3 in progress. Slices 4 and 5 not started.
