# Follow-up to the state and invariants review

Status: slices 1 (sparse-plot classification), 2 (failed preference write),
and 3 (publication/GC safety: touch on reuse, conditional object deletion)
are implemented on branch review-follow-up; slice 4 remains.
This is the handoff to the agent returning to the work. Keep this file only
while the follow-up needs sequencing. Contracts belong in the owning
documents, with the pending marker required by ARCHITECTURE.md. Delete this
file when the final slice lands; leave genuinely deferred items in TODO.md.

## Scope and evidence

The reviewed baseline is `3389c82`. The range `b389152..3389c82` contains
34 commits and both passes of the November 8 work session:

| Pass | Inclusive endpoints | Commits | UTC span |
| --- | --- | --- | --- |
| State modeling, corrections, and operational follow-ups | `9804bfd` through `4c72e94` | 28 | November 8, 14:49–20:26 |
| Invariants | `946607a` through `3389c82` | 6 | November 8, 22:52 through November 9, 00:21 |

The first pass starts with the explicit-state coding standard and contains the
current types, serving state, frontend views, feed lifecycle, derived caches,
plot jobs, manifest discriminator, retry-alert adjustment, and deployment
follow-ups. The second pass is explicit in the history:
`design/implicit-invariants.md` is added in `946607a`, updated through the
subsequent slices, and deleted by `3389c82`, whose title closes the invariants
effort. Its final contents are available with:

```bash
git show 3389c82^:design/implicit-invariants.md
```

The separate dependency refresh `b389152`, at November 8 02:39 UTC, was the
review's starting baseline, not part of its refactoring assessment. The review
therefore covers all of the two passes, including their after-midnight finish,
but should not be described as every change in the November 8 UTC calendar
day. Dependency changes were inspected when confirming scope, without a
separate dependency/security audit. Git history establishes the committed
work, not whether any particular commit was deployed or Terraform applied.

## Recommendation and order

Keep the core state refactors and the useful invariant fixes. Consolidate now;
do not start another repository-wide state or invariants sweep.

1. Fix sparse-temperature plot error classification in a small slice.
2. Fix temperature-preference fallback in a separate small slice.
3. Address the remaining publication/GC race as the next focused reliability
   task. It is the highest-impact outstanding correctness risk identified by
   this review, although it predates these changes.
4. Narrow the architecture standard and clarify future schema-change strategy.
   Do not perform another schema cutover to repair the previous one's design.
5. Validate the resulting behavior and inspect production health through the
   established operational workflow. Reconcile deferred work with existing
   TODO entries instead of opening another broad cleanup effort.

The two small fixes should be easy to review independently. They need not wait
for a complete solution to shared-store concurrency. Treat the GC task as
unfinished until it has a demonstrated guarantee or an explicit conservative
mitigation; another timing heuristic is not completion.

## Decisions to retain

The value of these changes comes from the particular invariants they enforce:

- **Feed state:** frame ownership, failure history, and scheduling previously
  depended on several fields being changed and interpreted together. Explicit
  states make restored failures and this-process attempts distinguishable.
  Keep retry continuity across runs, held versus unreached classification,
  and one classification instant shared by the snapshot and run summary.
- **Derived cache:** only commit a new cache version after its derivation has
  produced a result. An unavailable result is also worth caching. These rules
  prevent stale data being labeled as belonging to a newer input and repeated
  expensive derivation on requests.
- **Plot jobs:** retain the input frame version captured at submission, the
  last usable plot while regeneration proceeds, and per-job result validation.
  Those solve real stale-result and failure-isolation problems.
- **Predicted versus observed currents:** keep the separate domain types and
  deriving prediction direction from phase. This prevents contradictory output
  without requiring a public API change.
- **Frontend views and planner:** keep one interpretation of query states,
  explicit placeholder handling, URL-based planner transitions, and resetting
  location-specific state on navigation. The tests cover meaningful user
  behavior, including failed refreshes and stale image events.
- **Serving state and deadline:** keep one loaded generation value and the
  bounded elected refresh. The deadline fixes a real stuck-refresh failure.
  The old assignments had no intervening await, so describe the single value
  as stronger representation rather than claiming it repaired a proven swap
  race.
- **Invariant fixes:** latest-real-reading lookup, actual-time plot windows,
  year-boundary wrapping, elapsed-minute shifts, configuration validation,
  worker-side SVG rendering, and nonempty notification channels have concrete
  value independent of the state-modeling policy.

These are reasons to keep the work. They are not evidence that every optional
field needs a union or every implicit assumption needs a new abstraction.

## Slice 1: expected sparse data must not page as a plot defect

Start with `shallweswim/plot.py` (`_live_temp_window`) and
`shallweswim/core/manager.py` (`_plot_version`, `_collect_completed_plots`).
The plotter requires two non-null readings inside its time window. The manager
only counts total rows. A frame containing three six-minute rows with values
`[55.0, NaN, NaN]` is consequently submitted, raises the expected insufficient
data error, and becomes an ERROR with `plot_generation/failed`. The alert in
`infra/monitoring/alert_policies.tf` pages on that outcome.

The review reproduced this through the real manager and executor. The existing
worker test that asserts insufficient data does not log ERROR does not cover
what the collector logs afterward.

Implementation direction:

- Prefer a small shared eligibility calculation that matches the actual
  plotting window, or a narrowly typed expected-unavailable result handled by
  the collector. Choose the simpler fit with existing code. Keep Matplotlib
  and rendering in the process worker.
- Preserve any last good plot, including its actual input version. On a fresh
  publisher, verify that snapshot assembly can carry the base plot when this
  run produces none.
- Keep unexpected worker exceptions and malformed results as errors. Do not
  suppress every ValueError or weaken the failure alert to hide this case.
- Ensure a later frame with enough readings can generate a plot normally.

Acceptance evidence:

- Exercise manager submission and collection with blank rows, including two
  real readings separated by more than the supported window.
- Assert the absence of the failed plot-generation event for expected
  insufficiency, not just the worker's log level.
- Cover retaining an existing plot and subsequent recovery. Use the current
  job/snapshot fixtures rather than creating a parallel testing framework.
- Keep a control showing an unexpected rendering failure still produces the
  error event that monitoring consumes.

Update the owning plot/error semantics only if their description changes.
This is a classification fix, not a reason to redesign all plot-job states.

## Slice 2: a failed preference write must not undo the user's choice

Start with `frontend/src/hooks/useTemperatureUnit.ts`. `setUnit` records an
unsaved choice when persistence fails, but `getSnapshot` reads the saved
preference first. If storage contains F and writing C fails while reads still
work, the screen stays on F. The prior page-local state applied the choice
independently of persistence.

Make the in-memory choice authoritative when saving it failed. Explicitly
decide how it interacts with a later successful save and another tab's storage
event; changing only the null-coalescing order leaves that ownership question
unanswered. Recommended semantics: the latest local selection applies to all
subscribers immediately, successful persistence clears its fallback, and a
genuine subsequent external preference update or clear replaces it according
to the documented cross-tab behavior. Unrelated storage keys do not reset it.
Put any changed preference contract in `frontend/DESIGN.md`.

Acceptance evidence in `useTemperatureUnit.test.tsx`:

- Seed F, allow reads, make writes fail, select C, and observe C from two
  mounted consumers while storage still contains F.
- Check another local selection and a later successful write.
- Check the chosen external-update and storage-clear behavior after a failed
  write, not just when persistence succeeds.
- Ensure test isolation resets module-level fallback as well as localStorage.
  Keep the existing single-listener and cached-snapshot behavior.

Avoid adding a general preference-state framework for this fix.

## Slice 3: finish the publication/GC safety argument

Start with `shallweswim/snapshot/gc.py`, `publish.py`, `store.py`, the underlying
object-store implementations, and `tests/test_snapshot_gc.py`.

The second manifest listing narrows an existing race. It does not eliminate
it. The review reproduced this deterministic interleaving using the real
publisher and loader with an in-memory store:

1. An unreferenced content-addressed object is older than the safety age.
2. GC takes both manifest listings and selects that object for deletion.
3. A publisher reuses the existing object, writes its manifest, and promotes.
4. GC deletes the selected object.
5. GC and publication report success; loading the current generation fails
   with a missing-object error.

Turn that interleaving into a regression test first. A useful fixture can pause
GC immediately before deleting the candidate, let publication finish, then
resume deletion. Assert loadability of the promoted generation, not merely
the events or pointer value.

The commit title saying the race was closed is stronger than its body and the
current documentation, which already acknowledge the remaining window. Do
not rewrite history; correct any current unconditional safety claims and
implement or explicitly limit the guarantee.

Decide on a bounded solution before expanding implementation:

- If publication and destructive collection are serialized, enforce the
  serialization across every supported writer and sweeper for that store.
  An in-process lock, a second listing, and ordinary scheduler timing do not
  establish this across job instances, manual runs, and local processes.
- If shared-store coordination is needed, use store-supported conditional
  operations and account for crashes, expired ownership, and a paused process
  resuming. Do not assume a lease alone prevents an expired owner from deleting
  objects. State precisely which operations the protocol protects.
- If a correct coordination change is too large for this follow-up's immediate
  reliability slice, prefer a conservative repository-level option to defer
  destructive object collection until an exclusive maintenance window can be
  established. Document the storage-growth cost and recovery procedure. Do
  not silently change live infrastructure or describe that mitigation as a
  concurrent-GC solution.

Rechecking existence, adding a third listing, or increasing the safety age
only moves the race. Reject those as complete solutions unless the protocol
also prevents reuse/deletion between the check and action.

Acceptance evidence must cover the interleaving above, permitted concurrent
publishers, current and retained generations, interruption/failure of the
chosen coordination mechanism, and normal reclamation once it is safe. Keep
archive partitions out of the collector's reach. Update `DATA_PIPELINE.md`
and operational guidance to match the guarantee actually demonstrated.

## Slice 4: adjust the architectural rule and future rollout policy

The state rule in `ARCHITECTURE.md` is too absolute. Revise it to prefer
explicit variants when they remove meaningful invalid combinations or unify
several consumers' interpretations. Require named invariants and transitions,
but allow simple optional values and independent facts where they are the
clearest representation. Keep exhaustive dispatch for actual closed unions.

Separate internal representation from persisted compatibility. They may share
a discriminator when useful, but requiring identical representations made a
local modeling improvement trigger a schema cutover. A boundary adapter can be
the simpler design when it preserves operational compatibility.

Feedback on the schema decision:

- The discriminator itself is reasonable. Rejecting all old entries, losing
  carry-forward, exposing old-service cold starts during the handoff, and
  requiring a store rebuild for rollback were expensive choices for it.
- The deployment modes and documentation are competent responses to that
  choice. Their necessity does not independently justify the original choice.
- A previous-version reader alone is not a complete rolling-upgrade strategy:
  old readers still cannot understand a new writer. Future compatible
  evolution should consider deploying readers that accept both versions while
  writers still emit the old one, then switching writers, and retaining the
  objects and compatible binaries needed for the supported rollback window.
- First establish what is deployed using the existing credentials and
  read-only health/configuration checks. Git timestamps do not establish it.
  If v2 is already established and v1 is outside its rollback window, do not
  introduce obsolete compatibility code or trigger another cutover merely to
  make the past rollout more elegant. Apply the lesson to the next change.

Capture the revised rationale beside the relevant rules in ARCHITECTURE.md
and the actual supported rollout in the owning pipeline/deployment documents.
Do not put a new wire-format contract in this handoff or bump SCHEMA_VERSION
for these two small bug fixes.

## Feedback on the invariants pass and remaining priorities

The invariants pass is mostly justified separately from state modeling. It
fixes observable output and enforces real boundaries. Its five-slice plan is
visible in the removed design file, so the work was not an undifferentiated
rewrite. Preserve that useful sequencing.

Improve three aspects of the decision process:

- **Describe behavior changes as behavior changes.** Last-real-reading
  selection, DST fold resolution, plot windows, retry continuity, and
  freshness classification have product or operational consequences. The
  old plan's statement that the first three slices carried no behavior
  decision was too broad. For future work, state the before/after example,
  the decision being made, and the boundary test that verifies it.
- **Test the consumed guarantee.** Worker-local logging did not establish
  the collector's alert behavior. A second manifest listing did not establish
  safe concurrent deletion. Pure transition tests are useful; add boundary
  scenarios where another layer interprets the result. Keep the existing
  end-to-end retry restoration and real TanStack-hook tests as good examples.
- **Match claims to evidence.** Golden fixtures pin their represented wire
  shapes; regex/AST checks protect their supported literal forms. They do not
  prove every possible schema change or event/filter relationship correct.
  The existing TODO limitations should remain explicit. Avoid generalizing
  these checks into an interpreter merely to claim complete coverage.

One deliberate observability tradeoff also needs care: automatic client ERROR
tagging includes programmer/parser defects caught by broad handlers. Those
errors are excluded from the application-error policy and reach the repeated
feed-failure policy instead. The documentation admits this, but it does not
fully preserve the original goal that application errors identify our bugs.
As a later focused task, distinguish expected unavailability, upstream
failures, and internal defects at typed exception boundaries. Do not simply
remove all exclusions and restore duplicate pages.

Keep already-recorded debt separate from new regressions. Plot retry scope
within one publishing run, plot/source identity matching, time-fold
consistency, and process-pool sizing are existing TODOs. Reprioritize them
against observed impact after the focused fixes; this note is not an
instruction to implement the entire backlog.

## Validation, operational check, and completion

At reviewed HEAD, the verification was:

- Backend unit suite: 1,086 passed, 28 skipped, 41 deselected.
- Frontend unit suite: 127 passed.
- Ruff lint/format, configured Pyrefly, frontend TypeScript, and Biome passed.
- Live integration tests, browser tests, and live production verification
  were not rerun as part of that review. Do not describe it as release
  certification. Pyrefly's result uses the repository's configured warnings
  and suppressions.

For implementation, run focused regression tests during each slice, then the
repository's required checks from the repository root:

```bash
uv run pytest -v -k "not integration"
uv run pre-commit run --all-files
corepack pnpm@10.18.3 --dir frontend test
corepack pnpm@10.18.3 --dir frontend typecheck
corepack pnpm@10.18.3 --dir frontend lint
```

Use the documented pinned npx fallback if Corepack is absent. Before finishing
major changes, run `uv run pytest --run-integration -v` as AGENTS.md requires.
Use the browser/stack checks relevant to changed UI or API behavior. Install
Chromium only if those checks report it missing. Do not rerun every suite for
each prose edit, or call known integration teardown failures a pass: record
the actual failing check and its cause.

Use `infra/MONITORING.md` for read-only production checks: loaded generation
and freshness, publication/load failures, GC outcomes, expected sparse-data
handling, and retry behavior over enough scheduled runs to exercise a long
retry step. Distinguish repository state from deployed state and report any
unavailable verification honestly. Deployment and Terraform changes follow
the user's existing authorization; this handoff alone requests neither.

Follow AGENTS.md throughout: use uv for Python, preserve station IDs and data
sources, avoid global configuration changes, and do not commit without the
user explicitly saying to commit. Present each bounded change and its
validation clearly. No blanket rewrite, new state framework, dependency
upgrade, or additional schema version is needed to execute the immediate
recommendations.

The handoff is complete when the two concrete fixes are validated, the GC risk
is fixed or explicitly mitigated with a tested boundary, the architectural
guidance reflects the chosen policy, and remaining work is deliberately
captured in TODO.md. Remove this design file with the final implementation
slice once those decisions and contracts live with their owners.
