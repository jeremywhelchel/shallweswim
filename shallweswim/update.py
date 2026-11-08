"""One-shot bounded capture job for the durable observation archive.

This module is the job entry point (``uv run python -m shallweswim.update``).
It fetches every archivable feed once in a short-lived process so the existing
capture hook writes the observations to the archive. It is distinct from
``shallweswim.archive.capture``, which is that hook: the hook merges one feed's
observations into the archive, while this module is the host process that makes
the feeds fetch in the first place.

When ``SHALLWESWIM_SNAPSHOT_PUBLISH=1`` the job is also the snapshot publisher:
it runs the full serving cycle of every location through a
``LocationDataManager``, including tide and prediction
feeds, derived frames, and plots in a process pool, and then publishes one
snapshot generation under ``published/`` in the archive bucket and sweeps the
generations that publication superseded. Archive capture still happens inside
each feed's update, and the sweep never touches archive partitions. The job
never serves traffic or starts FastAPI.

The current generation is also the job's persisted feed schedule: before each
location's cycle the run restores every matching feed's next fetch time from
the current manifest, so a feed that is not yet due is not fetched and its
published entry and plots are carried forward. Each feed therefore keeps its
own interval whatever the job cadence is. A current manifest an older schema
version wrote is superseded and restores nothing, so every feed fetches.

``--backfill-from`` switches the run to a third mode, the deep-history walk in
``shallweswim.core.backfill``: every year each selected location's historical
temperature source still holds is fetched and archived, newest year first. The
selected locations run one after another, and the walk paces its requests, so
a run that archives decades asks a provider at a courteous rate. It is
capture-only like the default run, but it neither publishes nor hydrates, and
its summary event names itself so the scheduled capture metrics never count it.

That publishing cycle, ``publish_locations``, has a second host:
``shallweswim.local`` runs it on a timer inside the web app's process against a
local store. It therefore takes its process pool and its store locator as
parameters; this module's ``_run`` supplies the pool it creates and the bucket
its environment names.
"""

import argparse
import asyncio
import datetime
import logging
import os
import sys
import time
import uuid
from concurrent.futures import Executor, ProcessPoolExecutor

import aiohttp

from shallweswim import config as config_lib
from shallweswim import events, logging_utils
from shallweswim.archive.capture import CaptureResult
from shallweswim.archive.store import object_store
from shallweswim.clients import create_api_clients
from shallweswim.clients.base import BaseApiClient
from shallweswim.core import backfill, feed_state, feeds
from shallweswim.core.manager import (
    PLOT_HARD_TIMEOUT,
    LocationDataManager,
    build_feeds,
)
from shallweswim.snapshot.build import build_location_snapshot
from shallweswim.snapshot.gc import collect_generations
from shallweswim.snapshot.model import (
    LocationManifest,
    Manifest,
    Snapshot,
    SupersededManifest,
)
from shallweswim.snapshot.publish import publish
from shallweswim.snapshot.store import SnapshotStore
from shallweswim.types import DataSourceType
from shallweswim.util import utc_now

# Required; fetching without capturing is not a useful run.
ARCHIVE_BUCKET_ENV_VAR = "SHALLWESWIM_ARCHIVE_BUCKET"

# Exactly "1" makes the run publish a snapshot after its capture cycle. The
# job definition sets it; the web service never does.
SNAPSHOT_PUBLISH_ENV_VAR = "SHALLWESWIM_SNAPSHOT_PUBLISH"

# Required wherever the historical temperature feed runs, because it serves
# every year from the archive: publishing must name it, and a capture-only run
# defaults it to the archive bucket, which is the same store.
ARCHIVE_READ_BUCKET_ENV_VAR = "SHALLWESWIM_ARCHIVE_READ_BUCKET"

# Operation names of the two run summaries this job emits. The scheduled
# capture heartbeat metric and its alerts select the capture name, so a
# backfill, which runs by hand and archives decades in one pass, must never
# report itself as one.
CAPTURE_OPERATION = events.OPERATION_RUN
BACKFILL_OPERATION = "backfill"

# Levels the run summary is logged at, by outcome.
SUMMARY_LEVELS = {
    events.OUTCOME_SUCCESS: logging.INFO,
    events.OUTCOME_PARTIAL: logging.WARNING,
    events.OUTCOME_FAILED: logging.ERROR,
}

# Feeds whose observations belong in the archive. Tide feeds are predictions and
# never appear here; currents are included only for observation sources.
ARCHIVABLE_FEED_NAMES = (
    feeds.FEED_LIVE_TEMPS,
    feeds.FEED_HISTORIC_TEMPS,
    feeds.FEED_CURRENTS,
)


def run_outcome(published: int, attempted: int) -> str:
    """Return the bounded summary outcome for one capture run.

    Args:
        published: Number of selected feeds holding data after their update.
        attempted: Number of selected feeds the run tried to update.

    Returns:
        "success" when every attempted feed published, "partial" when only some
        did, and "failed" when none did. A run with nothing to capture is a
        success.
    """
    if published == attempted:
        return events.OUTCOME_SUCCESS
    if published > 0:
        return events.OUTCOME_PARTIAL
    return events.OUTCOME_FAILED


def _archivable_feeds(
    location_feeds: dict[feeds.FeedName, feeds.Feed | None],
) -> dict[feeds.FeedName, feeds.Feed]:
    """Select the configured feeds whose observations enter the archive.

    Args:
        location_feeds: All feeds built for one location, including None entries
            for unconfigured or disabled sources.

    Returns:
        Archivable feeds keyed by feed name, in fetch order.
    """
    selected: dict[feeds.FeedName, feeds.Feed] = {}
    for feed_name in ARCHIVABLE_FEED_NAMES:
        feed = location_feeds.get(feed_name)
        if feed is None:
            continue
        if feed_name == feeds.FEED_CURRENTS:
            currents_config = feed.feed_config
            assert isinstance(currents_config, config_lib.CurrentsFeedConfig)
            if currents_config.source_type != DataSourceType.OBSERVATION:
                # Prediction currents never enter the observation archive.
                continue
        selected[feed_name] = feed
    return selected


async def _capture_location(
    config: config_lib.LocationConfig,
    clients: dict[str, BaseApiClient],
    *,
    full_history: bool,
) -> tuple[int, int, int, CaptureResult]:
    """Update one location's archivable feeds sequentially.

    A fresh feed is always expired, so one update per feed is the whole cycle.
    Feed failures are isolated here so the location's remaining feeds still run.

    Args:
        config: Location configuration to capture.
        clients: Provider API clients keyed by provider name.
        full_history: Whether the historical feed serves the full configured
            year range instead of only the current UTC year. Its top-up capture
            fetches the current year either way.

    Returns:
        Tuple of attempted feed count, published feed count, total published row
        count, and the archive rows this location added and revised.
    """
    location_feeds = build_feeds(
        config,
        clients,
        historic_start_year=None if full_history else utc_now().year,
    )
    selected = _archivable_feeds(location_feeds)
    if not selected:
        logging.info(f"[{config.code}] No archivable feeds configured")
        return 0, 0, 0, CaptureResult(0, 0)

    published = 0
    record_count = 0
    new_count = 0
    revised_count = 0
    for feed_name, feed in selected.items():
        try:
            await feed.update(clients=clients, feed_name=feed_name)
        except Exception:
            # Feed.update already logged this failure at ERROR. Continue so one
            # bad feed does not stop the rest of this location.
            continue
        if feed.has_data:
            published += 1
            record_count += len(feed.values)
            if feed.last_capture is not None:
                new_count += feed.last_capture.new_count
                revised_count += feed.last_capture.revised_count
    return (
        len(selected),
        published,
        record_count,
        CaptureResult(new_count, revised_count),
    )


def _location_counts(
    location_feeds: dict[feeds.FeedName, feeds.Feed | None],
    *,
    now: datetime.datetime,
) -> tuple[int, int, int, CaptureResult]:
    """Count one location's feeds after its serving cycle ran.

    Each feed counts by its `feed_state.run_result`, the classification
    snapshot building also uses. A held feed, one not due (including a
    restored failing feed whose retry is not due), counts as published: the
    generation carries its entry forward byte for byte and its own schedule
    says the frame is current. An unreached feed, one due that the cycle never
    attempted because a defect stopped it first, counts as unpublished even
    though its entry is carried too, so such a run is `partial` rather than
    `success`. A failed feed counts as published only while it serves a frame
    fetched earlier in this process. The row count covers only the frames this
    process holds, because a held feed's rows were counted by the run that
    fetched them.

    Args:
        location_feeds: The feeds a manager holds, None for unconfigured ones.
        now: Naive UTC instant the cycle began, after schedule restoration,
            the same one snapshot building classifies with.

    Returns:
        Tuple of attempted feed count, published feed count, total published row
        count, and the archive rows this location added and revised.
    """
    attempted = 0
    published = 0
    record_count = 0
    new_count = 0
    revised_count = 0
    for feed in location_feeds.values():
        if feed is None:
            continue
        attempted += 1
        match feed_state.run_result(feed.state, now):
            case feed_state.FeedRunResult.FETCHED | feed_state.FeedRunResult.FAILED:
                if feed.has_data:
                    published += 1
                    record_count += len(feed.values)
            case feed_state.FeedRunResult.HELD:
                published += 1
            case feed_state.FeedRunResult.UNREACHED:
                pass
        if feed.last_capture is not None:
            new_count += feed.last_capture.new_count
            revised_count += feed.last_capture.revised_count
    return attempted, published, record_count, CaptureResult(new_count, revised_count)


# The cadence the scheduled job runs at, and the design's target. A feed whose
# restored next fetch time falls before the next run would start is fetched
# on this run: restoring it literally would hold a feed whose interval equals
# the cadence on every other run, because its next fetch time lands seconds
# after the next run begins.
JOB_CADENCE = datetime.timedelta(minutes=10)


def restore_schedule(
    manager: LocationDataManager,
    location_manifest: LocationManifest | None,
    *,
    cadence: datetime.timedelta = JOB_CADENCE,
) -> None:
    """Restore each feed's lifecycle state from the current generation.

    The published manifest is the job's persisted feed schedule. A fresh feed
    is always due, so without this a bounded run refetches everything on every
    execution; with it, each feed keeps its own expiration interval whatever
    the job cadence is, and a failing feed keeps its failure count, so its
    retries climb the ladder across runs. `feed_state.restored_state` owns the
    rules; a feed the manifest does not describe, or describes from a
    different source, stays unfetched and fetches.

    Args:
        manager: The location's freshly built data manager.
        location_manifest: The location's entry in the current generation's
            manifest, or None when there is no generation, no entry for this
            location, or the run ignores the schedule.
        cadence: How often runs start. A feed due before the next run stays
            due now rather than waiting a whole cadence past its interval.
    """
    if location_manifest is None:
        return
    now = utc_now()
    next_run = now + cadence
    for feed_name, feed in manager._feeds.items():
        # The manager exposes no accessor for the feed objects themselves.
        if feed is None:
            continue
        feed.restore(
            feed_state.restored_state(
                location_manifest.feeds.get(feed_name),
                source_identity=feed.feed_config.citation_key,
                interval=feed.expiration_interval,
                now=now,
                next_run=next_run,
            )
        )


async def _current_manifest(store: SnapshotStore) -> Manifest | None:
    """Return the manifest of the generation that is current right now.

    A manifest an older schema version wrote is superseded: the run treats
    it as no generation, logged at WARNING, so every feed starts unfetched
    and fetches, exactly as on an empty store.

    Args:
        store: The snapshot store the run publishes into.

    Returns:
        The current manifest, or None when no generation is published, the
        pointer names a manifest that is gone, or an older schema version
        wrote it.

    Raises:
        ValueError: If the current manifest does not parse, including one a
            newer schema version wrote.
    """
    current = await store.read_current()
    if current is None:
        return None
    pointer, _version = current
    match await store.read_manifest(pointer.manifest_key):
        case SupersededManifest(header=header):
            logging.warning(
                f"[snapshot] Current generation {header.generation_id} has superseded"
                f" schema version {header.schema_version}; restoring no schedule,"
                " so every feed fetches"
            )
            return None
        case manifest:
            return manifest


async def serve_location(manager: LocationDataManager) -> None:
    """Run one location's serving cycle to completion.

    A feed whose update raises has already logged the failure at ERROR and
    scheduled its retry at least a minute out, so re-entering the cycle skips
    it and updates the feeds after it. One entry per feed bounds the re-entry;
    a feed it never reaches stays unfetched: its published entry is carried
    unchanged, but it counts as unpublished and its freshness warns.

    The cycle's own ERROR names the feed whose failure interrupted it, so
    monitoring can tell a feed failure restated from a defect in the cycle
    itself, which carries no feed.

    Args:
        manager: The location's data manager, freshly built for this run.
    """
    for _ in range(len(manager._feeds)):
        try:
            await manager.update_once()
            return
        except Exception as error:
            # A feed failure has also been logged by the feed itself.
            failed_feed = next(
                (
                    name
                    for name, feed in manager._feeds.items()
                    if feed is not None and feed.last_exception is error
                ),
                None,
            )
            manager.log(
                f"Error in serving cycle: {error}",
                level=logging.ERROR,
                extra=None
                if failed_feed is None
                else {
                    "component": events.COMPONENT_UPDATER,
                    "location": manager.config.code,
                    "feed": failed_feed.value,
                    "outcome": events.OUTCOME_FAILED,
                },
            )


async def serve_location_and_collect_plots(manager: LocationDataManager) -> None:
    """Run one location's serving cycle, then collect the plots it submitted.

    Each location collects its own plots as soon as its own cycle ends, so a
    location held up by a slow or failing provider delays only its own plots
    and never inflates another location's submit-to-harvest latency.

    The comparison command (`scripts/compare_snapshot.py`) reuses this so its
    legacy side is exactly the state the publisher publishes from.

    Args:
        manager: The location's data manager, freshly built for this run.
    """
    await serve_location(manager)
    await manager.wait_for_plots(PLOT_HARD_TIMEOUT)


async def publish_locations(
    clients: dict[str, BaseApiClient],
    run_id: str,
    *,
    pool: Executor,
    locator: str,
    full_history: bool = False,
    cadence: datetime.timedelta = JOB_CADENCE,
    historic_start_year: int | None = None,
) -> tuple[list[tuple[int, int, int, CaptureResult]], str]:
    """Run every location's full serving cycle, then publish one snapshot.

    Locations run concurrently, each in its own manager, so archive capture happens inside each feed's update as it does in the
    capture-only path. Each location's schedule is restored from the current
    generation first, so only feeds that are due fetch and the rest keep the
    entries and plots they already published. Plots are generated in the
    caller's process pool and awaited before the snapshot is built. Every
    enabled location is published, whether or not its feeds fetched anything
    this run, so manifest assembly can carry the last published entry of a held
    or failed feed forward. Publication failure is isolated: `publish` has
    already logged its failed event, so the run's outcome and exit code stay
    those of the capture cycle.

    One generation sweep (`snapshot.gc.collect_generations`) follows
    publication, whatever its outcome, and is isolated the same way: it deletes
    the manifests of generations older than the retention window and the
    objects no retained manifest references, logs its own event, and never
    changes this run's outcome.

    The base manifest is read once here for scheduling only. `publish` reads
    the current pointer again for assembly and promotion, so a generation
    another publisher promotes in between cannot make a carried-forward entry
    disagree with the generation promotion is conditioned on.

    The pool and the store locator are parameters because this cycle has two
    hosts: this job, which creates a pool and reads the archive bucket from its
    environment, and `shallweswim.local`, which runs the same cycle inside the
    web app against the app's pool and a local store.

    Args:
        clients: Provider API clients keyed by provider name.
        run_id: Identifier correlating this run with platform execution logs.
        pool: Executor the plots run in; the caller owns its lifetime.
        locator: Store locator the generation is published into, as
            `archive.store.object_store` resolves it.
        full_history: Whether to ignore the published schedule so every feed
            fetches, for backfills and repairs.
        cadence: How often this cycle runs, so a feed due before the next run
            is fetched on this one rather than held for a whole cadence.
        historic_start_year: Earliest historical temperature year every location
            fetches. The job passes nothing and takes each source's whole
            configured range; `shallweswim.local` floors the range so a fresh
            local store does not fetch decades from the providers.

    Returns:
        Each location's counts in the order of `_capture_location`, and the
        snapshot publish outcome for the run summary.
    """
    store = SnapshotStore(await asyncio.to_thread(object_store, locator))
    base = None if full_history else await _current_manifest(store)
    managers = [
        LocationDataManager(
            location_config,
            clients,
            pool,
            historic_start_year=historic_start_year,
        )
        for location_config in config_lib.CONFIGS.values()
    ]
    for manager in managers:
        restore_schedule(
            manager,
            None if base is None else base.locations.get(manager.config.code),
            cadence=cadence,
        )
    # One instant classifies every feed for both the counts and the snapshot,
    # so a feed falling due between them cannot make the two disagree. It is
    # the instant the cycle began, after restoration: restoration holds only
    # a feed due after the next run starts, so at this instant no held feed is
    # due, while a restored failing feed due now that the cycle left untouched
    # was indeed unreached. Judged at the cycle's end, a cycle outlasting the
    # cadence would turn a legitimately held feed unreached.
    cycle_start = utc_now()
    await asyncio.gather(
        *(serve_location_and_collect_plots(manager) for manager in managers)
    )
    # The feeds themselves carry the capture counts; the manager exposes no
    # other accessor for them.
    results = [
        _location_counts(manager._feeds, now=cycle_start) for manager in managers
    ]

    # The publisher skips the run when the assembled manifest can reference
    # nothing at all, so no location is dropped here.
    snapshot = Snapshot(
        locations={
            manager.config.code: build_location_snapshot(manager, now=cycle_start)
            for manager in managers
        }
    )
    outcome = events.OUTCOME_FAILED
    try:
        result = await publish(
            store,
            snapshot,
            run_id=run_id,
            now=datetime.datetime.now(datetime.UTC),
        )
        outcome = result.outcome
    except Exception:
        # publish() logged the failed event before raising; the capture cycle
        # already ran, so the run keeps its own outcome.
        pass
    # The sweep runs whatever publication did, because a failed publication is
    # exactly when superseded generations are most likely to have piled up. It
    # logs its own event and returns rather than raising, so like publication
    # it cannot change the run's outcome.
    await collect_generations(store, now=datetime.datetime.now(datetime.UTC))
    return results, outcome


def _summary_fields(
    outcome: str,
    started_at: float,
    record_count: int,
    run_id: str,
    archived: CaptureResult,
    *,
    operation: str = CAPTURE_OPERATION,
) -> dict[str, object]:
    """Return bounded fields for the single run summary event.

    Args:
        outcome: Bounded run outcome value.
        started_at: Monotonic timestamp taken when the run started.
        record_count: Total published rows across captured feeds.
        run_id: Identifier correlating this run with platform execution logs.
        archived: Rows this run added to and revised in the archive.
        operation: Which kind of run this summarizes. A backfill names itself,
            so the scheduled capture metrics and alerts never count it.

    Returns:
        Approved structured logging fields for the summary event.
    """
    return {
        "component": events.COMPONENT_UPDATER,
        "operation": operation,
        "outcome": outcome,
        "duration_ms": max(0, round((time.monotonic() - started_at) * 1000)),
        "record_count": record_count,
        "new_count": archived.new_count,
        "revised_count": archived.revised_count,
        "run_id": run_id,
    }


async def _run(*, full_history: bool, publish_snapshot: bool) -> int:
    """Capture every enabled location concurrently and emit one summary event.

    The publishing path's process pool is shut down only after the summary is
    logged, and with its queued work cancelled: an abandoned plot worker can
    outlive the run, and the platform's task timeout may kill the process
    while the shutdown waits for it. The summary must already be in the log
    then, or a run that published would read as one that never ran.

    Args:
        full_history: Whether the historical feed serves the full configured
            year range instead of only the current UTC year. The publishing
            path always serves the full range, and takes the flag to mean
            "ignore the published schedule", so every feed fetches.
        publish_snapshot: Whether to run the full serving cycle and publish a
            snapshot instead of updating only the archivable feeds.

    Returns:
        Process exit code: 0 for success and partial runs, 1 for failed runs.
    """
    if not publish_snapshot:
        return await _run_cycle(full_history=full_history, pool=None)
    pool = ProcessPoolExecutor(max_workers=os.cpu_count())
    try:
        return await _run_cycle(full_history=full_history, pool=pool)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


async def _run_cycle(*, full_history: bool, pool: Executor | None) -> int:
    """Run the capture or publishing cycle and log its summary event.

    Args:
        full_history: As for `_run`.
        pool: The plot executor when publishing, or None for the capture-only
            path. The caller shuts it down after this returns.

    Returns:
        Process exit code: 0 for success and partial runs, 1 for failed runs.
    """
    started_at = time.monotonic()
    # Cloud Run sets CLOUD_RUN_EXECUTION on job tasks. This is the job's only
    # platform-specific input, and it exists so run summaries correlate with the
    # platform's execution name.
    run_id = os.environ.get("CLOUD_RUN_EXECUTION") or uuid.uuid4().hex
    attempted = 0
    published = 0
    record_count = 0
    archived = CaptureResult(0, 0)
    publish_note = ""
    try:
        async with aiohttp.ClientSession() as session:
            clients = create_api_clients(session)
            if pool is not None:
                results, publish_outcome = await publish_locations(
                    clients,
                    run_id,
                    pool=pool,
                    locator=os.environ[ARCHIVE_BUCKET_ENV_VAR],
                    full_history=full_history,
                    # Read at call time so tests can shorten the cadence.
                    cadence=JOB_CADENCE,
                )
                publish_note = f"; snapshot publish {publish_outcome}"
            else:
                results = await asyncio.gather(
                    *[
                        _capture_location(
                            location_config, clients, full_history=full_history
                        )
                        for location_config in config_lib.CONFIGS.values()
                    ]
                )
        attempted = sum(result[0] for result in results)
        published = sum(result[1] for result in results)
        record_count = sum(result[2] for result in results)
        archived = CaptureResult(
            sum(result[3].new_count for result in results),
            sum(result[3].revised_count for result in results),
        )
        outcome = run_outcome(published, attempted)
    except Exception as error:
        logging.error(
            f"Capture run failed: {error}",
            extra=_summary_fields(
                events.OUTCOME_FAILED, started_at, record_count, run_id, archived
            ),
        )
        return 1

    logging.log(
        SUMMARY_LEVELS[outcome],
        f"Capture run {outcome}: {published} of {attempted} feeds published"
        f"{publish_note}",
        extra=_summary_fields(outcome, started_at, record_count, run_id, archived),
    )
    return 0 if outcome != events.OUTCOME_FAILED else 1


async def _run_backfill(
    location_configs: list[config_lib.LocationConfig], *, floor_year: int
) -> int:
    """Walk every selected location's history and emit one summary event.

    Locations run one after another, in the order given, and each location's
    requests run one at a time inside its own walk: four stations walking at
    once would multiply the rate at one provider, and a backfill is run by
    hand, so its duration does not matter. Nothing here publishes, hydrates,
    or plots: a backfill only fetches and archives.

    Args:
        location_configs: The locations to walk.
        floor_year: Oldest year any walk will request.

    Returns:
        Process exit code: 0 when every walk ran, whatever it found, and 1 only
        when the run itself failed.
    """
    started_at = time.monotonic()
    # Cloud Run sets CLOUD_RUN_EXECUTION on job tasks; a backfill normally runs
    # from an operator's machine and gets a generated identifier instead.
    run_id = os.environ.get("CLOUD_RUN_EXECUTION") or uuid.uuid4().hex
    try:
        async with aiohttp.ClientSession() as session:
            clients = create_api_clients(session)
            results = [
                await backfill.backfill_location(
                    location_config, clients, floor_year=floor_year
                )
                for location_config in location_configs
            ]
    except Exception as error:
        logging.error(
            f"Backfill run failed: {error}",
            extra=_summary_fields(
                events.OUTCOME_FAILED,
                started_at,
                0,
                run_id,
                CaptureResult(0, 0),
                operation=BACKFILL_OPERATION,
            ),
        )
        return 1

    walks = [result for result in results if result is not None]
    archived = CaptureResult(
        sum(walk.archived.new_count for walk in walks),
        sum(walk.archived.revised_count for walk in walks),
    )
    # A walk that ended in an error archived the years it reached, and the
    # other locations finished, so the run is partial rather than failed.
    outcome = (
        events.OUTCOME_PARTIAL
        if any(walk.stop is backfill.BackfillStop.ERROR for walk in walks)
        else events.OUTCOME_SUCCESS
    )
    detail = "; ".join(walk.summary() for walk in walks) or "no sources to walk"
    logging.log(
        SUMMARY_LEVELS[outcome],
        f"Backfill {outcome}: {detail}",
        extra=_summary_fields(
            outcome,
            started_at,
            # A backfill publishes no frames, so its record count is what it
            # wrote: the archive rows it added plus the ones it revised.
            archived.new_count + archived.revised_count,
            run_id,
            archived,
            operation=BACKFILL_OPERATION,
        ),
    )
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse capture job arguments.

    Args:
        argv: Argument list to parse, or None to read from the command line.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python -m shallweswim.update",
        description="Fetch archivable feeds once so observations enter the archive.",
    )
    parser.add_argument(
        "--full-history",
        action="store_true",
        help=(
            "Serve the full configured historical temperature year range from "
            "the archive instead of only the current UTC year; the top-up "
            "capture fetches the current year either way. A publishing run "
            f"({SNAPSHOT_PUBLISH_ENV_VAR}=1) always uses the full range, and "
            "ignores the published schedule so every feed fetches."
        ),
    )
    parser.add_argument(
        "--backfill-from",
        nargs="?",
        type=int,
        const=backfill.BACKFILL_FLOOR_YEAR,
        default=None,
        metavar="YEAR",
        help=(
            "Archive every year each selected location's historical "
            "temperature source still holds, walking back from this year's "
            f"data to YEAR (default {backfill.BACKFILL_FLOOR_YEAR}). The run "
            "captures only: it publishes nothing and reads nothing back."
        ),
    )
    parser.add_argument(
        "--location",
        nargs="+",
        default=[],
        metavar="CODE",
        help="Location codes to back fill; defaults to every enabled location.",
    )
    return parser.parse_args(argv)


def _backfill_configs(codes: list[str]) -> list[config_lib.LocationConfig] | None:
    """Return the locations a backfill walks, or None when a code is unknown.

    Args:
        codes: Requested location codes, empty for every enabled location.

    Returns:
        The selected configurations, or None after logging which codes are not
        configured, so the run stops before any provider request.
    """
    if not codes:
        return list(config_lib.CONFIGS.values())
    unknown = [code for code in codes if code.lower() not in config_lib.CONFIGS]
    if unknown:
        logging.error(
            f"Unknown location code(s): {', '.join(unknown)}; "
            f"configured codes are {', '.join(sorted(config_lib.CONFIGS))}"
        )
        return None
    return [config_lib.CONFIGS[code.lower()] for code in codes]


def main(argv: list[str] | None = None) -> int:
    """Run one bounded capture job, or one backfill walk.

    Args:
        argv: Argument list to parse, or None to read from the command line.

    Returns:
        Process exit code: 0 for success and partial runs, 1 otherwise.
    """
    args = _parse_args(argv)
    logging_utils.setup_logging()
    backfill_from: int | None = args.backfill_from
    publish_snapshot = os.environ.get(SNAPSHOT_PUBLISH_ENV_VAR) == "1"
    # Usage is settled before the bucket and before any provider request, so a
    # run that cannot mean what it says never contacts a provider.
    if backfill_from is None and args.location:
        logging.error("--location selects the locations of a --backfill-from run")
        return 1
    if backfill_from is not None and args.full_history:
        logging.error(
            "--backfill-from and --full-history are different runs: a backfill "
            "walks every year the provider still holds, while --full-history "
            "fetches the configured historical range"
        )
        return 1
    if backfill_from is not None and publish_snapshot:
        logging.error(
            f"--backfill-from cannot run with {SNAPSHOT_PUBLISH_ENV_VAR}=1; "
            "a backfill captures only and publishes nothing"
        )
        return 1
    if not os.environ.get(ARCHIVE_BUCKET_ENV_VAR):
        logging.error(
            f"{ARCHIVE_BUCKET_ENV_VAR} is required; "
            "the capture job fetches only in order to archive"
        )
        return 1
    if backfill_from is not None:
        # A backfill needs no read bucket: it fetches every year from the
        # provider and never hydrates one from the archive.
        location_configs = _backfill_configs(args.location)
        if location_configs is None:
            return 1
        return asyncio.run(_run_backfill(location_configs, floor_year=backfill_from))
    if publish_snapshot:
        if not os.environ.get(ARCHIVE_READ_BUCKET_ENV_VAR):
            logging.error(
                f"{ARCHIVE_READ_BUCKET_ENV_VAR} is required when "
                f"{SNAPSHOT_PUBLISH_ENV_VAR}=1; a snapshot carries the full "
                "historical range, which it reads from the archive"
            )
            return 1
    elif not os.environ.get(ARCHIVE_READ_BUCKET_ENV_VAR):
        # A capture-only run updates the historical feed too, and that feed
        # serves every year from the archive. The run writes and reads one
        # store, so name it here rather than asking for the same locator twice.
        os.environ[ARCHIVE_READ_BUCKET_ENV_VAR] = os.environ[ARCHIVE_BUCKET_ENV_VAR]
    return asyncio.run(
        _run(full_history=args.full_history, publish_snapshot=publish_snapshot)
    )


if __name__ == "__main__":
    sys.exit(main())
