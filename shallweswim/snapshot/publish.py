"""Publish one snapshot generation.

Objects are written first, the manifest second, and the current pointer last,
conditionally, so readers see either the complete previous generation or the
complete new one. A generation whose objects and metadata all match the
current one is not published at all, provided the store still has every
object it references.

That proviso is the repair for an object removed outside the protocol (by
hand, not by the sweep). Assembly existence-checks every carried object (see
below); on the unchanged path the run's own objects are existence-checked
too, one metadata request each, concurrently. Production rarely takes that
path, since live temperatures change nearly every run, so the checks cost
little; a repair then spends a second request per object on the write
path's touch, which a path this rare does not justify code to avoid. When one of the run's own objects is missing, a WARNING names the
missing keys, and the run publishes through the normal write path: the write
recreates the object, a new manifest is written, and the pointer is promoted
conditionally, so the new generation names the broken one as its previous.
A carried object cannot be recreated, since this run holds no frame for it;
its entry is dropped, and the feed is absent from the generation until its
next successful fetch, which may be several runs away while its upstream is
down.

Objects are written or touched concurrently, and every one completes before
the manifest is written. An object whose content is already stored is reused
and touched, one request, so a concurrent sweep keeps it (see
`snapshot/gc.py`). A touch that fails fails the publish, so no manifest
references a reused object that was not touched.

A feed that failed this run keeps its last published entry: assembly copies it
from the base generation, the generation current when publication began, as a
`failing` entry with this run's failure fields. The manifest then says both
when the served frame was fetched and that its source is failing now, which
the per-feed freshness event reports.

The base can be newer than this run's own results: the job's task timeout is
longer than its cadence, so a run that started later may have published while
this one was still fetching. Each feed therefore keeps whichever of the base
entry and this run's result is newer (`_carry_forward`), and a late run never
regresses a feed.

Every object the assembly carries from the base is existence-checked first. A
missing one means that feed has no base, as if no earlier generation had held
it, and is logged at WARNING; otherwise every load of the generation, and of
each later one that kept carrying the key, would fail.

A feed the run did not attempt keeps its base entry byte for byte, failure
fields included, and its plots come with it. One held because its restored
schedule said it was not due is the normal state of a feed whose own interval
is longer than the job cadence, so its freshness is `held` at INFO. A
restored failing feed whose next retry is not due is held too, but its source
is still failing, so its freshness is reported like a failed feed's:
`carried`, or `stale` by the age rule, at WARNING. One the cycle never
reached, because a defect stopped the cycle first, is reported the same way.

A current generation an older schema version wrote is superseded
(`SupersededManifest`): assembly logs a WARNING and proceeds with no base
generation, so nothing is carried forward, and the new generation still names
it as its previous one.
"""

import asyncio
import dataclasses
import datetime
import logging
import time
from typing import assert_never

from shallweswim import events
from shallweswim.core.feed_state import FeedRunResult
from shallweswim.core.feeds import HEALTH_CHECK_BUFFER, FeedName, PlotName
from shallweswim.core.plot_jobs import PLOT_SOURCE_FEEDS
from shallweswim.snapshot.model import (
    SCHEMA_VERSION,
    CurrentPointer,
    FailingFeedMetadata,
    FailingFeedObject,
    FeedObject,
    FetchedFeedMetadata,
    FetchedFeedObject,
    LocationManifest,
    LocationSnapshot,
    Manifest,
    PlotObject,
    Snapshot,
    SupersededManifest,
    generation_id,
)
from shallweswim.snapshot.serialize import frame_to_parquet
from shallweswim.snapshot.store import PromotionConflictError, SnapshotStore, object_key

# The fields a failed feed's own failure replaces on the base entry it keeps.
_REPLACED_ON_FAILURE = {
    "state",
    "consecutive_failures",
    "last_error",
    "next_fetch_after",
}


@dataclasses.dataclass(frozen=True)
class PublishResult:
    """Outcome of one publish attempt.

    `objects_written` and `objects_reused` partition the distinct object keys
    this run serialized that the assembled manifest references; an object
    assembly set aside for a newer base entry is not stored and is in
    neither count, nor is a carried-forward object, which is referenced by
    key without being read or rewritten. `bytes_written` sums the
    objects and manifest actually stored. `reason` explains a failed outcome.
    """

    outcome: str
    generation_id: str
    objects_written: int
    objects_reused: int
    bytes_written: int
    duration_ms: int
    reason: str | None = None


def _event_fields(result: PublishResult, run_id: str) -> dict[str, object]:
    return {
        "component": events.COMPONENT_SNAPSHOT,
        "operation": events.OPERATION_PUBLISH,
        "outcome": result.outcome,
        "duration_ms": result.duration_ms,
        "record_count": result.objects_written,
        "generation_id": result.generation_id,
        "run_id": run_id,
    }


def _duration_ms(started_at: float) -> int:
    return max(0, round((time.monotonic() - started_at) * 1000))


async def _serialize(
    snapshot: Snapshot,
) -> tuple[dict[str, LocationManifest], dict[str, bytes]]:
    """Serialize every frame and hash every object, keyed for the manifest."""
    locations: dict[str, LocationManifest] = {}
    objects: dict[str, bytes] = {}
    for code, location in snapshot.locations.items():
        feed_objects: dict[FeedName, FeedObject] = {}
        for feed_name, feed in location.feeds.items():
            data = await asyncio.to_thread(frame_to_parquet, feed.frame)
            key = object_key(data, "parquet")
            objects[key] = data
            metadata = feed.metadata
            match metadata:
                case FetchedFeedMetadata():
                    feed_objects[feed_name] = FetchedFeedObject(
                        key=key, size_bytes=len(data), **metadata.model_dump()
                    )
                case FailingFeedMetadata():
                    feed_objects[feed_name] = FailingFeedObject(
                        key=key, size_bytes=len(data), **metadata.model_dump()
                    )
                case _:
                    assert_never(metadata)
        plot_objects: dict[PlotName, PlotObject] = {}
        for plot_name, plot in location.plots.items():
            key = object_key(plot.data, "svg")
            objects[key] = plot.data
            plot_objects[plot_name] = PlotObject(
                key=key,
                size_bytes=len(plot.data),
                feed=plot.feed,
                feed_fetch_timestamp=plot.feed_fetch_timestamp,
            )
        locations[code] = LocationManifest(feeds=feed_objects, plots=plot_objects)
    return locations, objects


def _base_entry(
    base: LocationManifest, feed_name: FeedName, source_identity: str
) -> FeedObject | None:
    """The base generation's entry for a feed, if it published the same source."""
    base_feed = base.feeds.get(feed_name)
    if base_feed is None or base_feed.source_identity != source_identity:
        return None
    return base_feed


def _failing_base_is_newer(
    base: FeedObject,
    consecutive_failures: int,
    next_fetch_after: datetime.datetime | None,
) -> bool:
    """Whether a failing base entry records a later failure than this run's.

    Failures only climb the retry ladder, so a higher count is a later
    failure; on an equal count the later scheduled retry is. A missing retry
    time compares as not later. This run's count is zero when its entry is
    fetched.
    """
    if not isinstance(base, FailingFeedObject):
        return False
    if base.consecutive_failures != consecutive_failures:
        return base.consecutive_failures > consecutive_failures
    return (
        base.next_fetch_after is not None
        and next_fetch_after is not None
        and base.next_fetch_after > next_fetch_after
    )


@dataclasses.dataclass(frozen=True)
class Assembled:
    """One location's assembled entry, and which feed entries are this run's.

    Attributes:
        manifest: The location's manifest entry.
        own_entries: The feeds whose entry is the one this run produced; every
            other feed in `manifest` has the base generation's entry, as is or
            with this run's failure fields.
    """

    manifest: LocationManifest
    own_entries: frozenset[FeedName]


def _carry_forward(
    location: LocationManifest,
    snapshot: LocationSnapshot,
    base: LocationManifest | None,
) -> Assembled:
    """Resolve one location's feeds and plots against the base generation.

    The base is the generation current when publication began, which a run
    that started later may have published while this one was still fetching,
    so each feed keeps whichever of the base entry and this run's result is
    newer:

    - A feed this run fetched (its entry has a frame) keeps the base entry
      instead when the base entry's `fetch_timestamp` is later than its own.
      On equal timestamps its own entry wins, unless its own entry is
      failing and the base entry is a failing one recording a later failure
      (`_failing_base_is_newer`).
    - A feed the run did not attempt, held or unreached, keeps the base entry
      exactly as published: the run learned nothing about it.
    - A failed feed keeps the base entry unchanged when that entry is
      `fetched` with a `fetch_timestamp` later than the failure's
      `failed_at`: a newer publisher fetched it after this run failed. It
      keeps a failing base entry unchanged when that entry records a later
      failure (`_failing_base_is_newer`): a higher failure count, or an equal
      one with a later scheduled retry. Otherwise the base entry becomes a
      failing entry, with the feed's own
      failure count, error, and scheduled retry replacing any the base entry
      had. The count is authoritative: the feed restored it from the base
      entry and advanced it by this run's failure.
    - A plot follows its feed's chosen entry. When the entry is the base
      generation's (as is or with this run's failure fields), the plot is
      the base generation's or none: this run's plot was drawn from an
      older frame than the one served. When the entry is this run's, the
      plot is this run's, or the base generation's when this run produced
      none (a worker that did not finish in time); its
      `feed_fetch_timestamp` then says it shows an older frame. A plot never
      outlives its feed.

    Nothing is carried for a feed the base generation lacks or published from
    a different source, and a feed or location that is no longer configured
    is never resurrected, because it is not in the snapshot at all.

    Args:
        location: The feeds and plots this run produced for the location.
        snapshot: The location's built serving state, holding its holds and
            failures.
        base: The same location in the base generation, if it has one.

    Returns:
        The location's assembled manifest entry.
    """
    if base is None:
        return Assembled(location, frozenset(location.feeds))
    feed_objects = dict(location.feeds)
    own_entries = set(location.feeds)
    for feed_name, own in location.feeds.items():
        base_feed = _base_entry(base, feed_name, own.source_identity)
        if base_feed is None:
            continue
        if base_feed.fetch_timestamp > own.fetch_timestamp or (
            base_feed.fetch_timestamp == own.fetch_timestamp
            and isinstance(own, FailingFeedObject)
            and _failing_base_is_newer(
                base_feed, own.consecutive_failures, own.next_fetch_after
            )
        ):
            feed_objects[feed_name] = base_feed
            own_entries.discard(feed_name)
    for feed_name, hold in snapshot.holds.items():
        base_feed = _base_entry(base, feed_name, hold.source_identity)
        if base_feed is not None:
            feed_objects[feed_name] = base_feed
    for feed_name, failure in snapshot.failures.items():
        base_feed = _base_entry(base, feed_name, failure.source_identity)
        if base_feed is None:
            continue
        if (
            isinstance(base_feed, FetchedFeedObject)
            and base_feed.fetch_timestamp > failure.failed_at
        ) or _failing_base_is_newer(
            base_feed, failure.consecutive_failures, failure.next_fetch_after
        ):
            feed_objects[feed_name] = base_feed
            continue
        # Whatever the base entry's state, the feed is failing now.
        feed_objects[feed_name] = FailingFeedObject(
            **base_feed.model_dump(exclude=_REPLACED_ON_FAILURE),
            consecutive_failures=failure.consecutive_failures,
            last_error=failure.last_error,
            next_fetch_after=failure.next_fetch_after,
        )
    plot_objects: dict[PlotName, PlotObject] = {}
    for plot_name in PlotName:
        feed_name = PLOT_SOURCE_FEEDS[plot_name]
        if feed_name not in feed_objects:
            continue
        base_plot = base.plots.get(plot_name)
        chosen = (
            location.plots.get(plot_name, base_plot)
            if feed_name in own_entries
            else base_plot
        )
        if chosen is not None:
            plot_objects[plot_name] = chosen
    return Assembled(
        LocationManifest(feeds=feed_objects, plots=plot_objects),
        frozenset(own_entries),
    )


def _carried_keys(
    locations: dict[str, LocationManifest], written: dict[str, bytes]
) -> set[str]:
    """The object keys an assembled manifest references but this run did not write."""
    keys = {
        entry.key
        for location in locations.values()
        for entry in (*location.feeds.values(), *location.plots.values())
    }
    return keys - set(written)


def _without_missing(
    code: str, base: LocationManifest, missing: set[str]
) -> LocationManifest:
    """The base location with every entry whose object is missing removed.

    A feed whose object is gone has no base: it is published as it would be
    if no earlier generation had held it. A missing plot is simply not
    carried. Each removal is logged at WARNING naming the feed or plot and
    the key.
    """
    feeds: dict[FeedName, FeedObject] = {}
    for feed_name, entry in base.feeds.items():
        if entry.key in missing:
            logging.warning(
                f"[{code}] {feed_name} base object {entry.key} is missing from"
                " the store; publishing the feed with no base",
                extra={"location": code, "feed": feed_name},
            )
            continue
        feeds[feed_name] = entry
    plots: dict[PlotName, PlotObject] = {}
    for plot_name, plot in base.plots.items():
        if plot.key in missing:
            logging.warning(
                f"[{code}] plot {plot_name} base object {plot.key} is missing"
                " from the store; not carrying it",
                extra={"location": code, "feed": plot.feed},
            )
            continue
        plots[plot_name] = plot
    return LocationManifest(feeds=feeds, plots=plots)


async def _missing(store: SnapshotStore, keys: list[str]) -> set[str]:
    """The keys the store lacks, checked with one metadata request each, concurrently.

    A store error propagates.
    """
    present = await asyncio.gather(*(store.object_exists(key) for key in keys))
    return {key for key, exists in zip(keys, present, strict=True) if not exists}


async def _assemble(
    store: SnapshotStore,
    locations: dict[str, LocationManifest],
    objects: dict[str, bytes],
    snapshot: Snapshot,
    base: Manifest | None,
) -> dict[str, Assembled]:
    """Assemble every location, carrying only base objects the store still has.

    Every object key the assembly would carry from the base generation is
    checked with one metadata request each, concurrently. A generation
    referencing a missing object would fail every load, and every later
    generation would inherit the key while the feed stays held or failing;
    so an entry whose object is gone is dropped from the base, and the
    locations are assembled again. Dropping base entries never adds a
    carried key, so the second assembly carries only checked objects. A
    store error propagates.
    """
    bases = {
        code: None if base is None else base.locations.get(code) for code in locations
    }

    def assemble() -> dict[str, Assembled]:
        return {
            code: _carry_forward(location, snapshot.locations[code], bases[code])
            for code, location in locations.items()
        }

    def manifests(assembled: dict[str, Assembled]) -> dict[str, LocationManifest]:
        return {code: entry.manifest for code, entry in assembled.items()}

    assembled = assemble()
    carried = sorted(_carried_keys(manifests(assembled), objects))
    missing = await _missing(store, carried)
    if not missing:
        return assembled
    bases = {
        code: None if location is None else _without_missing(code, location, missing)
        for code, location in bases.items()
    }
    assembled = assemble()
    assert _carried_keys(manifests(assembled), objects) <= set(carried) - missing
    return assembled


def _log_freshness(
    manifest: Manifest,
    snapshot: Snapshot,
    own_entries: dict[str, frozenset[FeedName]],
    now: datetime.datetime,
) -> None:
    """Log one freshness event per location and configured feed.

    The event is emitted after assembly whether or not the generation is
    promoted, so a feed stuck on carried-forward data shows a growing age even
    while nothing else about the snapshot changes. A held feed is serving the
    frame its own interval says is still current, so it is INFO like a fetched
    one. A failed feed, an unreached one (due, but the cycle never attempted
    it), and an absent one warn: an unreached feed's entry is carried
    unchanged like a held one's, but nothing vouches that its frame is
    current, so it is `carried` like a failed feed. A held feed whose carried
    entry is failing (restored failing, its next ladder retry not due) is
    `carried` too: its source failed when last attempted, so between retries
    it is described as on the retry runs, not as current. It still counts as
    published in the run summary. Every feed is classified from the entry
    assembly chose: one whose published entry is this run's is `success`; a
    fetched or failed feed published on a newer publisher's `fetched` entry
    is `held` at INFO, since that entry is kept unchanged and its frame is
    current, unless its age passes the rule below; one published on a
    `failing` base entry is `carried` like a failed feed. A carried feed
    whose age has
    passed its own interval plus the health buffer is `stale`: the served
    frame is older than the feed's rule allows, whatever the cause, and that
    verdict is what pages.

    Args:
        manifest: The assembled manifest, whose entries name the served frames.
        snapshot: The built serving state, distinguishing fetched from held
            from carried.
        own_entries: Per location, the feeds whose published entry is this
            run's own.
        now: The publication instant the ages are measured against.
    """
    for code, location in manifest.locations.items():
        built = snapshot.locations[code]
        for feed_name, feed_object in location.feeds.items():
            age_seconds = int((now - feed_object.fetch_timestamp).total_seconds())
            hold = built.holds.get(feed_name)
            stale = (
                feed_object.expiration_seconds is not None
                and age_seconds
                > feed_object.expiration_seconds + HEALTH_CHECK_BUFFER.total_seconds()
            )
            if feed_name in own_entries[code]:
                outcome = events.FRESHNESS_SUCCESS
            elif (
                hold is not None
                and hold.result is FeedRunResult.HELD
                and not isinstance(feed_object, FailingFeedObject)
            ):
                outcome = events.FRESHNESS_HELD
            elif (
                hold is None
                and isinstance(feed_object, FetchedFeedObject)
                and not stale
            ):
                # Fetched or failed this run, but a newer publisher's fetched
                # entry was kept: the frame served is current.
                outcome = events.FRESHNESS_HELD
            elif stale:
                outcome = events.FRESHNESS_STALE
            else:
                outcome = events.FRESHNESS_CARRIED
            logging.log(
                logging.WARNING
                if outcome in (events.FRESHNESS_CARRIED, events.FRESHNESS_STALE)
                else logging.INFO,
                f"[{code}] {feed_name} freshness {outcome} (age {age_seconds}s)",
                extra={
                    "component": events.COMPONENT_SNAPSHOT,
                    "operation": events.OPERATION_FRESHNESS,
                    "location": code,
                    "feed": feed_name,
                    "outcome": outcome,
                    "age_seconds": age_seconds,
                },
            )
        for feed_name in (*built.failures, *built.holds):
            if feed_name in location.feeds:
                continue
            logging.warning(
                f"[{code}] {feed_name} freshness {events.FRESHNESS_ABSENT}",
                extra={
                    "component": events.COMPONENT_SNAPSHOT,
                    "operation": events.OPERATION_FRESHNESS,
                    "location": code,
                    "feed": feed_name,
                    "outcome": events.FRESHNESS_ABSENT,
                },
            )


async def publish(
    store: SnapshotStore,
    snapshot: Snapshot,
    *,
    run_id: str,
    now: datetime.datetime,
) -> PublishResult:
    """Publish `snapshot` as a new generation unless it equals the current one.

    Args:
        store: The snapshot store to publish into.
        snapshot: The serving state of every location to publish.
        run_id: The publishing job's run identifier, part of the generation id.
        now: The timezone-aware publication instant.

    Returns:
        The attempt's outcome: `success`, `unchanged` when nothing was written
        because the assembled manifest matches the current one and every
        object it references exists, `skipped` when assembly produced a
        manifest referencing no object at all, or `failed` when a newer
        publisher promoted first. One structured `snapshot.publish` event is
        logged per attempt that reaches the store, and one
        `snapshot.freshness` event per location and configured feed once the
        manifest is assembled.

    Raises:
        Exception: Any store or serialization failure, after logging the failed
            event; the caller decides whether the run continues. An existence
            check that fails is such a store failure, on the unchanged path
            as during assembly.
    """
    started_at = time.monotonic()
    new_generation_id = generation_id(now, run_id)
    try:
        current = await store.read_current()
        current_version: str | None = None
        current_manifest: Manifest | None = None
        previous_generation_id: str | None = None
        if current is not None:
            pointer, current_version = current
            previous_generation_id = pointer.generation_id
            match await store.read_manifest(pointer.manifest_key):
                case SupersededManifest(header=header):
                    # A superseded generation carries nothing forward.
                    logging.warning(
                        f"[snapshot] Current generation {header.generation_id} has"
                        f" superseded schema version {header.schema_version};"
                        " assembling with no base generation"
                    )
                case read:
                    current_manifest = read

        locations, objects = await _serialize(snapshot)
        assembled = await _assemble(
            store, locations, objects, snapshot, current_manifest
        )
        manifest = Manifest(
            schema_version=SCHEMA_VERSION,
            generation_id=new_generation_id,
            published_at=now,
            previous_generation_id=previous_generation_id,
            locations={code: entry.manifest for code, entry in assembled.items()},
        )
        _log_freshness(
            manifest,
            snapshot,
            {code: entry.own_entries for code, entry in assembled.items()},
            now,
        )
        # Only what the manifest references is stored: an object assembly
        # set aside for a newer base entry would be an orphan.
        referenced = {
            entry.key
            for location in manifest.locations.values()
            for entry in (*location.feeds.values(), *location.plots.values())
        }
        objects = {key: data for key, data in objects.items() if key in referenced}

        if not any(
            location.feeds or location.plots for location in manifest.locations.values()
        ):
            result = PublishResult(
                "skipped",
                new_generation_id,
                0,
                0,
                0,
                _duration_ms(started_at),
                reason="no location holds data",
            )
            logging.warning("No location holds data; nothing to publish")
            return result

        unchanged = (
            current_manifest is not None
            and current_manifest.locations == manifest.locations
        )
        # Assembly checked every carried object; on the unchanged path the
        # run's own objects are checked too, so one removed outside the
        # protocol is recreated by the write path below. The repair WARNING
        # carries no structured fields: the publish event that follows is the
        # attempt's one completion event.
        missing_own = await _missing(store, sorted(objects)) if unchanged else set()
        if missing_own:
            logging.warning(
                f"[snapshot] Current generation {previous_generation_id} references"
                f" {len(missing_own)} missing object(s) this run serialized:"
                f" {', '.join(sorted(missing_own))}; publishing a new generation"
                f" to recreate them (run {run_id})"
            )
        elif unchanged:
            result = PublishResult(
                events.OUTCOME_UNCHANGED,
                new_generation_id,
                0,
                len(objects),
                0,
                _duration_ms(started_at),
            )
            logging.info(
                "Snapshot unchanged from generation %s",
                previous_generation_id,
                extra=_event_fields(result, run_id),
            )
            return result

        # Every write and touch completes before the manifest is written.
        written = await asyncio.gather(
            *(store.write_object(key, data) for key, data in objects.items())
        )
        objects_written = sum(written)
        bytes_written = sum(
            len(data)
            for data, wrote in zip(objects.values(), written, strict=True)
            if wrote
        )
        key, manifest_data = await store.write_manifest(manifest)
        bytes_written += len(manifest_data)
        objects_reused = len(objects) - objects_written

        try:
            await store.promote(
                CurrentPointer(manifest_key=key, generation_id=new_generation_id),
                current_version,
            )
        except PromotionConflictError as error:
            result = PublishResult(
                events.OUTCOME_FAILED,
                new_generation_id,
                objects_written,
                objects_reused,
                bytes_written,
                _duration_ms(started_at),
                reason=str(error),
            )
            logging.error(
                "Snapshot publish failed for generation %s: %s",
                new_generation_id,
                error,
                extra=_event_fields(result, run_id),
            )
            return result

        result = PublishResult(
            events.OUTCOME_SUCCESS,
            new_generation_id,
            objects_written,
            objects_reused,
            bytes_written,
            _duration_ms(started_at),
        )
        logging.info(
            "Snapshot published generation %s",
            new_generation_id,
            extra=_event_fields(result, run_id),
        )
        return result
    except Exception as error:
        result = PublishResult(
            events.OUTCOME_FAILED,
            new_generation_id,
            0,
            0,
            0,
            _duration_ms(started_at),
            str(error),
        )
        logging.error(
            "Snapshot publish failed for generation %s: %s",
            new_generation_id,
            error,
            extra=_event_fields(result, run_id),
        )
        raise
