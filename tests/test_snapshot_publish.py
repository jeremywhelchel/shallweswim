"""Publication and load of snapshot generations on the memory store."""

import asyncio
import dataclasses
import datetime
import logging
from unittest.mock import patch

import pandas as pd
import pytest

from shallweswim.archive.store import MemoryObjectStore
from shallweswim.core.feeds import FeedName, PlotName
from shallweswim.snapshot.load import LoadedSnapshot, load_current
from shallweswim.snapshot.model import (
    SCHEMA_VERSION,
    CurrentPointer,
    FailingFeedMetadata,
    FailingFeedObject,
    FetchedFeedObject,
    Manifest,
    Snapshot,
    SupersededManifest,
)
from shallweswim.snapshot.publish import PublishResult, publish
from shallweswim.snapshot.store import CURRENT_KEY, SnapshotStore, manifest_key
from tests.snapshot_fixtures import (
    FETCHED_AT,
    RETRY_AT,
    SAMPLE_OBJECT_COUNT,
    feed_failure,
    feed_hold,
    sample_snapshot,
    schema_v1_manifest,
)

NOW = datetime.datetime(2026, 9, 13, 15, 0, 0, tzinfo=datetime.UTC)
LATER = NOW + datetime.timedelta(hours=1)


def _publish_events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if getattr(record, "component", None) == "snapshot"
        and record.operation == "publish"
    ]


def _freshness_events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if getattr(record, "component", None) == "snapshot"
        and record.operation == "freshness"
    ]


def _assert_event(
    record: logging.LogRecord, result: PublishResult, run_id: str, level: int
) -> None:
    assert record.levelno == level
    assert record.operation == "publish"
    assert record.outcome == result.outcome
    assert record.duration_ms == result.duration_ms
    assert record.record_count == result.objects_written
    assert record.generation_id == result.generation_id
    assert record.run_id == run_id


@pytest.mark.asyncio
async def test_first_publish_writes_every_object_and_promotes(caplog) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)

    with caplog.at_level(logging.INFO):
        result = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    assert result.outcome == "success"
    assert result.generation_id == "20260913T150000Z-run-1"
    assert result.objects_written == SAMPLE_OBJECT_COUNT
    assert result.objects_reused == 0
    assert result.reason is None
    keys = sorted(objects._objects)
    assert keys.count(CURRENT_KEY) == 1
    assert [key for key in keys if key.startswith("published/manifests/")] == [
        manifest_key(result.generation_id)
    ]
    assert len([key for key in keys if key.startswith("published/objects/")]) == (
        SAMPLE_OBJECT_COUNT
    )
    manifest_bytes = objects._objects[manifest_key(result.generation_id)]
    assert result.bytes_written == len(manifest_bytes) + sum(
        len(objects._objects[key])
        for key in keys
        if key.startswith("published/objects/")
    )

    current = await store.read_current()
    assert current is not None
    assert current[0] == CurrentPointer(
        manifest_key=manifest_key(result.generation_id),
        generation_id=result.generation_id,
    )
    manifest = await store.read_manifest(current[0].manifest_key)
    assert isinstance(manifest, Manifest)
    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.published_at == NOW
    assert manifest.previous_generation_id is None
    location = manifest.locations["nyc"]
    assert set(location.feeds) == set(FeedName)
    assert set(location.plots) == set(PlotName)
    assert location.plots[PlotName.LIVE_TEMPS].feed is FeedName.LIVE_TEMPS
    assert location.plots[PlotName.LIVE_TEMPS].feed_fetch_timestamp == FETCHED_AT
    for feed in location.feeds.values():
        assert feed.size_bytes == len(objects._objects[feed.key])

    events = _publish_events(caplog)
    assert len(events) == 1
    _assert_event(events[0], result, "run-1", logging.INFO)


@pytest.mark.asyncio
async def test_identical_publish_is_unchanged_and_writes_nothing(caplog) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    before = dict(objects._objects)

    with caplog.at_level(logging.INFO):
        result = await publish(store, sample_snapshot(), run_id="run-2", now=LATER)

    assert result.outcome == "unchanged"
    assert result.generation_id == "20260913T160000Z-run-2"
    assert result.objects_written == 0
    assert result.objects_reused == SAMPLE_OBJECT_COUNT
    assert result.bytes_written == 0
    assert objects._objects == before
    current = await store.read_current()
    assert current is not None
    assert current[0].generation_id == first.generation_id
    events = _publish_events(caplog)
    assert len(events) == 1
    _assert_event(events[0], result, "run-2", logging.INFO)


@pytest.mark.asyncio
async def test_changed_frame_writes_one_object_and_reuses_the_rest() -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    before = dict(objects._objects)

    result = await publish(
        store, sample_snapshot(live_offset=0.5), run_id="run-2", now=LATER
    )

    assert result.outcome == "success"
    assert result.objects_written == 1
    assert result.objects_reused == SAMPLE_OBJECT_COUNT - 1
    added = set(objects._objects) - set(before)
    assert len(added) == 2
    assert manifest_key(result.generation_id) in added
    assert all(
        before[key] == objects._objects[key] for key in before if key != CURRENT_KEY
    )
    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    assert manifest.previous_generation_id == first.generation_id
    previous = await store.read_manifest(manifest_key(first.generation_id))
    assert isinstance(previous, Manifest)
    changed = {
        name
        for name, feed in manifest.locations["nyc"].feeds.items()
        if feed.key != previous.locations["nyc"].feeds[name].key
    }
    assert changed == {FeedName.LIVE_TEMPS}
    assert manifest.locations["nyc"].plots == previous.locations["nyc"].plots
    current = await store.read_current()
    assert current is not None
    assert current[0].generation_id == result.generation_id


@pytest.mark.asyncio
async def test_metadata_only_change_publishes_a_manifest_without_objects() -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    before = dict(objects._objects)

    refreshed = sample_snapshot(
        live_fetch_timestamp=FETCHED_AT + datetime.timedelta(minutes=10)
    )
    result = await publish(store, refreshed, run_id="run-2", now=LATER)

    assert result.outcome == "success"
    assert result.objects_written == 0
    assert result.objects_reused == SAMPLE_OBJECT_COUNT
    assert set(objects._objects) - set(before) == {manifest_key(result.generation_id)}
    assert result.bytes_written == len(
        objects._objects[manifest_key(result.generation_id)]
    )


@pytest.mark.asyncio
async def test_newer_publisher_wins_the_promotion(caplog) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-0", now=NOW)
    original_read_current = SnapshotStore.read_current
    other_generation: list[str] = []

    async def read_then_lose_the_race(self: SnapshotStore):  # type: ignore[no-untyped-def]
        # The late publisher observes the pointer, then another publisher
        # (which reads through the same patched method, so it runs only once)
        # promotes a newer generation before the late one promotes.
        observed = await original_read_current(self)
        if not other_generation:
            other_generation.append("racing")
            other = await publish(
                SnapshotStore(objects),
                sample_snapshot(live_offset=2.0),
                run_id="run-other",
                now=LATER,
            )
            other_generation[0] = other.generation_id
        return observed

    with (
        patch.object(SnapshotStore, "read_current", read_then_lose_the_race),
        caplog.at_level(logging.INFO),
    ):
        result = await publish(
            store, sample_snapshot(live_offset=1.0), run_id="run-late", now=LATER
        )

    assert result.outcome == "failed"
    assert result.reason is not None
    assert "current pointer changed" in result.reason
    assert result.objects_written == 1
    current = await store.read_current()
    assert current is not None
    assert current[0].generation_id == other_generation[0]
    assert await store.read_manifest(manifest_key(result.generation_id)) is not None
    events = [
        record
        for record in _publish_events(caplog)
        if record.generation_id == result.generation_id
    ]
    assert len(events) == 1
    _assert_event(events[0], result, "run-late", logging.ERROR)


@pytest.mark.asyncio
async def test_unexpected_store_failure_logs_failed_and_raises(caplog) -> None:
    store = SnapshotStore(MemoryObjectStore())

    async def broken(self: SnapshotStore, key: str, data: bytes) -> bool:
        raise RuntimeError("bucket offline")

    with (
        patch.object(SnapshotStore, "write_object", broken),
        caplog.at_level(logging.INFO),
        pytest.raises(RuntimeError, match="bucket offline"),
    ):
        await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    events = _publish_events(caplog)
    assert len(events) == 1
    assert events[0].levelno == logging.ERROR
    assert events[0].outcome == "failed"
    assert events[0].run_id == "run-1"
    assert await store.read_current() is None


@pytest.mark.asyncio
async def test_reuse_touches_every_reused_object_before_the_manifest() -> None:
    """A reused object's token changes, so a sweep's earlier listing cannot delete it."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    before = {listed.key: listed for listed in await store.list_objects()}
    contents = dict(objects._objects)

    result = await publish(
        store, sample_snapshot(live_offset=0.5), run_id="run-2", now=LATER
    )

    assert result.objects_reused == SAMPLE_OBJECT_COUNT - 1
    after = {listed.key: listed for listed in await store.list_objects()}
    touched = {key for key in before if after[key].token != before[key].token}
    assert len(touched) == result.objects_reused
    # A touch changes no content.
    assert all(objects._objects[key] == contents[key] for key in touched)


@pytest.mark.asyncio
async def test_a_failed_touch_fails_the_publish_before_the_manifest(caplog) -> None:
    """No manifest may reference a reused object that was not touched."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    async def broken_touch(key: str) -> bool:
        raise RuntimeError("metadata patch refused")

    with (
        patch.object(objects, "touch", broken_touch),
        caplog.at_level(logging.INFO),
        pytest.raises(RuntimeError, match="metadata patch refused"),
    ):
        await publish(
            store, sample_snapshot(live_offset=0.5), run_id="run-2", now=LATER
        )

    (event,) = _publish_events(caplog)
    assert event.outcome == "failed"
    manifests = [listed.key for listed in await store.list_manifests()]
    assert manifests == [manifest_key(first.generation_id)]
    current = await store.read_current()
    assert current is not None
    assert current[0].generation_id == first.generation_id


@pytest.mark.asyncio
async def test_generation_ids_differ_within_one_second() -> None:
    store = SnapshotStore(MemoryObjectStore())

    first = await publish(store, sample_snapshot(), run_id="run-a", now=NOW)
    second = await publish(
        store, sample_snapshot(live_offset=0.5), run_id="run-b", now=NOW
    )

    assert first.generation_id == "20260913T150000Z-run-a"
    assert second.generation_id == "20260913T150000Z-run-b"
    manifest = await store.read_manifest(manifest_key(second.generation_id))
    assert isinstance(manifest, Manifest)
    assert manifest.previous_generation_id == first.generation_id


@pytest.mark.asyncio
async def test_missing_current_manifest_still_publishes() -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    del objects._objects[manifest_key(first.generation_id)]

    result = await publish(store, sample_snapshot(), run_id="run-2", now=LATER)

    assert result.outcome == "success"
    assert result.objects_written == 0
    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    assert manifest.previous_generation_id == first.generation_id


@pytest.mark.asyncio
async def test_load_current_restores_frames_and_plots() -> None:
    store = SnapshotStore(MemoryObjectStore())
    assert await load_current(store) is None
    snapshot = sample_snapshot()
    result = await publish(store, snapshot, run_id="run-1", now=NOW)

    loaded = await load_current(store)

    assert isinstance(loaded, LoadedSnapshot)
    assert loaded.pointer.generation_id == result.generation_id
    assert loaded.manifest.generation_id == result.generation_id
    location = snapshot.locations["nyc"]
    assert set(loaded.frames["nyc"]) == set(location.feeds)
    for feed_name, feed in location.feeds.items():
        pd.testing.assert_frame_equal(
            feed.frame, loaded.frames["nyc"][feed_name], check_freq=False
        )
    assert loaded.plots["nyc"] == {
        name: plot.data for name, plot in location.plots.items()
    }


@pytest.mark.asyncio
async def test_load_current_rejects_objects_that_differ_from_the_manifest() -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    loaded = await load_current(store)
    assert isinstance(loaded, LoadedSnapshot)
    plot_key = loaded.manifest.locations["nyc"].plots[PlotName.LIVE_TEMPS].key

    objects._objects[plot_key] = b"<svg>tampered</svg>"
    with pytest.raises(ValueError, match="bytes, manifest says"):
        await load_current(store)

    objects._objects[plot_key] = b"<svg>livX</svg>"
    with pytest.raises(ValueError, match="does not match its key"):
        await load_current(store)

    del objects._objects[plot_key]
    with pytest.raises(ValueError, match="missing"):
        await load_current(store)


# =============================================================================
# Carry-forward of failed feeds and the per-feed freshness event
# =============================================================================


def _freshness(caplog: pytest.LogCaptureFixture) -> dict[str, logging.LogRecord]:
    """The run's freshness events keyed by feed name."""
    return {record.feed: record for record in _freshness_events(caplog)}


@pytest.mark.asyncio
async def test_failed_feed_carries_the_base_entry_forward(caplog) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await store.read_manifest(manifest_key(first.generation_id))
    assert isinstance(base, Manifest)
    before = dict(objects._objects)

    failing = sample_snapshot(
        failures={
            FeedName.LIVE_TEMPS: feed_failure(
                FeedName.LIVE_TEMPS, consecutive_failures=2, last_error="boom"
            )
        }
    )
    with caplog.at_level(logging.INFO):
        result = await publish(store, failing, run_id="run-2", now=LATER)

    # A carried-forward entry changes the manifest without writing any object.
    assert result.outcome == "success"
    assert result.objects_written == 0
    assert result.objects_reused == SAMPLE_OBJECT_COUNT - 2
    assert set(objects._objects) - set(before) == {manifest_key(result.generation_id)}
    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    base_feed = base.locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    carried = manifest.locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    # The fetched base entry becomes a failing one with this run's failure.
    assert isinstance(base_feed, FetchedFeedObject)
    assert carried == FailingFeedObject(
        **base_feed.model_dump(exclude={"state", "next_fetch_after"}),
        consecutive_failures=2,
        last_error="boom",
        next_fetch_after=RETRY_AT,
    )
    assert carried.key == base_feed.key
    assert carried.size_bytes == base_feed.size_bytes
    assert carried.fetch_timestamp == FETCHED_AT
    assert carried.record_count == base_feed.record_count
    # The plot drawn from the failed feed comes along unchanged.
    assert manifest.locations["nyc"].plots == base.locations["nyc"].plots

    loaded = await load_current(store)
    assert isinstance(loaded, LoadedSnapshot)
    pd.testing.assert_frame_equal(
        loaded.frames["nyc"][FeedName.LIVE_TEMPS],
        sample_snapshot().locations["nyc"].feeds[FeedName.LIVE_TEMPS].frame,
        check_freq=False,
    )

    events = _freshness(caplog)
    assert set(events) == {name.value for name in FeedName}
    live = events[FeedName.LIVE_TEMPS]
    # The carried frame is months older than the feed's ten-minute interval
    # plus the health buffer, so the verdict is stale.
    assert live.outcome == "stale"
    assert live.levelno == logging.WARNING
    assert live.age_seconds == int((LATER - FETCHED_AT).total_seconds())
    assert live.location == "nyc"
    assert f"(age {live.age_seconds}s)" in live.getMessage()
    tides = events[FeedName.TIDES]
    assert tides.outcome == "success"
    assert tides.levelno == logging.INFO
    assert tides.age_seconds == int((LATER - FETCHED_AT).total_seconds())


@pytest.mark.asyncio
async def test_the_carried_entry_takes_the_feeds_own_failure_count() -> None:
    """The count is authoritative: restored from the base, advanced by the run."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    await publish(
        store,
        sample_snapshot(
            failures={
                FeedName.LIVE_TEMPS: feed_failure(
                    FeedName.LIVE_TEMPS, consecutive_failures=2
                )
            }
        ),
        run_id="run-2",
        now=LATER,
    )

    result = await publish(
        store,
        sample_snapshot(
            failures={
                FeedName.LIVE_TEMPS: feed_failure(
                    FeedName.LIVE_TEMPS,
                    consecutive_failures=3,
                    last_error="still failing",
                    next_fetch_after=None,
                )
            }
        ),
        run_id="run-3",
        now=LATER + datetime.timedelta(hours=1),
    )

    assert result.outcome == "success"
    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    carried = manifest.locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    assert isinstance(carried, FailingFeedObject)
    assert carried.consecutive_failures == 3
    assert carried.last_error == "still failing"
    assert carried.next_fetch_after is None
    assert carried.fetch_timestamp == FETCHED_AT


@pytest.mark.asyncio
async def test_a_restored_failure_that_was_not_due_reproduces_the_base() -> None:
    """A failing feed the run did not attempt reports the base's own state."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    failure = {
        FeedName.LIVE_TEMPS: feed_failure(FeedName.LIVE_TEMPS, consecutive_failures=2)
    }
    first = await publish(
        store, sample_snapshot(failures=failure), run_id="run-2", now=LATER
    )

    result = await publish(
        store,
        sample_snapshot(failures=failure),
        run_id="run-3",
        now=LATER + datetime.timedelta(minutes=10),
    )

    assert first.outcome == "success"
    assert result.outcome == "unchanged"


@pytest.mark.asyncio
async def test_nothing_is_carried_when_the_base_lacks_the_feed(caplog) -> None:
    store = SnapshotStore(MemoryObjectStore())
    failure = {FeedName.LIVE_TEMPS: feed_failure(FeedName.LIVE_TEMPS)}
    first = await publish(
        store, sample_snapshot(failures=failure), run_id="run-1", now=NOW
    )

    with caplog.at_level(logging.INFO):
        result = await publish(
            store, sample_snapshot(failures=failure), run_id="run-2", now=LATER
        )

    assert first.outcome == "success"
    assert result.outcome == "unchanged"
    manifest = await store.read_manifest(manifest_key(first.generation_id))
    assert isinstance(manifest, Manifest)
    assert FeedName.LIVE_TEMPS not in manifest.locations["nyc"].feeds
    assert PlotName.LIVE_TEMPS not in manifest.locations["nyc"].plots
    live = _freshness(caplog)[FeedName.LIVE_TEMPS]
    assert live.outcome == "absent"
    assert live.levelno == logging.WARNING
    assert not hasattr(live, "age_seconds")


@pytest.mark.asyncio
async def test_nothing_is_carried_when_the_source_identity_differs() -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    result = await publish(
        store,
        sample_snapshot(
            failures={
                FeedName.LIVE_TEMPS: feed_failure(
                    FeedName.LIVE_TEMPS, source_identity="coops:live_temps:9999999"
                )
            }
        ),
        run_id="run-2",
        now=LATER,
    )

    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    assert FeedName.LIVE_TEMPS not in manifest.locations["nyc"].feeds


@pytest.mark.asyncio
async def test_feeds_and_locations_no_longer_configured_are_dropped() -> None:
    store = SnapshotStore(MemoryObjectStore())
    base_location = sample_snapshot().locations["nyc"]
    await publish(
        store,
        Snapshot(locations={"nyc": base_location, "obs": base_location}),
        run_id="run-1",
        now=NOW,
    )

    # The location keeps only two feeds, and the other location is gone.
    reduced = dataclasses.replace(
        base_location,
        feeds={
            name: feed
            for name, feed in base_location.feeds.items()
            if name in {FeedName.TIDES, FeedName.CURRENTS}
        },
        plots={},
    )
    result = await publish(
        store, Snapshot(locations={"nyc": reduced}), run_id="run-2", now=LATER
    )

    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    assert set(manifest.locations) == {"nyc"}
    assert set(manifest.locations["nyc"].feeds) == {FeedName.TIDES, FeedName.CURRENTS}
    # Every base plot was drawn from a feed that is no longer published, and a
    # plot never outlives its feed.
    assert manifest.locations["nyc"].plots == {}


@pytest.mark.asyncio
async def test_a_plot_this_run_did_not_produce_is_copied_from_the_base() -> None:
    store = SnapshotStore(MemoryObjectStore())
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await store.read_manifest(manifest_key(first.generation_id))
    assert isinstance(base, Manifest)

    # Every feed refreshed, but one plot did not complete in time.
    refetched = FETCHED_AT + datetime.timedelta(minutes=10)
    location = sample_snapshot(live_fetch_timestamp=refetched).locations["nyc"]
    incomplete = dataclasses.replace(
        location,
        plots={
            name: plot
            for name, plot in location.plots.items()
            if name is not PlotName.LIVE_TEMPS
        },
    )
    result = await publish(
        store, Snapshot(locations={"nyc": incomplete}), run_id="run-2", now=LATER
    )

    assert result.outcome == "success"
    assert result.objects_written == 0
    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    # The feed the plot was drawn from is still published, so the plot is too.
    assert set(manifest.locations["nyc"].plots) == set(PlotName)
    carried = manifest.locations["nyc"].plots[PlotName.LIVE_TEMPS]
    assert carried == base.locations["nyc"].plots[PlotName.LIVE_TEMPS]
    # The copied plot states the feed state it shows, which is now behind the
    # feed's own refreshed fetch timestamp.
    assert carried.feed_fetch_timestamp == FETCHED_AT
    assert manifest.locations["nyc"].feeds[FeedName.LIVE_TEMPS].fetch_timestamp == (
        refetched
    )


@pytest.mark.asyncio
async def test_a_plot_is_carried_only_while_its_feed_is_published() -> None:
    store = SnapshotStore(MemoryObjectStore())
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await store.read_manifest(manifest_key(first.generation_id))
    assert isinstance(base, Manifest)

    # live_temps fails and is carried forward, so its plot comes with it;
    # historic_temps is no longer configured, so both of its plots are dropped.
    failing = sample_snapshot(
        failures={FeedName.LIVE_TEMPS: feed_failure(FeedName.LIVE_TEMPS)}
    )
    location = failing.locations["nyc"]
    deconfigured = dataclasses.replace(
        location,
        feeds={
            name: feed
            for name, feed in location.feeds.items()
            if name is not FeedName.HISTORIC_TEMPS
        },
        plots={},
    )
    result = await publish(
        store, Snapshot(locations={"nyc": deconfigured}), run_id="run-2", now=LATER
    )

    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    assert set(manifest.locations["nyc"].feeds) == {
        FeedName.LIVE_TEMPS,
        FeedName.TIDES,
        FeedName.CURRENTS,
    }
    assert set(manifest.locations["nyc"].plots) == {PlotName.LIVE_TEMPS}
    assert (
        manifest.locations["nyc"].plots[PlotName.LIVE_TEMPS]
        == base.locations["nyc"].plots[PlotName.LIVE_TEMPS]
    )


@pytest.mark.asyncio
async def test_a_location_whose_feeds_all_failed_without_a_base_publishes_nothing(
    caplog,
) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    failures = {name: feed_failure(name) for name in FeedName}

    with caplog.at_level(logging.INFO):
        result = await publish(
            store, sample_snapshot(failures=failures), run_id="run-1", now=NOW
        )

    assert result.outcome == "skipped"
    assert result.objects_written == 0
    assert objects._objects == {}
    assert _publish_events(caplog) == []
    events = _freshness(caplog)
    assert {record.outcome for record in events.values()} == {"absent"}
    assert set(events) == {name.value for name in FeedName}


# =============================================================================
# Feeds the run held because they were not due
# =============================================================================


@pytest.mark.asyncio
async def test_held_feed_keeps_its_base_entry_and_plots_exactly(caplog) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await store.read_manifest(manifest_key(first.generation_id))
    assert isinstance(base, Manifest)

    # live_temps was not due this run; every other feed refetched.
    held = sample_snapshot(holds={FeedName.LIVE_TEMPS: feed_hold(FeedName.LIVE_TEMPS)})
    with caplog.at_level(logging.INFO):
        result = await publish(store, held, run_id="run-2", now=LATER)

    # Nothing about the held feed changed, so the generation is identical.
    assert result.outcome == "unchanged"
    manifest = await store.read_manifest(manifest_key(first.generation_id))
    assert isinstance(manifest, Manifest)
    assert (
        manifest.locations["nyc"].feeds[FeedName.LIVE_TEMPS]
        == (base.locations["nyc"].feeds[FeedName.LIVE_TEMPS])
    )
    assert manifest.locations["nyc"].plots == base.locations["nyc"].plots

    events = _freshness(caplog)
    live = events[FeedName.LIVE_TEMPS]
    assert live.outcome == "held"
    assert live.levelno == logging.INFO
    assert live.age_seconds == int((LATER - FETCHED_AT).total_seconds())
    assert events[FeedName.TIDES].outcome == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held_after", "outcome"),
    [
        (datetime.timedelta(minutes=2), "carried"),
        (datetime.timedelta(hours=2), "stale"),
    ],
)
async def test_a_held_feed_with_a_failing_entry_is_carried_not_held(
    caplog, held_after: datetime.timedelta, outcome: str
) -> None:
    """Between ladder retries a failing feed reads as failing, not current.

    The run holds it, a restored failing feed whose retry is not due, so its
    failing base entry is carried unchanged; its freshness follows the carried
    rule by the served frame's age. A held feed with a fetched entry stays
    `held`.
    """
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store, sample_snapshot(live_fetch_timestamp=NOW), run_id="run-1", now=NOW
    )
    failed = sample_snapshot(
        failures={FeedName.LIVE_TEMPS: feed_failure(FeedName.LIVE_TEMPS)}
    )
    await publish(
        store, failed, run_id="run-2", now=NOW + datetime.timedelta(minutes=1)
    )

    holds = {name: feed_hold(name) for name in (FeedName.LIVE_TEMPS, FeedName.TIDES)}
    with caplog.at_level(logging.INFO):
        await publish(
            store, sample_snapshot(holds=holds), run_id="run-3", now=NOW + held_after
        )

    events = _freshness(caplog)
    live = events[FeedName.LIVE_TEMPS]
    assert live.outcome == outcome
    assert live.levelno == logging.WARNING
    assert live.age_seconds == int(held_after.total_seconds())
    assert events[FeedName.TIDES].outcome == "held"
    assert events[FeedName.TIDES].levelno == logging.INFO


@pytest.mark.asyncio
async def test_a_run_that_holds_every_feed_publishes_nothing(caplog) -> None:
    """The `unchanged` outcome becomes reachable once no feed is due."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    before = dict(objects._objects)

    holds = {name: feed_hold(name) for name in FeedName}
    with caplog.at_level(logging.INFO):
        result = await publish(
            store, sample_snapshot(holds=holds), run_id="run-2", now=LATER
        )

    assert result.outcome == "unchanged"
    assert result.objects_written == 0
    assert objects._objects == before
    events = _freshness(caplog)
    assert {record.outcome for record in events.values()} == {"held"}
    assert all(record.levelno == logging.INFO for record in events.values())


@pytest.mark.asyncio
async def test_a_held_feed_the_base_never_published_is_absent(caplog) -> None:
    store = SnapshotStore(MemoryObjectStore())
    hold = {FeedName.LIVE_TEMPS: feed_hold(FeedName.LIVE_TEMPS)}
    await publish(store, sample_snapshot(holds=hold), run_id="run-1", now=NOW)

    with caplog.at_level(logging.INFO):
        result = await publish(
            store, sample_snapshot(holds=hold), run_id="run-2", now=LATER
        )

    # Nothing can be carried for it, so the second run has nothing new to say.
    assert result.outcome == "unchanged"
    assert await store.read_manifest(manifest_key(result.generation_id)) is None
    live = _freshness(caplog)[FeedName.LIVE_TEMPS]
    assert live.outcome == "absent"
    assert live.levelno == logging.WARNING
    assert not hasattr(live, "age_seconds")


@pytest.mark.asyncio
async def test_a_held_feed_whose_source_identity_differs_is_not_carried() -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    result = await publish(
        store,
        sample_snapshot(
            holds={
                FeedName.LIVE_TEMPS: feed_hold(
                    FeedName.LIVE_TEMPS, source_identity="coops:live_temps:9999999"
                )
            }
        ),
        run_id="run-2",
        now=LATER,
    )

    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    assert FeedName.LIVE_TEMPS not in manifest.locations["nyc"].feeds
    assert PlotName.LIVE_TEMPS not in manifest.locations["nyc"].plots


@pytest.mark.asyncio
async def test_carried_feed_within_its_interval_is_carried_not_stale(caplog) -> None:
    """A failed fetch soon after the last good one is carried, not yet stale."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    failing = sample_snapshot(
        failures={
            FeedName.LIVE_TEMPS: feed_failure(
                FeedName.LIVE_TEMPS, consecutive_failures=1, last_error="boom"
            )
        }
    )
    # Ten minutes after the frame was fetched: inside the live feed's
    # 600-second interval plus the fifteen-minute health buffer.
    soon = FETCHED_AT + datetime.timedelta(minutes=10)
    with caplog.at_level(logging.INFO):
        await publish(store, failing, run_id="run-2", now=soon)

    live = _freshness(caplog)[FeedName.LIVE_TEMPS]
    assert live.outcome == "carried"
    assert live.levelno == logging.WARNING
    assert live.age_seconds == 600


@pytest.mark.asyncio
async def test_a_superseded_current_generation_is_no_base(caplog) -> None:
    """The schema cutover carries nothing forward from an older version."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    superseded_key = manifest_key("gen-v1")
    await objects.compare_and_swap(
        superseded_key,
        expected_version=None,
        data=schema_v1_manifest("gen-v1", NOW, ["published/objects/sha256-0.parquet"]),
    )
    await store.promote(
        CurrentPointer(manifest_key=superseded_key, generation_id="gen-v1"), None
    )
    assert isinstance(await load_current(store), SupersededManifest)

    snapshot = sample_snapshot(
        failures={FeedName.LIVE_TEMPS: feed_failure(FeedName.LIVE_TEMPS)}
    )
    with caplog.at_level(logging.INFO):
        result = await publish(store, snapshot, run_id="run-2", now=LATER)

    assert result.outcome == "success"
    manifest = await store.read_manifest(manifest_key(result.generation_id))
    assert isinstance(manifest, Manifest)
    assert manifest.previous_generation_id == "gen-v1"
    # The failed feed has no base entry to carry, so it is absent.
    assert FeedName.LIVE_TEMPS not in manifest.locations["nyc"].feeds
    assert any(
        record.levelno == logging.WARNING
        and "superseded schema version 1" in record.getMessage()
        for record in caplog.records
    )


# =============================================================================
# Carried objects are checked at publish
# =============================================================================


async def _base_manifest(store: SnapshotStore) -> Manifest:
    current = await store.read_current()
    assert current is not None
    manifest = await store.read_manifest(current[0].manifest_key)
    assert isinstance(manifest, Manifest)
    return manifest


@pytest.mark.asyncio
async def test_a_carried_object_that_exists_is_carried_unchanged() -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await _base_manifest(store)
    held = sample_snapshot(holds={FeedName.LIVE_TEMPS: feed_hold(FeedName.LIVE_TEMPS)})
    checked: list[str] = []
    original = SnapshotStore.object_exists

    async def recording(self: SnapshotStore, key: str) -> bool:
        checked.append(key)
        return await original(self, key)

    with patch.object(SnapshotStore, "object_exists", recording):
        result = await publish(store, held, run_id="run-2", now=LATER)

    assert result.outcome == "unchanged"
    # Assembly checks what the run carries, the held feed and its plot, first;
    # the unchanged path then checks the run's own objects. Each key once.
    base_location = base.locations["nyc"]
    carried = [
        base_location.feeds[FeedName.LIVE_TEMPS].key,
        base_location.plots[PlotName.LIVE_TEMPS].key,
    ]
    assert sorted(checked[:2]) == sorted(carried)
    referenced = {
        entry.key
        for entry in (*base_location.feeds.values(), *base_location.plots.values())
    }
    assert sorted(checked) == sorted(referenced)


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [True, False], ids=["held", "failed"])
async def test_a_missing_carried_object_means_the_feed_has_no_base(
    caplog: pytest.LogCaptureFixture, held: bool
) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await _base_manifest(store)
    missing_key = base.locations["nyc"].feeds[FeedName.LIVE_TEMPS].key
    await objects.delete(missing_key)

    snapshot = (
        sample_snapshot(holds={FeedName.LIVE_TEMPS: feed_hold(FeedName.LIVE_TEMPS)})
        if held
        else sample_snapshot(
            failures={FeedName.LIVE_TEMPS: feed_failure(FeedName.LIVE_TEMPS)}
        )
    )
    with caplog.at_level(logging.INFO):
        result = await publish(store, snapshot, run_id="run-2", now=LATER)

    # Published as with no prior generation for the feed: absent, and its plot
    # with it, while every other entry is unchanged.
    assert result.outcome == "success"
    manifest = await _base_manifest(store)
    location = manifest.locations["nyc"]
    assert FeedName.LIVE_TEMPS not in location.feeds
    assert PlotName.LIVE_TEMPS not in location.plots
    for feed_name in (FeedName.TIDES, FeedName.CURRENTS, FeedName.HISTORIC_TEMPS):
        assert location.feeds[feed_name] == base.locations["nyc"].feeds[feed_name]
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and missing_key in record.getMessage()
    ]
    assert len(warnings) == 1
    assert warnings[0].feed == FeedName.LIVE_TEMPS
    assert _freshness(caplog)[FeedName.LIVE_TEMPS].outcome == "absent"
    # The generation loads, which the bad key would have prevented.
    assert isinstance(await load_current(store), LoadedSnapshot)


@pytest.mark.asyncio
async def test_a_missing_carried_plot_is_not_carried(
    caplog: pytest.LogCaptureFixture,
) -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await _base_manifest(store)
    missing_key = base.locations["nyc"].plots[PlotName.LIVE_TEMPS].key
    await objects.delete(missing_key)
    held = sample_snapshot(holds={FeedName.LIVE_TEMPS: feed_hold(FeedName.LIVE_TEMPS)})

    with caplog.at_level(logging.WARNING):
        result = await publish(store, held, run_id="run-2", now=LATER)

    assert result.outcome == "success"
    location = (await _base_manifest(store)).locations["nyc"]
    assert (
        location.feeds[FeedName.LIVE_TEMPS]
        == (base.locations["nyc"].feeds[FeedName.LIVE_TEMPS])
    )
    assert PlotName.LIVE_TEMPS not in location.plots
    assert any(missing_key in record.getMessage() for record in caplog.records)
    assert isinstance(await load_current(store), LoadedSnapshot)


def _repair_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.getMessage().startswith("[snapshot] Current generation")
        and "missing object" in record.getMessage()
    ]


@pytest.mark.asyncio
async def test_an_own_object_missing_on_the_unchanged_path_is_republished(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Identical content does not leave a current generation naming a lost object."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await _base_manifest(store)
    missing_key = base.locations["nyc"].feeds[FeedName.TIDES].key
    await objects.delete(missing_key)
    with pytest.raises(ValueError, match="Snapshot object missing"):
        await load_current(store)

    with caplog.at_level(logging.INFO):
        result = await publish(store, sample_snapshot(), run_id="run-2", now=LATER)

    assert result.outcome == "success"
    assert result.objects_written == 1
    assert result.objects_reused == SAMPLE_OBJECT_COUNT - 1
    manifest = await _base_manifest(store)
    assert manifest.generation_id == result.generation_id
    assert manifest.previous_generation_id == first.generation_id
    assert manifest.locations == base.locations
    assert manifest.locations["nyc"].feeds[FeedName.TIDES].key == missing_key
    assert await store.object_exists(missing_key)
    loaded = await load_current(store)
    assert isinstance(loaded, LoadedSnapshot)
    assert loaded.pointer.generation_id == result.generation_id
    repairs = _repair_warnings(caplog)
    assert len(repairs) == 1
    assert repairs[0].levelno == logging.WARNING
    assert missing_key in repairs[0].getMessage()
    assert not hasattr(repairs[0], "operation")
    assert first.generation_id in repairs[0].getMessage()
    events = _publish_events(caplog)
    assert len(events) == 1
    _assert_event(events[0], result, "run-2", logging.INFO)


@pytest.mark.asyncio
async def test_nothing_missing_on_the_unchanged_path_logs_no_repair(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    before = {listed.key: listed for listed in await store.list_objects()}
    manifests = await store.list_manifests()

    with caplog.at_level(logging.INFO):
        result = await publish(store, sample_snapshot(), run_id="run-2", now=LATER)

    assert result.outcome == "unchanged"
    # No write and no touch: every object's token is the one it had.
    after = {listed.key: listed for listed in await store.list_objects()}
    assert after == before
    assert await store.list_manifests() == manifests
    assert _repair_warnings(caplog) == []


@pytest.mark.asyncio
async def test_a_lost_carried_object_stays_absent_until_its_feed_fetches(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A carried object cannot be recreated; its feed returns on its next fetch."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await _base_manifest(store)
    missing_key = base.locations["nyc"].feeds[FeedName.LIVE_TEMPS].key
    await objects.delete(missing_key)
    failing = sample_snapshot(
        failures={FeedName.LIVE_TEMPS: feed_failure(FeedName.LIVE_TEMPS)}
    )

    # The upstream is down: the feed is dropped, and stays absent while it is.
    # The first run drops the feed; the second finds nothing to change.
    for run, now, outcome in (
        ("run-2", LATER, "success"),
        ("run-3", LATER + datetime.timedelta(hours=1), "unchanged"),
    ):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            result = await publish(store, failing, run_id=run, now=now)
        assert result.outcome == outcome
        location = (await _base_manifest(store)).locations["nyc"]
        assert FeedName.LIVE_TEMPS not in location.feeds
        assert _freshness(caplog)[FeedName.LIVE_TEMPS].outcome == "absent"
        assert isinstance(await load_current(store), LoadedSnapshot)

    # The next successful fetch writes the object and publishes the feed.
    result = await publish(
        store,
        sample_snapshot(),
        run_id="run-4",
        now=LATER + datetime.timedelta(hours=2),
    )
    assert result.outcome == "success"
    location = (await _base_manifest(store)).locations["nyc"]
    assert location.feeds[FeedName.LIVE_TEMPS].key == missing_key
    assert await store.object_exists(missing_key)
    assert isinstance(await load_current(store), LoadedSnapshot)


@pytest.mark.asyncio
async def test_a_store_error_checking_an_own_object_fails_the_publish(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """On the unchanged path the check fails the publish as other store errors do."""
    store = SnapshotStore(MemoryObjectStore())
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    async def broken(self: SnapshotStore, key: str) -> bool:
        raise RuntimeError("bucket offline")

    with (
        patch.object(SnapshotStore, "object_exists", broken),
        caplog.at_level(logging.INFO),
        pytest.raises(RuntimeError, match="bucket offline"),
    ):
        await publish(store, sample_snapshot(), run_id="run-2", now=LATER)

    events = _publish_events(caplog)
    assert [event.outcome for event in events] == ["failed"]
    assert events[0].levelno == logging.ERROR
    current = await store.read_current()
    assert current is not None
    assert current[0].generation_id == first.generation_id


@pytest.mark.asyncio
async def test_a_store_error_checking_a_carried_object_propagates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SnapshotStore(MemoryObjectStore())
    first = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    held = sample_snapshot(holds={FeedName.LIVE_TEMPS: feed_hold(FeedName.LIVE_TEMPS)})

    async def broken(self: SnapshotStore, key: str) -> bool:
        raise RuntimeError("bucket offline")

    with (
        patch.object(SnapshotStore, "object_exists", broken),
        caplog.at_level(logging.INFO),
        pytest.raises(RuntimeError, match="bucket offline"),
    ):
        await publish(store, held, run_id="run-2", now=LATER)

    events = _publish_events(caplog)
    assert [event.outcome for event in events] == ["failed"]
    assert events[0].levelno == logging.ERROR
    current = await store.read_current()
    assert current is not None
    assert current[0].generation_id == first.generation_id


# =============================================================================
# A late run never regresses a feed
# =============================================================================

NEWER_FETCH = FETCHED_AT + datetime.timedelta(minutes=10)


@pytest.mark.asyncio
async def test_a_newer_base_entry_is_kept_over_an_older_fetch() -> None:
    """A run that overtook this one published a later fetch; it stays."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store,
        sample_snapshot(live_offset=1.0, live_fetch_timestamp=NEWER_FETCH),
        run_id="run-2",
        now=NOW,
    )
    base = await _base_manifest(store)

    result = await publish(store, sample_snapshot(), run_id="run-1", now=LATER)

    assert result.outcome == "unchanged"
    location = (await _base_manifest(store)).locations["nyc"]
    assert location == base.locations["nyc"]
    assert location.feeds[FeedName.LIVE_TEMPS].fetch_timestamp == NEWER_FETCH
    assert location.plots[PlotName.LIVE_TEMPS].feed_fetch_timestamp == NEWER_FETCH


@pytest.mark.asyncio
async def test_a_newer_own_fetch_replaces_the_base_entry() -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    result = await publish(
        store,
        sample_snapshot(live_offset=1.0, live_fetch_timestamp=NEWER_FETCH),
        run_id="run-2",
        now=LATER,
    )

    assert result.outcome == "success"
    location = (await _base_manifest(store)).locations["nyc"]
    assert location.feeds[FeedName.LIVE_TEMPS].fetch_timestamp == NEWER_FETCH
    assert location.plots[PlotName.LIVE_TEMPS].feed_fetch_timestamp == NEWER_FETCH


@pytest.mark.asyncio
async def test_an_equal_fetch_timestamp_publishes_the_own_entry() -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = await _base_manifest(store)

    result = await publish(
        store, sample_snapshot(live_offset=1.0), run_id="run-2", now=LATER
    )

    assert result.outcome == "success"
    live = (await _base_manifest(store)).locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    assert live.fetch_timestamp == FETCHED_AT
    assert live.key != base.locations["nyc"].feeds[FeedName.LIVE_TEMPS].key


@pytest.mark.asyncio
async def test_a_failure_never_displaces_a_newer_fetched_base_entry() -> None:
    """The overtaking run fetched after this run failed, so its entry stands."""
    store = SnapshotStore(MemoryObjectStore())
    failed_at = FETCHED_AT + datetime.timedelta(minutes=5)
    await publish(
        store,
        sample_snapshot(live_fetch_timestamp=NEWER_FETCH),
        run_id="run-2",
        now=NOW,
    )
    base = await _base_manifest(store)

    result = await publish(
        store,
        sample_snapshot(
            failures={
                FeedName.LIVE_TEMPS: feed_failure(
                    FeedName.LIVE_TEMPS, failed_at=failed_at
                )
            }
        ),
        run_id="run-1",
        now=LATER,
    )

    assert result.outcome == "unchanged"
    location = (await _base_manifest(store)).locations["nyc"]
    assert isinstance(location.feeds[FeedName.LIVE_TEMPS], FetchedFeedObject)
    assert location == base.locations["nyc"]


@pytest.mark.asyncio
async def test_a_failure_later_than_the_base_fetch_marks_it_failing() -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store,
        sample_snapshot(live_fetch_timestamp=NEWER_FETCH),
        run_id="run-1",
        now=NOW,
    )

    await publish(
        store,
        sample_snapshot(
            failures={
                FeedName.LIVE_TEMPS: feed_failure(
                    FeedName.LIVE_TEMPS,
                    failed_at=NEWER_FETCH + datetime.timedelta(minutes=10),
                )
            }
        ),
        run_id="run-2",
        now=LATER,
    )

    live = (await _base_manifest(store)).locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    assert isinstance(live, FailingFeedObject)
    assert live.fetch_timestamp == NEWER_FETCH


def _with_failing_live_frame(
    snapshot: Snapshot,
    *,
    consecutive_failures: int,
    next_fetch_after: datetime.datetime,
) -> Snapshot:
    """The snapshot with live_temps failing over the frame it fetched earlier."""
    location = snapshot.locations["nyc"]
    live = location.feeds[FeedName.LIVE_TEMPS]
    metadata = FailingFeedMetadata(
        **live.metadata.model_dump(exclude={"state", "next_fetch_after"}),
        next_fetch_after=next_fetch_after,
        consecutive_failures=consecutive_failures,
        last_error=f"failure {consecutive_failures}",
    )
    return Snapshot(
        locations={
            "nyc": dataclasses.replace(
                location,
                feeds={
                    **location.feeds,
                    FeedName.LIVE_TEMPS: dataclasses.replace(live, metadata=metadata),
                },
            )
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("own_failures", "own_retry", "base_kept"),
    [
        (1, RETRY_AT - datetime.timedelta(minutes=5), True),
        (2, RETRY_AT - datetime.timedelta(minutes=5), True),
        (2, RETRY_AT, False),
        (2, RETRY_AT + datetime.timedelta(minutes=5), False),
        (3, RETRY_AT - datetime.timedelta(minutes=5), False),
    ],
    ids=[
        "lower-count",
        "equal-count-earlier-retry",
        "equal-count-equal-retry",
        "equal-count-later-retry",
        "higher-count",
    ],
)
async def test_a_failure_keeps_a_failing_base_entry_with_a_later_failure(
    own_failures: int, own_retry: datetime.datetime, base_kept: bool
) -> None:
    """A late run's failure never drops a rung a newer publisher climbed."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-0", now=NOW)
    await publish(
        store,
        sample_snapshot(
            failures={
                FeedName.LIVE_TEMPS: feed_failure(
                    FeedName.LIVE_TEMPS,
                    consecutive_failures=2,
                    last_error="newer",
                    next_fetch_after=RETRY_AT,
                )
            }
        ),
        run_id="run-2",
        now=NOW + datetime.timedelta(minutes=10),
    )
    base = await _base_manifest(store)

    await publish(
        store,
        sample_snapshot(
            failures={
                FeedName.LIVE_TEMPS: feed_failure(
                    FeedName.LIVE_TEMPS,
                    consecutive_failures=own_failures,
                    last_error="late",
                    next_fetch_after=own_retry,
                )
            }
        ),
        run_id="run-1",
        now=LATER,
    )

    live = (await _base_manifest(store)).locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    assert isinstance(live, FailingFeedObject)
    if base_kept:
        assert live == base.locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    else:
        assert (live.consecutive_failures, live.last_error, live.next_fetch_after) == (
            own_failures,
            "late",
            own_retry,
        )


@pytest.mark.asyncio
async def test_an_equal_fetch_keeps_a_failing_base_with_a_higher_count() -> None:
    """On a tie, a failing base entry ahead on the ladder beats the run's own."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store,
        _with_failing_live_frame(
            sample_snapshot(), consecutive_failures=2, next_fetch_after=RETRY_AT
        ),
        run_id="run-2",
        now=NOW,
    )
    base = await _base_manifest(store)

    result = await publish(
        store,
        _with_failing_live_frame(
            sample_snapshot(),
            consecutive_failures=1,
            next_fetch_after=RETRY_AT - datetime.timedelta(minutes=5),
        ),
        run_id="run-1",
        now=LATER,
    )

    assert result.outcome == "unchanged"
    assert (await _base_manifest(store)).locations == base.locations


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("age", "outcome", "level"),
    [
        (datetime.timedelta(minutes=1), "held", logging.INFO),
        (datetime.timedelta(hours=2), "stale", logging.WARNING),
    ],
)
async def test_a_failed_feed_kept_on_a_newer_fetch_reports_that_entry(
    caplog: pytest.LogCaptureFixture,
    age: datetime.timedelta,
    outcome: str,
    level: int,
) -> None:
    """Freshness follows the entry published: a current fetched one is held."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store,
        sample_snapshot(live_fetch_timestamp=NEWER_FETCH),
        run_id="run-2",
        now=NOW,
    )

    with caplog.at_level(logging.INFO):
        await publish(
            store,
            sample_snapshot(
                failures={
                    FeedName.LIVE_TEMPS: feed_failure(
                        FeedName.LIVE_TEMPS,
                        failed_at=NEWER_FETCH - datetime.timedelta(minutes=5),
                    )
                }
            ),
            run_id="run-1",
            now=NEWER_FETCH + age,
        )

    live = _freshness(caplog)[FeedName.LIVE_TEMPS]
    assert live.outcome == outcome
    assert live.levelno == level


@pytest.mark.asyncio
async def test_objects_that_lose_to_a_newer_base_are_not_written() -> None:
    """A late run stores only what its manifest references, and counts only that."""
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    await publish(
        store,
        sample_snapshot(live_offset=1.0, live_fetch_timestamp=NEWER_FETCH),
        run_id="run-2",
        now=NOW,
    )
    before = set(objects._objects)

    # The late run's live frame loses to the newer one; a tides failure makes
    # the manifest change, so the write path runs.
    result = await publish(
        store,
        sample_snapshot(failures={FeedName.TIDES: feed_failure(FeedName.TIDES)}),
        run_id="run-1",
        now=LATER,
    )

    assert result.outcome == "success"
    assert set(objects._objects) - before == {manifest_key(result.generation_id)}
    assert result.objects_written == 0
    # Every feed and plot object but the losing live frame and the failed
    # tides frame, all already stored.
    assert result.objects_reused == SAMPLE_OBJECT_COUNT - 2
    assert result.bytes_written == len(
        objects._objects[manifest_key(result.generation_id)]
    )


@pytest.mark.asyncio
async def test_carried_objects_are_checked_concurrently() -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(store, sample_snapshot(), run_id="run-1", now=NOW)
    base = (await _base_manifest(store)).locations["nyc"]
    in_flight: set[str] = set()
    overlaps: list[frozenset[str]] = []

    async def slow(self: SnapshotStore, key: str) -> bool:
        in_flight.add(key)
        overlaps.append(frozenset(in_flight))
        await asyncio.sleep(0.01)
        in_flight.discard(key)
        return True

    held = sample_snapshot(holds={FeedName.LIVE_TEMPS: feed_hold(FeedName.LIVE_TEMPS)})
    with patch.object(SnapshotStore, "object_exists", slow):
        await publish(store, held, run_id="run-2", now=LATER)

    # The held feed's frame and its plot are checked at once.
    carried = {
        base.feeds[FeedName.LIVE_TEMPS].key,
        base.plots[PlotName.LIVE_TEMPS].key,
    }
    assert carried in overlaps


@pytest.mark.asyncio
async def test_objects_are_written_concurrently_before_the_manifest() -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    in_flight = 0
    peak = 0
    original = SnapshotStore.write_object

    async def slow(self: SnapshotStore, key: str, data: bytes) -> bool:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return await original(self, key, data)

    async def manifest_after_objects(self: SnapshotStore, manifest: Manifest):
        assert in_flight == 0
        return await original_manifest(self, manifest)

    original_manifest = SnapshotStore.write_manifest
    with (
        patch.object(SnapshotStore, "write_object", slow),
        patch.object(SnapshotStore, "write_manifest", manifest_after_objects),
    ):
        result = await publish(store, sample_snapshot(), run_id="run-1", now=NOW)

    assert result.objects_written == SAMPLE_OBJECT_COUNT
    # The writes overlap.
    assert peak > 1


@pytest.mark.asyncio
async def test_an_equal_fetch_publishes_the_own_fetched_entry_over_a_failing_base() -> (
    None
):
    """This run's success is the more recent observation of the same frame."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store,
        _with_failing_live_frame(
            sample_snapshot(), consecutive_failures=2, next_fetch_after=RETRY_AT
        ),
        run_id="run-2",
        now=NOW,
    )

    result = await publish(store, sample_snapshot(), run_id="run-1", now=LATER)

    assert result.outcome == "success"
    live = (await _base_manifest(store)).locations["nyc"].feeds[FeedName.LIVE_TEMPS]
    assert isinstance(live, FetchedFeedObject)
    assert live.fetch_timestamp == FETCHED_AT


@pytest.mark.asyncio
async def test_a_newer_base_entry_without_a_plot_drops_the_older_plot() -> None:
    """A plot never sits beside a newer frame than the one it was drawn from."""
    store = SnapshotStore(MemoryObjectStore())
    newer = sample_snapshot(live_offset=1.0, live_fetch_timestamp=NEWER_FETCH)
    location = newer.locations["nyc"]
    no_live_plot = dataclasses.replace(
        location,
        plots={
            name: plot
            for name, plot in location.plots.items()
            if name is not PlotName.LIVE_TEMPS
        },
    )
    await publish(
        store, Snapshot(locations={"nyc": no_live_plot}), run_id="run-2", now=NOW
    )

    await publish(store, sample_snapshot(), run_id="run-1", now=LATER)

    published = (await _base_manifest(store)).locations["nyc"]
    assert published.feeds[FeedName.LIVE_TEMPS].fetch_timestamp == NEWER_FETCH
    assert PlotName.LIVE_TEMPS not in published.plots


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("age", "outcome", "level"),
    [
        (datetime.timedelta(minutes=1), "held", logging.INFO),
        (datetime.timedelta(hours=2), "stale", logging.WARNING),
    ],
)
async def test_a_fetched_feed_replaced_by_a_newer_entry_reports_that_entry(
    caplog: pytest.LogCaptureFixture,
    age: datetime.timedelta,
    outcome: str,
    level: int,
) -> None:
    """This run fetched it, but the newer entry published decides freshness."""
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store,
        sample_snapshot(live_offset=1.0, live_fetch_timestamp=NEWER_FETCH),
        run_id="run-2",
        now=NOW,
    )

    with caplog.at_level(logging.INFO):
        await publish(store, sample_snapshot(), run_id="run-1", now=NEWER_FETCH + age)

    events = _freshness(caplog)
    assert (
        events[FeedName.LIVE_TEMPS].outcome,
        events[FeedName.LIVE_TEMPS].levelno,
    ) == (
        outcome,
        level,
    )
    # A feed whose own entry was published is still a success.
    assert events[FeedName.TIDES].outcome == "success"


@pytest.mark.asyncio
async def test_a_fetched_feed_published_on_a_failing_base_entry_is_carried(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SnapshotStore(MemoryObjectStore())
    await publish(
        store,
        _with_failing_live_frame(
            sample_snapshot(), consecutive_failures=2, next_fetch_after=RETRY_AT
        ),
        run_id="run-2",
        now=NOW,
    )

    with caplog.at_level(logging.INFO):
        await publish(
            store,
            _with_failing_live_frame(
                sample_snapshot(),
                consecutive_failures=1,
                next_fetch_after=RETRY_AT - datetime.timedelta(minutes=5),
            ),
            run_id="run-1",
            now=FETCHED_AT + datetime.timedelta(minutes=1),
        )

    live = _freshness(caplog)[FeedName.LIVE_TEMPS]
    assert live.outcome == "carried"
    assert live.levelno == logging.WARNING
