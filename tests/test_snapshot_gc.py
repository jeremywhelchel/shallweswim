"""Generation collection on the memory store, at a controlled instant.

Every test drives `collect_generations` with an explicit `now` and ages objects
by writing the memory store's recorded update times, so the retention and
safety windows are exercised without waiting for real time to pass. Each test
pins one of the contract's safety rules.
"""

import asyncio
import datetime
import json
import logging

import pytest

from shallweswim.archive.store import DeleteOutcome, MemoryObjectStore
from shallweswim.core.feeds import FeedName
from shallweswim.snapshot.gc import (
    OBJECT_SAFETY_AGE,
    RETAINED_GENERATION_AGE,
    collect_generations,
)
from shallweswim.snapshot.load import LoadedSnapshot, load_current
from shallweswim.snapshot.model import (
    SCHEMA_VERSION,
    CurrentPointer,
    FetchedFeedObject,
    LocationManifest,
    Manifest,
)
from shallweswim.snapshot.publish import publish
from shallweswim.snapshot.store import (
    CURRENT_KEY,
    OBJECTS_PREFIX,
    SnapshotStore,
    manifest_key,
)
from tests.snapshot_fixtures import sample_snapshot, schema_v1_manifest

NOW = datetime.datetime(2026, 9, 14, 12, 0, 0, tzinfo=datetime.UTC)

# Comfortably outside each window, and comfortably inside it.
LONG_AGO = NOW - RETAINED_GENERATION_AGE - datetime.timedelta(hours=16)
RECENTLY = NOW - datetime.timedelta(minutes=30)
SWEEPABLE = NOW - OBJECT_SAFETY_AGE - datetime.timedelta(minutes=30)


def _object_key(name: str) -> str:
    return f"{OBJECTS_PREFIX}/sha256-{name}.parquet"


def _feed_object(key: str) -> FetchedFeedObject:
    """A manifest entry naming one object; only its key matters here."""
    return FetchedFeedObject(
        key=key,
        size_bytes=1,
        source_identity="coops:live_temps:8518750",
        fetch_timestamp=NOW,
        next_fetch_after=None,
        expiration_seconds=None,
        record_count=1,
        timezone="US/Eastern",
        historical=None,
    )


def _manifest(
    generation_id: str, published_at: datetime.datetime, keys: list[str]
) -> Manifest:
    """One generation referencing `keys`, one per feed name."""
    return Manifest(
        schema_version=SCHEMA_VERSION,
        generation_id=generation_id,
        published_at=published_at,
        previous_generation_id=None,
        locations={
            "nyc": LocationManifest(
                feeds={
                    name: _feed_object(key)
                    for name, key in zip(FeedName, keys, strict=False)
                },
                plots={},
            )
        },
    )


async def _write_object(
    store: SnapshotStore,
    memory: MemoryObjectStore,
    key: str,
    *,
    updated_at: datetime.datetime,
) -> None:
    """Write one object and age it to `updated_at`."""
    await store.write_object(key, key.encode())
    memory._updated[key] = updated_at


async def _write_generation(
    store: SnapshotStore,
    generation_id: str,
    published_at: datetime.datetime,
    keys: list[str],
    *,
    promote: bool = False,
) -> str:
    """Write one generation's manifest, optionally promoting it to current."""
    key, _data = await store.write_manifest(
        _manifest(generation_id, published_at, keys)
    )
    if promote:
        current = await store.read_current()
        await store.promote(
            CurrentPointer(manifest_key=key, generation_id=generation_id),
            None if current is None else current[1],
        )
    return key


def _keys(memory: MemoryObjectStore, prefix: str) -> list[str]:
    return sorted(key for key in memory._objects if key.startswith(prefix))


def _gc_events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if getattr(record, "component", None) == "snapshot" and record.operation == "gc"
    ]


@pytest.mark.asyncio
async def test_retained_manifests_keep_every_object_they_reference() -> None:
    """Including an object the current generation reuses from an older one."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    reused, dropped, fresh, recent = (
        _object_key("reused"),
        _object_key("dropped"),
        _object_key("fresh"),
        _object_key("recent"),
    )
    for key in (reused, dropped, fresh, recent):
        # Old enough that only reachability can save them.
        await _write_object(store, memory, key, updated_at=SWEEPABLE)
    # The expired generation wrote both `reused` and `dropped`.
    expired = await _write_generation(store, "gen-expired", LONG_AGO, [reused, dropped])
    # A generation inside the retention window that is not current.
    retained = await _write_generation(
        store, "gen-retained", NOW - datetime.timedelta(hours=6), [recent]
    )
    current = await _write_generation(
        store, "gen-current", NOW, [reused, fresh], promote=True
    )

    result = await collect_generations(store, now=NOW)

    assert result.outcome == "success"
    assert result.manifests_examined == 3
    assert result.manifests_deleted == 1
    assert result.objects_deleted == 1
    assert result.objects_skipped == 0
    assert _keys(memory, OBJECTS_PREFIX) == sorted([reused, fresh, recent])
    assert expired not in memory._objects
    assert {retained, current, CURRENT_KEY} <= set(memory._objects)


@pytest.mark.asyncio
async def test_unreferenced_object_survives_only_the_safety_window() -> None:
    """The same object is kept while young and deleted once it ages out."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    orphan = _object_key("orphan")
    await _write_object(store, memory, orphan, updated_at=RECENTLY)
    await _write_generation(store, "gen-current", NOW, [], promote=True)

    inside = await collect_generations(store, now=NOW)
    assert inside.objects_deleted == 0
    assert orphan in memory._objects

    # The same store one hour on: nothing else changed but the object's age.
    later = RECENTLY + OBJECT_SAFETY_AGE + datetime.timedelta(minutes=1)
    outside = await collect_generations(store, now=later)

    assert outside.objects_examined == 1
    assert outside.objects_deleted == 1
    assert orphan not in memory._objects


@pytest.mark.asyncio
async def test_a_publisher_that_has_not_promoted_yet_loses_nothing() -> None:
    """Its manifest is inside the retention window and its objects inside the safety one."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    published = _object_key("current")
    in_flight = _object_key("in-flight")
    await _write_object(store, memory, published, updated_at=SWEEPABLE)
    await _write_object(
        store, memory, in_flight, updated_at=NOW - datetime.timedelta(seconds=30)
    )
    await _write_generation(store, "gen-current", NOW, [published], promote=True)
    # Written seconds ago by a publisher that has not promoted it yet.
    unpromoted = await _write_generation(
        store, "gen-in-flight", NOW - datetime.timedelta(seconds=30), [in_flight]
    )

    result = await collect_generations(store, now=NOW)

    assert result.manifests_deleted == 0
    assert result.objects_deleted == 0
    assert unpromoted in memory._objects
    assert _keys(memory, OBJECTS_PREFIX) == sorted([published, in_flight])


@pytest.mark.asyncio
async def test_a_manifest_older_than_the_window_that_is_still_current_is_kept() -> None:
    """A job that has not published for days still has a serving generation."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    served = _object_key("served")
    await _write_object(store, memory, served, updated_at=LONG_AGO)
    stale_current = await _write_generation(
        store, "gen-stale", LONG_AGO, [served], promote=True
    )

    result = await collect_generations(store, now=NOW)

    assert result.manifests_deleted == 0
    assert result.objects_deleted == 0
    assert stale_current in memory._objects
    assert CURRENT_KEY in memory._objects
    assert served in memory._objects


@pytest.mark.asyncio
async def test_a_sweep_without_a_current_pointer_retains_only_the_window() -> None:
    """No pointer means nothing extra is retained, and nothing extra is deleted."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    orphan = _object_key("orphan")
    await _write_object(store, memory, orphan, updated_at=SWEEPABLE)
    expired = await _write_generation(store, "gen-expired", LONG_AGO, [orphan])

    result = await collect_generations(store, now=NOW)

    assert result.outcome == "success"
    assert result.manifests_deleted == 1
    assert result.objects_deleted == 1
    assert expired not in memory._objects
    assert memory._objects == {}


@pytest.mark.asyncio
async def test_an_unparsable_manifest_blocks_object_deletion_loudly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Its references are unknown, so no object can be shown to be unreachable."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    orphan = _object_key("orphan")
    await _write_object(store, memory, orphan, updated_at=SWEEPABLE)
    await _write_generation(store, "gen-current", NOW, [], promote=True)
    broken = manifest_key("gen-broken")
    await memory.compare_and_swap(broken, expected_version=None, data=b"{not json")

    with caplog.at_level(logging.INFO):
        result = await collect_generations(store, now=NOW)

    assert result.outcome == "blocked"
    assert result.reason is not None and broken in result.reason
    assert result.manifests_deleted == 0
    assert result.objects_examined == 1
    assert result.objects_deleted == 0
    assert broken in memory._objects
    assert orphan in memory._objects
    (event,) = _gc_events(caplog)
    assert event.levelno == logging.ERROR
    assert event.outcome == "blocked"
    assert event.record_count == 0
    assert broken in event.getMessage()
    assert "blocked until" in event.getMessage()
    # No object deletion ran, so nothing was refused.
    assert "refused" not in event.getMessage()


@pytest.mark.asyncio
async def test_an_object_reused_before_the_listing_is_inside_the_safety_age() -> None:
    """A publisher's reuse touches the object, so the sweep sees it as new.

    The publisher has reused the object but not written its manifest yet, so
    nothing the sweep lists references it; only its update time keeps it.
    """
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    reused = _object_key("reused")
    orphan = _object_key("orphan")
    await _write_object(store, memory, reused, updated_at=LONG_AGO)
    await _write_object(store, memory, orphan, updated_at=LONG_AGO)
    await _write_generation(store, "gen-current", NOW, [], promote=True)
    # The concurrent publisher finds the object already stored and touches it.
    assert not await store.write_object(reused, reused.encode())
    touched_at = memory._updated[reused]
    assert touched_at > LONG_AGO

    result = await collect_generations(
        store, now=touched_at + datetime.timedelta(minutes=1)
    )

    assert result.outcome == "success"
    assert result.objects_deleted == 1
    # Kept by age, not by a refused delete.
    assert result.objects_skipped == 0
    assert _keys(memory, OBJECTS_PREFIX) == [reused]


@pytest.mark.asyncio
async def test_a_reused_object_deleted_before_its_touch_is_written_again() -> None:
    """A sweep that deletes the object just before the touch loses nothing.

    The touch finds nothing, so the publisher creates the object again.
    """

    class _DeletingBeforeTouch(MemoryObjectStore):
        async def touch(self, key: str) -> bool:
            await self.delete(key)
            return await super().touch(key)

    memory = _DeletingBeforeTouch()
    store = SnapshotStore(memory)
    key = _object_key("raced")
    await _write_object(store, memory, key, updated_at=LONG_AGO)

    assert await store.write_object(key, key.encode()) is True

    assert memory._objects[key] == key.encode()
    assert memory._updated[key] > LONG_AGO


@pytest.mark.asyncio
async def test_a_candidate_already_gone_is_neither_deleted_nor_skipped() -> None:
    """Another sweep removed it after the listing; nothing was refused."""

    class _RemovedByAnotherSweep(MemoryObjectStore):
        async def delete_if_unchanged(self, key: str, token: str) -> DeleteOutcome:
            await self.delete(key)
            return await super().delete_if_unchanged(key, token)

    memory = _RemovedByAnotherSweep()
    store = SnapshotStore(memory)
    orphan = _object_key("orphan")
    await _write_object(store, memory, orphan, updated_at=SWEEPABLE)
    await _write_generation(store, "gen-current", NOW, [], promote=True)

    result = await collect_generations(store, now=NOW)

    assert result.outcome == "success"
    assert result.objects_examined == 1
    assert result.objects_deleted == 0
    assert result.objects_skipped == 0
    assert orphan not in memory._objects


@pytest.mark.asyncio
async def test_a_conditional_delete_error_fails_the_sweep(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused precondition is a skip; any other store error is a failure."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    orphan = _object_key("orphan")
    await _write_object(store, memory, orphan, updated_at=SWEEPABLE)
    await _write_generation(store, "gen-current", NOW, [], promote=True)

    async def failing_delete(key: str, token: str) -> DeleteOutcome:
        raise RuntimeError("delete refused")

    monkeypatch.setattr(memory, "delete_if_unchanged", failing_delete)

    with caplog.at_level(logging.INFO):
        result = await collect_generations(store, now=NOW)

    assert result.outcome == "failed"
    assert result.reason == "delete refused"
    assert result.objects_examined == 1
    assert result.objects_deleted == 0
    assert orphan in memory._objects
    (event,) = _gc_events(caplog)
    assert event.levelno == logging.ERROR
    assert event.outcome == "failed"


@pytest.mark.asyncio
async def test_one_success_event_carries_the_bounded_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    orphan = _object_key("orphan")
    await _write_object(store, memory, orphan, updated_at=SWEEPABLE)
    await _write_generation(store, "gen-expired", LONG_AGO, [orphan])

    with caplog.at_level(logging.INFO):
        result = await collect_generations(store, now=NOW)

    (event,) = _gc_events(caplog)
    assert event.levelno == logging.INFO
    assert event.outcome == "success"
    assert event.duration_ms == result.duration_ms
    assert event.record_count == result.objects_deleted == 1
    assert event.skipped_count == result.objects_skipped == 0
    assert "1 of 1 manifests" in event.getMessage()
    assert "1 of 1 examined objects" in event.getMessage()
    assert "keeping 0 the store refused" in event.getMessage()


@pytest.mark.asyncio
async def test_a_store_failure_logs_one_failed_event_and_does_not_raise(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    await _write_generation(store, "gen-current", NOW, [], promote=True)

    async def failing_list(prefix: str) -> list[object]:
        raise RuntimeError("bucket listing refused")

    monkeypatch.setattr(memory, "list", failing_list)

    with caplog.at_level(logging.INFO):
        result = await collect_generations(store, now=NOW)

    assert result.outcome == "failed"
    assert result.reason == "bucket listing refused"
    assert result.objects_deleted == 0
    (event,) = _gc_events(caplog)
    assert event.levelno == logging.ERROR
    assert event.outcome == "failed"
    assert event.record_count == 0


async def _write_v1_generation(
    memory: MemoryObjectStore,
    generation_id: str,
    published_at: datetime.datetime,
    keys: list[str],
) -> str:
    """Write a manifest as schema version 1 wrote it, without promoting it."""
    key = manifest_key(generation_id)
    await memory.compare_and_swap(
        key,
        expected_version=None,
        data=schema_v1_manifest(generation_id, published_at, keys),
    )
    return key


@pytest.mark.asyncio
async def test_a_superseded_manifest_is_collected_by_age_and_protects_nothing() -> None:
    """An older schema's generation never blocks, and its objects are not kept.

    A current generation that reuses one of its objects still keeps it; an
    object only a superseded generation names is swept like any unreferenced
    one, inside the window or not, but never inside the safety age.
    """
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    reused, superseded_only, too_young = (
        _object_key("reused"),
        _object_key("superseded-only"),
        _object_key("too-young"),
    )
    for key in (reused, superseded_only):
        await _write_object(store, memory, key, updated_at=SWEEPABLE)
    await _write_object(store, memory, too_young, updated_at=RECENTLY)
    expired = await _write_v1_generation(
        memory, "gen-v1-expired", LONG_AGO, [reused, superseded_only, too_young]
    )
    recent = await _write_v1_generation(
        memory, "gen-v1-recent", RECENTLY, [superseded_only]
    )
    current = await _write_generation(store, "gen-current", NOW, [reused], promote=True)

    result = await collect_generations(store, now=NOW)

    assert result.outcome == "success"
    assert result.manifests_deleted == 1
    assert expired not in memory._objects
    # Inside the window it is kept like any generation, but protects nothing.
    assert recent in memory._objects
    assert current in memory._objects
    assert _keys(memory, OBJECTS_PREFIX) == sorted([reused, too_young])


@pytest.mark.asyncio
async def test_a_current_superseded_manifest_defers_every_object_deletion(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The previous build may still serve it, so no object is swept.

    Expired manifests are still deleted by age, and the event says why
    object deletion did not run.
    """
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    served, orphan = _object_key("served"), _object_key("orphan")
    for key in (served, orphan):
        await _write_object(store, memory, key, updated_at=SWEEPABLE)
    expired = await _write_v1_generation(memory, "gen-v1-old", LONG_AGO, [orphan])
    stale_current = await _write_v1_generation(memory, "gen-v1", LONG_AGO, [served])
    await store.promote(
        CurrentPointer(manifest_key=stale_current, generation_id="gen-v1"), None
    )

    with caplog.at_level(logging.INFO):
        result = await collect_generations(store, now=NOW)

    assert result.outcome == "deferred"
    assert result.reason is not None and stale_current in result.reason
    assert result.manifests_deleted == 1
    assert result.objects_deleted == 0
    assert expired not in memory._objects
    assert stale_current in memory._objects
    assert _keys(memory, OBJECTS_PREFIX) == sorted([served, orphan])
    (event,) = _gc_events(caplog)
    assert event.levelno == logging.WARNING
    assert event.outcome == "deferred"
    assert event.record_count == 0
    assert stale_current in event.getMessage()


@pytest.mark.asyncio
async def test_a_newer_schema_manifest_still_blocks_beside_a_superseded_one() -> None:
    """A newer build's generation has unknown references, so nothing is swept."""
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    orphan = _object_key("orphan")
    await _write_object(store, memory, orphan, updated_at=SWEEPABLE)
    superseded = await _write_v1_generation(memory, "gen-v1", LONG_AGO, [orphan])
    newer = manifest_key("gen-next")
    await memory.compare_and_swap(
        newer,
        expected_version=None,
        data=json.dumps(
            {
                "schema_version": SCHEMA_VERSION + 1,
                "generation_id": "gen-next",
                "published_at": NOW.isoformat(),
            }
        ).encode(),
    )

    result = await collect_generations(store, now=NOW)

    assert result.outcome == "blocked"
    assert result.reason is not None and newer in result.reason
    assert superseded not in memory._objects
    assert newer in memory._objects
    assert orphan in memory._objects


def _referenced_by_current(memory: MemoryObjectStore) -> set[str]:
    """Every object key the current generation's manifest names."""
    pointer = CurrentPointer.model_validate_json(memory._objects[CURRENT_KEY])
    manifest = Manifest.model_validate_json(memory._objects[pointer.manifest_key])
    return {
        entry.key
        for location in manifest.locations.values()
        for entry in (*location.feeds.values(), *location.plots.values())
    }


class _PausingBeforeObjectDelete(MemoryObjectStore):
    """A memory store whose first object deletion waits to be released.

    The sweep pauses after it has listed and selected its candidates and
    before it deletes the first one, so a test can run a publisher in exactly
    that gap.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reached = asyncio.Event()
        self.release = asyncio.Event()

    async def _pause(self, key: str) -> None:
        if key.startswith(OBJECTS_PREFIX) and not self.reached.is_set():
            self.reached.set()
            await self.release.wait()

    async def delete(self, key: str) -> None:
        await self._pause(key)
        await super().delete(key)

    async def delete_if_unchanged(self, key: str, token: str) -> DeleteOutcome:
        await self._pause(key)
        return await super().delete_if_unchanged(key, token)


@pytest.mark.asyncio
async def test_an_object_reused_after_the_sweep_selected_it_still_loads() -> None:
    """The sweep has chosen an old orphan; a publisher reuses it and promotes.

    The promoted generation must load: the publisher's reuse of the object
    happens after every listing the sweep takes, so only the store's
    conditional delete can keep it.
    """
    memory = _PausingBeforeObjectDelete()
    store = SnapshotStore(memory)
    first = await publish(
        store,
        sample_snapshot(live_offset=0.0),
        run_id="a",
        now=LONG_AGO - datetime.timedelta(hours=1),
    )
    assert first.outcome == "success"
    first_keys = set(_keys(memory, OBJECTS_PREFIX))
    second = await publish(
        store, sample_snapshot(live_offset=1.0), run_id="b", now=LONG_AGO
    )
    assert second.outcome == "success"
    # The first generation's own objects are orphans once its manifest goes.
    candidates = first_keys - _referenced_by_current(memory)
    assert candidates
    for key in _keys(memory, OBJECTS_PREFIX):
        memory._updated[key] = LONG_AGO

    sweep = asyncio.create_task(collect_generations(store, now=NOW))
    await memory.reached.wait()
    # The first generation's content again: every candidate is reused.
    again = await publish(store, sample_snapshot(live_offset=0.0), run_id="c", now=NOW)
    assert again.outcome == "success"
    assert again.objects_written == 0
    memory.release.set()
    result = await sweep

    loaded = await load_current(store)
    assert isinstance(loaded, LoadedSnapshot)
    assert loaded.pointer.generation_id == again.generation_id
    assert result.outcome == "success"
    assert result.objects_deleted == 0
    assert result.objects_skipped == len(candidates)
    assert candidates <= set(memory._objects)
