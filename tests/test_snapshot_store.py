"""Snapshot store semantics over the conditional object stores."""

import asyncio
import datetime
import json

import pytest

from shallweswim.archive.store import (
    FilesystemObjectStore,
    MemoryObjectStore,
    ObjectStore,
    VersionConflictError,
)
from shallweswim.snapshot.model import (
    SCHEMA_VERSION,
    CurrentPointer,
    ManifestHeader,
    SupersededManifest,
)
from shallweswim.snapshot.store import (
    _MAX_WRITE_ATTEMPTS,
    CURRENT_KEY,
    PromotionConflictError,
    SnapshotStore,
    manifest_key,
    object_key,
)
from tests.snapshot_fixtures import schema_v1_manifest


def _object_store(kind: str, tmp_path) -> ObjectStore:
    return MemoryObjectStore() if kind == "memory" else FilesystemObjectStore(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("store_kind", ["memory", "filesystem"])
async def test_write_object_creates_once_then_touches(
    store_kind: str, tmp_path
) -> None:
    objects = _object_store(store_kind, tmp_path)
    store = SnapshotStore(objects)
    key = object_key(b"frame", "parquet")

    assert await store.write_object(key, b"frame") is True
    (created,) = await store.list_objects()
    assert await store.write_object(key, b"frame") is False
    (touched,) = await store.list_objects()

    # Reuse touched the object rather than rewriting it.
    assert touched.key == created.key == key
    assert touched.token != created.token
    assert await store.read_object(key) == b"frame"
    assert await store.read_object(object_key(b"absent", "svg")) is None


@pytest.mark.asyncio
async def test_publishers_racing_to_create_one_object_both_succeed() -> None:
    """Both touch an absent object; one creates it, the other touches it.

    The loser's create conflicts with the winner's, so it touches again and
    reports reuse. Neither raises, and the object is stored once.
    """

    class _BothTouchFirst(MemoryObjectStore):
        def __init__(self) -> None:
            super().__init__()
            self.touches: list[bool] = []
            self.creates = 0
            self._absent_touches = 0
            self._both_touched = asyncio.Event()

        async def touch(self, key: str) -> bool:
            touched = await super().touch(key)
            self.touches.append(touched)
            if not touched and self._absent_touches < 2:
                # Hold each publisher until both have seen the object absent.
                self._absent_touches += 1
                if self._absent_touches == 2:
                    self._both_touched.set()
                await self._both_touched.wait()
            return touched

        async def compare_and_swap(
            self, key: str, *, expected_version: str | None, data: bytes
        ) -> str:
            self.creates += 1
            return await super().compare_and_swap(
                key, expected_version=expected_version, data=data
            )

    objects = _BothTouchFirst()
    store = SnapshotStore(objects)
    key = object_key(b"frame", "parquet")

    results = await asyncio.gather(
        store.write_object(key, b"frame"), store.write_object(key, b"frame")
    )

    assert sorted(results) == [False, True]
    assert objects.touches == [False, False, True]
    assert objects.creates == 2
    assert await store.read_object(key) == b"frame"


@pytest.mark.asyncio
async def test_an_object_that_never_settles_exhausts_the_attempts() -> None:
    """A touch that always finds nothing and a create that always conflicts."""

    class _NeverSettles(MemoryObjectStore):
        attempts = 0

        async def touch(self, key: str) -> bool:
            self.attempts += 1
            return False

        async def compare_and_swap(
            self, key: str, *, expected_version: str | None, data: bytes
        ) -> str:
            raise VersionConflictError(key)

    objects = _NeverSettles()
    store = SnapshotStore(objects)

    with pytest.raises(RuntimeError, match="vanished on every reuse"):
        await store.write_object(object_key(b"frame", "parquet"), b"frame")
    assert objects.attempts == _MAX_WRITE_ATTEMPTS


@pytest.mark.asyncio
async def test_promote_replaces_only_the_observed_version() -> None:
    objects = MemoryObjectStore()
    store = SnapshotStore(objects)
    first = CurrentPointer(manifest_key="published/manifests/a.json", generation_id="a")
    second = CurrentPointer(
        manifest_key="published/manifests/b.json", generation_id="b"
    )
    assert await store.read_current() is None

    version = await store.promote(first, None)
    current = await store.read_current()
    assert current == (first, version)

    with pytest.raises(PromotionConflictError, match="b"):
        await store.promote(second, None)
    with pytest.raises(PromotionConflictError):
        await store.promote(second, "stale")
    await store.promote(second, version)
    stored = await objects.read(CURRENT_KEY)
    assert stored is not None
    assert CurrentPointer.model_validate_json(stored.data) == second


@pytest.mark.asyncio
async def test_manifest_reads_absent_as_none_and_writes_once() -> None:
    from tests.test_snapshot_model import _manifest

    store = SnapshotStore(MemoryObjectStore())
    manifest = _manifest()
    assert await store.read_manifest("published/manifests/missing.json") is None

    key, data = await store.write_manifest(manifest)

    assert key == f"published/manifests/{manifest.generation_id}.json"
    assert await store.read_manifest(key) == manifest
    assert await store.read_object(key) == data
    with pytest.raises(VersionConflictError):
        await store.write_manifest(manifest)


@pytest.mark.asyncio
async def test_a_manifest_an_older_schema_wrote_reads_as_superseded() -> None:
    """Its version is read from the header before the strict model rejects it."""
    published_at = datetime.datetime(2026, 9, 13, 14, 5, 9, tzinfo=datetime.UTC)
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    key = manifest_key("gen-v1")
    await memory.compare_and_swap(
        key,
        expected_version=None,
        data=schema_v1_manifest("gen-v1", published_at, [object_key(b"x", "svg")]),
    )

    assert await store.read_manifest(key) == SupersededManifest(
        header=ManifestHeader(
            schema_version=1, generation_id="gen-v1", published_at=published_at
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "match"),
    [
        pytest.param(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION + 1,
                    "generation_id": "gen-next",
                    "published_at": "2026-09-13T14:05:09Z",
                }
            ).encode(),
            "newer than",
            id="newer-schema",
        ),
        pytest.param(b"{not json", "Invalid JSON", id="garbage"),
        pytest.param(b'{"generation_id": "g"}', "schema_version", id="no-version"),
    ],
)
async def test_a_manifest_this_code_cannot_read_raises(data: bytes, match: str) -> None:
    memory = MemoryObjectStore()
    store = SnapshotStore(memory)
    key = manifest_key("gen-x")
    await memory.compare_and_swap(key, expected_version=None, data=data)

    with pytest.raises(ValueError, match=match):
        await store.read_manifest(key)
