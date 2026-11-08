"""Snapshot store semantics over the conditional object stores."""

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
async def test_write_object_is_create_only(store_kind: str, tmp_path) -> None:
    objects = _object_store(store_kind, tmp_path)
    store = SnapshotStore(objects)
    key = object_key(b"frame", "parquet")

    assert await store.write_object(key, b"frame") is True
    assert await store.write_object(key, b"frame") is False
    assert await store.read_object(key) == b"frame"
    assert await store.read_object(object_key(b"absent", "svg")) is None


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
