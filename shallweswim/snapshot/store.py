"""Content-addressed snapshot layout over the conditional object store.

Objects are immutable and named by their content, so writing one is
create-only and an identical key already present is reuse rather than a
conflict. Reuse touches the existing object, which tells a concurrent sweep
the object is in use (see `snapshot/gc.py`). The current pointer is the only
object ever replaced, and only conditionally, so promotion can never move it
backward past a newer publisher.
Memory, filesystem, and GCS backends all come from the existing `ObjectStore`
implementations.
"""

import hashlib
from typing import Literal

from shallweswim.archive.store import (
    DeleteOutcome,
    ListedObject,
    ObjectStore,
    VersionConflictError,
)
from shallweswim.snapshot.model import (
    SCHEMA_VERSION,
    CurrentPointer,
    Manifest,
    ManifestHeader,
    SupersededManifest,
)

# The bucket whose `published/` prefix a reader loads generations from. The web
# service and the comparison command both require it. It is read-only and
# distinct from the archive write and hydration variables.
SNAPSHOT_READ_BUCKET_ENV_VAR = "SHALLWESWIM_SNAPSHOT_READ_BUCKET"

OBJECTS_PREFIX = "published/objects"
MANIFESTS_PREFIX = "published/manifests"
CURRENT_KEY = "published/current.json"

# A touch that finds nothing is followed by a create; a create that conflicts
# means another publisher just created the object, and touching that new
# object succeeds, because a sweep never deletes an object that young. So two
# attempts always suffice.
_MAX_WRITE_ATTEMPTS = 2


class PromotionConflictError(Exception):
    """The current pointer changed since the publisher observed it."""


def object_key(data: bytes, suffix: Literal["parquet", "svg"]) -> str:
    """Return the content-addressed key for one object's bytes."""
    return f"{OBJECTS_PREFIX}/sha256-{hashlib.sha256(data).hexdigest()}.{suffix}"


def manifest_key(generation_id: str) -> str:
    """Return the key holding one generation's manifest."""
    return f"{MANIFESTS_PREFIX}/{generation_id}.json"


class SnapshotStore:
    """Read and write snapshot objects, manifests, and the current pointer."""

    def __init__(self, store: ObjectStore) -> None:
        self._store = store

    async def read_current(self) -> tuple[CurrentPointer, str] | None:
        """Return the current pointer and its store version, or None if unset."""
        stored = await self._store.read(CURRENT_KEY)
        if stored is None:
            return None
        return CurrentPointer.model_validate_json(stored.data), stored.version

    async def read_manifest(self, key: str) -> Manifest | SupersededManifest | None:
        """Return the manifest stored at `key`, by the schema version it has.

        The version is read before the full parse, from the header every
        version carries, so a manifest an older version wrote is reported as
        superseded rather than failing the strict model.

        Args:
            key: The manifest's object key.

        Returns:
            None if it is absent; a `SupersededManifest` if an older schema
            version wrote it; otherwise the parsed manifest.

        Raises:
            ValueError: If it does not parse, including a manifest a newer
                schema version wrote, which this code cannot read.
        """
        stored = await self._store.read(key)
        if stored is None:
            return None
        header = ManifestHeader.model_validate_json(stored.data)
        if header.schema_version < SCHEMA_VERSION:
            return SupersededManifest(header=header)
        if header.schema_version > SCHEMA_VERSION:
            raise ValueError(
                f"Manifest {key} has schema version {header.schema_version},"
                f" newer than this code's {SCHEMA_VERSION}"
            )
        return Manifest.model_validate_json(stored.data)

    async def list_manifests(self) -> list[ListedObject]:
        """Return every published manifest key with its update time and token.

        The current pointer lives beside the manifests prefix rather than
        under it, so it is never in this listing.
        """
        return await self._store.list(MANIFESTS_PREFIX)

    async def list_objects(self) -> list[ListedObject]:
        """Return every published object key with its update time and token."""
        return await self._store.list(OBJECTS_PREFIX)

    async def delete_manifest(self, key: str) -> None:
        """Remove one published manifest; an absent key is fine."""
        await self._store.delete(key)

    async def delete_object(self, listed: ListedObject) -> DeleteOutcome:
        """Remove one listed object unless it was written or touched since."""
        return await self._store.delete_if_unchanged(listed.key, listed.token)

    async def read_object(self, key: str) -> bytes | None:
        """Return one object's bytes, or None if it is absent."""
        stored = await self._store.read(key)
        return None if stored is None else stored.data

    async def object_exists(self, key: str) -> bool:
        """Return whether one object is stored, with one metadata request."""
        return await self._store.exists(key)

    async def write_object(self, key: str, data: bytes) -> bool:
        """Touch a content-addressed object, or create it if it is absent.

        A touch advances the existing object's update time and token, so a
        sweep that listed it before the touch cannot delete it, and one that
        lists it after sees it as new. Reuse, the common case, is one request.
        An object another publisher creates between the touch and the create
        is touched again.

        Returns:
            True if this call wrote the object; False if it reused it.

        Raises:
            RuntimeError: If the object keeps appearing and vanishing between
                touch and create, which no sweep's rules produce.
        """
        for _attempt in range(_MAX_WRITE_ATTEMPTS):
            if await self._store.touch(key):
                return False
            try:
                await self._store.compare_and_swap(
                    key, expected_version=None, data=data
                )
            except VersionConflictError:
                continue
            return True
        raise RuntimeError(f"Snapshot object vanished on every reuse: {key}")

    async def write_manifest(self, manifest: Manifest) -> tuple[str, bytes]:
        """Write a generation's manifest and return its key and bytes.

        Raises:
            VersionConflictError: If this generation id was already published,
                which two runs with the same run id would cause.
        """
        key = manifest_key(manifest.generation_id)
        data = manifest.model_dump_json().encode()
        await self._store.compare_and_swap(key, expected_version=None, data=data)
        return key, data

    async def promote(
        self, pointer: CurrentPointer, expected_version: str | None
    ) -> str:
        """Replace the current pointer only if it still has the observed version.

        Args:
            pointer: The pointer naming the newly written manifest.
            expected_version: The version observed by `read_current`, or None
                when no pointer existed.

        Returns:
            The pointer's new store version.

        Raises:
            PromotionConflictError: If another publisher promoted first.
        """
        try:
            return await self._store.compare_and_swap(
                CURRENT_KEY,
                expected_version=expected_version,
                data=pointer.model_dump_json().encode(),
            )
        except VersionConflictError as error:
            raise PromotionConflictError(
                f"current pointer changed while publishing {pointer.generation_id}"
            ) from error
