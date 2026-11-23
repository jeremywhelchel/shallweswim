"""Provider-neutral conditional byte-object storage.

Every store the application reads or writes is named by one locator string,
resolved by `object_store`:

- a bare name, such as `my-archive-bucket`, is a GCS bucket
- a locator containing `/`, such as `./local-store` or `/tmp/swim`, is a
  `FilesystemObjectStore` rooted at that path
- the literal `memory` is one process-wide `MemoryObjectStore`

The environment variables that select a store (`SHALLWESWIM_ARCHIVE_BUCKET`,
`SHALLWESWIM_ARCHIVE_READ_BUCKET`, `SHALLWESWIM_SNAPSHOT_READ_BUCKET`) carry a
locator, so the local entry point can point every one of them at a directory or
at memory without any code knowing it is not a bucket.
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import datetime

# The first-class filesystem target is Unix; fcntl provides inter-process locks.
import fcntl
import hashlib
import itertools
import os
import stat
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from google.cloud import storage


# The locator naming the process-wide in-memory store.
MEMORY_LOCATOR = "memory"


@dataclass(frozen=True)
class StoredObject:
    """One coherent object value and its opaque adapter-owned CAS version."""

    data: bytes
    version: str


@dataclass(frozen=True)
class ListedObject:
    """One key a listing found, as the store held it at that moment.

    Attributes:
        key: The object's key.
        updated_at: When the object was last written or touched.
        token: An opaque value that changes whenever the object is written or
            touched; `delete_if_unchanged` deletes only while it still holds.
    """

    key: str
    updated_at: datetime.datetime
    token: str


class DeleteOutcome(StrEnum):
    """What one conditional delete did.

    `DELETED`: this call removed the object. `REFUSED`: the object was written
    or touched since the listing, so it was kept. `ABSENT`: nothing was stored
    at the key, because another sweep or a retry already removed it.
    """

    DELETED = "deleted"
    REFUSED = "refused"
    ABSENT = "absent"


class VersionConflictError(Exception):
    """The object no longer has the version expected by the caller."""


class ObjectStore(Protocol):
    """Read and conditionally replace named byte objects.

    A create-only write whose conflict is an identical content-addressed object
    may be treated as success by the caller.
    """

    async def read(self, key: str) -> StoredObject | None:
        """Return one coherent object and version, or None when absent."""
        ...

    async def compare_and_swap(
        self,
        key: str,
        *,
        expected_version: str | None,
        data: bytes,
    ) -> str:
        """Create if absent or replace only the expected current version."""
        ...

    async def exists(self, key: str) -> bool:
        """Return whether an object is stored at `key`, without reading it."""
        ...

    async def list(self, prefix: str) -> builtins.list[ListedObject]:
        """Return every object under `prefix` with its update time and token."""
        ...

    async def touch(self, key: str) -> bool:
        """Mark an existing object as in use without changing its content.

        The object's update time becomes now and its token changes, atomically
        with respect to `delete_if_unchanged` on the same key.

        Returns:
            True if the object was touched; False if it is absent.
        """
        ...

    async def delete(self, key: str) -> None:
        """Remove one object; an absent key is not an error."""
        ...

    async def delete_if_unchanged(self, key: str, token: str) -> DeleteOutcome:
        """Remove one object only if it still has the token a listing reported."""
        ...


def _validate_key(key: str) -> PurePosixPath:
    path = PurePosixPath(key)
    if (
        not key
        or path.is_absolute()
        or str(path) != key
        or "\\" in key
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Invalid object key: {key!r}")
    return path


def _content_version(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MemoryObjectStore:
    """Concurrent in-memory object store for tests and local composition.

    `_updated` records when each key was last written or touched, the
    listing's update time. `_tokens` holds each key's token, drawn from one
    counter on every write and touch, so a token never repeats in the store's
    lifetime, even for a key deleted and written again. A test that needs an
    aged object overwrites its `_updated` entry.
    """

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self._updated: dict[str, datetime.datetime] = {}
        self._tokens: dict[str, str] = {}
        self._counter = itertools.count(1)
        self._lock = asyncio.Lock()

    def _stamp(self, key: str) -> None:
        now = datetime.datetime.now(datetime.UTC)
        previous = self._updated.get(key)
        if previous is not None and now <= previous:
            now = previous + datetime.timedelta(microseconds=1)
        self._updated[key] = now
        self._tokens[key] = str(next(self._counter))

    async def read(self, key: str) -> StoredObject | None:
        _validate_key(key)
        async with self._lock:
            data = self._objects.get(key)
            if data is None:
                return None
            return StoredObject(data=data, version=_content_version(data))

    async def exists(self, key: str) -> bool:
        _validate_key(key)
        async with self._lock:
            return key in self._objects

    async def compare_and_swap(
        self,
        key: str,
        *,
        expected_version: str | None,
        data: bytes,
    ) -> str:
        _validate_key(key)
        async with self._lock:
            current = self._objects.get(key)
            current_version = None if current is None else _content_version(current)
            if current_version != expected_version:
                raise VersionConflictError(key)
            self._objects[key] = data
            self._stamp(key)
            return _content_version(data)

    async def list(self, prefix: str) -> builtins.list[ListedObject]:
        _validate_key(prefix)
        async with self._lock:
            return [
                ListedObject(
                    key=key, updated_at=self._updated[key], token=self._tokens[key]
                )
                for key in sorted(self._objects)
                if key.startswith(prefix)
            ]

    async def touch(self, key: str) -> bool:
        _validate_key(key)
        async with self._lock:
            if key not in self._objects:
                return False
            self._stamp(key)
            return True

    async def delete(self, key: str) -> None:
        _validate_key(key)
        async with self._lock:
            self._remove(key)

    async def delete_if_unchanged(self, key: str, token: str) -> DeleteOutcome:
        _validate_key(key)
        async with self._lock:
            if key not in self._objects:
                return DeleteOutcome.ABSENT
            if self._tokens[key] != token:
                return DeleteOutcome.REFUSED
            self._remove(key)
            return DeleteOutcome.DELETED

    def _remove(self, key: str) -> None:
        self._objects.pop(key, None)
        self._updated.pop(key, None)
        self._tokens.pop(key, None)


class FilesystemObjectStore:
    """Atomic filesystem object store safe for concurrent local processes.

    Versions are content hashes. This deliberately permits benign ABA: CAS may
    succeed if an object changed and then returned to byte-identical content.
    Archive merges are state-based and idempotent, so identical current content
    is the same valid merge base. Do not replace this with mtime tokens.

    A listing's update time is the file's modification time, and its token is
    the file's inode number and modification time in nanoseconds, so both
    survive a restart with no sidecar. A write replaces the file with a new
    inode, and `touch` sets the modification time to now, or one nanosecond
    past the current one if the clock has not moved past it. The guarantee is
    that a write or touch changes the token of any object whose modification
    time is older than one kernel timestamp tick: within one tick, a write that
    reuses a freed inode, or a touch on a filesystem with timestamps coarser
    than a nanosecond, can repeat a token. A sweep deletes only objects more
    than an hour old, so that is all it needs. CAS, `touch`, and
    `delete_if_unchanged` hold the key's lock, so a touch and a conditional
    delete never interleave.
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._lock_root = self._root / ".locks"

    def _path(self, key: str) -> Path:
        return self._root.joinpath(*_validate_key(key).parts)

    def _lock_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self._lock_root / f"{digest}.lock"

    async def read(self, key: str) -> StoredObject | None:
        return await asyncio.to_thread(self._read_sync, key)

    def _read_sync(self, key: str) -> StoredObject | None:
        path = self._path(key)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        return StoredObject(data=data, version=_content_version(data))

    async def exists(self, key: str) -> bool:
        _validate_key(key)
        return await asyncio.to_thread(self._path(key).is_file)

    async def compare_and_swap(
        self,
        key: str,
        *,
        expected_version: str | None,
        data: bytes,
    ) -> str:
        return await asyncio.to_thread(
            self._compare_and_swap_sync, key, expected_version, data
        )

    @contextlib.contextmanager
    def _locked(self, key: str) -> Iterator[None]:
        """Hold the key's inter-process lock for the duration of the block."""
        lock_path = self._lock_path(key)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            yield

    def _compare_and_swap_sync(
        self, key: str, expected_version: str | None, data: bytes
    ) -> str:
        path = self._path(key)
        with self._locked(key):
            current = self._read_sync(key)
            current_version = None if current is None else current.version
            if current_version != expected_version:
                raise VersionConflictError(key)

            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, prefix=f".{path.name}.", delete=False
                ) as temporary:
                    temporary.write(data)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                    temporary_path = Path(temporary.name)
                os.replace(temporary_path, path)
                temporary_path = None
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
            return _content_version(data)

    async def list(self, prefix: str) -> builtins.list[ListedObject]:
        return await asyncio.to_thread(self._list_sync, prefix)

    def _list_sync(self, prefix: str) -> builtins.list[ListedObject]:
        """List one directory tree, dot-files excluded.

        The lock directory and the partially written temporaries CAS creates
        are both dot-named, and neither is an object, so a listing skips every
        name that starts with a dot. A prefix naming no directory lists
        nothing, as an empty bucket prefix does. A file deleted between the
        walk and its stat is skipped, as an absent key is.
        """
        base = self._root.joinpath(*_validate_key(prefix).parts)
        if not base.is_dir():
            return []
        listed = []
        for path in sorted(base.rglob("*")):
            if path.name.startswith("."):
                continue
            try:
                status = path.stat()
            except FileNotFoundError:
                # Deleted since the walk found it, by a concurrent sweep.
                continue
            if not stat.S_ISREG(status.st_mode):
                continue
            listed.append(
                ListedObject(
                    key=str(PurePosixPath(*path.relative_to(self._root).parts)),
                    updated_at=datetime.datetime.fromtimestamp(
                        status.st_mtime, datetime.UTC
                    ),
                    token=_file_token(status),
                )
            )
        return listed

    async def touch(self, key: str) -> bool:
        _validate_key(key)
        return await asyncio.to_thread(self._touch_sync, key)

    def _touch_sync(self, key: str) -> bool:
        path = self._path(key)
        with self._locked(key):
            try:
                status = path.stat()
            except FileNotFoundError:
                return False
            touched_ns = max(time.time_ns(), status.st_mtime_ns + 1)
            os.utime(path, ns=(touched_ns, touched_ns))
            return True

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._delete_sync, key)

    def _delete_sync(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    async def delete_if_unchanged(self, key: str, token: str) -> DeleteOutcome:
        _validate_key(key)
        return await asyncio.to_thread(self._delete_if_unchanged_sync, key, token)

    def _delete_if_unchanged_sync(self, key: str, token: str) -> DeleteOutcome:
        path = self._path(key)
        with self._locked(key):
            try:
                status = path.stat()
            except FileNotFoundError:
                return DeleteOutcome.ABSENT
            if _file_token(status) != token:
                return DeleteOutcome.REFUSED
            path.unlink()
            return DeleteOutcome.DELETED


def _file_token(status: os.stat_result) -> str:
    """The filesystem store's token: the file's inode and nanosecond mtime."""
    return f"{status.st_ino}:{status.st_mtime_ns}"


class GcsObjectStore:
    """GCS adapter using generation preconditions without event-loop blocking.

    A listing's update time is the object's `updated`, which a metadata
    change advances, and its token is the object's generation and
    metageneration. `touch` patches one custom metadata field, which advances
    `updated` and the metageneration without rewriting the content, and
    `delete_if_unchanged` deletes with both as preconditions, so a touch after
    the listing makes the delete fail its precondition. Any metadata change
    made outside this code changes the token too; it only makes a sweep keep
    an object longer.

    The client retries a conditional delete on a transient error. When an
    attempt removed the object but its response was lost, the retry finds
    nothing and the delete reports `ABSENT`, so a sweep's deleted count can
    fall short of what it removed.
    """

    # The custom metadata field `touch` sets to the instant of the touch.
    TOUCHED_METADATA_KEY = "touched"

    _MAX_COHERENT_READ_ATTEMPTS = 3

    def __init__(
        self,
        bucket_name: str,
        *,
        client: storage.Client | None = None,
    ) -> None:
        if client is None:
            from google.cloud import storage

            client = storage.Client()
        self._client = client
        self._bucket = self._client.bucket(bucket_name)

    async def read(self, key: str) -> StoredObject | None:
        _validate_key(key)
        return await asyncio.to_thread(self._read_sync, key)

    def _read_sync(self, key: str) -> StoredObject | None:
        from google.api_core import exceptions as google_exceptions

        for _attempt in range(self._MAX_COHERENT_READ_ATTEMPTS):
            blob = self._bucket.get_blob(key)
            if blob is None:
                return None
            generation = blob.generation
            if generation is None:
                raise RuntimeError(f"GCS object has no generation: {key}")
            try:
                data = blob.download_as_bytes(if_generation_match=generation)
            except google_exceptions.NotFound:
                continue
            except google_exceptions.PreconditionFailed:
                continue
            return StoredObject(data=data, version=str(generation))
        raise RuntimeError(f"GCS object changed during repeated reads: {key}")

    async def exists(self, key: str) -> bool:
        _validate_key(key)
        # A metadata request; the object's content is never downloaded.
        return await asyncio.to_thread(self._bucket.blob(key).exists)

    async def compare_and_swap(
        self,
        key: str,
        *,
        expected_version: str | None,
        data: bytes,
    ) -> str:
        _validate_key(key)
        return await asyncio.to_thread(
            self._compare_and_swap_sync, key, expected_version, data
        )

    def _compare_and_swap_sync(
        self, key: str, expected_version: str | None, data: bytes
    ) -> str:
        from google.api_core import exceptions as google_exceptions

        blob = self._bucket.blob(key)
        generation_match = 0 if expected_version is None else int(expected_version)
        try:
            blob.upload_from_string(data, if_generation_match=generation_match)
        except google_exceptions.PreconditionFailed as error:
            raise VersionConflictError(key) from error
        if blob.generation is None:
            raise RuntimeError(f"GCS write returned no generation: {key}")
        return str(blob.generation)

    async def list(self, prefix: str) -> builtins.list[ListedObject]:
        _validate_key(prefix)
        return await asyncio.to_thread(self._list_sync, prefix)

    def _list_sync(self, prefix: str) -> builtins.list[ListedObject]:
        listed = []
        for blob in self._bucket.list_blobs(prefix=prefix):
            if blob.updated is None:
                raise RuntimeError(f"GCS object has no update time: {blob.name}")
            if blob.generation is None or blob.metageneration is None:
                raise RuntimeError(f"GCS object has no generation: {blob.name}")
            listed.append(
                ListedObject(
                    key=blob.name,
                    updated_at=blob.updated.astimezone(datetime.UTC),
                    token=f"{blob.generation}:{blob.metageneration}",
                )
            )
        return listed

    async def touch(self, key: str) -> bool:
        _validate_key(key)
        return await asyncio.to_thread(self._touch_sync, key)

    def _touch_sync(self, key: str) -> bool:
        from google.api_core import exceptions as google_exceptions
        from google.cloud.storage.retry import DEFAULT_RETRY

        blob = self._bucket.blob(key)
        blob.metadata = {
            self.TOUCHED_METADATA_KEY: datetime.datetime.now(datetime.UTC).isoformat()
        }
        try:
            # Repeating a touch only touches again, so retrying is safe.
            blob.patch(retry=DEFAULT_RETRY)
        except google_exceptions.NotFound:
            return False
        return True

    async def delete(self, key: str) -> None:
        _validate_key(key)
        await asyncio.to_thread(self._delete_sync, key)

    def _delete_sync(self, key: str) -> None:
        from google.api_core import exceptions as google_exceptions

        try:
            self._bucket.blob(key).delete()
        except google_exceptions.NotFound:
            # Another sweep, or a retry of this one, already removed it.
            pass

    async def delete_if_unchanged(self, key: str, token: str) -> DeleteOutcome:
        _validate_key(key)
        return await asyncio.to_thread(self._delete_if_unchanged_sync, key, token)

    def _delete_if_unchanged_sync(self, key: str, token: str) -> DeleteOutcome:
        from google.api_core import exceptions as google_exceptions

        generation, metageneration = token.split(":")
        try:
            self._bucket.blob(key).delete(
                if_generation_match=int(generation),
                if_metageneration_match=int(metageneration),
            )
        except google_exceptions.PreconditionFailed:
            # Written, touched, or changed by the bucket since the listing.
            return DeleteOutcome.REFUSED
        except google_exceptions.NotFound:
            # Another sweep, or a retry of this one, already removed it.
            return DeleteOutcome.ABSENT
        return DeleteOutcome.DELETED


@cache
def gcs_store(bucket: str) -> GcsObjectStore:
    """Reuse the GCS client and connection pool for each bucket in this process.

    Capture writes through this store and local hydration reads through it, so
    one process holds at most one client per bucket.
    """
    return GcsObjectStore(bucket)


@cache
def memory_store() -> MemoryObjectStore:
    """Return the one in-memory store this process shares.

    The local entry point writes and reads the same store from one process, so
    the `memory` locator must resolve to a single instance rather than a new
    empty store per call.
    """
    return MemoryObjectStore()


def object_store(locator: str) -> ObjectStore:
    """Resolve one store locator to the store it names.

    Args:
        locator: `memory` for the process-wide in-memory store, a path
            containing `/` for a filesystem store rooted there, or a bare name
            for a GCS bucket.

    Returns:
        The store the locator names. GCS stores and the memory store are cached
        per process; a filesystem store holds no connection to reuse.
    """
    if locator == MEMORY_LOCATOR:
        return memory_store()
    if "/" in locator:
        return FilesystemObjectStore(locator)
    return gcs_store(locator)
