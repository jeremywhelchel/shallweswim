"""Web-side serving state: the loaded generation and its request-elected refresh.

Everything the web serves comes from here. `SnapshotState` holds one
`ServingState`: `Empty` until a load succeeds, then `Loaded`, which carries the
generation, the read-only per-location managers built from it, and when this
instance loaded it. An HTTP middleware elects one request per check interval to
bring it up to date. The state is replaced, never mutated: a check that finds a
new generation builds every manager first and then publishes the new `Loaded`
with one assignment, so a request that read the state sees one whole
generation, and one running during a swap finishes on the generation it started
with.

A check in flight is not a state of its own: it is the lock, held for the
duration of one bounded check, and `check_and_refresh` returns at once while it
is held. Every check is bounded, the startup load by
`INITIAL_LOAD_TIMEOUT_SECONDS` and an elected refresh by
`REFRESH_TIMEOUT_SECONDS`, so a hung store read cannot hold the lock and stall
refresh for the instance's life.
"""

import asyncio
import dataclasses
import datetime
import logging
import time
from collections.abc import Mapping
from types import MappingProxyType
from typing import assert_never

from shallweswim import config as config_lib
from shallweswim import events
from shallweswim.snapshot.load import LoadedSnapshot, load_generation, read_pointer
from shallweswim.snapshot.manager import SnapshotLocationManager
from shallweswim.snapshot.model import CurrentPointer, SupersededManifest
from shallweswim.snapshot.store import SnapshotStore

# How long a loaded generation is served before an arriving request is elected
# to check the pointer again.
CHECK_INTERVAL_SECONDS = 60.0

# The startup load is bounded so a slow or unreachable bucket cannot delay the
# instance. The instance then starts with no generation and serves nothing
# until an elected request loads one.
INITIAL_LOAD_TIMEOUT_SECONDS = 20.0

# An elected refresh is bounded so a hung store read releases the lock instead
# of stalling every later check. The elected request awaits the check, and a
# refresh can read a whole generation, which is what the startup bound already
# allows for; past that, serving the held generation for one more interval is
# better than holding the request longer.
REFRESH_TIMEOUT_SECONDS = 20.0

_NO_MANAGERS: Mapping[str, SnapshotLocationManager] = MappingProxyType({})


@dataclasses.dataclass(frozen=True)
class Empty:
    """No generation is loaded, so the instance has nothing to serve."""


@dataclasses.dataclass(frozen=True)
class Loaded:
    """A loaded generation and the managers that serve it.

    `managers` may be empty when no location in the generation is configured
    in this build; the instance then holds a generation but serves no location.
    """

    snapshot: LoadedSnapshot
    managers: Mapping[str, SnapshotLocationManager]
    loaded_at: datetime.datetime


type ServingState = Empty | Loaded


def loaded_state(snapshot: LoadedSnapshot, loaded_at: datetime.datetime) -> Loaded:
    """Build the state that serves `snapshot`, loaded at `loaded_at`.

    One read-only manager is built per published, configured location. A
    configured location the generation does not carry simply has no manager,
    as does a published location this build no longer configures.
    """
    managers = MappingProxyType(
        {
            code: SnapshotLocationManager(
                config_lib.CONFIGS[code],
                location,
                snapshot.frames[code],
                snapshot.plots[code],
                loaded_at,
            )
            for code, location in snapshot.manifest.locations.items()
            if code in config_lib.CONFIGS
        }
    )
    return Loaded(snapshot=snapshot, managers=managers, loaded_at=loaded_at)


def held_snapshot(state: ServingState) -> LoadedSnapshot | None:
    """The generation `state` holds, or None when it is empty."""
    match state:
        case Empty():
            return None
        case Loaded(snapshot=snapshot):
            return snapshot
        case _:
            assert_never(state)


class SnapshotState:
    """One instance's loaded generation, refreshed on elected requests."""

    def __init__(self, store: SnapshotStore) -> None:
        """Hold an empty state over `store` until the first load succeeds."""
        self._store = store
        self._lock = asyncio.Lock()
        self._state: ServingState = Empty()
        # The check schedule: when the last check finished, successful or not.
        self._last_check = time.monotonic()

    @property
    def serving(self) -> ServingState:
        """The current serving state."""
        return self._state

    @property
    def managers(self) -> Mapping[str, SnapshotLocationManager]:
        """The loaded generation's managers, empty while none is loaded."""
        state = self._state
        match state:
            case Empty():
                return _NO_MANAGERS
            case Loaded(managers=managers):
                return managers
            case _:
                assert_never(state)

    @property
    def generation_id(self) -> str | None:
        """The loaded generation's id, or None while none is loaded."""
        snapshot = held_snapshot(self._state)
        return None if snapshot is None else snapshot.manifest.generation_id

    @property
    def published_at(self) -> datetime.datetime | None:
        """When the loaded generation was published, or None without one."""
        snapshot = held_snapshot(self._state)
        return None if snapshot is None else snapshot.manifest.published_at

    @property
    def loaded_at(self) -> datetime.datetime | None:
        """When this instance loaded its generation, or None without one."""
        state = self._state
        match state:
            case Empty():
                return None
            case Loaded(loaded_at=loaded_at):
                return loaded_at
            case _:
                assert_never(state)

    async def initial_load(
        self,
        timeout: float = INITIAL_LOAD_TIMEOUT_SECONDS,
        *,
        empty_severity: int = logging.ERROR,
    ) -> None:
        """Load the current generation once, bounded by `timeout`.

        A failure, a timeout, or a store with no current pointer (or one
        naming a manifest an older schema version wrote) leaves the instance
        with the generation it already held, if any, and does not raise: the
        instance starts anyway and an elected request tries again a check
        interval later. A failure or timeout is logged at ERROR rather than the
        refresh path's WARNING, because an instance that has loaded no
        generation has nothing to serve.

        Args:
            timeout: Seconds to bound the load by.
            empty_severity: Level a store with no current pointer, or one
                naming a superseded manifest, is logged at. ERROR by default,
                for the same reason; a caller that expects an empty store,
                because it is about to publish into it, passes a lower one.
        """
        async with self._lock:
            await self._check(
                timeout, severity=logging.ERROR, empty_severity=empty_severity
            )

    async def check_and_refresh(self) -> None:
        """Check the pointer if the interval elapsed and no check is running.

        Returns immediately when another request is already checking, so a
        burst of concurrent requests performs one check between them. The check
        is bounded by `REFRESH_TIMEOUT_SECONDS`, so the lock is always released.
        """
        if time.monotonic() - self._last_check < CHECK_INTERVAL_SECONDS:
            return
        # The lock is acquired without suspending when it is free, so a caller
        # that sees it unheld is the one that takes it.
        if self._lock.locked():
            return
        async with self._lock:
            if time.monotonic() - self._last_check < CHECK_INTERVAL_SECONDS:
                return
            await self._check(
                REFRESH_TIMEOUT_SECONDS,
                severity=logging.WARNING,
                empty_severity=logging.WARNING,
            )

    async def _check(
        self, timeout: float, *, severity: int, empty_severity: int
    ) -> None:
        """Read the pointer and adopt a new generation, logging what it did.

        Every attempt, successful or not, schedules the next check a full
        interval later, so a failing bucket is not retried on every request.

        Args:
            timeout: Seconds to bound the whole check by.
            severity: Level a failed attempt is logged at.
            empty_severity: Level a store with no current pointer, or one
                naming a superseded manifest, is logged at.
        """
        started = time.monotonic()
        held = held_snapshot(self._state)
        pointer: CurrentPointer | None = None
        # Kept so a failure can tell this bound's expiry from a TimeoutError
        # raised inside it, such as a store client's own socket timeout.
        bound = asyncio.timeout(timeout)
        try:
            async with bound:
                pointer = await read_pointer(self._store)
                if pointer is None:
                    _log_no_pointer(held, empty_severity)
                    return
                if (
                    held is not None
                    and pointer.generation_id == held.pointer.generation_id
                ):
                    logging.debug(
                        f"[snapshot] generation unchanged: {pointer.generation_id}"
                    )
                    return
                snapshot = await load_generation(self._store, pointer, held)
                if isinstance(snapshot, SupersededManifest):
                    _log_superseded(snapshot, held, empty_severity)
                    return
            new_state = loaded_state(snapshot, datetime.datetime.now(datetime.UTC))
        except Exception as error:
            # The readiness-blocking startup load is ERROR, because an instance
            # that loaded no generation has nothing to serve; a failed refresh
            # over an already loaded generation stays WARNING and pages through
            # the bundle-age alert instead.
            _log_failure(
                error,
                timeout if bound.expired() else None,
                severity,
                started,
                pointer,
                held,
            )
            return
        finally:
            self._last_check = time.monotonic()

        self._state = new_state
        manifest = new_state.snapshot.manifest
        objects_read = new_state.snapshot.objects_read
        age_seconds = int((new_state.loaded_at - manifest.published_at).total_seconds())
        logging.info(
            f"[snapshot] loaded generation {manifest.generation_id}"
            f" ({objects_read} objects, {age_seconds}s behind)",
            extra=_event(
                events.OUTCOME_SUCCESS,
                started,
                generation_id=manifest.generation_id,
                age_seconds=age_seconds,
                record_count=objects_read,
            ),
        )


def _log_no_pointer(held: LoadedSnapshot | None, severity: int) -> None:
    """Log a store with no current pointer, once for the check that found it.

    With no generation loaded the instance has nothing to serve. Over a loaded
    one the pointer has vanished since it was loaded, and the instance keeps
    serving what it holds.
    """
    if held is None:
        logging.log(
            severity,
            "[snapshot] no generation published yet (no current pointer);"
            " nothing to serve",
        )
    else:
        logging.log(
            severity,
            "[snapshot] current pointer is missing; still serving generation"
            f" {held.manifest.generation_id}",
        )


def _log_superseded(
    superseded: SupersededManifest, held: LoadedSnapshot | None, severity: int
) -> None:
    """Log a pointer naming a manifest an older schema version wrote.

    It is treated as no generation published: with nothing loaded the
    instance has nothing to serve until the job publishes one of this
    version, and over a loaded one the instance keeps serving what it holds.
    """
    header = superseded.header
    serving = (
        "nothing to serve"
        if held is None
        else f"still serving generation {held.manifest.generation_id}"
    )
    logging.log(
        severity,
        f"[snapshot] current generation {header.generation_id} has superseded"
        f" schema version {header.schema_version}; {serving}",
    )


def _log_failure(
    error: Exception,
    expired_timeout: float | None,
    severity: int,
    started: float,
    pointer: CurrentPointer | None,
    held: LoadedSnapshot | None,
) -> None:
    """Log one failed check as a `failed` load event.

    The event names the generation being loaded when the pointer was read
    before the failure, and otherwise the generation still served; the message
    says which. Only the check's own bound expiring reads as a timeout; any
    other exception, a store client's socket `TimeoutError` included, is
    reported as itself.

    Args:
        error: The exception the check raised.
        expired_timeout: The check's bound in seconds when that bound expired,
            otherwise None.
        severity: Level the event is logged at.
        started: Monotonic instant the check started.
        pointer: The pointer read before the failure, if any.
        held: The generation still served, if any.
    """
    if expired_timeout is not None:
        reason = f"timed out after {expired_timeout:g}s"
    else:
        # An exception with no message, as a bare TimeoutError often is,
        # still names its type.
        reason = str(error) or repr(error)
    generation_id: str | None
    if pointer is not None:
        generation_id = pointer.generation_id
        message = f"[snapshot] load of generation {generation_id} failed: {reason}"
    else:
        generation_id = None if held is None else held.manifest.generation_id
        message = (
            f"[snapshot] load failed before reading the pointer: {reason};"
            f" still serving {generation_id or 'nothing'}"
        )
    logging.log(
        severity,
        message,
        extra=_event(
            events.OUTCOME_FAILED,
            started,
            generation_id=generation_id,
            age_seconds=None,
            record_count=0,
        ),
    )


def _event(
    outcome: str,
    started: float,
    *,
    generation_id: str | None,
    age_seconds: int | None,
    record_count: int,
) -> dict[str, object]:
    """The structured fields of one `snapshot` `load` event.

    `generation_id` is the generation loaded on success. On failure it is the
    generation being loaded when the pointer had been read, and otherwise the
    one still served, None when none is. `age_seconds` is present exactly when
    a generation was loaded, so a metric extractor reading it never has to
    distinguish a missing lag from a zero one. A failed load omits it, as the
    freshness event does for a feed that is absent.
    """
    fields: dict[str, object] = {
        "component": events.COMPONENT_SNAPSHOT,
        "operation": events.OPERATION_LOAD,
        "outcome": outcome,
        "generation_id": generation_id,
        "duration_ms": max(0, round((time.monotonic() - started) * 1000)),
        "record_count": record_count,
    }
    if age_seconds is not None:
        fields["age_seconds"] = age_seconds
    return fields
