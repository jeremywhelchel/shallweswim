"""Frames derived from a feed's frame, cached per version of that frame.

A derived frame (the minute tide curve, the current prediction columns) is
computed once per fetched frame and read many times. `DerivedFrameCache` holds
one, as one explicit state:

- `Empty`: nothing has been derived yet.
- `Valid`: `value` was derived from the frame at `version`.
- `Unavailable`: the frame at `version` cannot yield one
  (`DataUnavailableError`), so the cache does not retry until the frame changes.

`refresh` is compute-then-commit: it writes the version and the value together
only after the computation returns, so an unexpected error leaves the previous
state and propagates, and the next call computes again. See ARCHITECTURE.md
section 5, "Current Phase Semantics".
"""

import dataclasses
import datetime
from collections.abc import Callable
from typing import Protocol

import pandas as pd

from shallweswim.core.queries import DataUnavailableError


@dataclasses.dataclass(frozen=True)
class FrameVersion:
    """Identifies one served frame of one feed.

    Attributes:
        fetch_timestamp: Naive UTC instant the frame was fetched.
        data_id: `id()` of the frame object, which tells two frames with the
            same fetch time apart.
    """

    fetch_timestamp: datetime.datetime
    data_id: int


class VersionedFeed(Protocol):
    """What a frame version is read from: a feed's derived properties."""

    @property
    def has_data(self) -> bool: ...

    @property
    def fetch_timestamp(self) -> datetime.datetime | None: ...

    @property
    def values(self) -> pd.DataFrame: ...


def frame_version(feed: VersionedFeed | None) -> FrameVersion | None:
    """Return the version of the frame a feed serves, or None without one.

    Args:
        feed: The feed, or None when it is not configured.

    Returns:
        The served frame's version, taken from the feed's last good fetch.
    """
    if feed is None or not feed.has_data:
        return None
    fetch_timestamp = feed.fetch_timestamp
    if fetch_timestamp is None:
        return None
    return FrameVersion(fetch_timestamp=fetch_timestamp, data_id=id(feed.values))


@dataclasses.dataclass(frozen=True)
class Empty:
    """Nothing derived yet."""


@dataclasses.dataclass(frozen=True, eq=False)
class Valid[T]:
    """`value` was derived from the frame at `version`.

    Equality is identity, because a DataFrame has no single truth value.
    """

    version: FrameVersion
    value: T


@dataclasses.dataclass(frozen=True)
class Unavailable:
    """The frame at `version` cannot yield a derived value.

    Attributes:
        version: The frame the computation declined.
        reason: The `DataUnavailableError` message.
    """

    version: FrameVersion
    reason: str


type DerivedState[T] = Empty | Valid[T] | Unavailable


class DerivedFrameCache[T]:
    """One derived value, recomputed when its source frame's version changes."""

    def __init__(self) -> None:
        """Start empty."""
        self._state: DerivedState[T] = Empty()

    @property
    def state(self) -> DerivedState[T]:
        """The cache's state."""
        return self._state

    def refresh(self, version: FrameVersion, compute: Callable[[], T]) -> bool:
        """Derive the value for `version` unless the state already covers it.

        Compute-then-commit: the version and value are written together only
        after `compute` returns. `DataUnavailableError` commits `Unavailable`
        for the version; any other exception commits nothing and propagates,
        so the previous state stands and the next call computes again.

        Args:
            version: The source frame's current version.
            compute: Derives the value from that frame.

        Returns:
            True if this call computed, False if the state already covered
            `version`.

        Raises:
            Exception: Whatever `compute` raises, other than
                `DataUnavailableError`.
        """
        match self._state:
            case Valid(version=held) | Unavailable(version=held) if held == version:
                return False
            case _:
                pass
        try:
            value = compute()
        except DataUnavailableError as e:
            self._state = Unavailable(version=version, reason=str(e))
            return True
        self._state = Valid(version=version, value=value)
        return True

    def clear(self) -> None:
        """Return to `Empty`, so the next refresh computes."""
        self._state = Empty()
