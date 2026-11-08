"""A feed's lifecycle as one explicit state, and its pure transitions.

A feed is always in exactly one of four states:

- `Unfetched`: this process has never attempted a fetch, and it is due now.
- `Held`: restored from the published manifest, not yet due, and holding no
  frame in this process; the published generation keeps serving its frame.
- `Fetched`: the last attempt succeeded and the frame is current.
- `Failing`: the last one or more attempts failed; it keeps the last good
  frame when this process fetched one, and retries on the shared ladder.

Transitions take the clock as a parameter and never read it, so the table is
testable without patching time. See ARCHITECTURE.md section 6, "Feed
Lifecycle", and DATA_PIPELINE.md, "Schedule restoration".
"""

import dataclasses
import datetime
from typing import Protocol, assert_never

import pandas as pd

# The shared retry ladder after a failed attempt, indexed by the failure count.
# A feed's own interval caps every step, so retries are never less frequent
# than its ordinary refresh cadence.
FEED_RETRY_INTERVALS = (
    datetime.timedelta(minutes=1),
    datetime.timedelta(minutes=2),
    datetime.timedelta(minutes=5),
    datetime.timedelta(minutes=10),
    datetime.timedelta(minutes=20),
    datetime.timedelta(minutes=30),
)


@dataclasses.dataclass(frozen=True)
class Unfetched:
    """Never attempted in this process; due now."""


@dataclasses.dataclass(frozen=True)
class Held:
    """Restored from the manifest and not due; the published frame stands.

    Attributes:
        due_at: Naive UTC instant the feed falls due, or None when it never
            refreshes.
    """

    due_at: datetime.datetime | None


@dataclasses.dataclass(frozen=True, eq=False)
class Fetched:
    """The last attempt succeeded.

    Equality is identity, because a DataFrame has no single truth value.

    Attributes:
        frame: The served frame.
        fetched_at: Naive UTC instant of the successful fetch.
        due_at: Naive UTC instant of the next refresh, or None when the feed
            never refreshes.
    """

    frame: pd.DataFrame
    fetched_at: datetime.datetime
    due_at: datetime.datetime | None


@dataclasses.dataclass(frozen=True)
class Failing:
    """The last `failures` attempts failed.

    Attributes:
        last_good: The last successful fetch in this process, or None when
            there was none or the state was restored from a manifest, whose
            frames live in the store.
        failures: Consecutive failed attempts, at least one.
        error: Message of the last failure.
        exception: The live exception of the last failure, or None when the
            state was restored.
        due_at: Naive UTC instant of the next retry.
    """

    last_good: Fetched | None
    failures: int
    error: str
    exception: Exception | None
    due_at: datetime.datetime


type FeedState = Unfetched | Held | Fetched | Failing


class ScheduleEntry(Protocol):
    """What restoration reads from a published feed entry (`FeedObject`)."""

    @property
    def source_identity(self) -> str: ...

    @property
    def fetch_timestamp(self) -> datetime.datetime: ...

    @property
    def next_fetch_after(self) -> datetime.datetime | None: ...

    @property
    def consecutive_failures(self) -> int: ...

    @property
    def last_error(self) -> str | None: ...


def retry_delay(
    failures: int, interval: datetime.timedelta | None
) -> datetime.timedelta:
    """Return the ladder step for a failure count, capped at the interval.

    Args:
        failures: Consecutive failed attempts, at least one.
        interval: The feed's refresh interval, or None if it never refreshes.

    Returns:
        How long after this failure the next attempt falls due.
    """
    delay = FEED_RETRY_INTERVALS[min(failures - 1, len(FEED_RETRY_INTERVALS) - 1)]
    if interval is not None:
        delay = min(delay, interval)
    return delay


def after_success(
    state: FeedState,
    frame: pd.DataFrame,
    now: datetime.datetime,
    interval: datetime.timedelta | None,
) -> Fetched:
    """Return the state after a successful fetch from any state.

    Args:
        state: The state before the attempt; success discards it whole.
        frame: The frame the attempt produced.
        now: Naive UTC instant of the success.
        interval: The feed's refresh interval, or None if it never refreshes.

    Returns:
        The fetched state, due again one interval from now.
    """
    del state  # Success resets every prior state alike.
    return Fetched(
        frame=frame,
        fetched_at=now,
        due_at=None if interval is None else now + interval,
    )


def after_failure(
    state: FeedState,
    error: Exception,
    now: datetime.datetime,
    interval: datetime.timedelta | None,
) -> Failing:
    """Return the state after a failed attempt.

    The failure count climbs from the previous state's, including a count
    restored from the manifest, so the ladder advances across runs.

    Args:
        state: The state before the attempt.
        error: The exception the attempt raised.
        now: Naive UTC instant of the failure.
        interval: The feed's refresh interval, or None if it never refreshes.

    Returns:
        The failing state, keeping any last good frame, due one ladder step
        from now.
    """
    match state:
        case Unfetched() | Held():
            last_good, previous = None, 0
        case Fetched():
            last_good, previous = state, 0
        case Failing():
            last_good, previous = state.last_good, state.failures
        case _:
            assert_never(state)
    failures = previous + 1
    return Failing(
        last_good=last_good,
        failures=failures,
        error=str(error),
        exception=error,
        due_at=now + retry_delay(failures, interval),
    )


def is_due(state: FeedState, now: datetime.datetime) -> bool:
    """Whether a feed in `state` should attempt a fetch at `now`.

    Args:
        state: The feed's state.
        now: Naive UTC instant to judge against.

    Returns:
        True for a feed never attempted, or one whose due time has arrived.
    """
    match state:
        case Unfetched():
            return True
        case Held(due_at=due_at) | Fetched(due_at=due_at):
            return due_at is not None and now >= due_at
        case Failing(due_at=due_at):
            return now >= due_at
        case _:
            assert_never(state)


def _naive_utc(instant: datetime.datetime) -> datetime.datetime:
    """Convert a manifest's aware instant to the feeds' naive UTC."""
    if instant.tzinfo is None:
        return instant
    return instant.astimezone(datetime.UTC).replace(tzinfo=None)


def restored_state(
    entry: ScheduleEntry | None,
    *,
    source_identity: str,
    interval: datetime.timedelta | None,
    now: datetime.datetime,
    next_run: datetime.datetime,
) -> FeedState:
    """Return the state a fresh feed adopts from its published manifest entry.

    A failing entry restores its failure count and error, so the next failure
    climbs the ladder rather than restarting it, and its due time has no
    interval ceiling: the ladder already caps it. One due before the next run
    starts is due now. A successful entry is held until its due time, which is
    never later than its fetch time plus the feed's current interval, so a
    changed interval takes effect on the next run; one due before the next run
    starts is unfetched, so it fetches. A successful entry that names no due
    time from a feed with no interval never refreshes.

    Args:
        entry: The feed's entry in the current generation's manifest, or None.
        source_identity: The feed's own citation key, which the entry must
            name to be restored.
        interval: The feed's current refresh interval, or None.
        now: Naive UTC instant restoration runs at.
        next_run: Naive UTC instant the next run starts; a feed due before it
            is due now rather than waiting a whole cadence past its time.

    Returns:
        The restored state.
    """
    if entry is None or entry.source_identity != source_identity:
        return Unfetched()
    next_fetch_after = (
        None if entry.next_fetch_after is None else _naive_utc(entry.next_fetch_after)
    )
    if entry.consecutive_failures > 0:
        due_at = now if next_fetch_after is None else next_fetch_after
        if due_at <= next_run:
            due_at = min(due_at, now)
        return Failing(
            last_good=None,
            failures=entry.consecutive_failures,
            error=entry.last_error or "",
            exception=None,
            due_at=due_at,
        )
    candidates = [] if next_fetch_after is None else [next_fetch_after]
    if interval is not None:
        candidates.append(_naive_utc(entry.fetch_timestamp) + interval)
    if not candidates:
        return Held(due_at=None)
    due_at = min(candidates)
    if due_at <= next_run:
        return Unfetched()
    return Held(due_at=due_at)
