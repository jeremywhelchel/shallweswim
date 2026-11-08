"""A feed's lifecycle as one explicit state, and its pure transitions.

A feed is always in exactly one of five states:

- `Unfetched`: this process has never attempted a fetch, and it is due now.
- `Held`: restored from a fetched manifest entry, not yet due, and holding
  no frame in this process; the published generation keeps serving its frame.
- `HeldFailing`: restored from a failing manifest entry and not attempted in
  this process; it keeps the restored failure count so the ladder climbs
  across runs, and the published generation keeps serving its frame.
- `Fetched`: the last attempt succeeded and the frame is current.
- `Failing`: this process's last one or more attempts failed; it keeps the
  last good frame when this process fetched one, and retries on the shared
  ladder.

`run_result` is the one classification of what a run did with a feed:
fetched it, held it because it was not due, never reached it, or failed it.
Snapshot building, the run summary, and (through the hold record snapshot
building writes) the freshness events all match on it, so a feed's manifest
entry, its count, and its freshness outcome cannot disagree.

Transitions take the clock as a parameter and never read it, so the table is
testable without patching time. See ARCHITECTURE.md section 6, "Feed
Lifecycle", and DATA_PIPELINE.md, "Schedule restoration".
"""

import dataclasses
import datetime
import enum
from typing import Literal, Protocol, assert_never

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


@dataclasses.dataclass(frozen=True)
class HeldFailing:
    """Restored from a failing manifest entry; not attempted in this process.

    The run has learned nothing new about the feed, so until it attempts a
    fetch the published entry stands unchanged.

    Attributes:
        failures: Consecutive failed attempts the manifest recorded, at least
            one.
        error: Message of the last recorded failure.
        due_at: Naive UTC instant of the next retry.
    """

    failures: int
    error: str
    due_at: datetime.datetime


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
    """The last `failures` attempts failed, the latest in this process.

    Attributes:
        last_good: The last successful fetch in this process, or None when
            there was none.
        failures: Consecutive failed attempts, at least one, including any
            restored from the manifest.
        error: Message of the last failure.
        exception: The live exception of the last failure.
        due_at: Naive UTC instant of the next retry.
        failed_at: Naive UTC instant of the last failure, which publication
            compares with a newer publisher's fetch of the same feed.
    """

    last_good: Fetched | None
    failures: int
    error: str
    exception: Exception
    due_at: datetime.datetime
    failed_at: datetime.datetime


type FeedState = Unfetched | Held | HeldFailing | Fetched | Failing


class FetchedEntry(Protocol):
    """What restoration reads from a fetched published entry (`FetchedFeedObject`)."""

    @property
    def state(self) -> Literal["fetched"]: ...

    @property
    def source_identity(self) -> str: ...

    @property
    def fetch_timestamp(self) -> datetime.datetime: ...

    @property
    def next_fetch_after(self) -> datetime.datetime | None: ...


class FailingEntry(Protocol):
    """What restoration reads from a failing published entry (`FailingFeedObject`)."""

    @property
    def state(self) -> Literal["failing"]: ...

    @property
    def source_identity(self) -> str: ...

    @property
    def next_fetch_after(self) -> datetime.datetime | None: ...

    @property
    def consecutive_failures(self) -> int: ...

    @property
    def last_error(self) -> str: ...


# A published feed entry, discriminated by its `state` as the manifest is.
type ScheduleEntry = FetchedEntry | FailingEntry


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
        case HeldFailing():
            last_good, previous = None, state.failures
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
        failed_at=now,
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
        case HeldFailing(due_at=due_at) | Failing(due_at=due_at):
            return now >= due_at
        case _:
            assert_never(state)


class FeedRunResult(enum.StrEnum):
    """What one run did with a feed, judged from its state after the cycle.

    Members:
        FETCHED: The run's last attempt succeeded.
        HELD: The run restored the feed from the published generation and it
            is still not due, whether restored successful (`Held`) or failing
            (`HeldFailing`). The published frame is current by the feed's own
            schedule, so it counts as published.
        UNREACHED: The feed is due but the run never attempted it: never
            attempted at all (`Unfetched`), or restored and due (`Held` or
            `HeldFailing` whose due time has arrived). Within one run only a
            defect raised before it in the cycle causes this. The run learned
            nothing about the feed, so its published entry is carried
            unchanged, but nothing vouches that the frame is current, so it
            counts as unpublished and its freshness warns.
        FAILED: The run's last attempt failed (`Failing`); a frame fetched
            earlier in this process may still be served.
    """

    FETCHED = "fetched"
    HELD = "held"
    UNREACHED = "unreached"
    FAILED = "failed"


def run_result(state: FeedState, now: datetime.datetime) -> FeedRunResult:
    """Classify what a run did with a feed left in `state` after its cycle.

    A restored feed (`Held`, `HeldFailing`) is held while it is not due and
    unreached once it is: restoration makes a failing entry due before the
    next run `HeldFailing` due now, so the state alone cannot say whether the
    cycle skipped it legitimately. The caller passes one instant for every
    consumer of a run, so they all classify alike, and that instant is the
    one the cycle began at, after restoration. Restoration holds a feed only
    when it falls due after the next run starts, so at the cycle's start no
    `Held` feed is due, while a `HeldFailing` feed due now that is still in
    that state after the cycle was never attempted. Judged at the cycle's
    end instead, a cycle that outlasted the cadence would classify a
    legitimately held feed as unreached.

    Args:
        state: The feed's state after the run's serving cycle.
        now: Naive UTC instant the cycle began, after schedule restoration.

    Returns:
        The feed's result for this run.
    """
    match state:
        case Fetched():
            return FeedRunResult.FETCHED
        case Held() | HeldFailing():
            if is_due(state, now):
                return FeedRunResult.UNREACHED
            return FeedRunResult.HELD
        case Unfetched():
            return FeedRunResult.UNREACHED
        case Failing():
            return FeedRunResult.FAILED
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

    The entry's `state` decides. A failing entry restores as `HeldFailing`
    with its failure count and error, so the next failure climbs the ladder
    rather than restarting it, and its due time has no interval ceiling: the
    ladder already caps it. One due before the next run starts is due now. A
    fetched entry is held until its due time, which is
    never later than its fetch time plus the feed's current interval, so a
    changed interval takes effect on the next run; one due before the next run
    starts is unfetched, so it fetches. A fetched entry that names no due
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
    match entry.state:
        case "failing":
            due_at = now if next_fetch_after is None else next_fetch_after
            if due_at <= next_run:
                due_at = min(due_at, now)
            return HeldFailing(
                failures=entry.consecutive_failures,
                error=entry.last_error,
                due_at=due_at,
            )
        case "fetched":
            candidates = [] if next_fetch_after is None else [next_fetch_after]
            if interval is not None:
                candidates.append(_naive_utc(entry.fetch_timestamp) + interval)
            if not candidates:
                return Held(due_at=None)
            due_at = min(candidates)
            if due_at <= next_run:
                return Unfetched()
            return Held(due_at=due_at)
        case _:
            assert_never(entry)
