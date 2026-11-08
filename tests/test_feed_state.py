"""The feed lifecycle's transition table, without patching the clock."""

import datetime

import pandas as pd
import pytest

from shallweswim.core.feed_state import (
    FEED_RETRY_INTERVALS,
    Failing,
    FeedRunResult,
    FeedState,
    Fetched,
    Held,
    HeldFailing,
    Unfetched,
    after_failure,
    after_success,
    is_due,
    restored_state,
    retry_delay,
    run_result,
)
from shallweswim.snapshot.model import (
    FailingFeedObject,
    FeedObject,
    FetchedFeedObject,
)

NOW = datetime.datetime(2026, 6, 1, 12, 0)
MINUTE = datetime.timedelta(minutes=1)
TEN_MINUTES = datetime.timedelta(minutes=10)
DAY = datetime.timedelta(days=1)
CADENCE = TEN_MINUTES
NEXT_RUN = NOW + CADENCE
SOURCE = "coops:tides:8518750"
FRAME = pd.DataFrame({"value": [1.0]})
GOOD = Fetched(frame=FRAME, fetched_at=NOW - DAY, due_at=NOW - MINUTE)


def _failing(failures: int, due_at: datetime.datetime = NOW) -> HeldFailing:
    """A failing state as restored from the manifest, not yet attempted."""
    return HeldFailing(
        failures=failures,
        error="station returned no data",
        due_at=due_at,
    )


@pytest.mark.parametrize(
    ("failures", "interval", "expected"),
    [
        (1, None, MINUTE),
        (2, None, 2 * MINUTE),
        (3, None, 5 * MINUTE),
        (4, None, TEN_MINUTES),
        (5, None, 20 * MINUTE),
        (6, None, 30 * MINUTE),
        # The ladder tops out at its last step.
        (40, None, 30 * MINUTE),
        # A feed's own interval caps every step.
        (6, TEN_MINUTES, TEN_MINUTES),
        (2, 3 * MINUTE, 2 * MINUTE),
        (3, 3 * MINUTE, 3 * MINUTE),
    ],
)
def test_retry_delay_climbs_the_ladder_capped_at_the_interval(
    failures: int,
    interval: datetime.timedelta | None,
    expected: datetime.timedelta,
) -> None:
    assert retry_delay(failures, interval) == expected


def test_ladder_steps_are_the_documented_ones() -> None:
    assert [step.total_seconds() / 60 for step in FEED_RETRY_INTERVALS] == [
        1,
        2,
        5,
        10,
        20,
        30,
    ]


@pytest.mark.parametrize(
    "before",
    [Unfetched(), Held(due_at=NOW), Held(due_at=None), GOOD, _failing(3)],
    ids=["unfetched", "held", "held-forever", "fetched", "failing"],
)
@pytest.mark.parametrize(
    ("interval", "due_at"),
    [(TEN_MINUTES, NOW + TEN_MINUTES), (None, None)],
    ids=["refreshing", "never-refreshing"],
)
def test_success_from_any_state_is_fetched_due_one_interval_later(
    before: FeedState,
    interval: datetime.timedelta | None,
    due_at: datetime.datetime | None,
) -> None:
    after = after_success(before, FRAME, NOW, interval)

    assert after.frame is FRAME
    assert after.fetched_at == NOW
    assert after.due_at == due_at


@pytest.mark.parametrize(
    ("before", "failures", "last_good", "delay"),
    [
        (Unfetched(), 1, None, MINUTE),
        (Held(due_at=NOW), 1, None, MINUTE),
        (GOOD, 1, GOOD, MINUTE),
        (Failing(GOOD, 1, "x", RuntimeError("x"), NOW, NOW), 2, GOOD, 2 * MINUTE),
        # A count restored from the manifest keeps climbing the ladder.
        (_failing(3), 4, None, TEN_MINUTES),
        (_failing(5), 6, None, 30 * MINUTE),
        (_failing(6), 7, None, 30 * MINUTE),
    ],
    ids=[
        "unfetched",
        "held",
        "fetched",
        "failing-in-process",
        "restored-3",
        "restored-5",
        "restored-top",
    ],
)
def test_failure_climbs_from_the_previous_count_and_keeps_the_last_good_frame(
    before: FeedState,
    failures: int,
    last_good: Fetched | None,
    delay: datetime.timedelta,
) -> None:
    error = RuntimeError("provider down")

    after = after_failure(before, error, NOW, DAY)

    assert after.failures == failures
    assert after.last_good is last_good
    assert after.error == "provider down"
    assert after.exception is error
    assert after.due_at == NOW + delay


def test_failure_retry_is_capped_at_the_interval() -> None:
    after = after_failure(_failing(5), RuntimeError("x"), NOW, 3 * MINUTE)

    assert after.due_at == NOW + 3 * MINUTE


@pytest.mark.parametrize(
    ("state", "due"),
    [
        (Unfetched(), True),
        (Held(due_at=None), False),
        (Held(due_at=NOW + MINUTE), False),
        (Held(due_at=NOW), True),
        (Held(due_at=NOW - MINUTE), True),
        (Fetched(FRAME, NOW, None), False),
        (Fetched(FRAME, NOW, NOW + MINUTE), False),
        (Fetched(FRAME, NOW - DAY, NOW - MINUTE), True),
        (_failing(1, NOW + MINUTE), False),
        (_failing(1, NOW), True),
        (_failing(1, NOW - MINUTE), True),
        (Failing(None, 1, "x", RuntimeError("x"), NOW + MINUTE, NOW), False),
        (Failing(None, 1, "x", RuntimeError("x"), NOW, NOW), True),
    ],
    ids=[
        "unfetched",
        "held-forever",
        "held-later",
        "held-now",
        "held-past",
        "fetched-forever",
        "fetched-later",
        "fetched-past",
        "failing-later",
        "failing-now",
        "failing-past",
        "attempted-failing-later",
        "attempted-failing-now",
    ],
)
def test_is_due(state: FeedState, due: bool) -> None:
    assert is_due(state, NOW) is due


def _aware(instant: datetime.datetime) -> datetime.datetime:
    return instant.replace(tzinfo=datetime.UTC)


def _entry(
    *,
    fetched_at: datetime.datetime,
    next_fetch_after: datetime.datetime | None,
    source_identity: str = SOURCE,
) -> FetchedFeedObject:
    """A fetched published entry; times are given as naive UTC and stored aware."""
    return FetchedFeedObject(
        key="published/objects/sha256-0.parquet",
        size_bytes=1,
        source_identity=source_identity,
        fetch_timestamp=_aware(fetched_at),
        next_fetch_after=None if next_fetch_after is None else _aware(next_fetch_after),
        expiration_seconds=600.0,
        record_count=1,
        timezone="US/Eastern",
        historical=None,
    )


def _failing_entry(
    *,
    fetched_at: datetime.datetime,
    next_fetch_after: datetime.datetime | None,
    consecutive_failures: int,
    last_error: str,
) -> FailingFeedObject:
    """A failing published entry; times are given as naive UTC and stored aware."""
    return FailingFeedObject(
        **_entry(fetched_at=fetched_at, next_fetch_after=next_fetch_after).model_dump(
            exclude={"state"}
        ),
        consecutive_failures=consecutive_failures,
        last_error=last_error,
    )


@pytest.mark.parametrize(
    ("entry", "interval", "expected"),
    [
        pytest.param(None, DAY, Unfetched(), id="no-entry"),
        pytest.param(
            _entry(
                fetched_at=NOW,
                next_fetch_after=NOW + DAY,
                source_identity="coops:tides:other",
            ),
            DAY,
            Unfetched(),
            id="other-source",
        ),
        # Successful entries.
        pytest.param(
            _entry(fetched_at=NOW - MINUTE, next_fetch_after=NOW + DAY - MINUTE),
            DAY,
            Held(due_at=NOW + DAY - MINUTE),
            id="held-until-due",
        ),
        pytest.param(
            _entry(fetched_at=NOW - MINUTE, next_fetch_after=NOW + 5 * MINUTE),
            TEN_MINUTES,
            Unfetched(),
            id="due-before-next-run",
        ),
        pytest.param(
            _entry(fetched_at=NOW - MINUTE, next_fetch_after=NOW + 2 * DAY),
            DAY,
            Held(due_at=NOW - MINUTE + DAY),
            id="interval-ceiling",
        ),
        pytest.param(
            _entry(fetched_at=NOW - DAY, next_fetch_after=NOW + DAY),
            TEN_MINUTES,
            Unfetched(),
            id="interval-ceiling-already-due",
        ),
        pytest.param(
            _entry(fetched_at=NOW - MINUTE, next_fetch_after=None),
            None,
            Held(due_at=None),
            id="never-refreshes",
        ),
        pytest.param(
            _entry(fetched_at=NOW - MINUTE, next_fetch_after=None),
            DAY,
            Held(due_at=NOW - MINUTE + DAY),
            id="interval-now-set",
        ),
        pytest.param(
            _entry(fetched_at=NOW - MINUTE, next_fetch_after=NOW + DAY),
            None,
            Held(due_at=NOW + DAY),
            id="interval-now-unset",
        ),
        # Failing entries keep their count and error.
        pytest.param(
            _failing_entry(
                fetched_at=NOW - DAY,
                next_fetch_after=NOW + 20 * MINUTE,
                consecutive_failures=5,
                last_error="station returned no data",
            ),
            DAY,
            _failing(5, NOW + 20 * MINUTE),
            id="failing-not-due",
        ),
        pytest.param(
            _failing_entry(
                fetched_at=NOW - 2 * DAY,
                next_fetch_after=NOW + 20 * MINUTE,
                consecutive_failures=5,
                last_error="station returned no data",
            ),
            TEN_MINUTES,
            # No interval ceiling: fetch time plus interval is long past.
            _failing(5, NOW + 20 * MINUTE),
            id="failing-no-ceiling",
        ),
        pytest.param(
            _failing_entry(
                fetched_at=NOW - DAY,
                next_fetch_after=NOW + 5 * MINUTE,
                consecutive_failures=3,
                last_error="station returned no data",
            ),
            DAY,
            # Due before the next run, so due now.
            _failing(3, NOW),
            id="failing-due-before-next-run",
        ),
        pytest.param(
            _failing_entry(
                fetched_at=NOW - DAY,
                next_fetch_after=NOW - 5 * MINUTE,
                consecutive_failures=3,
                last_error="station returned no data",
            ),
            DAY,
            _failing(3, NOW - 5 * MINUTE),
            id="failing-overdue",
        ),
        pytest.param(
            _failing_entry(
                fetched_at=NOW - DAY,
                next_fetch_after=None,
                consecutive_failures=2,
                last_error="station returned no data",
            ),
            DAY,
            HeldFailing(2, "station returned no data", NOW),
            id="failing-without-due-time",
        ),
    ],
)
def test_restored_state(
    entry: FeedObject | None,
    interval: datetime.timedelta | None,
    expected: FeedState,
) -> None:
    restored = restored_state(
        entry,
        source_identity=SOURCE,
        interval=interval,
        now=NOW,
        next_run=NEXT_RUN,
    )

    assert restored == expected


def test_a_restored_failure_climbs_the_ladder_on_the_next_failure() -> None:
    """The count survives the process boundary, so retries back off."""
    entry = _failing_entry(
        fetched_at=NOW - DAY,
        next_fetch_after=NOW - MINUTE,
        consecutive_failures=4,
        last_error="station returned no data",
    )
    restored = restored_state(
        entry, source_identity=SOURCE, interval=DAY, now=NOW, next_run=NEXT_RUN
    )
    assert is_due(restored, NOW)

    after = after_failure(restored, RuntimeError("still down"), NOW, DAY)

    assert after.failures == 5
    assert after.due_at == NOW + 20 * MINUTE


@pytest.mark.parametrize(
    ("state", "result"),
    [
        # Due but never attempted: only a defect earlier in the cycle does this.
        (Unfetched(), FeedRunResult.UNREACHED),
        (Held(due_at=NOW + MINUTE), FeedRunResult.HELD),
        # Restored failing and not attempted: the run learned nothing new.
        (_failing(2, NOW + DAY), FeedRunResult.HELD),
        # Restored and due, yet not attempted: the cycle never reached it.
        (_failing(2, NOW), FeedRunResult.UNREACHED),
        (Held(due_at=NOW), FeedRunResult.UNREACHED),
        (GOOD, FeedRunResult.FETCHED),
        (
            Failing(None, 1, "x", RuntimeError("x"), NOW + MINUTE, NOW),
            FeedRunResult.FAILED,
        ),
        (
            Failing(GOOD, 1, "x", RuntimeError("x"), NOW + MINUTE, NOW),
            FeedRunResult.FAILED,
        ),
    ],
    ids=[
        "unfetched",
        "held",
        "restored-failing",
        "restored-failing-due",
        "held-due",
        "fetched",
        "failing",
        "failing-with-frame",
    ],
)
def test_run_result_classifies_each_state(
    state: FeedState, result: FeedRunResult
) -> None:
    assert run_result(state, NOW) is result


def test_attempting_a_restored_failure_stops_holding_it() -> None:
    after = after_failure(_failing(2, NOW), RuntimeError("still down"), NOW, DAY)

    assert run_result(after, NOW) is FeedRunResult.FAILED
