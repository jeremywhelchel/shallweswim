"""The derived frame cache and the plot job transitions, without a manager."""

import asyncio
import datetime

import pytest

from shallweswim.core import derived, plot_jobs
from shallweswim.core.derived import DerivedFrameCache, FrameVersion
from shallweswim.core.feeds import FeedName, PlotName
from shallweswim.core.queries import DataUnavailableError

V1 = FrameVersion(datetime.datetime(2026, 6, 1, 12, 0), 1)
V2 = FrameVersion(datetime.datetime(2026, 6, 1, 13, 0), 2)
NOW = datetime.datetime(2026, 6, 1, 13, 5)


def test_cache_computes_once_per_version() -> None:
    cache: DerivedFrameCache[str] = DerivedFrameCache()
    calls: list[str] = []

    def compute(value: str) -> str:
        calls.append(value)
        return value

    assert isinstance(cache.state, derived.Empty)
    assert cache.refresh(V1, lambda: compute("one"))
    assert not cache.refresh(V1, lambda: compute("again"))
    assert cache.refresh(V2, lambda: compute("two"))

    assert calls == ["one", "two"]
    state = cache.state
    assert isinstance(state, derived.Valid)
    assert (state.version, state.value) == (V2, "two")


def test_cache_commits_nothing_on_an_unexpected_error() -> None:
    """The previous version's value is kept, labelled with its own version."""
    cache: DerivedFrameCache[str] = DerivedFrameCache()
    cache.refresh(V1, lambda: "one")

    def boom() -> str:
        raise ValueError("tz-aware index")

    with pytest.raises(ValueError, match="tz-aware index"):
        cache.refresh(V2, boom)
    state = cache.state
    assert isinstance(state, derived.Valid)
    assert state.version == V1

    # The failed version is not cached, so the next call computes again.
    with pytest.raises(ValueError):
        cache.refresh(V2, boom)
    assert cache.refresh(V2, lambda: "two")
    assert isinstance(cache.state, derived.Valid)
    assert cache.state.version == V2


def test_cache_commits_unavailable_for_a_declined_version() -> None:
    cache: DerivedFrameCache[str] = DerivedFrameCache()
    calls = 0

    def decline() -> str:
        nonlocal calls
        calls += 1
        raise DataUnavailableError("too few events")

    assert cache.refresh(V1, decline)
    assert not cache.refresh(V1, decline)

    assert calls == 1
    assert cache.state == derived.Unavailable(version=V1, reason="too few events")
    assert cache.refresh(V2, lambda: "two")


def test_cache_clear_forces_a_recompute() -> None:
    cache: DerivedFrameCache[str] = DerivedFrameCache()
    cache.refresh(V1, lambda: "one")
    cache.clear()

    assert isinstance(cache.state, derived.Empty)
    assert cache.refresh(V1, lambda: "one")


def test_validate_result_accepts_each_feeds_shape() -> None:
    assert plot_jobs.validate_result(FeedName.LIVE_TEMPS, b"live") == {
        PlotName.LIVE_TEMPS: b"live"
    }
    assert plot_jobs.validate_result(
        FeedName.HISTORIC_TEMPS, {"2mo": b"a", "12mo": b"b"}
    ) == {PlotName.HISTORIC_TEMPS_2MO: b"a", PlotName.HISTORIC_TEMPS_12MO: b"b"}


@pytest.mark.parametrize(
    ("feed_name", "result"),
    [
        (FeedName.LIVE_TEMPS, None),
        (FeedName.LIVE_TEMPS, {"2mo": b"a"}),
        (FeedName.HISTORIC_TEMPS, {"2mo": b"a"}),
        (FeedName.HISTORIC_TEMPS, {"2mo": b"a", "12mo": None}),
        (FeedName.HISTORIC_TEMPS, b"not a mapping"),
    ],
)
def test_validate_result_rejects_a_malformed_result(
    feed_name: FeedName, result: object
) -> None:
    with pytest.raises(plot_jobs.MalformedPlotResult):
        plot_jobs.validate_result(feed_name, result)


@pytest.mark.asyncio
async def test_should_submit_follows_the_job_table() -> None:
    future: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()
    ready = plot_jobs.Ready(plots={PlotName.LIVE_TEMPS: b"x"}, for_version=V1)
    pending = plot_jobs.submitted(ready, future, NOW, V2)
    failed = plot_jobs.failed(pending, NOW, cycle=3)

    assert plot_jobs.should_submit(None, V1, cycle=1)
    assert not plot_jobs.should_submit(pending, V2, cycle=3)
    assert not plot_jobs.should_submit(ready, V1, cycle=3)
    # Stale: the feed's frame moved on since the plot was drawn.
    assert plot_jobs.should_submit(ready, V2, cycle=3)
    # Not retried for the same frame in the cycle it failed in.
    assert not plot_jobs.should_submit(failed, V2, cycle=3)
    assert plot_jobs.should_submit(failed, V2, cycle=4)
    assert plot_jobs.should_submit(failed, FrameVersion(NOW, 3), cycle=3)
    future.cancel()


@pytest.mark.asyncio
async def test_pending_and_failed_jobs_keep_serving_the_last_plots() -> None:
    future: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()
    ready = plot_jobs.Ready(plots={PlotName.LIVE_TEMPS: b"x"}, for_version=V1)
    pending = plot_jobs.submitted(ready, future, NOW, V2)

    assert plot_jobs.served(pending) is ready
    assert plot_jobs.served(plot_jobs.failed(pending, NOW, cycle=1)) is ready
    done = plot_jobs.succeeded(pending, {PlotName.LIVE_TEMPS: b"y"})
    assert plot_jobs.served(done) == plot_jobs.Ready(
        plots={PlotName.LIVE_TEMPS: b"y"}, for_version=V2
    )
    future.cancel()


@pytest.mark.asyncio
async def test_is_abandoned_only_past_the_hard_timeout() -> None:
    future: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()
    timeout = datetime.timedelta(seconds=300)
    job = plot_jobs.submitted(None, future, NOW, V1)

    assert not plot_jobs.is_abandoned(job, NOW + timeout, timeout)
    assert plot_jobs.is_abandoned(
        job, NOW + timeout + datetime.timedelta(seconds=1), timeout
    )
    future.set_result(b"late")
    assert not plot_jobs.is_abandoned(job, NOW + 2 * timeout, timeout)
