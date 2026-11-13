"""The manager's single serving cycle and bounded plot wait.

`update_once` is the publishing job's serving cycle; `wait_for_plots` lets the
job collect every submitted plot before it reads them.
"""

import asyncio
import concurrent.futures
import dataclasses
import datetime
import logging
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from shallweswim import events, plot_eligibility
from shallweswim.clients.coops import CoopsApi
from shallweswim.core import derived, feed_state, feeds, plot_jobs
from shallweswim.core import manager as manager_module
from shallweswim.core.derived import FrameVersion
from shallweswim.core.manager import LocationDataManager
from shallweswim.update import serve_location, serve_location_and_collect_plots
from shallweswim.util import utc_now
from tests.conftest import TEST_CONFIG_FULL
from tests.helpers import seed_feed
from tests.snapshot_fixtures import (
    FETCHED,
    currents_frame,
    live_temps_frame,
    seeded_manager,
    tides_frame,
)

EXPECTED_CYCLE = [
    ("update", feeds.FEED_TIDES),
    ("update", feeds.FEED_CURRENTS),
    ("update", feeds.FEED_LIVE_TEMPS),
    ("update", feeds.FEED_HISTORIC_TEMPS),
    ("precompute_tides",),
    ("precompute_currents",),
    ("generate_plots",),
]


VERSION = FrameVersion(datetime.datetime(2026, 6, 1, 12, 0), 0)


def _pending(
    future: asyncio.Future[Any], submitted_at: datetime.datetime
) -> plot_jobs.Pending:
    return plot_jobs.Pending(
        future=future, submitted_at=submitted_at, for_version=VERSION, last_ready=None
    )


def _manager() -> LocationDataManager:
    return LocationDataManager(
        TEST_CONFIG_FULL,
        clients={"coops": MagicMock(spec=CoopsApi)},
        process_pool=MagicMock(spec=ProcessPoolExecutor),
    )


def _record_cycle(
    manager: LocationDataManager, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[Any, ...]]:
    """Replace the cycle's steps with recorders and return their call log."""
    calls: list[tuple[Any, ...]] = []

    async def update_dataset(
        feeds_dict: object, clients: object, feed_name: feeds.FeedName
    ) -> None:
        assert feeds_dict is manager._feeds
        assert clients is manager.clients
        calls.append(("update", feed_name))

    monkeypatch.setattr(manager_module.updater, "update_dataset", update_dataset)
    monkeypatch.setattr(
        manager,
        "_precompute_tide_predictions",
        lambda: calls.append(("precompute_tides",)),
    )
    monkeypatch.setattr(
        manager,
        "_precompute_current_predictions",
        lambda: calls.append(("precompute_currents",)),
    )

    def generate_plots(loop: asyncio.AbstractEventLoop) -> None:
        assert loop is asyncio.get_running_loop()
        calls.append(("generate_plots",))

    monkeypatch.setattr(manager, "_generate_plots", generate_plots)
    return calls


@pytest.mark.asyncio
async def test_update_once_runs_the_cycle_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager()
    calls = _record_cycle(manager, monkeypatch)

    await manager.update_once()

    assert calls == EXPECTED_CYCLE


@pytest.mark.asyncio
async def test_update_once_propagates_a_feed_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising feed ends the cycle before the later steps run."""
    manager = _manager()
    calls = _record_cycle(manager, monkeypatch)
    failing = AsyncMock(side_effect=RuntimeError("currents boom"))
    monkeypatch.setattr(manager_module.updater, "update_dataset", failing)

    with pytest.raises(RuntimeError, match="currents boom"):
        await manager.update_once()
    assert calls == []


@pytest.mark.asyncio
async def test_wait_for_plots_returns_once_pending_plots_complete() -> None:
    manager = _manager()
    loop = asyncio.get_running_loop()
    live: asyncio.Future[bytes] = loop.create_future()
    historic: asyncio.Future[dict[str, bytes]] = loop.create_future()
    submitted_at = utc_now()
    manager._plot_jobs[feeds.FEED_LIVE_TEMPS] = _pending(live, submitted_at)
    manager._plot_jobs[feeds.FEED_HISTORIC_TEMPS] = _pending(historic, submitted_at)
    loop.call_later(0.01, live.set_result, b"<svg>live</svg>")
    loop.call_later(
        0.05,
        historic.set_result,
        {"2mo": b"<svg>2mo</svg>", "12mo": b"<svg>12mo</svg>"},
    )

    await asyncio.wait_for(manager.wait_for_plots(timeout=5.0), timeout=2.0)

    assert manager._pending_plot_jobs() == {}
    assert manager.get_plot(feeds.PLOT_LIVE_TEMPS) == b"<svg>live</svg>"
    assert manager.get_plot(feeds.PLOT_HISTORIC_TEMPS_2MO) == b"<svg>2mo</svg>"
    assert manager.get_plot(feeds.PLOT_HISTORIC_TEMPS_12MO) == b"<svg>12mo</svg>"


@pytest.mark.asyncio
async def test_wait_for_plots_returns_immediately_with_nothing_pending() -> None:
    manager = _manager()

    await asyncio.wait_for(manager.wait_for_plots(timeout=60.0), timeout=1.0)

    assert manager._pending_plot_jobs() == {}


@pytest.mark.asyncio
async def test_wait_for_plots_warns_on_timeout_and_leaves_the_future(
    caplog: pytest.LogCaptureFixture,
) -> None:
    manager = _manager()
    loop = asyncio.get_running_loop()
    stuck: asyncio.Future[bytes] = loop.create_future()
    manager._plot_jobs[feeds.FEED_LIVE_TEMPS] = _pending(stuck, utc_now())

    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(manager.wait_for_plots(timeout=0.05), timeout=2.0)

    assert not stuck.cancelled()
    assert feeds.FEED_LIVE_TEMPS in manager._pending_plot_jobs()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Plots for ['live_temps'] still pending after 0.05s" in (
        warnings[0].getMessage()
    )
    stuck.set_result(b"<svg>late</svg>")
    manager._collect_completed_plots()
    assert manager.get_plot(feeds.PLOT_LIVE_TEMPS) == b"<svg>late</svg>"


@pytest.mark.asyncio
async def test_wait_for_plots_abandons_a_hung_worker(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A future past the hard timeout is dropped by the shared harvest."""
    manager = _manager()
    loop = asyncio.get_running_loop()
    hung: asyncio.Future[bytes] = loop.create_future()
    manager._plot_jobs[feeds.FEED_LIVE_TEMPS] = _pending(
        hung,
        utc_now() - datetime.timedelta(seconds=manager_module.PLOT_HARD_TIMEOUT + 1),
    )

    with caplog.at_level(logging.ERROR):
        await asyncio.wait_for(manager.wait_for_plots(timeout=5.0), timeout=2.0)

    assert manager._pending_plot_jobs() == {}
    (record,) = [r for r in caplog.records if "abandoning" in r.getMessage()]
    # These fields route the failure to the plot generation failure policy and
    # keep it out of the application error policy (infra/MONITORING.md).
    assert (record.component, record.operation, record.outcome) == (
        "plot",
        "plot_generation",
        "failed",
    )
    hung.cancel()


@pytest.mark.asyncio
async def test_a_slow_location_does_not_delay_another_locations_plots() -> None:
    fast, slow = _manager(), _manager()
    slow_may_finish = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def fast_cycle() -> None:
        plot: asyncio.Future[bytes] = loop.create_future()
        plot.set_result(b"<svg>live</svg>")
        fast._plot_jobs[feeds.FEED_LIVE_TEMPS] = _pending(plot, utc_now())

    fast.update_once = AsyncMock(side_effect=fast_cycle)  # type: ignore[method-assign]
    slow.update_once = AsyncMock(side_effect=slow_may_finish.wait)  # type: ignore[method-assign]

    run = asyncio.gather(
        serve_location_and_collect_plots(fast),
        serve_location_and_collect_plots(slow),
    )
    try:
        async with asyncio.timeout(2.0):
            while fast._pending_plot_jobs() or not fast.update_once.await_count:
                await asyncio.sleep(0.01)
        # The fast location's plot is collected while the slow one still runs.
        assert fast.get_plot(feeds.PLOT_LIVE_TEMPS) == b"<svg>live</svg>"
        assert not run.done()
    finally:
        slow_may_finish.set()
        await run


@pytest.mark.asyncio
async def test_serving_cycle_error_names_the_feed_whose_failure_it_restates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    manager = _manager()
    error = RuntimeError("tides boom")
    tides = manager._feeds[feeds.FEED_TIDES]
    assert tides is not None
    tides.restore(
        feed_state.after_failure(
            tides.state, error, utc_now(), tides.expiration_interval
        )
    )
    manager.update_once = AsyncMock(side_effect=[error, None])  # type: ignore[method-assign]

    with caplog.at_level(logging.ERROR):
        await serve_location(manager)

    [record] = caplog.records
    assert (record.component, record.location, record.feed, record.outcome) == (  # type: ignore[attr-defined]
        "updater",
        manager.config.code,
        feeds.FEED_TIDES.value,
        "failed",
    )
    assert not hasattr(record, "operation")


@pytest.mark.asyncio
async def test_serving_cycle_error_outside_a_feed_carries_no_feed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    manager = _manager()
    manager.update_once = AsyncMock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("precompute boom"), None]
    )

    with caplog.at_level(logging.ERROR):
        await serve_location(manager)

    [record] = caplog.records
    # A defect in the cycle itself must stay an unattributed application error.
    assert not hasattr(record, "feed")
    assert not hasattr(record, "outcome")


class ControlledExecutor(Executor):
    """Records each submission and leaves its future for the test to settle."""

    def __init__(self) -> None:
        self.submitted: list[tuple[str, concurrent.futures.Future[Any]]] = []

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> concurrent.futures.Future[Any]:
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self.submitted.append((fn.__name__, future))
        return future

    def futures(self, fn_name: str) -> list[concurrent.futures.Future[Any]]:
        return [future for name, future in self.submitted if name == fn_name]


LIVE_WORKER = "_generate_live_temp_plot"
HISTORIC_WORKER = "_generate_historic_temp_plots"


async def _settle() -> None:
    """Let wrapped executor futures copy their results onto the loop."""
    for _ in range(3):
        await asyncio.sleep(0)


def _plotting_manager() -> tuple[LocationDataManager, ControlledExecutor]:
    manager = seeded_manager()
    manager._plot_jobs = {}
    executor = ControlledExecutor()
    manager.process_pool = executor
    manager._cycle = 1
    return manager, executor


def _live_feed(manager: LocationDataManager) -> feeds.Feed:
    live = manager._feeds[feeds.FEED_LIVE_TEMPS]
    assert live is not None
    return live


@pytest.mark.asyncio
async def test_a_feed_refreshed_while_its_plot_is_pending_is_plotted_again() -> None:
    manager, executor = _plotting_manager()
    loop = asyncio.get_running_loop()
    live = _live_feed(manager)
    first_version = derived.frame_version(live)
    manager._generate_plots(loop)
    [first] = executor.futures(LIVE_WORKER)

    seed_feed(live, live_temps_frame(offset=1.0), FETCHED + datetime.timedelta(hours=1))
    second_version = derived.frame_version(live)
    first.set_result(b"<svg>first</svg>")
    await _settle()
    manager._generate_plots(loop)

    # The landed plot is served, labelled with the frame it was drawn from,
    # and the newer frame has its own worker.
    assert manager.get_plot(feeds.PLOT_LIVE_TEMPS) == b"<svg>first</svg>"
    assert manager.get_plot_version(feeds.PLOT_LIVE_TEMPS) == first_version
    assert len(executor.futures(LIVE_WORKER)) == 2
    job = manager._plot_jobs[feeds.FEED_LIVE_TEMPS]
    assert isinstance(job, plot_jobs.Pending)
    assert job.for_version == second_version


@pytest.mark.asyncio
async def test_a_ready_plot_for_the_current_frame_is_not_resubmitted() -> None:
    manager, executor = _plotting_manager()
    loop = asyncio.get_running_loop()
    manager._generate_plots(loop)
    executor.futures(LIVE_WORKER)[0].set_result(b"<svg>live</svg>")
    await _settle()
    manager._cycle += 1
    manager._generate_plots(loop)

    assert len(executor.futures(LIVE_WORKER)) == 1
    assert isinstance(manager._plot_jobs[feeds.FEED_LIVE_TEMPS], plot_jobs.Ready)


@pytest.mark.asyncio
async def test_a_malformed_result_fails_its_job_without_wedging_the_table(
    caplog: pytest.LogCaptureFixture,
) -> None:
    manager, executor = _plotting_manager()
    loop = asyncio.get_running_loop()
    manager._generate_plots(loop)
    executor.futures(HISTORIC_WORKER)[0].set_result({"2mo": b"<svg>2mo</svg>"})
    executor.futures(LIVE_WORKER)[0].set_result(b"<svg>live</svg>")

    with caplog.at_level(logging.ERROR):
        await asyncio.wait_for(manager.wait_for_plots(timeout=5.0), timeout=2.0)

    assert manager._pending_plot_jobs() == {}
    assert isinstance(manager._plot_jobs[feeds.FEED_HISTORIC_TEMPS], plot_jobs.Failed)
    assert manager.get_plot(feeds.PLOT_HISTORIC_TEMPS_2MO) is None
    assert manager.get_plot(feeds.PLOT_LIVE_TEMPS) == b"<svg>live</svg>"
    assert any("no bytes at 12mo" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_failed_plot_is_not_resubmitted_until_the_next_cycle() -> None:
    manager, executor = _plotting_manager()
    loop = asyncio.get_running_loop()
    manager._generate_plots(loop)
    executor.futures(LIVE_WORKER)[0].set_exception(RuntimeError("render boom"))
    await _settle()

    manager._generate_plots(loop)
    manager._generate_plots(loop)
    assert len(executor.futures(LIVE_WORKER)) == 1
    assert isinstance(manager._plot_jobs[feeds.FEED_LIVE_TEMPS], plot_jobs.Failed)

    manager._cycle += 1
    manager._generate_plots(loop)
    assert len(executor.futures(LIVE_WORKER)) == 2


@pytest.mark.asyncio
async def test_an_abandoned_plot_is_failed_and_not_resubmitted_in_its_cycle() -> None:
    manager, executor = _plotting_manager()
    loop = asyncio.get_running_loop()
    manager._generate_plots(loop)
    job = manager._plot_jobs[feeds.FEED_LIVE_TEMPS]
    assert isinstance(job, plot_jobs.Pending)
    manager._plot_jobs[feeds.FEED_LIVE_TEMPS] = dataclasses.replace(
        job,
        submitted_at=job.submitted_at
        - datetime.timedelta(seconds=manager_module.PLOT_HARD_TIMEOUT + 1),
    )

    manager._generate_plots(loop)

    assert isinstance(manager._plot_jobs[feeds.FEED_LIVE_TEMPS], plot_jobs.Failed)
    assert len(executor.futures(LIVE_WORKER)) == 1


@pytest.mark.asyncio
async def test_too_few_rows_submits_nothing(caplog: pytest.LogCaptureFixture) -> None:
    manager, executor = _plotting_manager()
    live = _live_feed(manager)
    seed_feed(live, live_temps_frame().iloc[:1], FETCHED)

    with caplog.at_level(logging.DEBUG):
        manager._generate_plots(asyncio.get_running_loop())

    assert executor.futures(LIVE_WORKER) == []
    assert not manager._needs_plot(feeds.FEED_LIVE_TEMPS)
    assert feeds.FEED_LIVE_TEMPS not in manager._plot_jobs
    assert any("1 readings, needs 2" in r.getMessage() for r in caplog.records)


def test_tide_frame_is_not_served_stale_after_an_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compute-then-commit: a failed derivation raises, never serves the old curve."""
    manager = seeded_manager()
    tides = manager._feeds[feeds.FEED_TIDES]
    assert tides is not None
    at = datetime.datetime(2026, 6, 1, 9, 0)
    assert manager.predict_tide_at_time(at) is not None
    first_version = derived.frame_version(tides)

    calls = 0

    def boom(frame: pd.DataFrame) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise ValueError("tz-aware index")

    monkeypatch.setattr(manager_module.queries, "prepare_tide_prediction_frame", boom)
    seed_feed(tides, tides_frame(), FETCHED + datetime.timedelta(hours=1))

    with pytest.raises(ValueError, match="tz-aware index"):
        manager.predict_tide_at_time(at)
    state = manager._tide_predictions.state
    assert isinstance(state, derived.Valid)
    assert state.version == first_version
    with pytest.raises(ValueError, match="tz-aware index"):
        manager.predict_tide_at_time(at)
    assert calls == 2

    monkeypatch.undo()
    assert manager.predict_tide_at_time(at) is not None
    state = manager._tide_predictions.state
    assert isinstance(state, derived.Valid)
    assert state.version == derived.frame_version(tides)


def test_tide_frame_unavailable_is_cached_for_its_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = seeded_manager()
    calls = 0

    def decline(frame: pd.DataFrame) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise manager_module.queries.DataUnavailableError("too few events")

    monkeypatch.setattr(
        manager_module.queries, "prepare_tide_prediction_frame", decline
    )
    at = datetime.datetime(2026, 6, 1, 9, 0)

    assert manager.predict_tide_at_time(at) is None
    assert manager.predict_tide_at_time(at) is None
    assert calls == 1
    assert isinstance(manager._tide_predictions.state, derived.Unavailable)


def test_current_frame_unavailable_raises_without_rederiving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable current frame short-circuits; it is never rebuilt."""
    manager = seeded_manager()
    calls = 0

    def decline(frame: pd.DataFrame) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise manager_module.queries.DataUnavailableError("no current predictions")

    monkeypatch.setattr(
        manager_module.queries, "prepare_current_prediction_frame", decline
    )
    at = datetime.datetime(2026, 6, 1, 9, 0)

    for _ in range(3):
        with pytest.raises(
            manager_module.queries.DataUnavailableError,
            match="no current predictions",
        ):
            manager.predict_flow_at_time(at)
    assert calls == 1
    assert isinstance(manager._current_predictions.state, derived.Unavailable)


def test_current_frame_is_not_served_stale_after_an_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = seeded_manager()
    currents = manager._feeds[feeds.FEED_CURRENTS]
    assert currents is not None
    manager._precompute_current_predictions()
    first_version = derived.frame_version(currents)

    def boom(frame: pd.DataFrame) -> pd.DataFrame:
        raise ValueError("bad currents")

    monkeypatch.setattr(
        manager_module.queries, "prepare_current_prediction_frame", boom
    )
    seed_feed(currents, currents_frame(), FETCHED + datetime.timedelta(hours=1))

    with pytest.raises(ValueError, match="bad currents"):
        manager._precompute_current_predictions()
    state = manager._current_predictions.state
    assert isinstance(state, derived.Valid)
    assert state.version == first_version


def _threaded_plotting_manager() -> LocationDataManager:
    """A manager whose plot workers really run, in a thread pool."""
    manager = seeded_manager()
    manager._plot_jobs = {}
    manager.process_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    manager._cycle = 0
    return manager


async def _plot_cycle(manager: LocationDataManager) -> None:
    """One cycle's plot step, then the wait for every submitted plot."""
    manager._cycle += 1
    manager._generate_plots(asyncio.get_running_loop())
    await manager.wait_for_plots(timeout=60)


def _failed_plot_events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if getattr(r, "operation", None) == events.OPERATION_PLOT_GENERATION
        and getattr(r, "outcome", None) == events.OUTCOME_FAILED
    ]


def _sparse_live_frames() -> dict[str, pd.DataFrame]:
    start = datetime.datetime(2026, 6, 2)
    blank_tail = pd.DataFrame(
        {"water_temp": [55.0, float("nan"), float("nan")]},
        index=pd.date_range(start, periods=3, freq="6min"),
    )
    far_apart = pd.DataFrame(
        {"water_temp": [55.0, 56.0]},
        index=pd.DatetimeIndex([start, start + datetime.timedelta(hours=49)]),
    )
    return {"blank_tail": blank_tail, "far_apart": far_apart}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["blank_tail", "far_apart"])
async def test_sparse_live_temps_keep_the_previous_plot_and_raise_no_alert(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    manager = _threaded_plotting_manager()
    try:
        await _plot_cycle(manager)
        first_plot = manager.get_plot(feeds.PLOT_LIVE_TEMPS)
        first_version = manager.get_plot_version(feeds.PLOT_LIVE_TEMPS)
        assert first_plot is not None

        live = _live_feed(manager)
        seed_feed(
            live, _sparse_live_frames()[case], FETCHED + datetime.timedelta(hours=1)
        )
        with caplog.at_level(logging.DEBUG):
            await _plot_cycle(manager)
            await _plot_cycle(manager)

        assert _failed_plot_events(caplog) == []
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert manager.get_plot(feeds.PLOT_LIVE_TEMPS) == first_plot
        assert manager.get_plot_version(feeds.PLOT_LIVE_TEMPS) == first_version
        job = manager._plot_jobs[feeds.FEED_LIVE_TEMPS]
        assert isinstance(job, plot_jobs.Ready)
        assert job.for_version == first_version
    finally:
        manager.process_pool.shutdown()  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_a_later_live_frame_with_enough_readings_plots_and_advances() -> None:
    manager = _threaded_plotting_manager()
    try:
        live = _live_feed(manager)
        await _plot_cycle(manager)
        first_version = manager.get_plot_version(feeds.PLOT_LIVE_TEMPS)

        seed_feed(
            live,
            _sparse_live_frames()["blank_tail"],
            FETCHED + datetime.timedelta(hours=1),
        )
        await _plot_cycle(manager)
        assert manager.get_plot_version(feeds.PLOT_LIVE_TEMPS) == first_version

        seed_feed(
            live, live_temps_frame(offset=1.0), FETCHED + datetime.timedelta(hours=2)
        )
        await _plot_cycle(manager)

        second_version = manager.get_plot_version(feeds.PLOT_LIVE_TEMPS)
        assert second_version == derived.frame_version(live)
        assert second_version != first_version
        assert isinstance(manager._plot_jobs[feeds.FEED_LIVE_TEMPS], plot_jobs.Ready)
    finally:
        manager.process_pool.shutdown()  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_an_unexpected_rendering_failure_still_logs_the_failed_event(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*args: Any, **kwargs: Any) -> bytes:
        raise RuntimeError("renderer broke")

    monkeypatch.setattr(manager_module, "_generate_live_temp_plot", boom)
    manager = _threaded_plotting_manager()
    try:
        with caplog.at_level(logging.DEBUG):
            await _plot_cycle(manager)

        [event] = _failed_plot_events(caplog)
        assert event.levelno == logging.ERROR
        assert "renderer broke" in event.getMessage()
        assert isinstance(manager._plot_jobs[feeds.FEED_LIVE_TEMPS], plot_jobs.Failed)
    finally:
        manager.process_pool.shutdown()  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_a_frame_without_water_temp_submits_nothing() -> None:
    manager, executor = _plotting_manager()
    wrong = pd.DataFrame(
        {"air_temp": [55.0, 56.0, 57.0]},
        index=pd.date_range("2026-06-02", periods=3, freq="6min"),
    )
    seed_feed(_live_feed(manager), wrong, FETCHED + datetime.timedelta(hours=1))
    historic = manager._feeds[feeds.FEED_HISTORIC_TEMPS]
    assert historic is not None
    seed_feed(historic, wrong, FETCHED + datetime.timedelta(hours=1))

    manager._generate_plots(asyncio.get_running_loop())

    assert executor.submitted == []


@pytest.mark.asyncio
async def test_unreadable_historic_rows_submit_nothing() -> None:
    manager, executor = _plotting_manager()
    historic = manager._feeds[feeds.FEED_HISTORIC_TEMPS]
    assert historic is not None
    rows = plot_eligibility.HISTORIC_PLOT_MIN_READINGS + 5
    blank = pd.DataFrame(
        {"water_temp": [float("nan")] * rows},
        index=pd.date_range("2026-01-01", periods=rows, freq="h"),
    )
    nearly = blank.copy()
    nearly.iloc[0, 0] = 50.0
    for frame in (blank, nearly):
        seed_feed(historic, frame, FETCHED + datetime.timedelta(hours=1))
        manager._generate_plots(asyncio.get_running_loop())

    assert executor.futures(HISTORIC_WORKER) == []
    assert feeds.FEED_HISTORIC_TEMPS not in manager._plot_jobs
