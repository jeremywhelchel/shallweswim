"""Tests for API endpoint error handling.

Verifies routes.py handles missing/partial data gracefully:
- No data → 503 (with WARNING log, not ERROR)
- Partial data → partial response with nulls (not 500)

These tests emulate the conditions from production bugs to prevent regressions.
"""

import asyncio
import concurrent.futures
import datetime
import gc
import logging
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import pytz
from fastapi.testclient import TestClient
from freezegun import freeze_time

from shallweswim import types as sw_types
from shallweswim.api import register_routes, routes
from shallweswim.config import (
    CoopsCurrentsFeedConfig,
    CoopsTempFeedConfig,
    CoopsTideFeedConfig,
    LocationConfig,
    NwisCurrentFeedConfig,
)
from shallweswim.core.feeds import FEED_CURRENTS, FEED_LIVE_TEMPS, FEED_TIDES
from shallweswim.core.manager import LocationDataManager
from shallweswim.core.queries import DataUnavailableError, NoReadingError
from tests.helpers import create_test_app, install_managers


def create_nyc_config() -> LocationConfig:
    """Create a NYC location config for testing."""
    return LocationConfig(
        code="nyc",
        name="New York City",
        swim_location="Test Swim Spot NYC",
        swim_location_link="http://example.com/nyc",
        description="Mock NYC description",
        latitude=40.7128,
        longitude=-74.0060,
        timezone=pytz.timezone("US/Eastern"),
        default_temperature_unit="F",
        live_temp_source=CoopsTempFeedConfig(
            station=8518750, name="The Battery", live_enabled=True
        ),
        historic_temp_source=CoopsTempFeedConfig(
            station=8518750, name="The Battery", live_enabled=True
        ),
        tide_source=CoopsTideFeedConfig(station=8518750, name="The Battery"),
        currents_source=CoopsCurrentsFeedConfig(
            stations=["NYH1914"], name="Narrows North"
        ),
        enabled=True,
    )


def create_mock_tide_info() -> sw_types.TideInfo:
    """Create mock tide info for testing."""
    mock_dt = datetime.datetime(2025, 5, 4, 12, 0, 0)
    past_tide = sw_types.TideEntry(
        time=mock_dt - datetime.timedelta(hours=6),
        type=sw_types.TideCategory.LOW,
        prediction=-0.5,
    )
    next_tide = sw_types.TideEntry(
        time=mock_dt + datetime.timedelta(hours=6),
        type=sw_types.TideCategory.HIGH,
        prediction=1.2,
    )
    return sw_types.TideInfo(past=[past_tide], next=[next_tide])


def create_mock_current_info() -> sw_types.CurrentInfo:
    """Create mock current info for testing."""
    return sw_types.PredictedCurrent(
        timestamp=datetime.datetime(2025, 5, 4, 12, 0, 0),
        magnitude=0.75,
        magnitude_pct=0.65,
        phase=sw_types.CurrentPhase.FLOOD,
        strength=sw_types.CurrentStrength.MODERATE,
        trend=sw_types.CurrentTrend.BUILDING,
        state_description="moderate flood and building",
        range=None,
    )


@pytest.fixture
def app_with_mock_manager() -> Any:
    """Create app with controllable mock data manager.

    Yields:
        Tuple of (app, mock_manager) where mock_manager can be configured
        for different test scenarios.
    """
    app = create_test_app()
    register_routes(app)

    mock_manager = MagicMock(spec=LocationDataManager)
    mock_manager.config = create_nyc_config()
    # Default: no data
    mock_manager.has_data = False
    mock_manager.has_feed_data.return_value = False

    with patch("shallweswim.config.get") as mock_get:
        mock_get.return_value = create_nyc_config()
        install_managers(app, {"nyc": mock_manager})
        yield app, mock_manager


# =============================================================================
# /api/{location}/conditions endpoint tests
# =============================================================================


def test_conditions_no_data_returns_503(app_with_mock_manager: Any) -> None:
    """No data available → 503 (not 500).

    Emulates startup before any data has been loaded.
    The endpoint should return 503 "temporarily unavailable", not crash.
    """
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = False

    client = TestClient(app)
    response = client.get("/api/nyc/conditions")

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]


def test_conditions_no_data_logs_warning(
    app_with_mock_manager: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """No data available logs WARNING (not ERROR).

    503 for missing data is an expected operational condition during startup
    or refresh windows, so it should log at WARNING level to avoid triggering
    alerts.
    """
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = False

    with caplog.at_level(logging.DEBUG):
        client = TestClient(app)
        client.get("/api/nyc/conditions")

    # Should log at WARNING level, not ERROR
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    error_records = [r for r in caplog.records if r.levelno == logging.ERROR]

    assert len(warning_records) >= 1, "Expected at least one WARNING log"
    assert any("No data available" in r.message for r in warning_records)
    # Should NOT have ERROR logs for this expected condition
    assert len(error_records) == 0, f"Unexpected ERROR logs: {error_records}"


def test_conditions_partial_data_returns_200(app_with_mock_manager: Any) -> None:
    """Partial data (tides available, temps not) → 200 with temp=null.

    This is the exact regression test for the 500 bug:
    - has_data was True (some feed had data)
    - But specific feed (live_temps) had no data
    - Code tried to access it → AssertionError → 500

    With the fix, we check has_feed_data() before accessing each feed,
    returning null for unavailable feeds instead of crashing.
    """
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True  # Some feed has data

    # Configure: tides available, temps and currents not
    def has_feed_data_side_effect(feed_name: str) -> bool:
        return feed_name == FEED_TIDES

    mock_manager.has_feed_data.side_effect = has_feed_data_side_effect
    mock_manager.get_tide_info_at_time.return_value = create_mock_tide_info()
    mock_manager.predict_tide_at_time.return_value = None

    client = TestClient(app)
    response = client.get("/api/nyc/conditions")

    # Should return 200 with partial data, not 500
    assert response.status_code == 200
    data = response.json()
    assert data["temperature"] is None  # Not available - no crash
    assert data["tides"] is not None  # Available
    assert data["current"] is None  # Not available - no crash


def test_conditions_ignores_unavailable_derived_tide_frame(
    app_with_mock_manager: Any,
) -> None:
    """Conditions can serve high/low tides when derived tide state is unavailable."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    def has_feed_data_side_effect(feed_name: str) -> bool:
        return feed_name == FEED_TIDES

    mock_manager.has_feed_data.side_effect = has_feed_data_side_effect
    mock_manager._tide_prediction_frame = None
    mock_manager.get_tide_info_at_time.return_value = create_mock_tide_info()
    mock_manager.predict_tide_at_time.return_value = None

    client = TestClient(app)
    response = client.get("/api/nyc/conditions")

    assert response.status_code == 200
    data = response.json()
    assert data["tides"] is not None
    assert data["tides"]["state"] is None
    assert data["tides"]["past"][0]["type"] == "low"
    assert data["tides"]["next"][0]["type"] == "high"
    mock_manager.get_tide_info_at_time.assert_called_once()


def test_conditions_all_blank_temperature_is_absent(
    app_with_mock_manager: Any,
) -> None:
    """A live temperature with no value in any row is null, not a 503."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    def has_feed_data_side_effect(feed_name: str) -> bool:
        return feed_name in (FEED_LIVE_TEMPS, FEED_TIDES)

    mock_manager.has_feed_data.side_effect = has_feed_data_side_effect
    mock_manager.get_current_temperature.side_effect = NoReadingError(
        "No row has a 'water_temp' reading"
    )
    mock_manager.get_tide_info_at_time.return_value = create_mock_tide_info()
    mock_manager.predict_tide_at_time.return_value = None

    response = TestClient(app).get("/api/nyc/conditions")

    assert response.status_code == 200
    data = response.json()
    assert data["temperature"] is None
    assert data["tides"] is not None


def test_conditions_other_temperature_unavailability_returns_503(
    app_with_mock_manager: Any,
) -> None:
    """Only a missing reading is a null field; other unavailability is a 503."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    mock_manager.has_feed_data.side_effect = lambda feed_name: (
        feed_name == FEED_LIVE_TEMPS
    )
    mock_manager.get_current_temperature.side_effect = DataUnavailableError(
        "Feed 'live_temps' data not available"
    )

    response = TestClient(app).get("/api/nyc/conditions")

    assert response.status_code == 503


def test_conditions_all_blank_observed_current_is_absent(
    app_with_mock_manager: Any,
) -> None:
    """An observed current with no velocity in any row is null, not a 503."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    observed_config = create_nyc_config().model_copy(
        update={
            "currents_source": NwisCurrentFeedConfig(
                site_no="12345678", parameter_cd="72255", name="River Current"
            )
        }
    )

    def has_feed_data_side_effect(feed_name: str) -> bool:
        return feed_name == FEED_CURRENTS

    mock_manager.has_feed_data.side_effect = has_feed_data_side_effect
    mock_manager.get_current_flow_info.side_effect = NoReadingError(
        "No row has a 'velocity' reading"
    )

    with patch("shallweswim.config.get", return_value=observed_config):
        response = TestClient(app).get("/api/nyc/conditions")

    assert response.status_code == 200
    assert response.json()["current"] is None
    mock_manager.get_current_flow_info.assert_called_once()


def test_conditions_unavailable_tides_returns_503(
    app_with_mock_manager: Any,
) -> None:
    """A builder whose feed data turns out unavailable answers 503, not 500."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    with patch(
        "shallweswim.api.routes.api_conditions_tide_info",
        side_effect=DataUnavailableError("Feed 'tides' data not available"),
    ):
        response = TestClient(app).get("/api/nyc/conditions")

    assert response.status_code == 503
    assert "tides" in response.json()["detail"]


def test_conditions_all_feeds_missing_specific_data(
    app_with_mock_manager: Any,
) -> None:
    """has_data=True but all specific feeds missing → 200 with all nulls.

    Edge case: has_data passes (technically true - feeds exist) but
    none of the specific feeds have data yet. Should still return 200
    with null fields, not crash.
    """
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True  # Passes the initial check
    mock_manager.has_feed_data.return_value = False  # But no specific feed has data

    client = TestClient(app)
    response = client.get("/api/nyc/conditions")

    assert response.status_code == 200
    data = response.json()
    assert data["temperature"] is None
    assert data["tides"] is None
    assert data["current"] is None
    # Location info should still be present
    assert data["location"]["code"] == "nyc"
    assert data["location"]["name"] == "New York City"


# =============================================================================
# /api/{location}/plots/current_tide endpoint tests
# =============================================================================


def test_plot_missing_tides_returns_503(app_with_mock_manager: Any) -> None:
    """Plot endpoint with missing tides data → 503.

    The plot endpoint requires both tides AND currents data.
    If tides is missing, should return 503, not crash.
    """
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    # Currents available, tides not
    def has_feed_data_side_effect(feed_name: str) -> bool:
        return feed_name == FEED_CURRENTS

    mock_manager.has_feed_data.side_effect = has_feed_data_side_effect

    client = TestClient(app)
    response = client.get("/api/nyc/plots/current_tide")

    assert response.status_code == 503
    assert "tide/current data temporarily unavailable" in response.json()["detail"]


@pytest.mark.parametrize(
    "at",
    [
        "2026-05-18T15:30:00-04:00",
        "2026-05-18T19:30:00Z",
    ],
)
def test_plot_rejects_at_with_timezone_offset(
    app_with_mock_manager: Any, at: str
) -> None:
    """Plot endpoint validates local planner time before generating work."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    client = TestClient(app)
    response = client.get("/api/nyc/plots/current_tide", params={"at": at})

    assert response.status_code == 400
    assert "must not include a timezone offset" in response.json()["detail"]
    mock_manager.has_feed_data.assert_not_called()


@freeze_time("2026-05-18T18:00:00Z")
def test_plot_rejects_at_outside_prediction_window(
    app_with_mock_manager: Any,
) -> None:
    """Plot endpoint validates planner range before generating work."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    client = TestClient(app)
    response = client.get("/api/nyc/plots/current_tide?at=2026-05-19T14:01:00")

    assert response.status_code == 400
    assert "within 24 hours" in response.json()["detail"]
    mock_manager.has_feed_data.assert_not_called()


def test_plot_missing_currents_returns_503(app_with_mock_manager: Any) -> None:
    """Plot endpoint with missing currents data → 503.

    The plot endpoint requires both tides AND currents data.
    If currents is missing, should return 503, not crash.
    """
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    # Tides available, currents not
    def has_feed_data_side_effect(feed_name: str) -> bool:
        return feed_name == FEED_TIDES

    mock_manager.has_feed_data.side_effect = has_feed_data_side_effect

    client = TestClient(app)
    response = client.get("/api/nyc/plots/current_tide")

    assert response.status_code == 503
    assert "tide/current data temporarily unavailable" in response.json()["detail"]


def test_plot_insufficient_rows_returns_503(app_with_mock_manager: Any) -> None:
    """Plot endpoint with too few rows returns 503.

    The feeds have data objects, but there is not enough tide/current data to
    render a meaningful plot. This is a data availability problem, not a 404.
    """
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    mock_manager.has_feed_data.return_value = True
    mock_manager.get_feed_values.return_value = pd.DataFrame({"value": [1]})

    client = TestClient(app)
    response = client.get("/api/nyc/plots/current_tide")

    assert response.status_code == 503
    assert "tide/current data temporarily unavailable" in response.json()["detail"]


@freeze_time("2026-05-24T16:00:00Z")
def test_current_tide_plot_handles_window_without_tide_extrema(
    app_with_mock_manager: Any,
) -> None:
    """Plot endpoint should render when the window has curve data but no extrema."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    mock_manager.has_feed_data.return_value = True

    tides = pd.DataFrame(
        {
            "prediction": [0.2, 5.0],
            "type": [sw_types.TideCategory.LOW.value, sw_types.TideCategory.HIGH.value],
        },
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2026, 5, 24, 6, 0, 0),
                datetime.datetime(2026, 5, 24, 18, 0, 0),
            ]
        ),
    )
    current_index = pd.date_range("2026-05-24T06:00:00", periods=13, freq="h")
    currents = pd.DataFrame(
        {"velocity": np.sin(np.linspace(-np.pi, np.pi, len(current_index)))},
        index=current_index,
    )

    def get_feed_values(feed_name: str) -> pd.DataFrame:
        if feed_name == FEED_TIDES:
            return tides
        if feed_name == FEED_CURRENTS:
            return currents
        raise AssertionError(f"Unexpected feed requested: {feed_name}")

    mock_manager.get_feed_values.side_effect = get_feed_values
    app.state.process_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        client = TestClient(app)
        response = client.get("/api/nyc/plots/current_tide?at=2026-05-24T12:00:00")
    finally:
        app.state.process_pool.shutdown(wait=False)

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/svg+xml"
    assert b"<svg" in response.content


def _plot_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A tide and current frame the detail plots render for 2026-05-24."""
    tides = pd.DataFrame(
        {
            "prediction": [0.2, 5.0],
            "type": [sw_types.TideCategory.LOW.value, sw_types.TideCategory.HIGH.value],
        },
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2026, 5, 24, 6, 0, 0),
                datetime.datetime(2026, 5, 24, 18, 0, 0),
            ]
        ),
    )
    current_index = pd.date_range("2026-05-24T06:00:00", periods=13, freq="h")
    currents = pd.DataFrame(
        {"velocity": np.sin(np.linspace(-np.pi, np.pi, len(current_index)))},
        index=current_index,
    )
    return tides, currents


class _RecordingExecutor(concurrent.futures.ThreadPoolExecutor):
    """A thread pool that records what each worker returned across the boundary."""

    def __init__(self) -> None:
        super().__init__(max_workers=1)
        self.returned: list[object] = []

    def submit(self, fn, /, *args, **kwargs):  # type: ignore[no-untyped-def, override]
        def recorded():  # type: ignore[no-untyped-def]
            result = fn(*args, **kwargs)
            self.returned.append(result)
            return result

        return super().submit(recorded)


@pytest.mark.parametrize(
    ("path", "feeds_needed"),
    [
        ("/api/nyc/plots/current_tide", (FEED_TIDES, FEED_CURRENTS)),
        ("/api/nyc/plots/tide", (FEED_TIDES,)),
    ],
)
@freeze_time("2026-05-24T16:00:00Z")
def test_detail_plots_are_rendered_to_bytes_in_the_worker(
    app_with_mock_manager: Any, path: str, feeds_needed: tuple[str, ...]
) -> None:
    """Only SVG bytes cross the pool boundary; no Figure reaches the web process."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    mock_manager.has_feed_data.side_effect = lambda name: name in feeds_needed
    tides, currents = _plot_frames()
    mock_manager.get_feed_values.side_effect = lambda name: (
        tides if name == FEED_TIDES else currents
    )
    executor = _RecordingExecutor()
    app.state.process_pool = executor
    try:
        response = TestClient(app).get(path, params={"at": "2026-05-24T12:00:00"})
    finally:
        executor.shutdown(wait=True)

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/svg+xml"
    assert len(executor.returned) == 1
    assert isinstance(executor.returned[0], bytes)
    assert response.content == executor.returned[0]
    assert b"<svg" in response.content


@pytest.mark.parametrize(
    ("path", "worker"),
    [
        ("/api/nyc/plots/current_tide", "_render_tide_current_plot"),
        ("/api/nyc/plots/tide", "_render_tide_plot"),
    ],
)
def test_a_timed_out_detail_plot_is_abandoned_not_awaited(
    app_with_mock_manager: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    path: str,
    worker: str,
) -> None:
    """The route answers 503 at the timeout while the worker is still running."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    mock_manager.has_feed_data.return_value = True
    tides, currents = _plot_frames()
    mock_manager.get_feed_values.side_effect = lambda name: (
        tides if name == FEED_TIDES else currents
    )
    release = threading.Event()
    finished = threading.Event()

    def hung_worker(*_args: object) -> bytes:
        release.wait(timeout=30)
        finished.set()
        return b"<svg/>"

    monkeypatch.setattr(routes, worker, hung_worker)
    monkeypatch.setattr(routes, "PLOT_TIMEOUT", 0.05)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    app.state.process_pool = executor
    try:
        client = TestClient(app)
        with caplog.at_level(logging.ERROR):
            response = client.get(path)
        # The worker is still running: the route returned without awaiting it,
        # and the app keeps answering other requests meanwhile.
        assert not finished.is_set()
        assert client.get("/api/healthy").status_code == 200
    finally:
        release.set()
        executor.shutdown(wait=True)

    assert response.status_code == 503
    assert response.json()["detail"] == "Plot generation timed out"
    assert any("timed out" in record.getMessage() for record in caplog.records)
    assert finished.is_set()


@pytest.mark.asyncio
async def test_a_timed_out_queued_render_is_dropped_and_a_running_one_abandoned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a backlog, a timed-out render still queued never runs later."""
    # Long enough that the first render cannot time out before it starts.
    monkeypatch.setattr(routes, "PLOT_TIMEOUT", 30.0)
    release = threading.Event()
    running_started = threading.Event()
    running_finished = threading.Event()
    queued_ran = threading.Event()

    def running_worker() -> bytes:
        running_started.set()
        release.wait(timeout=30)
        running_finished.set()
        return b"<svg/>"

    def queued_worker() -> bytes:
        queued_ran.set()
        return b"<svg/>"

    # One worker, held by the first render, so the second stays queued.
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        running = asyncio.create_task(routes._render_in_pool(executor, running_worker))
        assert await asyncio.to_thread(running_started.wait, 30)
        monkeypatch.setattr(routes, "PLOT_TIMEOUT", 0.05)
        with pytest.raises(TimeoutError):
            await routes._render_in_pool(executor, queued_worker)
        # The running render's handler is cancelled, as on a disconnect.
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        # The running worker was abandoned, not stopped.
        assert not running_finished.is_set()
        release.set()
        assert await asyncio.to_thread(running_finished.wait, 30)
    finally:
        release.set()
        executor.shutdown(wait=True)

    assert not queued_ran.is_set()


@pytest.mark.asyncio
async def test_a_cancelled_plot_request_leaves_no_unretrieved_worker_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A handler cancelled mid-render abandons a worker whose failure is silent.

    Without the discard callback, the worker's exception would reach asyncio's
    "never retrieved" handler, an ERROR the application error policy pages on.
    """
    release = threading.Event()
    raised = threading.Event()

    def failing_worker() -> bytes:
        release.wait(timeout=30)
        try:
            raise RuntimeError("worker failed after its request went away")
        finally:
            raised.set()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        with caplog.at_level(logging.ERROR):
            task = asyncio.create_task(routes._render_in_pool(executor, failing_worker))
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            assert await asyncio.to_thread(raised.wait, 30)
            # Let the loop deliver the result, then collect the abandoned future.
            for _ in range(5):
                await asyncio.sleep(0.01)
            del task
            gc.collect()
            await asyncio.sleep(0.01)
    finally:
        release.set()
        executor.shutdown(wait=True)

    assert not [
        record for record in caplog.records if "never retrieved" in record.getMessage()
    ]


# =============================================================================
# /api/{location}/plots/tide endpoint tests
# =============================================================================


def test_tide_plot_missing_tides_returns_503(app_with_mock_manager: Any) -> None:
    """Tide-only plot endpoint with missing tides data returns 503."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    mock_manager.has_feed_data.return_value = False

    client = TestClient(app)
    response = client.get("/api/nyc/plots/tide")

    assert response.status_code == 503
    assert "tide data temporarily unavailable" in response.json()["detail"]


@pytest.mark.parametrize(
    "at",
    [
        "2026-05-18T15:30:00-04:00",
        "2026-05-18T19:30:00Z",
    ],
)
def test_tide_plot_rejects_at_with_timezone_offset(
    app_with_mock_manager: Any, at: str
) -> None:
    """Tide-only plot endpoint validates local planner time before feed access."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    client = TestClient(app)
    response = client.get("/api/nyc/plots/tide", params={"at": at})

    assert response.status_code == 400
    assert "must not include a timezone offset" in response.json()["detail"]
    mock_manager.has_feed_data.assert_not_called()


@freeze_time("2026-05-18T18:00:00Z")
def test_tide_plot_rejects_at_outside_prediction_window(
    app_with_mock_manager: Any,
) -> None:
    """Tide-only plot endpoint validates planner range before feed access."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True

    client = TestClient(app)
    response = client.get("/api/nyc/plots/tide?at=2026-05-19T14:01:00")

    assert response.status_code == 400
    assert "within 24 hours" in response.json()["detail"]
    mock_manager.has_feed_data.assert_not_called()


def test_tide_plot_insufficient_rows_returns_503(
    app_with_mock_manager: Any,
) -> None:
    """Tide-only plot endpoint with too few rows returns 503."""
    app, mock_manager = app_with_mock_manager
    mock_manager.has_data = True
    mock_manager.has_feed_data.return_value = True
    mock_manager.get_feed_values.return_value = pd.DataFrame({"value": [1]})

    client = TestClient(app)
    response = client.get("/api/nyc/plots/tide")

    assert response.status_code == 503
    assert "tide data temporarily unavailable" in response.json()["detail"]


# =============================================================================
# /api/{location}/plots/historic_temps endpoint tests
# =============================================================================


def test_historic_temps_plot_invalid_period(app_with_mock_manager: Any) -> None:
    """Historic temps plot with invalid period returns 400."""
    app, _ = app_with_mock_manager
    client = TestClient(app)
    response = client.get("/api/nyc/plots/historic_temps?period=invalid")

    assert response.status_code == 400
    assert "Invalid period" in response.json()["detail"]


# =============================================================================
# /api/healthy endpoint tests
# =============================================================================


def test_healthy_without_a_loaded_generation_returns_503() -> None:
    """An instance that has loaded no generation has nothing to serve."""
    app = create_test_app()
    install_managers(app, {})  # No generation loaded
    register_routes(app)

    client = TestClient(app)
    response = client.get("/api/healthy")

    assert response.status_code == 503
    assert "no published generation loaded" in response.json()["detail"]


def test_status_without_a_loaded_generation_is_empty() -> None:
    """The status endpoint reports what is loaded, and nothing is."""
    app = create_test_app()
    install_managers(app, {})
    register_routes(app)

    client = TestClient(app)
    response = client.get("/api/status")

    assert response.status_code == 200
    assert response.json() == {}


def test_location_status_absent_from_the_generation_returns_503() -> None:
    """A configured location the loaded generation omits has no status."""
    app = create_test_app()
    install_managers(app, {})
    register_routes(app)

    with patch("shallweswim.config.get") as mock_get:
        mock_get.return_value = create_nyc_config()
        client = TestClient(app)
        response = client.get("/api/nyc/status")

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]


def test_healthy_no_location_has_data_returns_503() -> None:
    """All locations have no data → 503.

    Service should be unhealthy if no location can serve data.
    """
    app = create_test_app()
    register_routes(app)

    # Create two mock managers with no data
    mock_manager1 = MagicMock(spec=LocationDataManager)
    mock_manager1.has_data = False

    mock_manager2 = MagicMock(spec=LocationDataManager)
    mock_manager2.has_data = False

    install_managers(app, {"nyc": mock_manager1, "sfo": mock_manager2})

    client = TestClient(app)
    response = client.get("/api/healthy")

    assert response.status_code == 503
    assert "no location has data" in response.json()["detail"]


def test_healthy_at_least_one_location_has_data_returns_200(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """At least one location has data → 200 (healthy).

    Service is healthy if at least one location can serve data.
    This is a lenient check - single station outages shouldn't
    mark the entire service unhealthy.
    """
    app = create_test_app()
    register_routes(app)

    # One location with data, one without
    mock_manager_with_data = MagicMock(spec=LocationDataManager)
    mock_manager_with_data.has_data = True

    mock_manager_without_data = MagicMock(spec=LocationDataManager)
    mock_manager_without_data.has_data = False

    install_managers(
        app, {"nyc": mock_manager_with_data, "sfo": mock_manager_without_data}
    )

    client = TestClient(app)
    with caplog.at_level(logging.INFO):
        response = client.get("/api/healthy")

    assert response.status_code == 200
    assert response.json() is True
    assert not any(
        record.pathname.endswith("shallweswim/api/routes.py")
        for record in caplog.records
    )


def test_health_alias_at_least_one_location_has_data_returns_200() -> None:
    """/api/health is an alias for /api/healthy."""
    app = create_test_app()
    register_routes(app)

    mock_manager = MagicMock(spec=LocationDataManager)
    mock_manager.has_data = True
    install_managers(app, {"nyc": mock_manager})

    client = TestClient(app)
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() is True


def test_healthy_all_locations_have_data_returns_200() -> None:
    """All locations have data → 200 (healthy)."""
    app = create_test_app()
    register_routes(app)

    mock_manager1 = MagicMock(spec=LocationDataManager)
    mock_manager1.has_data = True

    mock_manager2 = MagicMock(spec=LocationDataManager)
    mock_manager2.has_data = True

    install_managers(app, {"nyc": mock_manager1, "sfo": mock_manager2})

    client = TestClient(app)
    response = client.get("/api/healthy")

    assert response.status_code == 200
    assert response.json() is True
