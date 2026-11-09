"""Configuration for pytest.

This file contains setup for integration tests that hit live external API endpoints,
as well as shared test fixtures including fake location configs for deterministic testing.
"""

# Standard library imports
import logging
import os
from collections.abc import Iterator

# Third-party imports
import pytest
import pytz

from shallweswim.config import (
    CoopsCurrentsFeedConfig,
    CoopsTempFeedConfig,
    CoopsTideFeedConfig,
    LocationConfig,
    NwisCurrentFeedConfig,
)

# =============================================================================
# Fake Test Configs
# =============================================================================
# These configs are used by unit and E2E tests to ensure deterministic behavior
# independent of production config changes. Integration tests should use real
# production configs instead.

# Full-featured location - has temp, tides, currents (PREDICTION type), and charts
# Uses code="nyc" to match existing test URLs (the NYC-specific logic has been removed)
TEST_CONFIG_FULL = LocationConfig(
    code="nyc",
    name="Test Location",
    swim_location="Test Beach",
    swim_location_link="http://example.com/test",
    description="Test location with all features",
    latitude=40.0,
    longitude=-74.0,
    timezone=pytz.timezone("US/Eastern"),
    default_temperature_unit="F",
    live_temp_source=CoopsTempFeedConfig(station=1234567, name="Test Temp Station"),
    historic_temp_source=CoopsTempFeedConfig(station=1234567, name="Test Temp Station"),
    tide_source=CoopsTideFeedConfig(station=1234567, name="Test Tide Station"),
    currents_source=CoopsCurrentsFeedConfig(
        stations=["TEST001"], name="Test Current", has_static_charts=True
    ),
    enabled=True,
)

# Has currents_source but OBSERVATION type (for testing 404 path in /currents endpoint)
# The /currents endpoint only works with PREDICTION-type sources
TEST_CONFIG_OBSERVATION_CURRENTS = LocationConfig(
    code="obs",
    name="Observation Currents Location",
    swim_location="River Beach",
    swim_location_link="http://example.com/river",
    description="Test location with observation-only currents (like Louisville)",
    latitude=35.0,
    longitude=-80.0,
    timezone=pytz.timezone("US/Eastern"),
    default_temperature_unit="F",
    live_temp_source=CoopsTempFeedConfig(station=2345678, name="Other Temp"),
    historic_temp_source=CoopsTempFeedConfig(station=2345678, name="Other Temp"),
    tide_source=CoopsTideFeedConfig(station=2345678, name="Other Tide"),
    currents_source=NwisCurrentFeedConfig(
        site_no="12345678", parameter_cd="72255", name="River Current"
    ),
    enabled=True,
)

# PREDICTION-type currents but no static charts (for testing null chart fields)
TEST_CONFIG_PREDICTION_NO_CHARTS = LocationConfig(
    code="pnc",
    name="Prediction No Charts Location",
    swim_location="Chart-less Beach",
    swim_location_link="http://example.com/chartless",
    description="Test location with PREDICTION currents but no static chart assets",
    latitude=32.0,
    longitude=-82.0,
    timezone=pytz.timezone("US/Eastern"),
    default_temperature_unit="F",
    live_temp_source=CoopsTempFeedConfig(station=4567890, name="Chartless Temp"),
    historic_temp_source=CoopsTempFeedConfig(station=4567890, name="Chartless Temp"),
    tide_source=CoopsTideFeedConfig(station=4567890, name="Chartless Tide"),
    currents_source=CoopsCurrentsFeedConfig(
        stations=["TEST002"], name="Chartless Current", has_static_charts=False
    ),
    enabled=True,
)

# No currents source
TEST_CONFIG_NO_CURRENTS = LocationConfig(
    code="noc",
    name="No Currents Location",
    swim_location="Calm Beach",
    swim_location_link="http://example.com/calm",
    description="Test location without currents",
    latitude=30.0,
    longitude=-85.0,
    timezone=pytz.timezone("US/Eastern"),
    default_temperature_unit="F",
    live_temp_source=CoopsTempFeedConfig(station=3456789, name="Calm Temp"),
    historic_temp_source=CoopsTempFeedConfig(station=3456789, name="Calm Temp"),
    tide_source=CoopsTideFeedConfig(station=3456789, name="Calm Tide"),
    currents_source=None,  # No currents
    enabled=True,
)


# =============================================================================
# Pytest Configuration
# =============================================================================


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add custom command line options to pytest."""
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests that hit live external APIs",
    )
    parser.addoption(
        "--run-browser",
        action="store_true",
        default=False,
        help="Run browser tests that require Playwright browser binaries",
    )
    parser.addoption(
        "--run-performance",
        action="store_true",
        default=False,
        help="Run performance regression tests for request-path latency",
    )
    parser.addoption(
        "--run-gcs",
        action="store_true",
        default=False,
        help=(
            "Run live GCS conformance tests against the scratch bucket named "
            "by SHALLWESWIM_GCS_CONFORMANCE_BUCKET"
        ),
    )


# Tests must never reach the operator's buckets. Developer shells and the
# sandbox load `.env`, which names the production archive, and a feed update
# with fixture data would merge that fixture into the real archive (this
# happened on 2026-09-14). Every bucket variable is removed before collection,
# in this process, so capture, hydration, and snapshot loading stay off unless
# a test sets the variable itself with monkeypatch.
OPERATOR_BUCKET_ENV_VARS = (
    "SHALLWESWIM_ARCHIVE_BUCKET",
    "SHALLWESWIM_ARCHIVE_READ_BUCKET",
    "SHALLWESWIM_SNAPSHOT_READ_BUCKET",
)


def pytest_configure(config: pytest.Config) -> None:
    """Configure custom pytest markers and isolate the operator environment.

    The bucket variables are stripped here, before any test module is
    imported, so no fixture-driven feed update can reach a real archive.
    """
    for name in OPERATOR_BUCKET_ENV_VARS:
        os.environ.pop(name, None)
    config.addinivalue_line(
        "markers", "integration: mark test as hitting live external API services"
    )
    config.addinivalue_line(
        "markers", "browser: mark test as requiring a real browser via Playwright"
    )
    config.addinivalue_line(
        "markers", "performance: mark test as a request-path performance guardrail"
    )
    config.addinivalue_line(
        "markers", "gcs: mark test as running against a live scratch GCS bucket"
    )


@pytest.fixture(autouse=True)
def isolate_store_variables() -> Iterator[None]:
    """Remove the bucket variables again after every test.

    `pytest_configure` strips them before collection, but a test that runs the
    job's entry point lets it name the read locator itself, as a capture-only
    run does, and that assignment must not outlive the test.
    """
    yield
    for name in OPERATOR_BUCKET_ENV_VARS:
        os.environ.pop(name, None)


@pytest.fixture
def restored_root_logger() -> Iterator[None]:
    """Restore the root logger's handlers, filters, and level after the test.

    `setup_logging` replaces the root logger's configuration, which would
    otherwise outlive the test that called it.
    """
    root_logger = logging.getLogger()
    handlers = root_logger.handlers.copy()
    filters = root_logger.filters.copy()
    level = root_logger.level
    try:
        yield
    finally:
        root_logger.handlers = handlers
        root_logger.filters = filters
        root_logger.setLevel(level)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Modify test collection to skip integration tests unless requested."""
    if not config.getoption("--run-integration"):
        skip_integration = pytest.mark.skip(
            reason="Need --run-integration option to run"
        )
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_integration)

    if not config.getoption("--run-browser"):
        skip_browser = pytest.mark.skip(reason="Need --run-browser option to run")
        for item in items:
            if "browser" in item.keywords:
                item.add_marker(skip_browser)

    if not config.getoption("--run-performance"):
        skip_performance = pytest.mark.skip(
            reason="Need --run-performance option to run"
        )
        for item in items:
            if "performance" in item.keywords:
                item.add_marker(skip_performance)

    if not config.getoption("--run-gcs"):
        skip_gcs = pytest.mark.skip(reason="Need --run-gcs option to run")
        for item in items:
            if "gcs" in item.keywords:
                item.add_marker(skip_gcs)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Force exit on GitHub Actions to avoid pytest-asyncio cleanup hangs.

    GitHub Actions has known issues with pytest cleanup hanging indefinitely
    after tests complete. This only affects CI - local runs exit normally.
    See: https://github.com/pytest-dev/pytest-asyncio/issues/222
    """
    if os.environ.get("GITHUB_ACTIONS"):
        os._exit(exitstatus)
