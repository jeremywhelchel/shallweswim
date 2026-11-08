"""Unit tests for configuration module."""

import datetime
import json
import zoneinfo
from importlib import resources
from pathlib import Path

import pandas as pd
import pydantic
import pytest
import pytz

from shallweswim import config, harmonic_tides, util
from shallweswim import types as sw_types
from shallweswim.core.feeds import (
    CompositeFeed,
    HistoricalTempsFeed,
    MultiStationCurrentsFeed,
)


def test_config_list_not_empty() -> None:
    """Test that the location configurations list contains at least one location."""
    assert len(config.get_all_configs()) > 0, (
        "Location configurations list should not be empty"
    )


def test_all_configs_valid() -> None:
    """Test that all configs are valid according to Pydantic validation."""
    # This test implicitly validates all configs since they're already instantiated
    # If any were invalid, we would have gotten an error during module import
    for cfg in config.get_all_configs():
        assert isinstance(cfg, config.LocationConfig)


def test_coordinates_property() -> None:
    """Test the coordinates property returns the correct tuple."""
    for cfg in config.get_all_configs():
        assert cfg.coordinates == (cfg.latitude, cfg.longitude)


def test_display_name_property() -> None:
    """Test the display_name property formats correctly."""
    for cfg in config.get_all_configs():
        expected = f"{cfg.name} ({cfg.swim_location})"
        assert cfg.display_name == expected


def test_presentation_integrations_are_typed() -> None:
    """Test configured presentation integrations are explicit typed providers."""
    nyc = config.get("nyc")
    assert nyc is not None
    assert nyc.presentation.webcam is not None
    assert nyc.presentation.webcam.provider == sw_types.WebcamProvider.YOUTUBE_LIVE
    assert nyc.presentation.transit is not None
    assert [
        route.goodservice_route_id for route in nyc.presentation.transit.routes
    ] == [
        "B",
        "Q",
    ]
    assert [
        route.goodservice_direction for route in nyc.presentation.transit.routes
    ] == [
        sw_types.GoodServiceDirection.SOUTH,
        sw_types.GoodServiceDirection.SOUTH,
    ]

    chi = config.get("chi")
    assert chi is not None
    assert chi.presentation.webcam is not None
    assert chi.presentation.webcam.provider == sw_types.WebcamProvider.IFRAME
    assert chi.presentation.webcam.embed_url is not None

    sdf = config.get("sdf")
    assert sdf is not None
    assert sdf.live_temp_source is None
    assert sdf.historic_temp_source is None
    assert sdf.presentation.webcam is not None
    assert sdf.presentation.webcam.provider == sw_types.WebcamProvider.EARTHCAM_EMBED
    assert sdf.presentation.webcam.embed_url is not None
    assert sdf.presentation.windy.overlay == "wind"
    assert sdf.presentation.windy.product == "ecmwf"

    aus = config.get("aus")
    assert aus is not None
    assert aus.presentation.windy.overlay == "wind"
    assert aus.presentation.windy.product == "ecmwf"


def test_historic_temp_plot_policy_defaults_and_sparse_overrides() -> None:
    """Historical temp plot policy overrides are source-scoped."""
    nyc = config.get("nyc")
    assert nyc is not None
    assert nyc.historic_temp_source is not None
    assert nyc.historic_temp_source.historic_plot_policy.smoothing_min_periods is None
    assert nyc.historic_temp_source.historic_plot_policy.min_segment is None

    dov = config.get("dov")
    assert dov is not None
    assert isinstance(dov.historic_temp_source, config.CspfTempFeedConfig)
    assert dov.historic_temp_source.historic_plot_policy.smoothing_min_periods == 3
    assert dov.historic_temp_source.historic_plot_policy.min_segment == (
        datetime.timedelta(hours=6)
    )


def test_display_notes_resolve_from_source_configs() -> None:
    """Condition display notes are owned by the relevant source config."""
    cork = config.get("cor")
    nyc = config.get("nyc")

    assert cork is not None
    assert cork.temperature_note == cork.live_temp_source.display_note
    assert cork.water_movement_note == cork.tide_source.display_note
    assert "Sandycove Island" in (cork.temperature_note or "")

    assert nyc is not None
    assert nyc.temperature_note == nyc.live_temp_source.display_note
    assert nyc.water_movement_note == nyc.currents_source.display_note


def test_base_feed_config_requires_citation_key_override() -> None:
    """A feed config that implements citation but not citation_key cannot be built.

    citation_key is the stable, non-HTML identity used to de-duplicate citations.
    The base default must not silently fall back to the rendered HTML citation.
    """
    with pytest.raises(TypeError, match="citation_key"):

        class _IncompleteConfig(config.BaseFeedConfig, frozen=True):
            @property
            def citation(self) -> str:
                return "Incomplete Citation"

        _IncompleteConfig()  # type: ignore[bad-instantiation]


def test_historical_temperature_display_note_must_match_live_source() -> None:
    """Temperature card notes describe the live temperature source only."""
    with pytest.raises(ValueError, match=r"historic_temp_source\.display_note"):
        config.LocationConfig(
            code="bad",
            name="Bad",
            swim_location="Bad Beach",
            swim_location_link="https://example.com",
            description="Bad config",
            latitude=0,
            longitude=0,
            timezone=pytz.UTC,
            default_temperature_unit="F",
            live_temp_source=config.CoopsTempFeedConfig(
                station=8518750,
                name="Live",
            ),
            historic_temp_source=config.CoopsTempFeedConfig(
                station=8518750,
                name="Historic",
                display_note="Historic-only context",
            ),
        )


def test_cork_uses_approved_irish_sources() -> None:
    """Cork uses approved tide and temperature source configs."""
    cork = config.get("cor")

    assert cork is not None
    assert isinstance(cork.tide_source, config.MarineInstituteTideFeedConfig)
    assert cork.tide_source.station_id == "Kinsale"
    assert cork.tide_source.height_offset_m == pytest.approx(2.01)
    assert isinstance(cork.live_temp_source, config.IrishLightsTempFeedConfig)
    assert cork.live_temp_source is cork.historic_temp_source
    assert cork.live_temp_source.mmsi == "992501100"
    assert cork.live_temp_source.start_year == 2024
    assert "about 19 km east of Sandycove" in cork.live_temp_source.citation
    assert [row.label for row in cork.temperature_source_citations] == ["Temperature"]


def configured_composite_feeds() -> list[CompositeFeed]:
    """Build configured composite feeds whose combine output owns schema shape."""
    feeds: list[CompositeFeed] = []

    for cfg in config.get_all_configs():
        current_config = cfg.currents_source
        if (
            isinstance(current_config, config.CoopsCurrentsFeedConfig)
            and len(current_config.stations) > 1
        ):
            feeds.append(
                MultiStationCurrentsFeed(
                    location_config=cfg,
                    feed_config=current_config,
                    expiration_interval=datetime.timedelta(hours=1),
                )
            )

        if cfg.historic_temp_source is not None:
            feeds.append(
                HistoricalTempsFeed(
                    location_config=cfg,
                    feed_config=cfg.historic_temp_source,
                    expiration_interval=datetime.timedelta(hours=1),
                    start_year=2024,
                    end_year=2025,
                )
            )

    return feeds


def sample_source_frames(feed: CompositeFeed) -> list[pd.DataFrame]:
    """Return minimal source frames that should combine into the feed schema."""
    if isinstance(feed, MultiStationCurrentsFeed):
        index1 = pd.date_range(
            start=datetime.datetime(2025, 4, 22, 0, 0, 0),
            periods=3,
            freq="1h",
        )
        index2 = pd.date_range(
            start=datetime.datetime(2025, 4, 22, 1, 0, 0),
            periods=3,
            freq="1h",
        )
        return [
            pd.DataFrame({"velocity": [1.0, 2.0, 3.0]}, index=index1),
            pd.DataFrame({"velocity": [4.0, 5.0, 6.0]}, index=index2),
        ]

    if isinstance(feed, HistoricalTempsFeed):
        index1 = pd.date_range(
            start=datetime.datetime(2024, 7, 15, 12, 0, 0),
            periods=3,
            freq="1h",
        )
        index2 = pd.date_range(
            start=datetime.datetime(2025, 7, 15, 12, 0, 0),
            periods=3,
            freq="1h",
        )
        return [
            pd.DataFrame({"water_temp": [60.0, 61.0, 62.0]}, index=index1),
            pd.DataFrame({"water_temp": [63.0, 64.0, 65.0]}, index=index2),
        ]

    raise AssertionError(f"No sample frames defined for {type(feed).__name__}")


def test_configured_composite_feeds_preserve_declared_schema() -> None:
    """Test configured composite feeds combine source frames into valid feed data."""
    checked_feeds = []

    for feed in configured_composite_feeds():
        result = feed._combine_feeds(sample_source_frames(feed))

        feed.data_model.validate(result, lazy=True)
        checked_feeds.append((feed.location_config.code, type(feed).__name__))

    assert ("nyc", "MultiStationCurrentsFeed") in checked_feeds
    assert any(feed_type == "HistoricalTempsFeed" for _, feed_type in checked_feeds)


def test_webcam_provider_requires_rendering_url() -> None:
    """Test webcam provider configs fail when required provider fields are absent."""
    with pytest.raises(pydantic.ValidationError):
        config.WebcamConfig(provider="iframe")

    with pytest.raises(pydantic.ValidationError):
        config.WebcamConfig(provider="earthcam_embed")

    with pytest.raises(pydantic.ValidationError):
        config.WebcamConfig(
            provider="earthcam_embed",
            embed_url="https://share.earthcam.net/test.player",
            script_url="https://share.earthcam.net/embed/test",
        )

    earthcam = config.WebcamConfig(
        provider="earthcam_embed",
        embed_url="https://share.earthcam.net/test.player",
    )
    assert earthcam.embed_url == "https://share.earthcam.net/test.player"


def test_timezone_objects() -> None:
    """Test that timezone objects are used correctly."""
    # Valid timezone object should work directly
    tz_obj = pytz.timezone("US/Pacific")
    loc = config.LocationConfig(
        code="abc",
        name="Test",
        swim_location="Test Beach",
        swim_location_link="https://example.com",
        description="Test description",
        latitude=0.0,
        longitude=0.0,
        timezone=tz_obj,  # Using timezone object
        default_temperature_unit="F",
    )
    assert loc.timezone is tz_obj

    # String should fail since we now require tzinfo objects
    with pytest.raises(pydantic.ValidationError):
        # This deliberately passes an invalid string to verify it's rejected
        # mypy will flag this, but it's intentional for the test
        config.LocationConfig(
            code="def",
            name="Test",
            swim_location="Test Beach",
            swim_location_link="https://example.com",
            description="Test description",
            latitude=0.0,
            longitude=0.0,
            timezone="US/Eastern",  # type: ignore # String should fail - intentional invalid input
            default_temperature_unit="F",
        )


def test_get_function() -> None:
    """Test that the get() function returns the correct config."""
    # Test that we can retrieve all enabled configs by their code
    for cfg in config.get_all_configs():
        if cfg.enabled:
            retrieved = config.get(cfg.code)
            assert retrieved is not None, (
                f"get() should return a config for '{cfg.code}'"
            )
            assert retrieved.code == cfg.code
        else:
            retrieved = config.get(cfg.code)
            assert retrieved is None, (
                f"get() should not return a disabled config for '{cfg.code}'"
            )

    # Test with a non-existent code
    assert config.get("zzz") is None, "get() should return None for non-existent codes"

    # Test case insensitivity
    test_configs = {c.code.lower(): c for c in config.get_all_configs() if c.enabled}
    test_nyc = test_configs.get("nyc")
    assert test_nyc is not None
    assert test_nyc.code == "nyc"
    assert config.get("NYC") == test_nyc
    assert config.get("Nyc") == test_nyc


def test_config_unique_codes() -> None:
    """Test that all location codes are unique."""
    codes = [cfg.code for cfg in config.get_all_configs()]
    assert len(codes) == len(set(codes)), "Location codes must be unique"


def _location_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "code": "xyz",
        "name": "Test",
        "swim_location": "Test Beach",
        "swim_location_link": "https://example.com",
        "description": "Test description",
        "latitude": 0.0,
        "longitude": 0.0,
        "timezone": pytz.timezone("US/Eastern"),
        "default_temperature_unit": "F",
    }
    base.update(overrides)
    return base


def test_non_pytz_timezone_is_rejected() -> None:
    """The snapshot builder localizes through pytz, so a ZoneInfo cannot publish."""
    with pytest.raises(pydantic.ValidationError, match=r"xyz.*pytz"):
        config.LocationConfig(
            **_location_kwargs(timezone=zoneinfo.ZoneInfo("America/New_York"))  # type: ignore[arg-type]
        )
    for cfg in config.get_all_configs():
        assert hasattr(cfg.timezone, "localize")


def test_unknown_nwis_parameter_codes_are_rejected() -> None:
    """The NWIS client converts and names columns for a fixed set of codes."""
    with pytest.raises(pydantic.ValidationError):
        config.NwisTempFeedConfig(site_no="01646500", parameter_cd="00020")  # type: ignore[arg-type]
    with pytest.raises(pydantic.ValidationError):
        config.NwisCurrentFeedConfig(site_no="01646500", parameter_cd="72255--1")  # type: ignore[arg-type]


def test_static_charts_require_tide_and_prediction_currents() -> None:
    """The static chart pages are built from tide events and predicted currents."""
    flagged = _nyc_currents()
    assert flagged.has_static_charts
    with pytest.raises(pydantic.ValidationError, match="requires a tide_source"):
        config.LocationConfig(**_location_kwargs(currents_source=flagged))  # type: ignore[arg-type]
    observed = config.NwisCurrentFeedConfig(
        site_no="01646500", parameter_cd="72255", has_static_charts=True
    )
    with pytest.raises(pydantic.ValidationError, match="prediction-kind"):
        config.LocationConfig(
            **_location_kwargs(currents_source=observed, tide_source=_nyc().tide_source)  # type: ignore[arg-type]
        )


def _nyc() -> config.LocationConfig:
    return next(cfg for cfg in config.get_all_configs() if cfg.code == "nyc")


def _nyc_currents() -> config.CoopsCurrentsFeedConfig:
    currents = _nyc().currents_source
    assert isinstance(currents, config.CoopsCurrentsFeedConfig)
    return currents


def test_static_chart_assets_exist_for_flagged_locations() -> None:
    """Every chart path the code derives for a flagged location is on disk."""
    static = Path(__file__).parent.parent / "shallweswim" / "static"
    flagged = [
        cfg
        for cfg in config.get_all_configs()
        if cfg.currents_source and cfg.currents_source.has_static_charts
    ]
    assert flagged
    for cfg in flagged:
        # Tide charts: `{type}+{hours}.png`, hours 0-5 (see get_chart_info).
        for tide_type in sw_types.TideCategory:
            for hours in range(6):
                assert (
                    static / "tidecharts" / f"{tide_type.value}+{hours}.png"
                ).exists()
        # Current charts: one per direction and magnitude bin.
        for direction in sw_types.CurrentDirection:
            for magnitude_bin in util.MAGNITUDE_BINS:
                url = util.get_current_chart_filename(
                    direction.value, magnitude_bin, cfg.code
                )
                assert (static.parent / url.lstrip("/")).exists(), url


def test_every_configured_harmonic_model_loads_with_an_aware_epoch() -> None:
    """A wrong model path or naive epoch would otherwise fail on every fetch."""
    paths = {
        cfg.tide_source.model_path
        for cfg in config.get_all_configs()
        if isinstance(cfg.tide_source, config.LocalHarmonicTideFeedConfig)
    }
    assert paths
    for path in paths:
        model = harmonic_tides.load_model(path)
        assert model.epoch_utc.utcoffset() == datetime.timedelta(0), path


def test_harmonic_model_rejects_a_naive_epoch() -> None:
    """The epoch must name UTC; a naive one would be read as host-local time."""
    raw = json.loads(
        resources.files("shallweswim")
        .joinpath("data/tides/dov_harmonics.json")
        .read_text(encoding="utf-8")
    )
    raw["epoch_utc"] = "2025-06-25T00:00:00"
    with pytest.raises(ValueError, match="UTC marker"):
        harmonic_tides.HarmonicTideModel.from_dict(raw)


def test_chart_info_sweep_only_names_existing_chart_assets() -> None:
    """Every hours-since-tide yields one of the shipped tide chart images."""
    from unittest.mock import MagicMock

    from shallweswim.core import feeds, queries

    static = Path(__file__).parent.parent / "shallweswim" / "static" / "tidecharts"
    cfg = _nyc()
    tide_time = datetime.datetime(2025, 4, 22, 0, 0)
    tides = pd.DataFrame(
        {"type": ["high", "low"], "prediction": [5.0, 0.0]},
        index=pd.DatetimeIndex([tide_time, tide_time + datetime.timedelta(hours=12)]),
    )
    feed = MagicMock()
    feed.has_data = True
    feed.values = tides
    for step in range(0, 121):
        t = tide_time + datetime.timedelta(minutes=step * 6)  # 0.1 h steps
        info = queries.get_chart_info({feeds.FEED_TIDES: feed}, cfg, t)
        assert info is not None
        assert (static / info.chart_filename).exists(), (step, info.chart_filename)


def test_chart_info_more_than_a_day_after_the_last_tide() -> None:
    """Whole days count: a tide 26 hours back is past the 5.5 hour boundary."""
    from unittest.mock import MagicMock

    from shallweswim.core import feeds, queries

    tide_time = datetime.datetime(2025, 4, 22, 0, 0)
    tides = pd.DataFrame(
        {"type": ["high", "low"], "prediction": [5.0, 0.0]},
        index=pd.DatetimeIndex([tide_time, tide_time + datetime.timedelta(hours=48)]),
    )
    feed = MagicMock()
    feed.has_data = True
    feed.values = tides

    info = queries.get_chart_info(
        {feeds.FEED_TIDES: feed}, _nyc(), tide_time + datetime.timedelta(hours=26)
    )

    assert info is not None
    assert info.hours_since_last_tide == 26.0
    assert info.chart_filename == "low+0.png"
