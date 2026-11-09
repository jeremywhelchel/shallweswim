"""Tests for the Marine Institute Ireland API client."""

import datetime
from unittest.mock import MagicMock

import pandas as pd
import pytest

from shallweswim.clients.base import StationUnavailableError
from shallweswim.clients.marine_institute import (
    MARINE_INSTITUTE_TIDE_HIGH_LOW_URL,
    METERS_TO_FEET,
    MarineInstituteApi,
    MarineInstituteDataError,
    _high_low_tide_predictions_to_feed,
)


def test_build_tide_high_low_url_encodes_station_and_time_constraints() -> None:
    """Marine Institute high/low URLs use explicit tabledap constraints."""
    client = MarineInstituteApi(session=MagicMock())

    url = client._build_tide_high_low_url(
        station_id="Kinsale",
        begin_utc=datetime.datetime(2026, 6, 14, tzinfo=datetime.UTC),
        end_utc=datetime.datetime(2026, 6, 16, tzinfo=datetime.UTC),
    )

    assert url.startswith(MARINE_INSTITUTE_TIDE_HIGH_LOW_URL)
    assert "time,stationID,longitude,latitude,tide_time_category" in url
    assert "Water_Level_ODMalin" in url
    assert "stationID=%22Kinsale%22" in url
    assert "time%3E=2026-06-14T00:00:00Z" in url
    assert "time%3C=2026-06-16T00:00:00Z" in url


def test_high_low_tide_predictions_convert_units_and_datum() -> None:
    """OD Malin high/low rows become UTC-indexed LAT-like feet events."""
    raw_df = pd.DataFrame(
        {
            "time": [
                "2026-06-14T04:00:00Z",
                "2026-06-14T10:20:00Z",
            ],
            "Water_Level_ODMalin": [1.564, -1.482],
            "tide_time_category": ["HIGH", "LOW"],
        }
    )

    result = _high_low_tide_predictions_to_feed(
        raw_df=raw_df,
        height_offset_m=2.01,
    )

    assert list(result["type"].astype(str)) == ["high", "low"]
    assert result["prediction"].to_list() == pytest.approx(
        [(1.564 + 2.01) * METERS_TO_FEET, (-1.482 + 2.01) * METERS_TO_FEET]
    )
    assert result.index.to_list() == [
        pd.Timestamp("2026-06-14 04:00:00", tz="UTC"),
        pd.Timestamp("2026-06-14 10:20:00", tz="UTC"),
    ]
    assert result.index.name == "time"
    assert str(result.index.tz) == "UTC"


def test_high_low_tide_predictions_require_expected_columns() -> None:
    """Unexpected Marine Institute tide response schemas fail loudly."""
    raw_df = pd.DataFrame({"time": ["2026-06-14T00:00:00Z"]})

    with pytest.raises(MarineInstituteDataError, match="Water_Level_ODMalin"):
        _high_low_tide_predictions_to_feed(
            raw_df=raw_df,
            height_offset_m=2.01,
        )


def test_high_low_tide_predictions_require_usable_rows() -> None:
    """Rows without parseable time, height, or tide type are unavailable."""
    raw_df = pd.DataFrame(
        {
            "time": ["not-a-time"],
            "Water_Level_ODMalin": ["not-a-height"],
            "tide_time_category": ["UNKNOWN"],
        }
    )

    with pytest.raises(StationUnavailableError, match="no usable high/low events"):
        _high_low_tide_predictions_to_feed(
            raw_df=raw_df,
            height_offset_m=2.01,
        )


class _FakeResponse:
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body

    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def text(self) -> str:
        return self._body


@pytest.mark.asyncio
async def test_404_no_matching_results_is_station_unavailable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """ERDDAP's 404 for an empty selection is routine: WARNING, not ERROR."""
    session = MagicMock()
    session.get.return_value = _FakeResponse(
        404,
        'Error {\n    code=404;\n    message="Not Found: Your query produced no '
        "matching results. (time>=2026-06-14T00:00:00Z is outside of the "
        "variable's actual_range)\";\n}\n",
    )
    client = MarineInstituteApi(session=session)

    with caplog.at_level("DEBUG"), pytest.raises(StationUnavailableError):
        await client._execute_csv_request("https://example.test/x.csv", "dub")

    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert [r for r in caplog.records if r.levelname == "WARNING"]
