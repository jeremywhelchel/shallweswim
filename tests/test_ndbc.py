"""Tests for NOAA NDBC API client."""

# pylint: disable=duplicate-code

# Standard library imports
import contextlib
import datetime
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

# Third-party imports
import aiohttp
import pandas as pd
import pytest

from shallweswim.clients.base import RetryableClientError, StationUnavailableError

# Local imports
from shallweswim.clients.ndbc import (
    NDBC_BASE_URL,
    NDBC_CURRENT_MONTH_FILE_EXTENSION,
    NDBC_DATA_PATH,
    NDBC_HISTORICAL_DATA_PATH,
    NDBC_HISTORICAL_VIEW_PATH,
    NDBC_MAX_CONCURRENT_REQUESTS,
    NDBC_REALTIME_PATH,
    NdbcApi,
    NdbcDataError,
)
from shallweswim.core.feeds import to_serving_index
from shallweswim.util import c_to_f

# Station timezone used wherever these tests derive a serving index
EASTERN = "US/Eastern"


def create_mock_ndbc_data(mode: str = "stdmet") -> pd.DataFrame:
    """Create mock NDBC data for testing.

    Args:
        mode: Data mode to create mock data for ('stdmet' or 'ocean')
    """
    # Create MultiIndex with timestamp and station_id
    index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2025-04-19 14:00:00", tz="UTC"), "44025"),
            (pd.Timestamp("2025-04-19 15:00:00", tz="UTC"), "44025"),
        ],
        names=["timestamp", "station_id"],
    )

    # Create DataFrame with water temperature in Celsius
    # Use appropriate column name based on mode
    temp_column = "WTMP" if mode == "stdmet" else "OTMP"
    df = pd.DataFrame(
        {
            temp_column: [15.5, 16.2],  # ~60°F and ~61°F in Fahrenheit
        },
        index=index,
    )

    return df


@pytest.fixture
def ndbc_client() -> NdbcApi:
    """Provides an NdbcApi instance for testing."""
    return NdbcApi(session=None)


# Mock data fixtures
@pytest.fixture
def mock_ndbc_stdmet_raw() -> pd.DataFrame:
    """Mock raw DataFrame for stdmet data, with UTC instants as NDBC reports."""
    index = pd.MultiIndex.from_tuples(
        [
            ("44013", pd.Timestamp("2025-04-19 10:00:00", tz="UTC")),
            ("44013", pd.Timestamp("2025-04-19 11:00:00", tz="UTC")),
        ],
        names=["station_id", "timestamp"],
    )
    return pd.DataFrame({"WTMP": [15.0, 15.5]}, index=index)  # Celsius


@pytest.fixture
def mock_ndbc_ocean_raw() -> pd.DataFrame:
    """Mock raw DataFrame for ocean data, with UTC instants as NDBC reports."""
    index = pd.MultiIndex.from_tuples(
        [
            ("44013", pd.Timestamp("2025-04-19 10:00:00", tz="UTC")),
            ("44013", pd.Timestamp("2025-04-19 11:00:00", tz="UTC")),
        ],
        names=["station_id", "timestamp"],
    )
    return pd.DataFrame({"OTMP": [14.8, 15.2]}, index=index)  # Celsius


@pytest.mark.asyncio
async def test_temperature_success(
    ndbc_client: NdbcApi, mock_ndbc_stdmet_raw: pd.DataFrame
) -> None:
    """Test successful temperature fetch using default stdmet."""
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        mock_request.return_value = mock_ndbc_stdmet_raw

        result = await ndbc_client.temperature(  # Use instance
            station_id="44013",
            begin_date=datetime.date(2025, 4, 19),
            end_date=datetime.date(2025, 4, 19),
        )

        assert not result.empty
        assert "water_temp" in result.columns
        assert pd.api.types.is_datetime64_any_dtype(result.index)
        assert str(result.index.tz) == "UTC"
        assert result.index.name == "time"
        # Check C to F conversion
        assert result["water_temp"].iloc[0] == pytest.approx(c_to_f(15.0))
        mock_request.assert_called_once()
        call_args = mock_request.call_args[1]
        assert call_args["station_id"] == "44013"
        assert call_args["mode"] == "stdmet"


@pytest.mark.asyncio
async def test_temperature_stdmet(
    ndbc_client: NdbcApi, mock_ndbc_stdmet_raw: pd.DataFrame
) -> None:
    """Test temperature fetch explicitly using stdmet mode."""
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        mock_request.return_value = mock_ndbc_stdmet_raw

        result = await ndbc_client.temperature(  # Use instance
            station_id="44013",
            begin_date=datetime.date(2025, 4, 19),
            end_date=datetime.date(2025, 4, 19),
            mode="stdmet",
        )

        assert not result.empty
        assert result["water_temp"].iloc[0] == pytest.approx(c_to_f(15.0))
        mock_request.assert_called_once()
        assert mock_request.call_args[1]["mode"] == "stdmet"


@pytest.mark.asyncio
async def test_temperature_ocean(
    ndbc_client: NdbcApi, mock_ndbc_ocean_raw: pd.DataFrame
) -> None:
    """Test temperature fetch using ocean mode."""
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        mock_request.return_value = mock_ndbc_ocean_raw

        result = await ndbc_client.temperature(  # Use instance
            station_id="44013",
            begin_date=datetime.date(2025, 4, 19),
            end_date=datetime.date(2025, 4, 19),
            mode="ocean",
        )

        assert not result.empty
        assert result["water_temp"].iloc[0] == pytest.approx(c_to_f(14.8))
        mock_request.assert_called_once()
        assert mock_request.call_args[1]["mode"] == "ocean"


@pytest.mark.asyncio
async def test_api_error(
    ndbc_client: NdbcApi,
) -> None:
    """Test handling of connection errors (RetryableClientError)."""
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        mock_request.side_effect = RetryableClientError("NDBC connection failed")

        with pytest.raises(RetryableClientError, match="NDBC connection failed"):
            await ndbc_client.temperature(  # Use instance
                station_id="44013",
                begin_date=datetime.date(2025, 4, 19),
                end_date=datetime.date(2025, 4, 19),
            )


@pytest.mark.asyncio
async def test_execute_request_retries_client_errors(
    ndbc_client: NdbcApi,
) -> None:
    """Transient fetch failures propagate as retryable NDBC errors."""
    with patch.object(
        ndbc_client,
        "_fetch_url",
        new_callable=AsyncMock,
        side_effect=RetryableClientError("bad response"),
    ):
        with pytest.raises(RetryableClientError, match="bad response"):
            await ndbc_client._execute_request(
                station_id="44013",
                mode="stdmet",
                start_time="2025-04-19",
                end_time="2025-04-20",
                location_code="test",
            )


@pytest.mark.asyncio
async def test_execute_request_includes_full_end_date_without_next_day(
    ndbc_client: NdbcApi,
) -> None:
    """Same-day requests include the full end date but not the next day."""
    response_body = """#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS PTDY  TIDE
#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi  hPa    ft
2026 06 11 00 00 250  2.6   MM   1.3    MM     6  MM 1017.3  12.4  14.9   7.9   11   MM    MM
2026 06 10 17 00 250  2.6   MM   1.3    MM     6  MM 1017.3  12.4  14.8   7.9   11   MM    MM
2026 06 10 00 00 250  3.6   MM   0.5    MM     6  MM 1014.2  13.0  14.1   8.1   11   MM    MM
2026 06 09 23 00 240  4.1   MM   0.6    MM     6  MM 1014.0  13.2  14.0   8.0   11   MM    MM
"""

    with patch.object(
        ndbc_client,
        "_fetch_url",
        new_callable=AsyncMock,
        return_value=type("Response", (), {"status": 200, "body": response_body})(),
    ):
        result = await ndbc_client._execute_request(
            station_id="62304",
            mode="stdmet",
            start_time="2026-06-10",
            end_time="2026-06-10",
            location_code="test",
        )

    # NDBC text files are UTC, so the window edges name UTC day boundaries.
    timestamps = result.index.get_level_values("timestamp")
    assert list(timestamps) == [
        pd.Timestamp("2026-06-10 00:00:00", tz="UTC"),
        pd.Timestamp("2026-06-10 17:00:00", tz="UTC"),
    ]
    assert pd.Timestamp("2026-06-10 17:00:00", tz="UTC") in timestamps
    assert pd.Timestamp("2026-06-09 23:00:00", tz="UTC") not in timestamps
    assert pd.Timestamp("2026-06-11 00:00:00", tz="UTC") not in timestamps


@pytest.mark.asyncio
async def test_fetch_url_with_session_uses_provider_request_gate(
    ndbc_client: NdbcApi,
) -> None:
    """NDBC HTTP calls pass through the shared provider request gate."""
    entered_gate = False

    @contextlib.asynccontextmanager
    async def mock_provider_request_slot(
        provider: str, max_concurrent_requests: int
    ) -> AsyncIterator[None]:
        nonlocal entered_gate
        entered_gate = True
        assert provider == "ndbc"
        assert max_concurrent_requests == NDBC_MAX_CONCURRENT_REQUESTS
        yield

    class MockResponse:
        status = 200

        async def __aenter__(self) -> "MockResponse":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def text(self) -> str:
            return "body"

    session = AsyncMock(spec=aiohttp.ClientSession)
    session.get.return_value = MockResponse()

    with patch(
        "shallweswim.clients.ndbc.provider_request_slot",
        mock_provider_request_slot,
    ):
        response = await ndbc_client._fetch_url_with_session(
            session=session,
            url="https://example.test",
            station_id="44013",
            location_code="test",
            timeout=aiohttp.ClientTimeout(total=30),
        )

    assert entered_gate
    assert response.body == "body"


def test_build_request_urls_for_current_year_historical_range() -> None:
    """Current-year historical ranges include monthly and realtime NDBC URLs."""
    urls = NdbcApi._build_request_urls(
        station_id="44013",
        mode="stdmet",
        start_time=datetime.datetime(2026, 1, 1),
        end_time=datetime.datetime(2026, 6, 4),
        now=datetime.datetime(2026, 6, 4),
    )

    assert urls == [
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=4401312026.txt.gz&dir={NDBC_DATA_PATH}stdmet/Jan/",
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=4401322026.txt.gz&dir={NDBC_DATA_PATH}stdmet/Feb/",
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=4401332026.txt.gz&dir={NDBC_DATA_PATH}stdmet/Mar/",
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=4401342026.txt.gz&dir={NDBC_DATA_PATH}stdmet/Apr/",
        f"{NDBC_BASE_URL}{NDBC_DATA_PATH}stdmet/Apr/44013.txt",
        f"{NDBC_BASE_URL}{NDBC_REALTIME_PATH}44013.txt",
    ]
    assert urls[0].startswith(f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}")
    assert urls[0].endswith(f"&dir={NDBC_DATA_PATH}stdmet/Jan/")
    assert urls[-2].endswith(f"/44013{NDBC_CURRENT_MONTH_FILE_EXTENSION}")
    assert urls[-1].endswith("/44013.txt")


def test_build_request_urls_for_ocean_current_year_historical_range() -> None:
    """Ocean archive URLs use .txt current-month files and .ocean realtime files."""
    urls = NdbcApi._build_request_urls(
        station_id="npqn6",
        mode="ocean",
        start_time=datetime.datetime(2026, 1, 1),
        end_time=datetime.datetime(2026, 6, 4),
        now=datetime.datetime(2026, 6, 4),
    )

    assert urls == [
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=npqn612026.txt.gz&dir={NDBC_DATA_PATH}ocean/Jan/",
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=npqn622026.txt.gz&dir={NDBC_DATA_PATH}ocean/Feb/",
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=npqn632026.txt.gz&dir={NDBC_DATA_PATH}ocean/Mar/",
        f"{NDBC_BASE_URL}{NDBC_HISTORICAL_VIEW_PATH}?filename=npqn642026.txt.gz&dir={NDBC_DATA_PATH}ocean/Apr/",
        f"{NDBC_BASE_URL}{NDBC_DATA_PATH}ocean/Apr/npqn6{NDBC_CURRENT_MONTH_FILE_EXTENSION}",
        f"{NDBC_BASE_URL}{NDBC_REALTIME_PATH}NPQN6.ocean",
    ]
    assert all(NDBC_HISTORICAL_DATA_PATH not in url for url in urls[:-2])
    assert urls[-2].endswith("/npqn6.txt")
    assert urls[-1].endswith("/NPQN6.ocean")


def test_parse_stdmet_response_body() -> None:
    """NDBC whitespace text responses parse into timestamp-indexed frames."""
    body = (
        "#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS  TIDE\n"
        "#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC   mi    ft\n"
        "2025 01 01 00 00 169  4.7  5.9 99.00 99.00 99.00 999 1012.6   7.0   7.6   3.2 99.0 99.00\n"
        "2025 01 01 00 10 167  4.7  5.7  0.70  9.09  4.88  89 1012.6   7.0   MM   3.3 99.0 99.00\n"
    )

    result = NdbcApi._parse_response_body(body=body, station_id="44013", mode="stdmet")

    assert list(result.index) == [
        pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2025-01-01 00:10:00", tz="UTC"),
    ]
    assert result["WTMP"].iloc[0] == pytest.approx(7.6)
    assert pd.isna(result["WTMP"].iloc[1])


def test_parse_two_digit_year_response_body() -> None:
    """The 1984-1998 yearly layout parses: no "#", two-digit year, no minutes.

    Rows are taken from NDBC's real 44013h1984.txt. A two-digit year is
    1900-based, every reading is on the hour, and a missing WTMP written as
    999.0 is a missing value.
    """
    body = (
        "YY MM DD hh WD   WSPD GST  WVHT  DPD   APD  MWD  BAR    ATMP  WTMP  DEWP  VIS\n"
        "84 08 09 00 080 02.0 03.0 99.00 99.00 99.00 999 1011.1  19.3  19.2 999.0 99.0\n"
        "84 08 09 01 020 01.0 02.0 99.00 99.00 99.00 999 1011.7  19.1  19.3 999.0 99.0\n"
        "84 09 07 04 999 99.0 99.0 99.00 99.00 99.00 999 9999.0 999.0 999.0 999.0 99.0\n"
    )

    result = NdbcApi._parse_response_body(body=body, station_id="44013", mode="stdmet")

    assert list(result.index) == [
        pd.Timestamp("1984-08-09 00:00:00", tz="UTC"),
        pd.Timestamp("1984-08-09 01:00:00", tz="UTC"),
        pd.Timestamp("1984-09-07 04:00:00", tz="UTC"),
    ]
    assert str(result.index.tz) == "UTC"
    assert result["WTMP"].iloc[0] == pytest.approx(19.2)
    assert pd.isna(result["WTMP"].iloc[2])
    assert pd.isna(result["DEWP"].iloc[0])
    assert "YY" not in result.columns


def test_parse_four_digit_year_response_body() -> None:
    """The 1999-2004 yearly layout parses: no "#", four-digit year, no minutes.

    Rows are taken from NDBC's real 44013h1999.txt.
    """
    body = (
        "YYYY MM DD hh WD   WSPD GST  WVHT  DPD   APD  MWD  BAR    ATMP  WTMP  DEWP  VIS\n"
        "1999 01 01 00 221  5.4  7.2   .33 11.11  5.25 999 1017.4  -4.3   5.6 999.0 99.0\n"
        "1999 01 01 01 218  5.6  7.3   .31 11.11  5.51 999 1016.5  -4.0   5.7 999.0 99.0\n"
        "1999 01 07 15 999 99.0 99.0 99.00 99.00 99.00 999 9999.0 999.0 999.0 999.0 99.0\n"
    )

    result = NdbcApi._parse_response_body(body=body, station_id="44013", mode="stdmet")

    assert list(result.index) == [
        pd.Timestamp("1999-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("1999-01-01 01:00:00", tz="UTC"),
        pd.Timestamp("1999-01-07 15:00:00", tz="UTC"),
    ]
    assert result["WTMP"].iloc[1] == pytest.approx(5.7)
    assert pd.isna(result["WTMP"].iloc[2])


def test_parse_unmarked_header_with_minutes_response_body() -> None:
    """The 2005-2006 yearly layout parses: no "#", four-digit year, minutes.

    Rows are taken from NDBC's real 44013h2005.txt.
    """
    body = (
        "YYYY MM DD hh mm  WD  WSPD GST  WVHT  DPD   APD  MWD  BAR    ATMP  WTMP  DEWP  VIS  TIDE\n"
        "2005 01 01 00 00 187  9.0 10.1  0.85  3.23  3.58 999 1022.6   7.6   6.3   7.1 99.0 99.00\n"
        "2005 01 01 01 00 193  8.3 10.5  0.78  3.85  3.57 999 1022.1   8.3   6.3   6.1 99.0 99.00\n"
        "2005 01 24 11 00 311 12.8 99.0 99.00 99.00 99.00 999 9999.0 999.0 999.0 999.0 99.0 99.00\n"
    )

    result = NdbcApi._parse_response_body(body=body, station_id="44013", mode="stdmet")

    assert list(result.index) == [
        pd.Timestamp("2005-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2005-01-01 01:00:00", tz="UTC"),
        pd.Timestamp("2005-01-24 11:00:00", tz="UTC"),
    ]
    assert result["WTMP"].iloc[0] == pytest.approx(6.3)
    assert pd.isna(result["WTMP"].iloc[2])


def test_parse_response_body_pads_rows_shorter_than_the_header() -> None:
    """A column appended mid-file leaves earlier rows short of the header.

    Rows are taken from NDBC's real 44013h2000.txt, where TIDE was added
    partway through the year. Earlier rows keep their readings by position
    and the missing trailing column is a missing value.
    """
    body = (
        "YYYY MM DD hh  WD  WSPD GST  WVHT  DPD   APD  MWD  BAR    ATMP  WTMP  DEWP  VIS  TIDE\n"
        "2000 01 01 00 315  0.8  1.5  0.54 10.00  4.55 999 1019.2   1.1   5.9  -3.6 99.0\n"
        "2000 12 31 23 262 14.4 17.3  1.56  4.55  4.03 999 1000.0  -1.5   4.3  -7.8 99.0 99.00\n"
    )

    result = NdbcApi._parse_response_body(body=body, station_id="44013", mode="stdmet")

    assert list(result.index) == [
        pd.Timestamp("2000-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2000-12-31 23:00:00", tz="UTC"),
    ]
    assert result["WTMP"].iloc[0] == pytest.approx(5.9)
    assert pd.isna(result["TIDE"].iloc[0])
    assert result["WTMP"].iloc[1] == pytest.approx(4.3)


def test_parse_response_body_rejects_rows_wider_than_the_header() -> None:
    """A row with more values than the header names is rejected."""
    body = (
        "YYYY MM DD hh WD   WSPD GST  WVHT  DPD   APD  MWD  BAR    ATMP  WTMP  DEWP\n"
        "1999 01 01 00 221  5.4  7.2   .33 11.11  5.25 999 1017.4  -4.3   5.6 999.0 99.0\n"
    )

    with pytest.raises(NdbcDataError, match="values but"):
        NdbcApi._parse_response_body(body=body, station_id="44013", mode="stdmet")


@pytest.mark.asyncio
async def test_execute_request_retries_http_5xx(
    ndbc_client: NdbcApi,
) -> None:
    """Retryable HTTP statuses are transient for NDBC."""
    with patch.object(
        ndbc_client,
        "_fetch_url",
        new_callable=AsyncMock,
        side_effect=RetryableClientError("NDBC request returned HTTP 503"),
    ):
        with pytest.raises(RetryableClientError, match="HTTP 503"):
            await ndbc_client._execute_request(
                station_id="44013",
                mode="stdmet",
                start_time="2025-04-19",
                end_time="2025-04-20",
                location_code="test",
            )


@pytest.mark.asyncio
async def test_dictionary_result(
    ndbc_client: NdbcApi,
) -> None:
    """Test handling when API returns a dictionary instead of DataFrame."""
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        # Simulate _execute_request raising NdbcDataError
        mock_request.side_effect = NdbcDataError("NDBC API returned a dictionary")

        with pytest.raises(NdbcDataError, match="NDBC API returned a dictionary"):
            await ndbc_client.temperature(  # Use instance
                station_id="44013",
                begin_date=datetime.date(2025, 4, 19),
                end_date=datetime.date(2025, 4, 19),
            )


@pytest.mark.asyncio
async def test_missing_temp_column_stdmet(
    ndbc_client: NdbcApi,
) -> None:
    """Test handling when stdmet data misses WTMP column."""
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        # Return data missing the expected column
        index = pd.MultiIndex.from_tuples(
            [("44013", pd.Timestamp("2025-04-19 10:00:00"))],
            names=["station_id", "timestamp"],
        )
        mock_df_bad = pd.DataFrame({"ATMP": [20.0]}, index=index)
        mock_request.return_value = mock_df_bad

        with pytest.raises(
            NdbcDataError, match=r"No water temperature data \(\'WTMP\'\) available"
        ):
            await ndbc_client.temperature(  # Use instance
                station_id="44013",
                begin_date=datetime.date(2025, 4, 19),
                end_date=datetime.date(2025, 4, 19),
                mode="stdmet",
            )


@pytest.mark.asyncio
async def test_missing_temp_column_ocean(
    ndbc_client: NdbcApi,
) -> None:
    """Test handling when ocean data misses OTMP column."""
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        index = pd.MultiIndex.from_tuples(
            [("44013", pd.Timestamp("2025-04-19 10:00:00"))],
            names=["station_id", "timestamp"],
        )
        mock_df_bad = pd.DataFrame({"SomeOtherMetric": [10.0]}, index=index)
        mock_request.return_value = mock_df_bad

        with pytest.raises(
            NdbcDataError, match=r"No water temperature data \(\'OTMP\'\) available"
        ):
            await ndbc_client.temperature(  # Use instance
                station_id="44013",
                begin_date=datetime.date(2025, 4, 19),
                end_date=datetime.date(2025, 4, 19),
                mode="ocean",
            )


@pytest.mark.asyncio
async def test_temperature_drops_rows_without_water_temperature(
    ndbc_client: NdbcApi,
) -> None:
    """Rows a buoy reports while its water sensor is down are not readings."""
    index = pd.MultiIndex.from_tuples(
        [
            ("44013", pd.Timestamp("2025-04-19 10:00:00", tz="UTC")),
            ("44013", pd.Timestamp("2025-04-19 11:00:00", tz="UTC")),
        ],
        names=["station_id", "timestamp"],
    )
    raw = pd.DataFrame({"WTMP": [15.0, "MM"]}, index=index)
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        mock_request.return_value = raw

        result = await ndbc_client.temperature(
            station_id="44013",
            begin_date=datetime.date(2025, 4, 19),
            end_date=datetime.date(2025, 4, 19),
        )

    assert list(result.index) == [pd.Timestamp("2025-04-19 10:00:00", tz="UTC")]
    assert result["water_temp"].iloc[0] == pytest.approx(c_to_f(15.0))


@pytest.mark.asyncio
async def test_temperature_with_water_sensor_down_is_station_unavailable(
    ndbc_client: NdbcApi,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No water temperature in any row is station-unavailable, logged as WARNING."""
    index = pd.MultiIndex.from_tuples(
        [
            ("44013", pd.Timestamp("2025-04-19 10:00:00", tz="UTC")),
            ("44013", pd.Timestamp("2025-04-19 11:00:00", tz="UTC")),
        ],
        names=["station_id", "timestamp"],
    )
    raw = pd.DataFrame({"WTMP": ["MM", "MM"], "ATMP": [12.0, 12.5]}, index=index)
    with patch.object(
        ndbc_client, "request_with_retry", new_callable=AsyncMock
    ) as mock_request:
        mock_request.return_value = raw

        with pytest.raises(StationUnavailableError):
            await ndbc_client.temperature(
                station_id="44013",
                begin_date=datetime.date(2025, 4, 19),
                end_date=datetime.date(2025, 4, 19),
            )

    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert any(r.levelname == "WARNING" for r in caplog.records)


FALL_BACK_REALTIME_BODY = """#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS PTDY  TIDE
#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi  hPa    ft
2025 11 02 07 00 250  2.6   MM   1.3    MM     6  MM 1017.3  12.4  14.0   7.9   11   MM    MM
2025 11 02 06 00 250  2.6   MM   1.3    MM     6  MM 1017.3  12.4  15.0   7.9   11   MM    MM
2025 11 02 05 00 250  3.6   MM   0.5    MM     6  MM 1014.2  13.0  16.0   8.1   11   MM    MM
"""


@pytest.mark.asyncio
async def test_execute_request_keeps_both_folds_of_the_fall_back_hour(
    ndbc_client: NdbcApi,
) -> None:
    """The two 01:00 US/Eastern readings are distinct UTC instants.

    05:00Z is 01:00 EDT and 06:00Z is 01:00 EST on 2025-11-02. Sorting by the
    instant keeps them in fetch order instead of interleaving the folds, and
    serving keeps only the first of the repeated wall time.
    """
    with patch.object(
        ndbc_client,
        "_fetch_url",
        new_callable=AsyncMock,
        return_value=type(
            "Response", (), {"status": 200, "body": FALL_BACK_REALTIME_BODY}
        )(),
    ):
        result = await ndbc_client._execute_request(
            station_id="44013",
            mode="stdmet",
            start_time="2025-11-02",
            end_time="2025-11-02",
            location_code="test",
        )

    timestamps = result.index.get_level_values("timestamp")
    assert str(timestamps.tz) == "UTC"
    assert timestamps.is_unique
    assert timestamps.is_monotonic_increasing
    assert list(timestamps) == [
        pd.Timestamp("2025-11-02 05:00:00", tz="UTC"),
        pd.Timestamp("2025-11-02 06:00:00", tz="UTC"),
        pd.Timestamp("2025-11-02 07:00:00", tz="UTC"),
    ]

    frame = result.droplevel("station_id")[["WTMP"]]
    assert timestamps.tz_convert(EASTERN).strftime("%H:%M").tolist() == [
        "01:00",
        "01:00",
        "02:00",
    ]

    served = to_serving_index(frame, ZoneInfo(EASTERN))
    assert served.index.tz is None
    assert served.index.is_unique
    assert served.index.strftime("%H:%M").tolist() == ["01:00", "02:00"]
    # The kept 01:00 reading is the daylight time fold, the earlier instant.
    assert served["WTMP"].tolist() == [16.0, 14.0]


@pytest.mark.asyncio
async def test_execute_request_collapses_duplicate_utc_instants_keep_first(
    ndbc_client: NdbcApi,
) -> None:
    """Overlapping realtime and monthly components de-duplicate on the instant."""
    monthly_body = """#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS PTDY  TIDE
#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi  hPa    ft
2025 11 02 05 00 250  3.6   MM   0.5    MM     6  MM 1014.2  13.0  20.0   8.1   11   MM    MM
2025 11 02 06 00 250  2.6   MM   1.3    MM     6  MM 1017.3  12.4  21.0   7.9   11   MM    MM
"""

    responses = [
        type("Response", (), {"status": 200, "body": FALL_BACK_REALTIME_BODY})(),
        type("Response", (), {"status": 200, "body": monthly_body})(),
    ]

    with patch.object(
        ndbc_client, "_build_request_urls", return_value=["url-a", "url-b"]
    ):
        with patch.object(
            ndbc_client,
            "_fetch_url",
            new_callable=AsyncMock,
            side_effect=responses,
        ):
            result = await ndbc_client._execute_request(
                station_id="44013",
                mode="stdmet",
                start_time="2025-11-02",
                end_time="2025-11-02",
                location_code="test",
            )

    timestamps = result.index.get_level_values("timestamp")
    assert timestamps.is_unique
    assert len(result) == 3
    # Both folds survive, and the first component supplying an instant wins, so
    # the monthly file's differing readings never replace the realtime ones.
    assert result["WTMP"].tolist() == [16.0, 15.0, 14.0]


# Example from user about potential data issue
