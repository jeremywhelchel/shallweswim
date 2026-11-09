"""Data feed abstractions for ShallWeSwim application.

This module defines the feed framework for fetching and managing different types of data,
including temperature, tides, and currents from various sources like NOAA.
"""

# Standard library imports
import abc
import asyncio
import dataclasses
import datetime
import logging
import os
import time
from enum import StrEnum
from typing import Any, Literal, assert_never

# Third-party imports
import pandas as pd
from pandera.pandas import DataFrameModel
from pydantic import BaseModel, ConfigDict

# Local imports
from shallweswim import config as config_lib
from shallweswim import dataframe_models as df_models
from shallweswim import events, harmonic_tides
from shallweswim.api_types import DataFrameSummary, FeedStatus, HistoricalTempStatus
from shallweswim.archive.capture import CaptureResult, capture_observations
from shallweswim.archive.hydrate import hydrate_year
from shallweswim.archive.observations import (
    COOPS_HOURLY_PRODUCT,
    COOPS_SIX_MINUTE_PRODUCT,
    CSPF_PRODUCT,
    CURRENTS_MEASUREMENT,
    CURRENTS_UNIT,
    CURRENTS_VALUE_COLUMN,
    IRISH_LIGHTS_PRODUCT,
    NDBC_FILES_PRODUCT,
    NDBC_REALTIME_PRODUCT,
    NWIS_PRODUCT,
    TEMPERATURE_MEASUREMENT,
    TEMPERATURE_UNIT,
    TEMPERATURE_VALUE_COLUMN,
)
from shallweswim.archive.store import object_store
from shallweswim.clients import coops, cspf, irish_lights, marine_institute, ndbc, nwis
from shallweswim.clients.base import (
    BaseApiClient,
    RetryableClientError,
    StationUnavailableError,
)
from shallweswim.clients.coops import CoopsApi
from shallweswim.clients.cspf import CspfApi
from shallweswim.clients.irish_lights import IrishLightsApi
from shallweswim.clients.marine_institute import MarineInstituteApi
from shallweswim.clients.nwis import NwisApi
from shallweswim.core.feed_state import (
    Failing,
    FeedState,
    Fetched,
    Held,
    HeldFailing,
    Unfetched,
    after_failure,
    after_success,
    is_due,
)
from shallweswim.types import DataSourceType
from shallweswim.util import fps_to_knots, summarize_dataframe, utc_now

METERS_TO_FEET = 3.280839895013123

# CO-OPS publishes one product per interval, and the archive records which one a
# row came from. The hourly product is the on-the-hour six-minute sample, so the
# merge ranks them equally; see `archive/merge.py`.
COOPS_PRODUCT_BY_INTERVAL = {
    "h": COOPS_HOURLY_PRODUCT,
    "6-min": COOPS_SIX_MINUTE_PRODUCT,
}


class FeedName(StrEnum):
    """Names of data feeds. Used as keys in feeds dicts throughout the app."""

    TIDES = "tides"
    CURRENTS = "currents"
    LIVE_TEMPS = "live_temps"
    HISTORIC_TEMPS = "historic_temps"


class PlotName(StrEnum):
    """Names of generated plot types. Used as keys in the plots dict."""

    LIVE_TEMPS = "live_temps"
    HISTORIC_TEMPS_2MO = "historic_temps_2mo"
    HISTORIC_TEMPS_12MO = "historic_temps_12mo"


# Convenience aliases for backwards compatibility
FEED_TIDES = FeedName.TIDES
FEED_CURRENTS = FeedName.CURRENTS
FEED_LIVE_TEMPS = FeedName.LIVE_TEMPS
FEED_HISTORIC_TEMPS = FeedName.HISTORIC_TEMPS

PLOT_LIVE_TEMPS = PlotName.LIVE_TEMPS
PLOT_HISTORIC_TEMPS_2MO = PlotName.HISTORIC_TEMPS_2MO
PLOT_HISTORIC_TEMPS_12MO = PlotName.HISTORIC_TEMPS_12MO

# Additional buffer before reporting data as expired
# This gives the system time to refresh data without showing as expired
HEALTH_CHECK_BUFFER = datetime.timedelta(
    minutes=15
)  # Longer buffer for service health checks

# How current a served observation is, as reported to every client on the live
# temperature and on observed currents. See "Freshness of what is served" in
# DATA_PIPELINE.md. Deliberately looser than the fetch interval above: a
# healthy NDBC buoy reports hourly and posts with a lag, so its latest reading
# is routinely thirty to ninety minutes old.
OBSERVATION_FRESH_FOR = datetime.timedelta(hours=2)
OBSERVATION_STALE_FOR = datetime.timedelta(hours=24)

# Archive partition reads are network-bound and independent per year. This bounds
# concurrent reads so a long configured history does not open a read per year.
ARCHIVE_HYDRATION_CONCURRENCY = 8


def to_serving_index(frame: pd.DataFrame, timezone: datetime.tzinfo) -> pd.DataFrame:
    """Derive a feed's naive local serving index from a client frame.

    Published frames are naive local, unique, and monotonic. A UTC-indexed
    client frame is converted to the location timezone, stripped of its
    timezone, and collapsed so a repeated wall time keeps its first occurrence
    in instant order. The two folds of a fall-back hour arrive as distinct
    instants, so keeping the first occurrence keeps the daylight-time reading
    and drops the standard-time repeat for serving only; the archive still
    receives both folds from the unconverted frame.

    Raises:
        ValueError: If the frame is not indexed by datetimes.
    """
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(
            f"Feed frame must have a DatetimeIndex, got {type(index).__name__}"
        )
    # Every client returns UTC, but composite feeds publish frames their member
    # feeds already converted, so a naive frame is passed through as-is.
    if index.tz is None:
        return frame

    local = index.tz_convert(timezone).tz_localize(None)
    # Order by the absolute instant, not by wall time: a fall-back hour's two
    # folds share wall times, and only instant order identifies which reading
    # came first.
    order = index.argsort(kind="stable")
    ordered = local[order]
    keep = ~ordered.duplicated(keep="first")
    result = frame.iloc[order][keep].set_axis(ordered[keep], axis=0)
    result.index.name = "time"
    return result


class Feed(BaseModel, abc.ABC):
    """Abstract base class for all data feeds.

    A feed represents a source of time-series data that can be fetched,
    processed, and cached. Feeds handle their own expiration logic and
    can be configured to refresh at different intervals.

    The feed's lifecycle is one explicit value, `state` (see
    `core/feed_state.py`): unfetched, held, fetched, or failing. `update()`
    advances it through the pure transitions there, and `restore()` is the
    only way code outside the class sets it. Every other property is derived
    from it.
    """

    # Configuration for the location this feed is associated with
    location_config: config_lib.LocationConfig

    # Feed configuration
    feed_config: config_lib.BaseFeedConfig

    # Normal refresh cadence after a successful update. If None, failed attempts
    # still retry with backoff until first success; after success the feed will
    # not refresh automatically.
    expiration_interval: datetime.timedelta | None

    # The feed's lifecycle; see core/feed_state.py.
    _state: FeedState = Unfetched()
    # Archive rows this update's capture added and revised, or None when this
    # feed has not captured (no archive bucket, or no capture attempted this
    # update).
    _last_capture: CaptureResult | None = None
    # The feed name the update in progress reports under (`update`'s
    # `feed_name`), so an ERROR logged during it carries the same `feed`
    # label as its `feed_update` event; None outside an update.
    _updating_as: FeedName | None = None

    # Modern Pydantic v2 configuration using model_config
    model_config = ConfigDict(
        # Allow arbitrary types like pandas DataFrame
        arbitrary_types_allowed=True,
        # Validate assignment to attributes
        validate_assignment=True,
        # Forbid extra fields not defined in the model
        extra="forbid",
    )

    @property
    def state(self) -> FeedState:
        """The feed's lifecycle state."""
        return self._state

    def restore(self, state: FeedState) -> None:
        """Adopt a state decided outside the feed.

        Schedule restoration (`update.restore_schedule`) adopts the state the
        published manifest implies; tests use it to place a feed in a state.

        Args:
            state: The state to adopt.
        """
        self._state = state

    @property
    def _last_good(self) -> Fetched | None:
        """The successful fetch whose frame this feed serves, if any."""
        match self._state:
            case Fetched():
                return self._state
            case Failing(last_good=last_good):
                return last_good
            case Unfetched() | Held() | HeldFailing():
                return None
            case _:
                assert_never(self._state)

    @property
    def fetch_timestamp(self) -> datetime.datetime | None:
        """Naive UTC instant of the served frame's fetch, if this feed has one."""
        last_good = self._last_good
        return None if last_good is None else last_good.fetched_at

    @property
    def next_fetch_after(self) -> datetime.datetime | None:
        """Naive UTC instant of the next scheduled attempt, if one is scheduled.

        None for a feed never attempted (it is due now) and for one that never
        refreshes.
        """
        match self._state:
            case Unfetched():
                return None
            case (
                Held(due_at=due_at)
                | Fetched(due_at=due_at)
                | HeldFailing(due_at=due_at)
                | Failing(due_at=due_at)
            ):
                return due_at
            case _:
                assert_never(self._state)

    @property
    def consecutive_failures(self) -> int:
        """Failed attempts since the last success, including restored ones."""
        match self._state:
            case HeldFailing(failures=failures) | Failing(failures=failures):
                return failures
            case Unfetched() | Held() | Fetched():
                return 0
            case _:
                assert_never(self._state)

    @property
    def last_error(self) -> str | None:
        """Message of the last failed attempt while the feed is failing."""
        match self._state:
            case HeldFailing(error=error) | Failing(error=error):
                return error
            case Unfetched() | Held() | Fetched():
                return None
            case _:
                assert_never(self._state)

    @property
    def last_exception(self) -> Exception | None:
        """The live exception of the last failure in this process, if any."""
        match self._state:
            case Failing(exception=exception):
                return exception
            case Unfetched() | Held() | HeldFailing() | Fetched():
                return None
            case _:
                assert_never(self._state)

    @property
    def age(self) -> datetime.timedelta | None:
        """Calculate the age of the data as a timedelta.

        Returns:
            Age as a timedelta, or None if data has not been fetched yet
        """
        fetched_at = self.fetch_timestamp
        if fetched_at is None:
            return None
        # All datetimes should be naive
        return utc_now() - fetched_at

    @property
    def is_expired(self) -> bool:
        """Whether the feed is due for a fetch attempt now.

        Returns:
            True if we should attempt to fetch, False otherwise
        """
        return is_due(self._state, utc_now())

    @property
    def seconds_until_next_fetch(self) -> float | None:
        """Seconds until the next scheduled fetch attempt."""
        due_at = self.next_fetch_after
        if due_at is None:
            return None
        return max(0.0, (due_at - utc_now()).total_seconds())

    @property
    def is_healthy(self) -> bool:
        """Check if the feed data is recent enough to be considered healthy for service status.

        This uses a longer buffer (HEALTH_CHECK_BUFFER) than is_expired to avoid flapping
        the service health status due to minor delays in data fetching.

        Returns:
            bool: True if the data is considered healthy, False otherwise.
        """
        # No data yet, definitely not healthy
        if self.fetch_timestamp is None:
            return False

        # No interval means it's always considered healthy (as it doesn't expire)
        if self.expiration_interval is None:
            return True

        age_td = self.age
        # Healthy if age is within the expiration interval plus the health check buffer
        if age_td is None:
            return False
        return age_td <= (self.expiration_interval + HEALTH_CHECK_BUFFER)

    @property
    def has_data(self) -> bool:
        """Whether this feed currently holds data, fresh or stale.

        Returns:
            True if data has been published at least once, False otherwise
        """
        return self._last_good is not None

    @property
    def archive_product(self) -> str:
        """The provider product every row this feed archives records.

        The archive ranks products per provider when two fetches disagree about
        one instant, so a capturing feed must name the product its fetch
        returns. A prediction feed never captures, so reaching this is a defect.

        Raises:
            NotImplementedError: If the feed does not archive observations.
        """
        raise NotImplementedError(f"{self.__class__.__name__} archives no observations")

    @property
    def last_capture(self) -> CaptureResult | None:
        """Archive rows the last update added and revised.

        Returns:
            Counts from the most recent update's capture, zeros when it failed,
            or None when this feed has not captured observations.
        """
        return self._last_capture

    @property
    def values(self) -> pd.DataFrame:
        """Get the processed data from this feed.

        Returns:
            DataFrame containing the feed data

        Raises:
            ValueError: If data is not available
        """
        last_good = self._last_good
        if last_good is None:
            raise ValueError("Data not yet fetched")
        return last_good.frame

    def log(
        self,
        message: str,
        level: int = logging.INFO,
        *,
        extra: dict[str, object] | None = None,
    ) -> None:
        """Log a message with standardized formatting including location code.

        A record at ERROR or above whose `extra` names no `component` gets
        `_failure_fields`, merged under any fields given, so an ERROR a feed
        logs while fetching or validating is tagged as that feed's failure
        without each call site remembering to. A line that is not a feed
        failure names its own component. tests/test_log_event_contract.py
        holds every ERROR in this module to this method.

        Args:
            message: The message to log
            level: The logging level (default: INFO)
            extra: Approved structured fields to attach to the log record
        """
        log_message = f"[{self.location_config.code}] {message}"
        if level >= logging.ERROR and (extra is None or "component" not in extra):
            extra = {**self._failure_fields(), **(extra or {})}
        logging.log(level, log_message, extra=extra)

    def _failure_fields(self, feed_name: FeedName | None = None) -> dict[str, object]:
        """Structured fields for an ERROR a feed logs while fetching or validating.

        They name the feed whose update the error fails with the same `feed`
        value as the update's own `feed_update` event (`feed_name`, else the
        name of the update in progress), so the application error policy
        excludes the line and the repeated feed failures policy reports it.
        No `operation` is set, so no metric counts the line twice. With no
        feed name known, outside an update, the `feed` label is omitted
        rather than invented, and the line reaches the application error
        policy.
        """
        name = feed_name if feed_name is not None else self._updating_as
        fields: dict[str, object] = {
            "component": events.COMPONENT_UPDATER,
            "location": self.location_config.code,
            "outcome": events.OUTCOME_FAILED,
        }
        if name is not None:
            fields["feed"] = name.value
        return fields

    def _update_event_fields(
        self, feed_name: FeedName | None, outcome: str, started_at: float
    ) -> dict[str, object]:
        """Return bounded fields for one completed feed update attempt."""
        return {
            "component": events.COMPONENT_UPDATER,
            "operation": events.OPERATION_FEED_UPDATE,
            "location": self.location_config.code,
            "feed": feed_name.value
            if feed_name is not None
            else self.__class__.__name__,
            "provider": self.feed_config.citation_key.partition(":")[0],
            "outcome": outcome,
            "duration_ms": max(0, round((time.monotonic() - started_at) * 1000)),
        }

    @property
    def status(self) -> FeedStatus:
        """Get a Pydantic model with the current status of this feed.

        Returns:
            A FeedStatus object containing information about the feed's status
        """
        data_summary: DataFrameSummary | None = None
        last_good = self._last_good
        if last_good is not None:
            data_summary = summarize_dataframe(last_good.frame)

        # Get age as timedelta
        age_td = self.age

        # Convert age to seconds for the API
        age_sec = None
        if age_td is not None:
            age_sec = age_td.total_seconds()

        # Calculate expiration info
        expiration_sec = None
        if self.expiration_interval:
            expiration_sec = self.expiration_interval.total_seconds()

        # Build status object
        status_obj = FeedStatus(
            name=self.__class__.__name__,
            location=self.location_config.code,
            fetch_timestamp=self.fetch_timestamp,
            next_fetch_after=self.next_fetch_after,
            age_seconds=age_sec,
            seconds_until_next_fetch=self.seconds_until_next_fetch,
            consecutive_failures=self.consecutive_failures,
            is_expired=self.is_expired,
            is_healthy=self.is_healthy,
            expiration_seconds=expiration_sec,
            data_summary=data_summary,  # Pass the summary object directly
            error=self.last_error,
        )

        return status_obj

    async def update(
        self,
        clients: dict[str, BaseApiClient],
        feed_name: FeedName | None = None,
    ) -> None:
        """Update the data from this feed if it is expired.

        On success the feed becomes fetched with the new frame, due again one
        interval later. On failure it becomes failing: it keeps any frame this
        process fetched, its failure count climbs from the previous state's,
        and its next attempt falls due one step up the retry ladder.

        StationUnavailableError is handled gracefully - the feed schedules its next
        attempt and doesn't propagate the error. Other errors are re-raised.

        Args:
            clients: Provider API clients keyed by provider name.
            feed_name: Semantic feed key for structured events. Direct diagnostic
                callers may omit it and receive the concrete class name instead.
        """
        if not is_due(self._state, utc_now()):
            self.log(
                f"Skipping update for non-expired {self.__class__.__name__}",
                logging.DEBUG,
            )
            return

        started_at = time.monotonic()
        # A stale count must never outlive the update that produced it. Reset
        # once here so the captures _fetch runs accumulate into this update.
        self._last_capture = None
        self._updating_as = feed_name
        try:
            self.log(f"Fetching data for {self.__class__.__name__}", logging.DEBUG)
            # Pass clients to _fetch
            fetched = await self._fetch(clients=clients)

            # Serving owns the naive local index; the archive keeps the client
            # frame, whose absolute instants survive the fall-back hour.
            df = to_serving_index(fetched, self.location_config.timezone)

            # Validate the dataframe before storing it
            self._validate_frame(df)

            df = self._remove_outliers(df)

            now = utc_now()
            self._state = after_success(self._state, df, now, self.expiration_interval)
            fields = self._update_event_fields(
                feed_name, events.OUTCOME_SUCCESS, started_at
            )
            fields["record_count"] = len(df)
            self.log(
                f"Feed update succeeded for {self.__class__.__name__}",
                extra=fields,
            )
            if isinstance(self, TempFeed):
                await self._capture_observations(
                    fetched,
                    now,
                    measurement=TEMPERATURE_MEASUREMENT,
                    value_column=TEMPERATURE_VALUE_COLUMN,
                    unit=TEMPERATURE_UNIT,
                    product=self.archive_product,
                )
            elif (
                isinstance(self, CurrentsFeed)
                and self.feed_config.source_type == DataSourceType.OBSERVATION
            ):
                # Prediction feeds never enter the observation archive.
                await self._capture_observations(
                    fetched,
                    now,
                    measurement=CURRENTS_MEASUREMENT,
                    value_column=CURRENTS_VALUE_COLUMN,
                    unit=CURRENTS_UNIT,
                    product=self.archive_product,
                )

        except StationUnavailableError as e:
            # Expected operational condition - station has no data
            # Log at WARNING (no GCP alerts), schedule next attempt, don't propagate
            # See ARCHITECTURE.md Section 5 for error handling documentation
            self.log(
                f"Station unavailable for {self.__class__.__name__}: {e}",
                logging.WARNING,
                extra=self._update_event_fields(feed_name, "unavailable", started_at),
            )
            self._state = after_failure(
                self._state, e, utc_now(), self.expiration_interval
            )
            # Don't raise - scheduled retry preserves existing data.
        except Exception as e:
            # Unexpected error - log at ERROR (triggers GCP alerts)
            self.log(
                f"Feed update failed for {self.__class__.__name__}: {e}",
                logging.ERROR,
                extra=self._update_event_fields(
                    feed_name, events.OUTCOME_FAILED, started_at
                ),
            )
            self._state = after_failure(
                self._state, e, utc_now(), self.expiration_interval
            )
            raise
        finally:
            self._updating_as = None

    async def _capture_observations(
        self,
        frame: pd.DataFrame,
        retrieved_at: datetime.datetime,
        *,
        measurement: str,
        value_column: str,
        unit: str,
        product: str,
    ) -> None:
        """Isolate all archive failures from feed publication and scheduling.

        The archive keeps provider readings unfiltered: the frame arrives as the
        client returned it, indexed by timezone-aware UTC instants. Configured
        outlier removal is a serving concern and applies only to published data.

        The resulting counts become _last_capture, which the capture job sums
        across feeds for its run summary.

        Args:
            frame: The client frame to archive, unconverted and unfiltered.
            retrieved_at: When the fetch that returned the frame happened.
            measurement: The archived measurement, such as `temperature`.
            value_column: The frame column holding the scalar value.
            unit: The canonical unit every archived row carries.
            product: The provider product the fetch returned. A composite feed
                passes the product of the member feed that fetched the frame.
        """
        locator = os.environ.get("SHALLWESWIM_ARCHIVE_BUCKET")
        if not locator:
            return
        started_at = time.monotonic()
        try:
            self._last_capture = await capture_observations(
                locator,
                frame=frame,
                source_identity=self.feed_config.citation_key,
                measurement=measurement,
                value_column=value_column,
                unit=unit,
                retrieved_at=retrieved_at,
                product=product,
            )
        except Exception as error:
            self.log(
                f"Archive capture failed: {error}",
                logging.ERROR,
                extra={
                    "component": events.COMPONENT_ARCHIVE,
                    "operation": events.OPERATION_MERGE,
                    "source_identity": self.feed_config.citation_key,
                    "outcome": events.OUTCOME_FAILED,
                    "duration_ms": max(
                        0, round((time.monotonic() - started_at) * 1000)
                    ),
                    "record_count": 0,
                    "attempt_count": 0,
                },
            )
            # This capture archived nothing, which the run summary must still
            # count as a capture that ran.
            self._last_capture = CaptureResult(0, 0)

    @abc.abstractmethod
    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch data from the external source.

        This method should be implemented by subclasses to fetch data
        from their specific sources and process it.

        Returns:
            DataFrame containing the fetched data

        Raises:
            Exception: If fetching fails
        """
        ...

    @abc.abstractproperty
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        ...

    def _validate_frame(self, df: pd.DataFrame) -> None:
        """Validate a dataframe to ensure it meets requirements.

        Args:
            df: DataFrame to validate

        Raises:
            ValueError: If the dataframe is empty or contains timezone info
        """
        # Check if dataframe is None
        if df is None:
            raise ValueError(f"Received None dataframe from {self.__class__.__name__}")

        # lazy=True collects all validation errors.
        self.data_model.validate(df, lazy=True)

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove known erroneous data points from a DataFrame.

        Uses the outliers list from the temperature configuration to identify and
        remove specific timestamps that are known to have bad data. This helps to
        improve data quality by filtering out known anomalies.

        Args:
            df: DataFrame with DatetimeIndex to remove outliers from

        Returns:
            DataFrame with outliers removed
        """
        # Check if feed_config has outliers and they're not empty
        if not self.feed_config.outliers:
            return df

        result_df = df
        for timestamp in self.feed_config.outliers:
            try:
                result_df = result_df.drop(pd.to_datetime(timestamp))
            except KeyError:
                # Skip if the timestamp doesn't exist in the data
                self.log(
                    f"Outlier timestamp {timestamp} not found in data", logging.WARNING
                )

        return result_df


# XXX longterm and short term handled in data management layer
# XXX long-term temp is impelemented as multiple years fetched in parallel
# XXX will want a hook to update charts, etc, upon refresh


class TempFeed(Feed, abc.ABC):
    """Base class for temperature data feeds.

    This abstract class defines the interface for all temperature data sources,
    regardless of the specific provider (NOAA, USGS, etc).
    """

    # Feed configuration
    feed_config: config_lib.TempFeedConfig  # type: ignore[assignment]

    # Data resolution ("h" for hourly, "6-min" for 6-minute intervals)
    interval: Literal["h", "6-min"]  # XXX 6-min is noaa specific. Make a type

    # Optional time range for data fetch
    start: datetime.datetime | None = None
    end: datetime.datetime | None = None

    @property
    def name(self) -> str:
        """Get the name of this temperature feed.

        Returns:
            Human-readable name of the temperature source
        """
        return self.feed_config.name or "Unknown Temperature Source"

    async def archive_once(
        self, clients: dict[str, BaseApiClient]
    ) -> CaptureResult | None:
        """Fetch this feed's window once and archive it, publishing nothing.

        An update pairs fetching and capture with publication, outlier removal,
        and scheduling, all of which serve the running app. The backfill walk
        (`core/backfill.py`) wants only the pair: it fetches one past year, or
        one month of one, and archives the client frame exactly as the
        historical feed archives a freshly fetched year - the raw
        provider-cadence frame rather than the serving index, with the fetch
        time as its retrieval time. The feed keeps no data and is not
        rescheduled, so it is used once and discarded.

        Args:
            clients: Provider API clients keyed by provider name.

        Returns:
            The rows this capture added to and revised in the archive, or None
            when no archive bucket is configured and nothing was captured. The
            capture job requires a bucket, so its walks always get counts.

        Raises:
            StationUnavailableError: When the provider has no data for this
                window, which the caller counts as an empty request.
        """
        # A capture sets _last_capture, which the update path resets per
        # update; this call is its own unit of work.
        self._last_capture = None
        frame = await self._fetch(clients=clients)
        await self._capture_observations(
            frame,
            utc_now(),
            measurement=TEMPERATURE_MEASUREMENT,
            value_column=TEMPERATURE_VALUE_COLUMN,
            unit=TEMPERATURE_UNIT,
            product=self.archive_product,
        )
        return self._last_capture


class CurrentsFeed(Feed, abc.ABC):
    """Abstract base class for all currents data feeds.

    A feed represents a source of current data (velocity, direction) that can be fetched,
    processed, and cached.
    """

    # Feed configuration
    feed_config: config_lib.CurrentsFeedConfig  # type: ignore[assignment]

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        # All current feeds should conform to the CurrentDataModel
        return df_models.CurrentDataModel  # type: ignore[return-value]


class CoopsTempFeed(TempFeed):
    """NOAA CO-OPS specific implementation of temperature data feed.

    Fetches temperature data from NOAA CO-OPS stations using the CO-OPS API.
    """

    feed_config: config_lib.CoopsTempFeedConfig  # type: ignore[assignment]
    product: Literal["air_temperature", "water_temperature"] = "water_temperature"

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.WaterTempDataModel  # type: ignore[return-value]

    @property
    def archive_product(self) -> str:
        """CO-OPS publishes one temperature product per interval."""
        return COOPS_PRODUCT_BY_INTERVAL[self.interval]

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch temperature data from NOAA CO-OPS API.

        Returns:
            DataFrame of temperature data indexed by timezone-aware UTC time

        Raises:
            Exception: If fetching fails
        """
        station_id = self.feed_config.station
        # Use parameters if provided, otherwise use defaults
        begin_date = self.start or (datetime.date.today() - datetime.timedelta(days=8))
        end_date = self.end or datetime.date.today()

        try:
            # Get Coops client instance
            coops_client: CoopsApi = clients["coops"]  # type: ignore

            # Fetch data from NOAA CO-OPS API using the client instance
            df = await coops_client.temperature(
                station=station_id,
                begin_date=begin_date,
                end_date=end_date,
                product=self.product,  # Use the feed's product attribute
                interval=self.interval,
                # The window edges are local dates; the client sends them in UTC.
                timezone=str(self.location_config.timezone),
                location_code=self.location_config.code,
            )
            return df

        except coops.CoopsApiError as e:
            self.log(f"Live temp fetch error: {e}", logging.WARNING)
            # Following the project principle of failing fast for internal errors
            raise


class NdbcTempFeed(TempFeed):
    """NOAA NDBC specific implementation of temperature data feed.

    Fetches temperature data from NOAA National Data Buoy Center (NDBC) stations
    using the ndbc module.
    """

    feed_config: config_lib.NdbcTempFeedConfig  # type: ignore[assignment]
    interval: Literal["h", "6-min"] = "h"
    mode: Literal["stdmet", "ocean"] = "stdmet"
    client: ndbc.NdbcApi  # Add type hint for mypy

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.WaterTempDataModel  # type: ignore[return-value]

    @property
    def archive_product(self) -> str:
        """NDBC's product is the kind of fetch, not the file each row came from.

        The client answers a window that begins inside
        `NDBC_HISTORICAL_THRESHOLD` from the realtime file alone, and any
        longer one from the quality-controlled monthly and yearly files, with
        the realtime tail appended when the window reaches to now. A year fetch
        therefore mixes the two, and its rows are recorded as the files it
        asked for: the merge ranks that above realtime, which is what makes a
        later quality-controlled reading supersede a live one.
        """
        begin_date, _ = self._window()
        if datetime.datetime.today() - begin_date < ndbc.NDBC_HISTORICAL_THRESHOLD:
            return NDBC_REALTIME_PRODUCT
        return NDBC_FILES_PRODUCT

    def _window(self) -> tuple[datetime.datetime, datetime.datetime]:
        """Return the request window, defaulting to the recent live window."""
        begin_date = self.start or (
            datetime.datetime.today() - datetime.timedelta(days=8)
        )
        end_date = self.end or datetime.datetime.today()
        return begin_date, end_date

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch temperature data from NOAA NDBC API.

        Returns:
            DataFrame of temperature data indexed by timezone-aware UTC time

        Raises:
            Exception: If fetching fails
        """
        station_id = self.feed_config.station
        begin_date, end_date = self._window()

        try:
            # Fetch the data using the NDBC API client
            self.log(f"Fetching NDBC data for station {station_id}", logging.DEBUG)

            # NDBC publishes in UTC and its request window is UTC days, so the
            # client needs no station timezone.
            temp_df = await self.client.temperature(  # Corrected call
                station_id=station_id,
                begin_date=begin_date,
                end_date=end_date,
                location_code=self.location_config.code,
                mode=self.mode,
            )

            self.log(
                f"Successfully fetched {len(temp_df)} temperature readings for NDBC station {station_id}",
                logging.DEBUG,
            )

            return temp_df
        except ndbc.NdbcApiError as e:
            self.log(f"Error fetching NDBC data: {e}", logging.WARNING)
            # Following the project principle of failing fast for internal errors
            raise


class NwisTempFeed(TempFeed):
    """USGS NWIS specific implementation of temperature data feed.

    Fetches temperature data from USGS National Water Information System (NWIS)
    sites through the configured NWIS API client.
    """

    feed_config: config_lib.NwisTempFeedConfig  # type: ignore[assignment]
    interval: Literal["h", "6-min"] = "h"  # NWIS typically provides hourly data

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.WaterTempDataModel  # type: ignore[return-value]

    @property
    def archive_product(self) -> str:
        """NWIS publishes one product."""
        return NWIS_PRODUCT

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch temperature data from USGS NWIS API.

        Returns:
            DataFrame of temperature data indexed by timezone-aware UTC time

        Raises:
            Exception: If fetching fails
        """
        site_no = self.feed_config.site_no
        parameter_cd = self.feed_config.parameter_cd
        # Use parameters if provided, otherwise use defaults
        begin_date = self.start or (
            datetime.datetime.today() - datetime.timedelta(days=8)
        )
        end_date = self.end or datetime.datetime.today()

        try:
            # Get NWIS instance from the passed clients dict
            nwis_client: NwisApi = clients["nwis"]  # type: ignore
            temp_df = await nwis_client.temperature(
                site_no=site_no,
                begin_date=begin_date,
                end_date=end_date,
                # The window edges are local dates; the client sends them in UTC.
                timezone=str(self.location_config.timezone),
                location_code=self.location_config.code,
                parameter_cd=parameter_cd,
            )

            self.log(
                f"Successfully fetched {len(temp_df)} temperature readings for NWIS site {site_no}",
                logging.DEBUG,
            )

            return temp_df
        except nwis.NwisApiError as e:
            self.log(f"Error fetching NWIS data: {e}", logging.WARNING)
            # Following the project principle of failing fast for internal errors
            raise


class CspfTempFeed(TempFeed):
    """CSPF Sandettie historical temperature feed."""

    feed_config: config_lib.CspfTempFeedConfig  # type: ignore[assignment]
    interval: Literal["h", "6-min"] = "h"

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.WaterTempDataModel  # type: ignore[return-value]

    @property
    def archive_product(self) -> str:
        """CSPF publishes one product."""
        return CSPF_PRODUCT

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch historical Sandettie temperatures from CSPF pages.

        Returns:
            DataFrame of temperature data indexed by timezone-aware UTC time

        Raises:
            CspfApiError: If fetching fails
        """
        begin_date = self.start or (
            datetime.datetime.today() - datetime.timedelta(days=8)
        )
        end_date = self.end or datetime.datetime.today()

        try:
            cspf_client: CspfApi = clients["cspf"]  # type: ignore
            temp_df = await cspf_client.sandettie_temperature(
                begin_date=begin_date,
                end_date=end_date,
                station_slug=self.feed_config.station_slug,
                # The window edges are local wall times naming a local calendar
                # year; the client trims the UTC instants they bound.
                timezone=self.location_config.timezone,
                location_code=self.location_config.code,
            )

            self.log(
                f"Successfully fetched {len(temp_df)} temperature readings from CSPF Sandettie",
                logging.DEBUG,
            )
            return temp_df
        except cspf.CspfApiError as e:
            self.log(f"Error fetching CSPF data: {e}", logging.WARNING)
            raise


class IrishLightsTempFeed(TempFeed):
    """Irish Lights MetOcean buoy temperature feed."""

    feed_config: config_lib.IrishLightsTempFeedConfig  # type: ignore[assignment]
    interval: Literal["h", "6-min"] = "h"

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.WaterTempDataModel  # type: ignore[return-value]

    @property
    def archive_product(self) -> str:
        """Irish Lights publishes one product."""
        return IRISH_LIGHTS_PRODUCT

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch Irish Lights buoy water-temperature observations.

        Returns:
            DataFrame of temperature data indexed by timezone-aware UTC time

        Raises:
            IrishLightsApiError: If fetching fails
        """
        begin_date = self.start or (
            datetime.datetime.today() - datetime.timedelta(days=8)
        )
        end_date = self.end or datetime.datetime.today()

        try:
            irish_lights_client: IrishLightsApi = clients["irish_lights"]  # type: ignore
            # MetOcean publishes UTC and its request window is UTC, so the
            # client needs no station timezone.
            temp_df = await irish_lights_client.water_temperature(
                mmsi=self.feed_config.mmsi,
                begin_date=begin_date,
                end_date=end_date,
                location_code=self.location_config.code,
                min_valid_temp_c=self.feed_config.min_valid_temp_c,
                max_valid_temp_c=self.feed_config.max_valid_temp_c,
            )

            self.log(
                f"Successfully fetched {len(temp_df)} temperature readings from Irish Lights MMSI {self.feed_config.mmsi}",
                logging.DEBUG,
            )
            return temp_df
        except irish_lights.IrishLightsApiError as e:
            self.log(f"Error fetching Irish Lights data: {e}", logging.WARNING)
            raise


class CoopsTidesFeed(Feed):
    """Feed for NOAA CO-OPS tide predictions.

    Fetches tide predictions from NOAA CO-OPS stations using the CO-OPS API.
    Tide predictions include high and low tide times and heights.
    """

    feed_config: config_lib.CoopsTideFeedConfig  # type: ignore[assignment]
    interval: Literal["h", "6-min"] = "h"  # Add default interval
    start: datetime.date | None = None

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.TidePredictionDataModel  # type: ignore[return-value]

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch tide predictions from NOAA CO-OPS API.

        Returns:
            DataFrame of tide predictions indexed by timezone-aware UTC time

        Raises:
            Exception: If fetching fails
        """
        station_id = self.feed_config.station

        try:
            # Get Coops client instance
            coops_client: CoopsApi = clients["coops"]  # type: ignore

            # Fetch data from NOAA CO-OPS API using the client instance
            df = await coops_client.tides(
                station=station_id,
                timezone=str(self.location_config.timezone),
                location_code=self.location_config.code,
            )
            return df
        except coops.CoopsApiError as e:
            self.log(f"Tide fetch error: {e}", logging.WARNING)
            # Following the project principle of failing fast for internal errors
            raise


class LocalHarmonicTidesFeed(Feed):
    """Feed for locally generated harmonic tide predictions.

    The model coefficients are derived offline from observed tide-gauge history.
    Runtime fetching only loads the compact model and generates the same
    yesterday-through-two-days-ahead high/low prediction window as CO-OPS tides.
    Internal tide predictions are feet, matching NOAA CO-OPS and API/plot
    expectations, so meter-native model output is converted here.
    """

    feed_config: config_lib.LocalHarmonicTideFeedConfig  # type: ignore[assignment]

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.TidePredictionDataModel  # type: ignore[return-value]

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Generate tide predictions locally from stored harmonic coefficients.

        Returns:
            DataFrame of tide predictions indexed by timezone-aware UTC time
        """
        model = harmonic_tides.load_model(self.feed_config.model_path)
        today = datetime.datetime.now(datetime.UTC).date()
        start_utc = datetime.datetime.combine(
            today - datetime.timedelta(days=1),
            datetime.time.min,
            tzinfo=datetime.UTC,
        )
        end_utc = datetime.datetime.combine(
            today + datetime.timedelta(days=2),
            datetime.time.max,
            tzinfo=datetime.UTC,
        )
        df = harmonic_tides.predict_high_low_events(
            model,
            start_utc=start_utc,
            end_utc=end_utc,
        )
        return _convert_tide_predictions_to_feet(df, model.height_units)


class MarineInstituteTidesFeed(Feed):
    """Feed for Marine Institute Ireland tide predictions."""

    feed_config: config_lib.MarineInstituteTideFeedConfig  # type: ignore[assignment]

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.TidePredictionDataModel  # type: ignore[return-value]

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch tide predictions from Marine Institute Ireland ERDDAP.

        Returns:
            DataFrame of tide predictions indexed by timezone-aware UTC time

        Raises:
            MarineInstituteApiError: If fetching fails
        """
        try:
            marine_client: MarineInstituteApi = clients["marine_institute"]  # type: ignore
            # ERDDAP publishes UTC and its request window is UTC days, so the
            # client needs no station timezone.
            return await marine_client.tides(
                station_id=self.feed_config.station_id,
                height_offset_m=self.feed_config.height_offset_m,
                location_code=self.location_config.code,
            )
        except marine_institute.MarineInstituteApiError as e:
            self.log(f"Marine Institute tide fetch error: {e}", logging.WARNING)
            raise


def _convert_tide_predictions_to_feet(
    tides: pd.DataFrame, source_units: str
) -> pd.DataFrame:
    """Return tide predictions in feet, the app's internal tide-height unit."""
    normalized_units = source_units.strip().lower()
    if normalized_units in {"ft", "feet", "foot"}:
        return tides
    if normalized_units in {"m", "meter", "meters", "metre", "metres"}:
        converted = tides.copy()
        converted["prediction"] = converted["prediction"] * METERS_TO_FEET
        return converted
    raise ValueError(f"Unsupported harmonic tide height units: {source_units}")


class CoopsCurrentsFeed(CurrentsFeed):
    """Feed for NOAA CO-OPS current predictions.

    Fetches current predictions from NOAA CO-OPS stations using the CO-OPS API.
    Current predictions include velocity, direction, and type (flood/ebb/slack).
    """

    feed_config: config_lib.CoopsCurrentsFeedConfig  # type: ignore[assignment]
    interval: Literal["h", "6-min"] = "h"  # Add default interval
    start: datetime.date | None = None

    # The station to use for fetching currents data (optional, will use first station from config if not provided)
    station: str | None = None

    # Whether to interpolate between flood/slack/ebb points
    interpolate: bool = True

    def __init__(self, **data: Any) -> None:
        """Initialize the feed and set default station if none provided."""
        super().__init__(**data)
        if not self.station and self.feed_config.stations:
            self.station = self.feed_config.stations[0]

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch current predictions from NOAA CO-OPS API.

        Returns:
            DataFrame of current predictions indexed by timezone-aware UTC time

        Raises:
            Exception: If fetching fails
        """
        try:
            # Get Coops client instance
            coops_client: CoopsApi = clients["coops"]  # type: ignore

            # We know self.station is set in __init__ if it wasn't provided.
            if self.station is None:
                raise ValueError("Station must be set")

            # Fetch data from NOAA CO-OPS API using the client instance
            df = await coops_client.currents(
                station=self.station,
                timezone=str(self.location_config.timezone),
                location_code=self.location_config.code,
                interpolate=self.interpolate,
            )
            return df

        except coops.CoopsApiError as e:
            self.log(f"Current fetch error: {e}", logging.WARNING)
            # Following the project principle of failing fast for internal errors
            raise


class CompositeFeed(Feed, abc.ABC):
    """Base class for feeds that combine data from multiple sources.

    This allows for aggregating data from multiple feeds into a single feed.
    For example, combining current data from multiple stations or temperature
    data from multiple years.
    """

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch data from all underlying feeds and combine them.

        The specific combination logic is implemented in _combine_feeds.

        Returns:
            Combined DataFrame from all feeds

        Raises:
            Exception: If fetching fails
        """
        # Get all the underlying feeds
        feeds = self._get_feeds(clients=clients)

        # Fetch data from all feeds concurrently
        tasks = [feed._fetch(clients=clients) for feed in feeds]
        results = await asyncio.gather(*tasks)

        # Combine the results using the specific combination logic
        return self._combine_feeds(results)

    @abc.abstractmethod
    def _get_feeds(self, clients: dict[str, BaseApiClient]) -> list[Feed]:
        """Get the list of feeds to combine.

        Returns:
            List of Feed objects
        """
        pass

    @abc.abstractmethod
    def _combine_feeds(self, dataframes: list[pd.DataFrame]) -> pd.DataFrame:
        """Combine the DataFrames from multiple feeds.

        Args:
            dataframes: List of DataFrames from the underlying feeds

        Returns:
            Combined DataFrame
        """
        pass


class MultiStationCurrentsFeed(CompositeFeed):
    """Feed for current data from multiple NOAA stations.

    Fetches current predictions from multiple NOAA stations and combines them.
    This is useful for locations where multiple current stations provide
    complementary data about water conditions in the area.
    """

    feed_config: config_lib.CoopsCurrentsFeedConfig  # type: ignore[assignment]

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.CurrentDataModel  # type: ignore[return-value]

    def _get_feeds(self, clients: dict[str, BaseApiClient]) -> list[Feed]:
        """Create a CoopsCurrentsFeed for each station in the config.

        Returns:
            List of CoopsCurrentsFeed instances, one for each station
        """
        feeds: list[Feed] = []
        for station in self.feed_config.stations:
            feed = create_current_feed(
                location_config=self.location_config,
                current_config=self.feed_config,
                station=station,
                expiration_interval=self.expiration_interval,
                clients=clients,
            )
            feeds.append(feed)
        return feeds

    def _combine_feeds(self, dataframes: list[pd.DataFrame]) -> pd.DataFrame:
        """Combine current data from multiple stations.

        Strategy: For overlapping timestamps, calculate the average velocity.
        This matches the legacy implementation in LocationDataManager._fetch_tides_and_currents.

        Stations are averaged on the component frames' own index, which CO-OPS
        stations express as timezone-aware UTC instants, so stations align on
        the absolute instant rather than on a wall time. The combined frame
        keeps that index; Feed.update derives the naive local serving index.

        Args:
            dataframes: List of DataFrames from individual current stations

        Returns:
            Combined DataFrame with averaged velocity data

        Raises:
            ValueError: If no valid dataframes are provided
        """
        if not dataframes:
            raise ValueError("No dataframes provided to combine")

        # If there's only one dataframe, we need special handling because we need to select
        # only the velocity column, which is different from the concat+groupby approach
        if len(dataframes) == 1:
            # If there's only one dataframe, just select the velocity column
            result_df = dataframes[0][["velocity"]].copy()
            result_df.index.name = "time"
            return result_df  # type: ignore[return-value]

        # Combine all dataframes, select only the velocity column, and average by timestamp
        # This exactly matches the legacy implementation: pd.concat(currents)[["velocity"]].groupby(level=0).mean()
        result_df = pd.concat(dataframes)[["velocity"]].groupby(level=0).mean()
        result_df.index.name = "time"

        # Note for future improvement: A more comprehensive implementation could:
        # 1. Preserve all numeric columns by averaging them
        # 2. Handle categorical columns like 'type' (flood/ebb/slack) by using the most common value
        # 3. Ensure the result is properly sorted by timestamp

        return result_df  # type: ignore[return-value]


def create_temp_feed(
    location_config: config_lib.LocationConfig,
    temp_config: config_lib.TempFeedConfig,
    start: datetime.datetime | None = None,
    end: datetime.datetime | None = None,
    interval: Literal["h", "6-min"] = "h",
    expiration_interval: datetime.timedelta | None = None,
    clients: dict[str, BaseApiClient] | None = None,
    **kwargs: Any,
) -> TempFeed:
    """Create a temperature feed based on the configuration type.

    This factory function creates the appropriate temperature feed based on the
    type of the temperature source configuration.

    Args:
        location_config: Location configuration
        temp_config: Temperature source configuration
        start: Start date for data fetching (optional)
        end: End date for data fetching (optional)
        interval: Data interval ('h' for hourly, '6-min' for 6-minute)
        expiration_interval: Custom expiration interval (optional)
        clients: Dict of clients to use for fetching data (optional)
        **kwargs: Additional keyword arguments for specific feed types

    Returns:
        Configured temperature feed

    Raises:
        TypeError: If an unsupported temperature source type is provided
    """
    if clients is None:
        clients = {}

    # Create the appropriate feed based on the config type
    if isinstance(temp_config, config_lib.CoopsTempFeedConfig):
        return CoopsTempFeed(
            location_config=location_config,
            feed_config=temp_config,
            start=start,
            end=end,
            interval=interval,
            expiration_interval=expiration_interval,
        )
    elif isinstance(temp_config, config_lib.NdbcTempFeedConfig):
        ndbc_client = clients.get("ndbc")
        if not isinstance(ndbc_client, ndbc.NdbcApi):
            raise TypeError(
                "NDBC client not found or incorrect type in provided clients dict"
            )

        # Get the mode parameter if provided
        mode = kwargs.get("mode", "stdmet")

        return NdbcTempFeed(
            location_config=location_config,
            feed_config=temp_config,
            start=start,
            end=end,
            mode=mode,
            client=ndbc_client,  # Pass the client instance
            expiration_interval=expiration_interval,
        )
    elif isinstance(temp_config, config_lib.NwisTempFeedConfig):
        # Get the parameter_cd if provided
        parameter_cd = kwargs.get("parameter_cd")
        feed_kwargs = {}
        if parameter_cd is not None:
            feed_kwargs["parameter_cd"] = parameter_cd

        # Retrieve the specific NWIS client
        nwis_client = clients.get("nwis")
        if not isinstance(nwis_client, nwis.NwisApi):
            raise TypeError(
                "NWIS client not found or incorrect type in provided clients dict"
            )

        return NwisTempFeed(
            location_config=location_config,
            feed_config=temp_config,
            start=start,
            end=end,
            expiration_interval=expiration_interval,
            **feed_kwargs,
        )
    elif isinstance(temp_config, config_lib.CspfTempFeedConfig):
        cspf_client = clients.get("cspf")
        if not isinstance(cspf_client, cspf.CspfApi):
            raise TypeError(
                "CSPF client not found or incorrect type in provided clients dict"
            )

        return CspfTempFeed(
            location_config=location_config,
            feed_config=temp_config,
            start=start,
            end=end,
            expiration_interval=expiration_interval,
        )
    elif isinstance(temp_config, config_lib.IrishLightsTempFeedConfig):
        irish_lights_client = clients.get("irish_lights")
        if not isinstance(irish_lights_client, irish_lights.IrishLightsApi):
            raise TypeError(
                "Irish Lights client not found or incorrect type in provided clients dict"
            )

        return IrishLightsTempFeed(
            location_config=location_config,
            feed_config=temp_config,
            start=start,
            end=end,
            expiration_interval=expiration_interval,
        )
    else:
        # Unsupported temperature source type - fail fast and loud
        raise TypeError(
            f"Unsupported temperature source type: {type(temp_config).__name__}"
        )


def create_current_feed(
    location_config: config_lib.LocationConfig,
    current_config: config_lib.CurrentsFeedConfig,
    station: str | None = None,
    expiration_interval: datetime.timedelta | None = None,
    clients: dict[str, BaseApiClient] | None = None,  # Add clients param
) -> Feed:
    """Create a current feed based on the configuration type.

    This factory function creates the appropriate current feed based on the
    configuration type, handling the specific initialization requirements for each.

    Args:
        location_config: Location configuration
        current_config: Currents source configuration (subclass of CurrentsFeedConfig)
        station: Station ID to use (optional, for multi-station CO-OPS configs)
        expiration_interval: Custom expiration interval (optional)
        clients: Dict of clients to use for fetching data (optional)

    Returns:
        Configured current feed

    Raises:
        TypeError: If the current_config type is unsupported.
        NotImplementedError: If the current_config type is recognized but not yet implemented.
    """
    # --- Dispatch based on config type ---
    if isinstance(current_config, config_lib.CoopsCurrentsFeedConfig):
        # Add check for coops client
        if clients is None or "coops" not in clients:
            raise ValueError("CO-OPS client required for CO-OPS current feeds")
        # For multi-station configs without a specific station, create a composite feed
        if current_config.stations and not station:
            return MultiStationCurrentsFeed(
                location_config=location_config,
                feed_config=current_config,
                expiration_interval=expiration_interval,
            )
        # For single station or when a specific station is provided
        else:
            return CoopsCurrentsFeed(
                location_config=location_config,
                feed_config=current_config,
                station=station,
                expiration_interval=expiration_interval,
            )
    elif isinstance(current_config, config_lib.NwisCurrentFeedConfig):
        if clients is None or "nwis" not in clients:
            raise ValueError("NWIS client required for NwisCurrentFeed")
        return NwisCurrentFeed(
            location_config=location_config,
            feed_config=current_config,
            expiration_interval=expiration_interval,
        )

    else:
        # Unsupported config type
        raise TypeError(
            f"Unsupported current configuration type: {type(current_config).__name__}"
        )


def create_tide_feed(
    location_config: config_lib.LocationConfig,
    tide_config: config_lib.TideFeedConfig,
    expiration_interval: datetime.timedelta | None = None,
) -> Feed:
    """Create a tide feed based on the configuration type.

    This factory function creates the appropriate tide feed based on the
    tide source configuration.

    Args:
        location_config: Location configuration
        tide_config: Tide source configuration
        expiration_interval: Custom expiration interval (optional)

    Returns:
        Configured tide feed
    """
    if isinstance(tide_config, config_lib.CoopsTideFeedConfig):
        return CoopsTidesFeed(
            location_config=location_config,
            feed_config=tide_config,
            expiration_interval=expiration_interval,
        )
    if isinstance(tide_config, config_lib.LocalHarmonicTideFeedConfig):
        return LocalHarmonicTidesFeed(
            location_config=location_config,
            feed_config=tide_config,
            expiration_interval=expiration_interval,
        )
    if isinstance(tide_config, config_lib.MarineInstituteTideFeedConfig):
        return MarineInstituteTidesFeed(
            location_config=location_config,
            feed_config=tide_config,
            expiration_interval=expiration_interval,
        )
    raise TypeError(
        f"Unsupported tide configuration type: {type(tide_config).__name__}"
    )


class NwisCurrentFeed(CurrentsFeed):
    """Feed for fetching current data from USGS NWIS.

    Uses the NWIS API client to retrieve current velocity/discharge data based on
    site number and parameter code specified in the configuration.
    """

    feed_config: config_lib.NwisCurrentFeedConfig  # type: ignore[assignment]

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.CurrentDataModel  # type: ignore[return-value]

    @property
    def archive_product(self) -> str:
        """NWIS publishes one product."""
        return NWIS_PRODUCT

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Fetch currents data from NWIS.

        Returns:
            DataFrame of currents data indexed by timezone-aware UTC time

        Raises:
            Exception: If fetching fails
        """
        self.log("Fetching NWIS current data", logging.DEBUG)

        nwis_client = clients.get("nwis")
        if not isinstance(nwis_client, nwis.NwisApi):  # Use correct class name NwisApi
            raise TypeError("NWIS client not configured or is incorrect type")

        # Check for site configuration *after* verifying client
        if not self.feed_config.site_no:
            raise ValueError("NWIS site number not configured for currents feed")

        # Fetch raw data using site_no and parameter_cd
        # Call the new 'currents' method on the client
        df = await nwis_client.currents(
            site_no=self.feed_config.site_no,
            parameter_cd=self.feed_config.parameter_cd,
            # The client expresses its request window in station-local days.
            timezone=str(self.location_config.timezone),
            location_code=self.location_config.code,
        )

        # --- DataFrame Processing --- #
        if df is None or df.empty:
            raise ValueError(
                "NWIS client returned no current data for the requested site/parameter."
            )

        # Guard clause: Check if the expected column is missing
        if "velocity_fps" not in df.columns:
            error_msg = f"Expected 'velocity_fps' column not found in NWIS data. Columns: {df.columns.tolist()}"
            self.log(
                error_msg,
                level=logging.ERROR,
                extra=self._failure_fields(FeedName.CURRENTS),
            )
            raise ValueError(error_msg)

        # Convert fps to knots and assign to 'velocity' column
        df["velocity"] = df["velocity_fps"].apply(fps_to_knots)
        processed_df = df[["velocity"]]

        self.log(
            f"Successfully processed {len(processed_df)} rows of NWIS current data.",
            logging.DEBUG,
        )
        return processed_df  # type: ignore[return-value]
        # --- End Processing --- #


@dataclasses.dataclass(frozen=True)
class HydrationResult:
    """What one historical temperature refresh found, replaced whole each time.

    Attributes:
        required_years: The configured year range the refresh served.
        fetched_years: Years the top-up capture fetched from the provider.
        available_years: Required years the archive held, in order.
        failed_years: Year-to-error map from the top-up capture.
        frames: The served frame of each available year.
    """

    required_years: tuple[int, ...]
    fetched_years: tuple[int, ...]
    available_years: tuple[int, ...]
    failed_years: dict[int, str]
    frames: dict[int, pd.DataFrame]


class HistoricalTempsFeed(CompositeFeed):
    """Feed for historical temperature data across multiple years.

    The archive is the only source of served history. Each refresh tops the
    archive up with one fetch of the current year and then builds the served
    frame from the years the archive holds, so the frame and the archive agree
    by construction and a year no provider can supply is a gap rather than a
    failure.
    """

    feed_config: config_lib.TempFeedConfig  # type: ignore[assignment]
    start_year: int
    end_year: int
    interval: Literal["h", "6-min"] = "h"
    clients: dict[str, BaseApiClient] = {}  # Add clients dict parameter
    # The last refresh's year diagnostics and frames, or None before the first.
    # Every refresh hydrates the whole range, so it is replaced whole rather
    # than accumulated, and its years always agree with its frames.
    _hydration: HydrationResult | None = None

    @property
    def data_model(self) -> type[DataFrameModel]:
        """The Pandera data model class used to validate the fetched data."""
        return df_models.WaterTempDataModel  # type: ignore[return-value]

    @property
    def hydration(self) -> HydrationResult | None:
        """The last refresh's result, or None before the first refresh."""
        return self._hydration

    def restore_hydration(self, hydration: HydrationResult | None) -> None:
        """Adopt a refresh result decided outside the feed, as tests do.

        Args:
            hydration: The result to adopt.
        """
        self._hydration = hydration

    @property
    def last_required_years(self) -> tuple[int, ...]:
        """Years the last historical temperature refresh required."""
        return () if self._hydration is None else self._hydration.required_years

    @property
    def last_successful_years(self) -> tuple[int, ...]:
        """Years the archive held on the last refresh; kept for compatibility."""
        return self.last_available_years

    @property
    def last_fetched_years(self) -> tuple[int, ...]:
        """Years the last refresh's top-up capture fetched from the provider."""
        return () if self._hydration is None else self._hydration.fetched_years

    @property
    def last_available_years(self) -> tuple[int, ...]:
        """Required years the archive held on the last refresh."""
        return () if self._hydration is None else self._hydration.available_years

    @property
    def last_failed_years(self) -> dict[int, str]:
        """Year-to-error map from the last refresh's top-up capture."""
        return {} if self._hydration is None else dict(self._hydration.failed_years)

    @property
    def status(self) -> FeedStatus:
        """Get feed status with year-level historical temperature diagnostics."""
        hydration = self._hydration
        required_years = (
            self._required_years() if hydration is None else hydration.required_years
        )
        available_years = self.last_available_years
        missing_years = tuple(
            year for year in required_years if year not in available_years
        )
        historical_temp_status = HistoricalTempStatus(
            required_years=list(required_years),
            available_years=list(available_years),
            cached_years=[] if hydration is None else sorted(hydration.frames),
            missing_years=list(missing_years),
            fetched_years=list(self.last_fetched_years),
            failed_years=self.last_failed_years,
        )
        return super().status.model_copy(
            update={"historical_temp_status": historical_temp_status}
        )

    def _required_years(self) -> tuple[int, ...]:
        """Return the complete configured historical year range."""
        return tuple(range(self.start_year, self.end_year + 1))

    def _current_historical_year(self) -> int:
        """Return the year the top-up capture fetches."""
        return utc_now().year

    def _year_feed(self, year: int, clients: dict[str, BaseApiClient]) -> TempFeed:
        """Build the one-year feed that fetches one year from the provider.

        The window is the station-local year the provider would return, capped
        at now for the current year so no request asks for future dates. Past
        years never change, so their feeds never expire; the current year's
        carries this feed's interval. The top-up and the backfill walk both
        archive what these feeds return.

        Args:
            year: The year to fetch.
            clients: Provider API clients keyed by provider name.

        Returns:
            A temperature feed bounded to that year.
        """
        current_date = utc_now()
        start_date = datetime.datetime(year, 1, 1)
        if year == current_date.year:
            end_date = current_date
        else:
            end_date = datetime.datetime(year, 12, 31, 23, 59, 59)
        expiration_interval = (
            None if year < current_date.year else self.expiration_interval
        )
        return create_temp_feed(
            location_config=self.location_config,
            temp_config=self.feed_config,
            start=start_date,
            end=end_date,
            interval="h",  # Use hourly data for historical feeds
            expiration_interval=expiration_interval,
            clients=clients,
        )

    def _get_feeds(self, clients: dict[str, BaseApiClient]) -> list[Feed]:
        """Create one temperature feed for each year in the configured range.

        Returns:
            List of TempFeed instances, one for each year in the range
        """
        return [self._year_feed(year, clients) for year in self._required_years()]

    async def _fetch(self, clients: dict[str, BaseApiClient]) -> pd.DataFrame:
        """Top the archive up with this year, then serve what the archive holds.

        Nothing the top-up fetches reaches the served frame directly: hydration
        reads it back with every other year, so the served current year also
        carries the live feed's captures from the runs since the last refresh.

        Returns:
            The combined hourly frame of every year the archive held.

        Raises:
            StationUnavailableError: If the archive holds no year of the
                configured range, which is this feed's only failure.
        """
        required_years = self._required_years()
        fetched_years, failed_years = await self._top_up_current_year(
            clients, required_years
        )
        hydrated = await self._hydrate_from_archive(required_years)

        self._hydration = HydrationResult(
            required_years=required_years,
            fetched_years=fetched_years,
            available_years=tuple(sorted(hydrated)),
            failed_years=failed_years,
            frames=hydrated,
        )
        if not hydrated:
            raise StationUnavailableError(
                "Historical temperature archive holds none of the required "
                f"years: {list(required_years)}"
            )

        return self._combine_feeds([hydrated[year] for year in sorted(hydrated)])

    async def _top_up_current_year(
        self, clients: dict[str, BaseApiClient], required_years: tuple[int, ...]
    ) -> tuple[tuple[int, ...], dict[int, str]]:
        """Fetch the current year from the provider and merge it into the archive.

        This is a capture only, so its failure is isolated exactly as any
        capture failure is: it is logged, an expected no-data answer at WARNING
        and anything else at ERROR, and the refresh continues into hydration,
        which serves whatever the archive already holds. A provider that offers
        no history is not a special case: its archive begins with its live
        feed's first capture and grows from there.

        The provider's native cadence is archived, before the hourly serving
        resample collapses the repeated daylight-saving fall-back hour. The
        frame is deliberately not validated against the serving model, which
        requires a unique local time index that a fall-back day's native-cadence
        frame legitimately violates.

        Args:
            clients: Provider API clients keyed by provider name.
            required_years: The complete configured historical year range; a
                range that ended before this year has nothing to top up.

        Returns:
            The years fetched from the provider, and a year-to-error map of
            the fetch that failed.
        """
        year = self._current_historical_year()
        if year not in required_years:
            return (), {}
        feed = self._year_feed(year, clients)
        try:
            frame = await feed._fetch(clients=clients)
        except StationUnavailableError as error:
            self.log(
                f"Historical temperature top-up found no data for {year}: {error}",
                logging.WARNING,
            )
            return (), {year: f"{error.__class__.__name__}: {error}"}
        except RetryableClientError as error:
            # A provider outage after the client's retries. The client has
            # already logged the exhausted request at ERROR, and the next
            # top-up refetches the whole year, so a missed one loses nothing.
            self.log(
                f"Historical temperature top-up failed for {year}: {error}",
                logging.WARNING,
            )
            return (), {year: f"{error.__class__.__name__}: {error}"}
        except Exception as error:
            # Not a failure of the feed's update, which goes on to serve the
            # archive, so no feed failure policy sees it: it names the archive
            # capture it is, which the application error policy reports.
            self.log(
                f"Historical temperature top-up failed for {year}: {error}",
                logging.ERROR,
                extra={
                    "component": events.COMPONENT_ARCHIVE,
                    "location": self.location_config.code,
                    "source_identity": self.feed_config.citation_key,
                    "outcome": events.OUTCOME_FAILED,
                },
            )
            return (), {year: f"{error.__class__.__name__}: {error}"}

        await self._capture_observations(
            frame,
            utc_now(),
            measurement=TEMPERATURE_MEASUREMENT,
            value_column=TEMPERATURE_VALUE_COLUMN,
            unit=TEMPERATURE_UNIT,
            product=feed.archive_product,
        )
        return (year,), {}

    async def _hydrate_from_archive(
        self, required_years: tuple[int, ...]
    ) -> dict[int, pd.DataFrame]:
        """Read every required year out of the archive as a served frame.

        The current year is read like any other: its rows are the live feed's
        captures from every run since the last refresh, plus this refresh's
        top-up, so the served current year does not wait for the next one.
        Archived rows follow exactly the provider path - serving index, hourly
        resample keeping the first reading of each hour, validation - so a year
        serves as the fetch that archived it would have, whatever cadence it
        holds.

        Each year's archive reads run concurrently under a bounded number of
        slots, because a configured history can span many years.

        Args:
            required_years: The complete configured historical year range.

        Returns:
            The served frame of each year the archive held, keyed by year. A
            year the archive lacks, or one whose read or validation fails, is
            logged and absent: it is a gap in the frame and the plot.
        """
        locator = os.environ.get("SHALLWESWIM_ARCHIVE_READ_BUCKET")
        if not locator:
            # The read locator is required wherever this feed runs; without it
            # there is no history to serve at all.
            self.log(
                "SHALLWESWIM_ARCHIVE_READ_BUCKET is unset, so no historical "
                "temperature year can be read",
                logging.WARNING,
            )
            return {}

        store = await asyncio.to_thread(object_store, locator)
        read_slots = asyncio.Semaphore(ARCHIVE_HYDRATION_CONCURRENCY)

        async def read_year(year: int) -> pd.DataFrame | None:
            """Read one year's partitions under the shared concurrency bound."""
            async with read_slots:
                return await hydrate_year(
                    store,
                    source_identity=self.feed_config.citation_key,
                    measurement=TEMPERATURE_MEASUREMENT,
                    value_column=TEMPERATURE_VALUE_COLUMN,
                    unit=TEMPERATURE_UNIT,
                    year=year,
                    timezone=self.location_config.timezone,
                )

        # Reads run concurrently; the serving conversion below stays sequential
        # because it is small CPU work, and results are consumed in year order.
        frames = await asyncio.gather(
            *(read_year(year) for year in required_years), return_exceptions=True
        )

        hydrated: dict[int, pd.DataFrame] = {}
        absent_years: list[int] = []
        failed_years: list[int] = []
        record_count = 0
        for year, frame in zip(required_years, frames, strict=True):
            try:
                if isinstance(frame, BaseException):
                    raise frame
                if frame is None:
                    absent_years.append(year)
                    continue
                served = self._combine_feeds(
                    [to_serving_index(frame, self.location_config.timezone)]
                )
                self._validate_frame(served)
            except Exception as error:
                failed_years.append(year)
                self.log(
                    f"Archive read of {year} failed: {error}",
                    logging.WARNING,
                )
                continue
            hydrated[year] = served
            record_count += len(frame)

        # One event per refresh reports the served result against what was
        # configured: every configured year exists in the archive since the
        # backfill and the live feed writes the current one every run, so any
        # year absent or unreadable is a defect, and the policy on this event
        # pages on anything but success.
        if len(hydrated) == len(required_years):
            outcome = events.OUTCOME_SUCCESS
        elif hydrated:
            outcome = events.OUTCOME_PARTIAL
        else:
            outcome = events.OUTCOME_FAILED
        message = f"Archive read served years {sorted(hydrated)}"
        if absent_years:
            message += f"; years {absent_years} are absent from the archive"
        if failed_years:
            message += f"; years {failed_years} could not be read"
        self.log(
            message,
            logging.INFO if outcome == events.OUTCOME_SUCCESS else logging.WARNING,
            extra={
                "component": events.COMPONENT_ARCHIVE,
                "operation": events.OPERATION_HYDRATE,
                "location": self.location_config.code,
                # This class is the historical temperature feed, so its event
                # carries that feed name rather than the class name.
                "feed": FeedName.HISTORIC_TEMPS.value,
                "outcome": outcome,
                "record_count": record_count,
            },
        )
        return hydrated

    def _combine_feeds(self, dataframes: list[pd.DataFrame]) -> pd.DataFrame:
        """Combine temperature data from multiple years.

        Simply concatenates the dataframes from different years and resamples to hourly intervals.
        The only reason to fetch years separately is for efficient parallel fetching.

        Args:
            dataframes: List of DataFrames from individual years

        Returns:
            Combined DataFrame with temperature data from all years, resampled to hourly intervals

        Raises:
            ValueError: If no valid dataframes are provided
        """
        if not dataframes:
            raise ValueError("No dataframes provided to combine")

        # If there's only one dataframe, pd.concat will just return it
        # If there are multiple dataframes, pd.concat will combine them
        result_df = pd.concat(dataframes)

        # Sort by timestamp index and resample to hourly intervals
        # This matches the legacy implementation: historic_temps.resample("h").first()
        result_df = result_df.sort_index().resample("h").first()
        result_df.index.name = "time"
        return result_df
