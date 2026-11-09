"""Query functions for retrieving current data from feeds.

These functions extract and process data from feeds to answer specific queries
about temperature, tides, and currents.
"""

import datetime
from collections.abc import Mapping
from typing import Any, assert_never, cast

import numpy as np
import pandas as pd

from shallweswim import config as config_lib
from shallweswim import util
from shallweswim.core import feeds
from shallweswim.core.feeds import (
    FEED_CURRENTS,
    FEED_LIVE_TEMPS,
    FEED_TIDES,
    OBSERVATION_FRESH_FOR,
    OBSERVATION_STALE_FOR,
)
from shallweswim.core.serving import FeedData
from shallweswim.types import (
    CurrentDirection,
    CurrentPhase,
    CurrentRange,
    CurrentRangePoint,
    CurrentStrength,
    CurrentTrend,
    Freshness,
    FreshnessState,
    LegacyChartInfo,
    ObservedCurrent,
    PredictedCurrent,
    TemperatureReading,
    TideCategory,
    TideEntry,
    TideInfo,
    TideState,
    TideTrend,
)

# =============================================================================
# Exceptions
# =============================================================================


class DataUnavailableError(Exception):
    """Raised when feed data is requested but not currently available.

    This is an expected operational condition (not a bug) that occurs when:
    - A station has no recent data (StationUnavailableError during fetch)
    - Data hasn't been fetched yet (startup race)

    API routes should catch this and return HTTP 503.
    """

    pass


class NoReadingError(DataUnavailableError):
    """Raised when an observation frame holds no real reading in a column.

    The feed is present and loaded, but every row is blank, so the condition is
    absent rather than a fault; builders that treat that as an absent field
    catch this and let any other `DataUnavailableError` map to HTTP 503.
    """


# =============================================================================
# Helper functions
# =============================================================================


SLACK_MAGNITUDE_THRESHOLD_KNOTS = 0.2
LIGHT_CURRENT_MAX_PCT = 1 / 3
MODERATE_CURRENT_MAX_PCT = 2 / 3
TIDE_CURVE_FREQUENCY = "60s"


def get_feed_data(
    feeds_dict: Mapping[feeds.FeedName, FeedData | None], feed_name: feeds.FeedName
) -> pd.DataFrame:
    """Get data from a feed, raising if unavailable.

    Args:
        feeds_dict: Mapping from feed names to served feeds (fetched feeds or
            loaded snapshot feeds), None for unconfigured ones
        feed_name: The name of the feed to get data from

    Returns:
        The feed data as a pandas DataFrame

    Raises:
        DataUnavailableError: If the feed data is not available
    """
    feed = feeds_dict.get(feed_name)
    if feed is None or not feed.has_data:
        raise DataUnavailableError(f"Feed '{feed_name}' data not available")
    return feed.values


def observation_freshness(
    timestamp: datetime.datetime,
    config: config_lib.LocationConfig,
    now_utc: datetime.datetime | None = None,
) -> Freshness:
    """Decide how current one observation is, for every client at once.

    See "Freshness of what is served" in DATA_PIPELINE.md. The age is measured
    from the reading's own timestamp, not from the fetch, and the observation
    time and value are served unchanged in every state: an old reading is still
    the last known reading.

    Args:
        timestamp: The observation's naive location-local timestamp.
        config: Location configuration, for its timezone.
        now_utc: Naive UTC instant to measure against, defaulting to now.

    Returns:
        The observation's freshness state and its age in whole seconds.
    """
    if now_utc is None:
        now_utc = util.utc_now()

    # Resolve the local reading through the location's timezone before
    # subtracting: naive local arithmetic is an hour wrong across a DST change.
    observed_utc = util.local_to_utc(timestamp, config.timezone)
    age = now_utc - observed_utc

    # A reading timestamped slightly ahead of our clock is fresh, not negative.
    age_seconds = max(0, int(age.total_seconds()))

    if age < OBSERVATION_FRESH_FOR:
        state = FreshnessState.FRESH
    elif age < OBSERVATION_STALE_FOR:
        state = FreshnessState.STALE
    else:
        state = FreshnessState.OLD

    return Freshness(state=state, age_seconds=age_seconds)


def frame_covers_time(df: pd.DataFrame, t: datetime.datetime) -> bool:
    """Whether a served prediction frame holds the requested instant.

    A prediction is answered only inside the window the served frame holds,
    from its first through its last predicted instant; outside it the condition
    is absent rather than answered with an edge row. See "Freshness of what is
    served" in DATA_PIPELINE.md.
    """
    if df.empty:
        return False
    index = cast(pd.DatetimeIndex, df.index)
    return bool(index.min() <= pd.Timestamp(t) <= index.max())


def get_latest_row(df: pd.DataFrame, column: str) -> pd.Series:
    """Get the latest row whose value in a column is a real number.

    Providers leave blank (NaN) readings at the tail of an observation series,
    and the frame schemas allow them, so the latest reading is the last row
    that has one, not the last row.

    Args:
        df: DataFrame with a DatetimeIndex
        column: Column that must hold a reading

    Returns:
        The latest row with a reading in the column, as a pandas Series whose
        name is that row's timestamp

    Raises:
        NoReadingError: If no row has a reading in the column
    """
    valid = df[column].notna().to_numpy()
    if not valid.any():
        raise NoReadingError(f"No row has a '{column}' reading")
    # Positional, so a timestamp the index repeats still yields one row: the
    # last one holding a reading.
    return df.iloc[int(np.flatnonzero(valid)[-1])]


def get_row_at_time(df: pd.DataFrame, t: datetime.datetime) -> pd.Series:
    """Get the latest row at or before the specified time.

    Args:
        df: DataFrame with a DatetimeIndex
        t: Time to find the latest row for

    Returns:
        The latest row at or before the specified time as a pandas Series

    Raises:
        DataUnavailableError: If no row is at or before the time.
        ValueError: If the index is not sorted ascending; a served frame
            always is, so an unsorted one is a defect, not missing data.
    """
    # All times should be assumed to be naive
    _require_naive_datetime_index(df, "Point-in-time lookup")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Point-in-time lookup requires an ascending index")

    # Positional, so a timestamp the index repeats still yields one row: the
    # last one at or before `t`.
    position = int(df.index.searchsorted(t, side="right")) - 1
    if position < 0:
        raise DataUnavailableError(f"No data available at or before {t.isoformat()}")

    return df.iloc[position]


def _require_naive_datetime_index(df: pd.DataFrame, context: str) -> None:
    """Validate that a query input frame uses local naive datetimes."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataUnavailableError(f"{context} DataFrame must use a DatetimeIndex")
    if df.index.tz is not None:
        raise DataUnavailableError(f"{context} DataFrame should use naive datetimes")


def record_to_tide_entry(record: dict[str, Any]) -> TideEntry:
    """Convert a record dictionary to a TideEntry object."""
    return TideEntry(
        time=record["time"],
        type=TideCategory(record["type"]),
        prediction=record["prediction"],
    )


def prepare_tide_prediction_frame(tides_data: pd.DataFrame) -> pd.DataFrame:
    """Precompute a minute-resolution tide-height curve from high/low events.

    The current tide feed stores NOAA high/low predictions only. This prepares a
    derived frame that can later support cheap point-in-time tide-state lookups
    without changing the upstream NOAA request shape.
    """
    if len(tides_data) < 2:
        raise DataUnavailableError("At least two tide predictions are required")

    if not isinstance(tides_data.index, pd.DatetimeIndex):
        raise ValueError("Tide prediction DataFrame must use a DatetimeIndex")
    if tides_data.index.tz is not None:
        raise ValueError("Tide prediction DataFrame should use naive datetimes")

    tides = tides_data.sort_index()
    interpolation_method = "polynomial" if len(tides) >= 3 else "linear"
    interpolation_kwargs: dict[str, int] = (
        {"order": 2} if interpolation_method == "polynomial" else {}
    )

    df = (
        tides[["prediction"]]
        .resample(TIDE_CURVE_FREQUENCY)
        .interpolate(
            interpolation_method,
            **interpolation_kwargs,
        )
    )

    event_times = tides.index
    curve_times = df.index
    if not isinstance(event_times, pd.DatetimeIndex) or not isinstance(
        curve_times, pd.DatetimeIndex
    ):
        raise DataUnavailableError("Tide prediction DataFrame must use datetimes")

    event_ns = event_times.asi8
    curve_ns = curve_times.asi8
    previous_positions = np.clip(
        np.searchsorted(event_ns, curve_ns, side="right") - 1,
        0,
        len(event_ns) - 1,
    )
    next_positions = np.clip(
        np.searchsorted(event_ns, curve_ns, side="left"),
        0,
        len(event_ns) - 1,
    )

    previous_heights = tides["prediction"].to_numpy(dtype=float)[previous_positions]
    next_heights = tides["prediction"].to_numpy(dtype=float)[next_positions]
    low_heights = np.minimum(previous_heights, next_heights)
    high_heights = np.maximum(previous_heights, next_heights)
    height_ranges = high_heights - low_heights

    df["height_pct"] = np.divide(
        df["prediction"].to_numpy(dtype=float) - low_heights,
        height_ranges,
        out=np.zeros(len(df), dtype=float),
        where=height_ranges > 0,
    )
    df["height_pct"] = df["height_pct"].clip(0.0, 1.0)
    df["trend"] = np.select(
        [next_heights > previous_heights, next_heights < previous_heights],
        ["rising", "falling"],
        default="steady",
    )

    return df


def predict_tide_from_precomputed_frame(
    df: pd.DataFrame,
    config: config_lib.LocationConfig,
    t: datetime.datetime | None = None,
) -> TideState | None:
    """Estimate point-in-time tide state from a precomputed tide frame.

    Args:
        df: Precomputed tide prediction DataFrame from prepare_tide_prediction_frame().
        config: Location configuration.
        t: Time to estimate tide state for, defaults to current local time.

    Returns:
        Estimated tide state for the closest available minute at or before `t`,
        or None when `t` lies outside the frame's window: a prediction is
        present or absent, never carried past what was fetched.

    Raises:
        ValueError: If input datetime has timezone info or the frame contract is invalid.
    """
    if not t:
        t = config.local_now()

    if t.tzinfo is not None:
        raise ValueError("Input datetime must be naive")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Tide prediction DataFrame must use a DatetimeIndex")
    if df.index.tz is not None:
        raise ValueError("Tide prediction DataFrame should use naive datetimes")

    if not frame_covers_time(df, t):
        return None

    row = get_row_at_time(df, t)
    timestamp = row.name
    if not isinstance(timestamp, datetime.datetime):
        raise ValueError("Tide prediction row index must contain datetimes")

    height_pct = row["height_pct"]

    return TideState(
        timestamp=timestamp,
        estimated_height=float(row["prediction"]),
        units="ft",
        trend=TideTrend(row["trend"]),
        height_pct=None if pd.isna(height_pct) else float(height_pct),
    )


def prepare_current_prediction_frame(currents_data: pd.DataFrame) -> pd.DataFrame:
    """Precompute derived current prediction columns for fast point-in-time lookup."""
    df = currents_data.copy()
    _require_naive_datetime_index(df, "Current prediction")

    # Convert raw velocity to magnitude and direction
    df["v"] = df["velocity"]
    df["magnitude"] = df["v"].abs()
    velocities = df["v"].to_numpy(dtype=float)
    magnitudes = np.abs(velocities)
    index = cast(pd.DatetimeIndex, df.index)

    # Add a slope column to track if current is strengthening or weakening
    df["raw_slope"] = df["v"].diff()

    # Create a directionally correct slope column
    conditions = [
        (df["v"] > 0),  # flooding
        (df["v"] < 0),  # ebbing
    ]
    choices = [
        df["raw_slope"],  # for flooding, use raw slope
        -df["raw_slope"],  # for ebbing, negate the slope
    ]
    df["slope"] = np.select(conditions, choices, default=0)

    # Mark direction as flood or ebb
    conditions = [
        (df["v"] > 0),  # flooding
        (df["v"] < 0),  # ebbing
    ]
    choices = [CurrentDirection.FLOODING.value, CurrentDirection.EBBING.value]
    df["direction"] = np.select(conditions, choices, default="")

    direction_values = df["direction"].to_numpy(dtype=str)
    local_mag_pct = np.zeros(len(df), dtype=float)
    segment_ids = np.full(len(df), np.nan)
    segment_phases = np.full(len(df), None, dtype=object)
    nat_ns = np.datetime64("NaT", "ns")
    segment_peak_times = np.full(len(df), nat_ns, dtype="datetime64[ns]")
    segment_peak_magnitudes = np.full(len(df), np.nan)
    segment_start_slack_times = np.full(len(df), nat_ns, dtype="datetime64[ns]")
    segment_start_slack_magnitudes = np.full(len(df), np.nan)
    segment_end_slack_times = np.full(len(df), nat_ns, dtype="datetime64[ns]")
    segment_end_slack_magnitudes = np.full(len(df), np.nan)

    def interpolated_slack_time(
        left_position: int,
        right_position: int,
    ) -> datetime.datetime | None:
        left_time = df.index[left_position]
        right_time = df.index[right_position]
        if not isinstance(left_time, datetime.datetime) or not isinstance(
            right_time, datetime.datetime
        ):
            return None

        left_velocity = float(df.iloc[left_position]["v"])
        right_velocity = float(df.iloc[right_position]["v"])
        velocity_delta = right_velocity - left_velocity
        # A NaN velocity is a missing prediction, so there is no crossing to
        # interpolate across it.
        if np.isnan(velocity_delta) or velocity_delta == 0:
            return None

        zero_fraction = -left_velocity / velocity_delta
        if zero_fraction < 0 or zero_fraction > 1:
            return None

        return left_time + (right_time - left_time) * zero_fraction

    def slack_boundary_before(position: int) -> tuple[datetime.datetime, float] | None:
        if position == 0:
            return None

        # Use an explicit slack row when the prediction curve provides one.
        # Otherwise store an interpolated zero-crossing as the semantic slack
        # boundary for this segment.
        previous_time = df.index[position - 1]
        if magnitudes[position - 1] < SLACK_MAGNITUDE_THRESHOLD_KNOTS:
            return previous_time, float(magnitudes[position - 1])  # type: ignore[return-value]

        slack_time = interpolated_slack_time(position - 1, position)
        return (slack_time, 0.0) if slack_time is not None else None

    def slack_boundary_after(position: int) -> tuple[datetime.datetime, float] | None:
        if position >= len(df) - 1:
            return None

        # Mirror slack_boundary_before: prefer real slack rows, and fall back to
        # zero-crossing interpolation when adjacent non-slack rows change sign.
        next_time = df.index[position + 1]
        if magnitudes[position + 1] < SLACK_MAGNITUDE_THRESHOLD_KNOTS:
            return next_time, float(magnitudes[position + 1])  # type: ignore[return-value]

        slack_time = interpolated_slack_time(position, position + 1)
        return (slack_time, 0.0) if slack_time is not None else None

    non_slack = (magnitudes >= SLACK_MAGNITUDE_THRESHOLD_KNOTS) & (
        direction_values != ""
    )
    previous_non_slack = np.concatenate(([False], non_slack[:-1]))
    previous_directions = np.concatenate(([""], direction_values[:-1]))
    segment_starts = non_slack & (
        ~previous_non_slack | (direction_values != previous_directions)
    )
    segment_marker = np.cumsum(segment_starts)
    segment_lookup = np.where(non_slack, segment_marker, 0)

    for segment_id in range(1, int(segment_marker.max()) + 1):
        positions = np.flatnonzero(segment_lookup == segment_id)
        if len(positions) == 0:
            continue

        active_direction = direction_values[positions[0]]
        peak_position = positions[int(magnitudes[positions].argmax())]
        peak_time = index[peak_position]
        peak_magnitude = float(magnitudes[peak_position])

        start_position = positions[0]
        end_position = positions[-1]
        start_slack = slack_boundary_before(start_position)
        end_slack = slack_boundary_after(end_position)

        segment_ids[positions] = segment_id
        segment_phases[positions] = (
            CurrentPhase.FLOOD.value
            if active_direction == CurrentDirection.FLOODING.value
            else CurrentPhase.EBB.value
        )
        segment_peak_times[positions] = np.datetime64(peak_time, "ns")
        segment_peak_magnitudes[positions] = peak_magnitude
        if peak_magnitude > 0:
            local_mag_pct[positions] = np.minimum(
                magnitudes[positions] / peak_magnitude, 1.0
            )

        if start_slack is not None:
            slack_time, slack_magnitude = start_slack
            segment_start_slack_times[positions] = np.datetime64(slack_time, "ns")
            segment_start_slack_magnitudes[positions] = slack_magnitude
        if end_slack is not None:
            slack_time, slack_magnitude = end_slack
            segment_end_slack_times[positions] = np.datetime64(slack_time, "ns")
            segment_end_slack_magnitudes[positions] = slack_magnitude

    df["local_mag_pct"] = local_mag_pct
    df["segment_id"] = segment_ids
    df["segment_phase"] = segment_phases
    df["segment_peak_time"] = segment_peak_times
    df["segment_peak_magnitude"] = segment_peak_magnitudes
    df["segment_start_slack_time"] = segment_start_slack_times
    df["segment_start_slack_magnitude"] = segment_start_slack_magnitudes
    df["segment_end_slack_time"] = segment_end_slack_times
    df["segment_end_slack_magnitude"] = segment_end_slack_magnitudes
    return df


def _next_non_slack_direction(
    df: pd.DataFrame,
    t: datetime.datetime,
) -> CurrentDirection | None:
    """Find the next predicted flood/ebb direction above the slack threshold."""
    future = df[(df.index > t) & (df["magnitude"] >= SLACK_MAGNITUDE_THRESHOLD_KNOTS)]
    if future.empty:
        return None

    direction = future.iloc[0]["direction"]
    if direction == CurrentDirection.FLOODING.value:
        return CurrentDirection.FLOODING
    if direction == CurrentDirection.EBBING.value:
        return CurrentDirection.EBBING
    return None


def _phase_for_current(
    df: pd.DataFrame,
    row_time: datetime.datetime,
    magnitude: float,
    direction_str: str,
) -> CurrentPhase:
    """Return the compact current phase for a prediction row.

    Below the slack threshold the phase looks ahead to the next non-slack
    direction, whatever the sign of the row's own small velocity. At or above
    the threshold the velocity is non-zero, so the row's direction is set.
    The caller has already excluded a row whose velocity is NaN, which has no
    magnitude to compare and no direction.
    """
    if magnitude < SLACK_MAGNITUDE_THRESHOLD_KNOTS:
        next_direction = _next_non_slack_direction(df, row_time)
        match next_direction:
            case CurrentDirection.FLOODING:
                return CurrentPhase.SLACK_BEFORE_FLOOD
            case CurrentDirection.EBBING:
                return CurrentPhase.SLACK_BEFORE_EBB
            case None:
                return CurrentPhase.SLACK
            case _:
                assert_never(next_direction)

    direction = CurrentDirection(direction_str)
    match direction:
        case CurrentDirection.FLOODING:
            return CurrentPhase.FLOOD
        case CurrentDirection.EBBING:
            return CurrentPhase.EBB
        case _:
            assert_never(direction)


def _strength_for_current(
    phase: CurrentPhase,
    magnitude_pct: float,
) -> CurrentStrength | None:
    """Return the display strength bucket for a non-slack tidal current."""
    if phase in {
        CurrentPhase.SLACK_BEFORE_FLOOD,
        CurrentPhase.SLACK_BEFORE_EBB,
        CurrentPhase.SLACK,
    }:
        return None
    if pd.isna(magnitude_pct):
        return None
    if magnitude_pct < LIGHT_CURRENT_MAX_PCT:
        return CurrentStrength.LIGHT
    if magnitude_pct < MODERATE_CURRENT_MAX_PCT:
        return CurrentStrength.MODERATE
    return CurrentStrength.STRONG


def _trend_for_current(
    phase: CurrentPhase,
    slope: float,
) -> CurrentTrend | None:
    """Return the display trend for a non-slack tidal current."""
    if phase in {
        CurrentPhase.SLACK_BEFORE_FLOOD,
        CurrentPhase.SLACK_BEFORE_EBB,
        CurrentPhase.SLACK,
    }:
        return None
    if slope > 0:
        return CurrentTrend.BUILDING
    if slope < 0:
        return CurrentTrend.EASING
    return CurrentTrend.STEADY


def _state_description_for_current(
    phase: CurrentPhase,
    strength: CurrentStrength | None,
    trend: CurrentTrend | None,
) -> str:
    """Return a compact phrase for user-facing current state text."""
    match phase:
        case CurrentPhase.SLACK_BEFORE_FLOOD:
            return "slack before flood"
        case CurrentPhase.SLACK_BEFORE_EBB:
            return "slack before ebb"
        case CurrentPhase.SLACK:
            return "slack"
        case CurrentPhase.FLOOD | CurrentPhase.EBB:
            base = phase.value
            if strength is not None:
                base = f"{strength.value} {base}"
            if trend is None:
                return base
            return f"{base} and {trend.value}"
        case _:
            assert_never(phase)


def _datetime_or_none(value: Any) -> datetime.datetime | None:
    """Convert a pandas/numpy datetime scalar to a Python datetime."""
    if value is None or pd.isna(value):
        return None

    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        return None
    return timestamp.to_pydatetime()


def _float_or_none(value: Any) -> float | None:
    """Convert a pandas/numpy numeric scalar to float when finite."""
    if value is None or pd.isna(value):
        return None

    result = float(value)
    return result if np.isfinite(result) else None


def _current_range_from_segment_context(
    *,
    phase: CurrentPhase,
    trend: CurrentTrend | None,
    segment_peak_time: Any,
    segment_peak_magnitude: Any,
    segment_phase: Any,
    segment_start_slack_time: Any,
    segment_start_slack_magnitude: Any,
    segment_end_slack_time: Any,
    segment_end_slack_magnitude: Any,
) -> CurrentRange | None:
    """Build current range metadata from precomputed segment columns."""
    if phase in {
        CurrentPhase.SLACK_BEFORE_FLOOD,
        CurrentPhase.SLACK_BEFORE_EBB,
        CurrentPhase.SLACK,
    }:
        return None

    peak_time = _datetime_or_none(segment_peak_time)
    peak_magnitude = _float_or_none(segment_peak_magnitude)
    if peak_time is None or peak_magnitude is None:
        return None

    try:
        peak_phase = CurrentPhase(str(segment_phase))
    except ValueError:
        return None
    if peak_phase not in {CurrentPhase.FLOOD, CurrentPhase.EBB}:
        return None

    start_slack = (
        _datetime_or_none(segment_start_slack_time),
        _float_or_none(segment_start_slack_magnitude),
    )
    end_slack = (
        _datetime_or_none(segment_end_slack_time),
        _float_or_none(segment_end_slack_magnitude),
    )
    if trend == CurrentTrend.EASING:
        slack_time, slack_magnitude = end_slack
    else:
        slack_time, slack_magnitude = start_slack
        if trend == CurrentTrend.STEADY and (
            slack_time is None or slack_magnitude is None
        ):
            slack_time, slack_magnitude = end_slack

    if slack_time is None or slack_magnitude is None:
        return None

    return CurrentRange(
        slack=CurrentRangePoint(
            timestamp=slack_time,
            magnitude=slack_magnitude,
            phase=None,
        ),
        peak=CurrentRangePoint(
            timestamp=peak_time,
            magnitude=peak_magnitude,
            phase=peak_phase,
        ),
    )


# =============================================================================
# Query functions
# =============================================================================


def get_current_temperature(
    feeds_dict: Mapping[feeds.FeedName, FeedData | None],
    config: config_lib.LocationConfig,
) -> TemperatureReading:
    """Get the most recent water temperature reading.

    Retrieves the latest reading from the configured temperature source,
    skipping trailing rows with no temperature. The temperature is rounded to
    1 decimal place for consistency.

    Args:
        feeds_dict: Mapping from feed names to served feeds
        config: Location configuration, for the timezone the reading's age is
            measured through

    Returns:
        A TemperatureReading object containing:
            - timestamp: datetime of when the reading was taken
            - temperature: float representing the water temperature in degrees Fahrenheit
            - freshness: how current the reading is, and its age in seconds

    Raises:
        DataUnavailableError: If no temperature data is available, no row holds
            a temperature, or the feed is not configured
    """
    # Get live temperature data from the feed
    live_temps_data = get_feed_data(feeds_dict, FEED_LIVE_TEMPS)

    # Get the latest temperature reading
    latest_row = get_latest_row(live_temps_data, "water_temp")
    time = latest_row.name
    temp = latest_row["water_temp"]

    # Round temperature to 1 decimal place to avoid excessive precision
    rounded_temp = round(temp, 1)  # type: ignore[call-overload]

    return TemperatureReading(
        timestamp=time,  # type: ignore[arg-type]
        temperature=rounded_temp,
        freshness=observation_freshness(time, config),  # type: ignore[arg-type]
    )


def get_tide_info_at_time(
    feeds_dict: Mapping[feeds.FeedName, FeedData | None],
    config: config_lib.LocationConfig,
    t: datetime.datetime | None = None,
) -> TideInfo | None:
    """Get the previous tide and upcoming tides relative to a target time.

    Retrieves the most recent tide at or before the target time and the next
    two tides strictly after it, so a tide at exactly the target time is the
    last tide and never also the next one. All times are naive datetimes in
    the location's timezone.

    Args:
        feeds_dict: Mapping from feed names to served feeds
        config: Location configuration
        t: Target local time, defaults to current local time

    Returns:
        A TideInfo object containing:
            - past: List of TideEntry objects with the most recent tide information
            - next: List of TideEntry objects with the next two upcoming tides

        None when the requested time lies outside the served frame's window,
        first through last predicted tide: a prediction is present or absent,
        never carried past what was fetched.

    Raises:
        DataUnavailableError: If tide data feed is missing or not properly configured
    """
    # Get tides data from the feed
    tides_data = get_feed_data(feeds_dict, FEED_TIDES)

    if t is None:
        t = config.local_now()
    if t.tzinfo is not None:
        raise ValueError("Input datetime must be naive")

    # Convert the target local time to pandas Timestamp for slicing.
    now_ts = pd.Timestamp(t)

    # Ensure DataFrame has no timezone info for consistent comparison
    _require_naive_datetime_index(tides_data, "Tide")

    if not frame_covers_time(tides_data, t):
        return None

    # Extract past and future tide data. A tide at exactly the target time is
    # the last tide only, so the next tides are strictly after it.
    past_tides_df = tides_data[:now_ts].tail(1)
    next_tides_df = tides_data[tides_data.index > now_ts].head(2)

    # Convert DataFrames to dictionaries for processing
    past_tide_dicts = past_tides_df.reset_index().to_dict(orient="records")
    next_tide_dicts = next_tides_df.reset_index().to_dict(orient="records")

    # Convert DataFrame records to TideEntry objects using the helper function
    past_tides = [
        record_to_tide_entry(cast(dict[str, Any], record)) for record in past_tide_dicts
    ]
    next_tides = [
        record_to_tide_entry(cast(dict[str, Any], record)) for record in next_tide_dicts
    ]

    return TideInfo(past=past_tides, next=next_tides)


def get_chart_info(
    feeds_dict: Mapping[feeds.FeedName, FeedData | None],
    config: config_lib.LocationConfig,
    t: datetime.datetime | None = None,
) -> LegacyChartInfo | None:
    """Generate chart information based on tide data for the specified time.

    Calculates the time since the last tide event and generates appropriate
    chart information including filenames and titles. This supports the legacy
    chart display system.

    Args:
        feeds_dict: Mapping from feed names to served feeds
        config: Location configuration
        t: The time to generate chart info for, defaults to current time in location's timezone

    Returns:
        A LegacyChartInfo object containing:
            - hours_since_last_tide: Number of hours since last tide
            - last_tide_type: Type of last tide ("high" or "low")
            - chart_filename: Filename for the chart image
            - map_title: Formatted title for the map display

        None when the requested time lies outside the served tide frame's
        window, since the chart describes a tide prediction.

    Raises:
        DataUnavailableError: If tide data is not available
    """
    if not t:
        t = config.local_now()

    # Get tides data from the feed
    tides_data = get_feed_data(feeds_dict, FEED_TIDES)

    if not frame_covers_time(tides_data, t):
        return None

    # Get the row closest to the specified time
    row = get_row_at_time(tides_data, t)
    tide_type = TideCategory(row["type"])

    # Get the timestamp from the row
    row_time = row.name

    offset = t - row_time  # type: ignore[operator]
    offset_hrs = offset.total_seconds() / (60 * 60)
    # Charts 0-5 exist per tide type. From 5.5 hours on, the next tide is nearer
    # than a sixth hour, so the opposite type's chart 0 is shown; below that
    # the hour rounds half up, which never reaches 6 (Python's round() is
    # half-to-even).
    if offset_hrs >= 5.5:
        chart_num = 0
        INVERT = {
            TideCategory.HIGH: TideCategory.LOW,
            TideCategory.LOW: TideCategory.HIGH,
        }
        chart_type = INVERT[tide_type].value
    else:
        chart_num = int(offset_hrs + 0.5)
        chart_type = tide_type.value

    legacy_map_title = f"{chart_type.capitalize()} Water at New York"
    if chart_num:
        suffix = "s" if chart_num > 1 else ""
        legacy_map_title = f"{chart_num} Hour{suffix} after " + legacy_map_title
    filename = f"{chart_type}+{chart_num}.png"

    return LegacyChartInfo(
        hours_since_last_tide=offset_hrs,
        last_tide_type=tide_type,
        chart_filename=filename,
        map_title=legacy_map_title,
    )


def get_current_flow_info(
    feeds_dict: Mapping[feeds.FeedName, FeedData | None],
    config: config_lib.LocationConfig,
) -> ObservedCurrent:
    """Get the latest observed current information.

    Retrieves the most recent current observation from the configured current
    source, skipping trailing rows with no velocity. This returns actual
    observed data, not predictions.

    Args:
        feeds_dict: Mapping from feed names to served feeds
        config: Location configuration, for the timezone the observation's age
            is measured through

    Returns:
        An ObservedCurrent with the timestamp, magnitude, and freshness of
        the most recent current observation

    Raises:
        DataUnavailableError: If current data is not available, not properly
            loaded, or no row holds a velocity
    """
    # Get currents data from the feed
    currents_data = get_feed_data(feeds_dict, FEED_CURRENTS)

    # Get the latest current reading
    latest_reading = get_latest_row(currents_data, "velocity")
    latest_timestamp = latest_reading.name  # Timestamp is in the index

    return ObservedCurrent(
        timestamp=latest_timestamp,  # type: ignore[arg-type]
        magnitude=latest_reading["velocity"],  # type: ignore[arg-type]
        freshness=observation_freshness(latest_timestamp, config),  # type: ignore[arg-type]
    )


def predict_flow_from_precomputed_frame(
    df: pd.DataFrame,
    config: config_lib.LocationConfig,
    t: datetime.datetime | None = None,
) -> PredictedCurrent | None:
    """Predict tidal current conditions for a specific time.

    Uses a precomputed current prediction frame from
    prepare_current_prediction_frame() to determine the state, direction, and
    magnitude of the tidal current at the specified time.

    NOTE: This method is currently specific to TIDAL current systems.
    River current predictions will require a separate implementation.

    Args:
        df: Precomputed current prediction DataFrame
        config: Location configuration
        t: Time to predict current for, defaults to current time in location's timezone.
           Must be a naive datetime in the location's timezone.

    Returns:
        A PredictedCurrent containing:
            - phase: Compact phase (flood, ebb, slack_before_flood, slack_before_ebb, or slack),
              from which the direction is derived (see `direction_for_phase`)
            - magnitude: Magnitude of current in knots
            - magnitude_pct: Relative magnitude percentage (0.0-1.0) compared to the
              peak in the current continuous flood or ebb segment
            - state_description: Display-ready current state phrase
            - range: Optional slack-to-peak context for the active current segment

        None when `t` lies outside the frame's window, first through last
        predicted instant, or its row has no velocity (NaN): a prediction is
        present or absent, never carried past what was fetched nor invented
        where the source has none.

    Raises:
        DataUnavailableError: If the frame's row index is not a datetime.
        ValueError: If input datetime has timezone info.
    """
    if not t:
        t = config.local_now()

    # Ensure we're using a naive datetime for DataFrame slicing
    if t.tzinfo is not None:
        raise ValueError("Input datetime must be naive")
    _require_naive_datetime_index(df, "Current prediction")

    if not frame_covers_time(df, t):
        return None

    # Fetch only the scalar columns needed for the public response. The
    # precomputed frame also carries segment metadata for range labels, and
    # materializing a full mixed-type pandas row on every request is measurably
    # slower.
    row_time = df.index.asof(t)
    # Inside the window there is always a row at or before `t`; this guards the
    # frame's contract, not the request.
    if pd.isna(row_time) or not isinstance(row_time, datetime.datetime):
        raise DataUnavailableError(
            "Current prediction row index must contain datetimes"
        )

    magnitude = float(df.at[row_time, "magnitude"])
    if np.isnan(magnitude):
        # No velocity at this instant (a multi-station mean over stations all
        # missing it, say): there is no prediction, the same as an instant
        # outside the window, so it is absent rather than read as slack.
        return None
    local_pct = float(df.at[row_time, "local_mag_pct"])
    slope = float(df.at[row_time, "slope"])
    direction_str = str(df.at[row_time, "direction"])
    segment_peak_time = df.at[row_time, "segment_peak_time"]
    segment_peak_magnitude = df.at[row_time, "segment_peak_magnitude"]
    segment_phase = df.at[row_time, "segment_phase"]
    segment_start_slack_time = df.at[row_time, "segment_start_slack_time"]
    segment_start_slack_magnitude = df.at[row_time, "segment_start_slack_magnitude"]
    segment_end_slack_time = df.at[row_time, "segment_end_slack_time"]
    segment_end_slack_magnitude = df.at[row_time, "segment_end_slack_magnitude"]

    phase = _phase_for_current(df, row_time, magnitude, direction_str)
    strength = _strength_for_current(phase, local_pct)
    trend = _trend_for_current(phase, slope)
    state_description = _state_description_for_current(phase, strength, trend)
    current_range = _current_range_from_segment_context(
        phase=phase,
        trend=trend,
        segment_peak_time=segment_peak_time,
        segment_peak_magnitude=segment_peak_magnitude,
        segment_phase=segment_phase,
        segment_start_slack_time=segment_start_slack_time,
        segment_start_slack_magnitude=segment_start_slack_magnitude,
        segment_end_slack_time=segment_end_slack_time,
        segment_end_slack_magnitude=segment_end_slack_magnitude,
    )

    return PredictedCurrent(
        timestamp=t,
        phase=phase,
        strength=strength,
        trend=trend,
        magnitude=magnitude,
        magnitude_pct=local_pct,
        state_description=state_description,
        range=current_range,
    )


def predict_flow_at_time(
    feeds_dict: Mapping[feeds.FeedName, FeedData | None],
    config: config_lib.LocationConfig,
    t: datetime.datetime | None = None,
) -> PredictedCurrent | None:
    """Predict tidal current conditions for a specific time.

    This convenience path derives the current prediction frame on demand. Runtime
    managers should prefer prepare_current_prediction_frame() plus
    predict_flow_from_precomputed_frame() so repeated requests are cheap.

    Returns None when the requested time lies outside the served frame's window.
    """
    currents_data = get_feed_data(feeds_dict, FEED_CURRENTS)
    prediction_frame = prepare_current_prediction_frame(currents_data)
    return predict_flow_from_precomputed_frame(prediction_frame, config, t)
