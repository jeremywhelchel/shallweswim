"""Shared utilities."""

# Standard library imports
import dataclasses
import datetime
from typing import cast

# Third-party imports
import numpy as np
import pandas as pd
import pytz

# Local application imports
from shallweswim import api_types

# Time shift limits for current predictions (in minutes)
MAX_SHIFT_LIMIT = 1440  # 24 hours forward
MIN_SHIFT_LIMIT = -1440  # 24 hours backward


@dataclasses.dataclass(frozen=True)
class EffectiveTimeQuery:
    """Resolved effective time for shift-aware endpoints."""

    timestamp: datetime.datetime
    shift_minutes: int
    at: str | None = None


def utc_now() -> datetime.datetime:
    """Returns the current time in UTC as a naive datetime (without timezone information).

    Clients return frames indexed by timezone-aware UTC instants, and feeds
    derive the naive location-local index they publish for serving. This clock
    is separate from both: it is a naive UTC wall clock used for feed scheduling
    and retrieval times.
    """
    # Get timezone-aware UTC time, then strip the timezone to make it naive
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)


def local_to_utc(
    timestamp: datetime.datetime, timezone: datetime.tzinfo
) -> datetime.datetime:
    """Convert a naive location-local datetime to the naive UTC clock.

    Feeds publish a naive location-local index, so an observation's age is only
    correct when the local instant is resolved through the location's timezone:
    subtracting naive local datetimes would be off by an hour across a
    daylight-saving change. Ambiguous local instants, the repeated hour of a
    fall-back, resolve to the standard-time reading; the resulting hour of
    slack is immaterial to an age measured in hours.

    Args:
        timestamp: Naive datetime in the location's timezone.
        timezone: The location's timezone.

    Returns:
        The same instant as a naive UTC datetime, comparable to `utc_now()`.

    Raises:
        ValueError: If the input datetime carries timezone information.
    """
    if timestamp.tzinfo is not None:
        raise ValueError("Input datetime must be naive")

    localize = getattr(timezone, "localize", None)
    if callable(localize):
        aware = localize(timestamp)
    else:
        aware = timestamp.replace(tzinfo=timezone)
    return aware.astimezone(datetime.UTC).replace(tzinfo=None)


def clamp_shift(shift_minutes: int) -> int:
    """Clamp a relative time shift to the supported prediction window.

    Args:
        shift_minutes: Requested shift in minutes from the current time.

    Returns:
        The shift limited to `MIN_SHIFT_LIMIT` through `MAX_SHIFT_LIMIT`.
    """
    return max(MIN_SHIFT_LIMIT, min(shift_minutes, MAX_SHIFT_LIMIT))


def effective_time(
    timezone: datetime.tzinfo,
    shift_minutes: int = 0,
    now_utc: datetime.datetime | None = None,
) -> datetime.datetime:
    """Calculate the effective time with an optional shift, in the specified timezone.

    The shift counts real minutes: it is added to the UTC instant before the
    conversion to local time, so a shift across a daylight-saving change lands
    on the instant that many minutes away rather than an hour off. The shift is
    applied as given; `effective_time_query` clamps it first.

    Args:
        timezone: Timezone to convert the time to (required)
        shift_minutes: Number of minutes to shift from current time
        now_utc: Optional aware UTC base time, primarily for tests

    Returns:
        Naive datetime with the shift applied, in the specified timezone with tzinfo removed
    """
    if now_utc is None:
        now_utc = datetime.datetime.now(datetime.UTC)

    shifted = now_utc + datetime.timedelta(minutes=shift_minutes)
    return shifted.astimezone(timezone).replace(tzinfo=None)


def resolve_local_time(
    target: datetime.datetime, timezone: datetime.tzinfo
) -> datetime.datetime:
    """Resolve a naive location-local wall time to the instant it names.

    A repeated fall-back wall time resolves to its first, daylight occurrence,
    matching `to_serving_index`: the served frames hold that fold, and the
    planner cannot avoid producing one.

    Args:
        target: Naive wall time in the location's timezone.
        timezone: The location's timezone.

    Returns:
        The aware instant in UTC.

    Raises:
        ValueError: If the wall time is skipped by a spring-forward.
    """
    localize = getattr(timezone, "localize", None)
    if callable(localize):
        try:
            target_aware = localize(target, is_dst=None)
        except pytz.exceptions.AmbiguousTimeError:
            target_aware = localize(target, is_dst=True)
        except pytz.exceptions.NonExistentTimeError as e:
            # A skipped spring-forward wall time names no instant.
            raise ValueError("at must be a valid location-local timestamp") from e
    else:
        # Fixed-offset fallback is primarily for tests. Production locations
        # use pytz timezones so DST gaps and repeated hours are resolved above.
        target_aware = target.replace(tzinfo=timezone)
    return target_aware.astimezone(datetime.UTC)


def effective_time_query(
    timezone: datetime.tzinfo,
    *,
    shift_minutes: int = 0,
    at: str | None = None,
    now_utc: datetime.datetime | None = None,
) -> EffectiveTimeQuery:
    """Resolve either a location-local ``at`` timestamp or a relative minute shift.

    ``at`` is the canonical query parameter for planner-style URLs because it
    names the target moment directly. ``shift_minutes`` remains supported for
    existing callers and simple relative controls. When both are provided,
    ``at`` wins.

    Both resolve the naive local timestamp through `resolve_local_time`, so a
    repeated fall-back wall time names its first, daylight-time occurrence, as
    the serving index does, and the reported shift is the real minutes to that
    instant. A shift whose instant falls in the second pass through the
    repeated hour is therefore reported an hour shorter, exactly as an ``at``
    naming the same wall time. A skipped spring-forward wall time in ``at``
    names no instant and is rejected.

    Args:
        timezone: Location timezone for the returned naive local timestamp.
        shift_minutes: Relative shift in minutes from current time.
        at: Location-local ISO-8601 timestamp without timezone offset.
        now_utc: Optional aware UTC base time, primarily for tests.

    Returns:
        EffectiveTimeQuery with a naive local timestamp and equivalent shift
        in real minutes; a requested shift is clamped to the window first.

    Raises:
        ValueError: If ``at`` is invalid, includes timezone information, names
            a skipped local time, or falls outside the supported prediction
            window.
    """
    if now_utc is None:
        now_utc = datetime.datetime.now(datetime.UTC)
    elif now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    else:
        now_utc = now_utc.astimezone(datetime.UTC)

    if at is None:
        target = effective_time(
            timezone, shift_minutes=clamp_shift(shift_minutes), now_utc=now_utc
        )
        target_utc = resolve_local_time(target, timezone)
        return EffectiveTimeQuery(
            timestamp=target,
            shift_minutes=round((target_utc - now_utc).total_seconds() / 60),
            at=None,
        )

    try:
        target = datetime.datetime.fromisoformat(at.strip())
    except ValueError as e:
        raise ValueError("at must be a location-local ISO-8601 timestamp") from e

    if target.tzinfo is not None or target.utcoffset() is not None:
        raise ValueError("at must not include a timezone offset")

    target_utc = resolve_local_time(target, timezone)
    resolved_shift = round((target_utc - now_utc).total_seconds() / 60)
    if not MIN_SHIFT_LIMIT <= resolved_shift <= MAX_SHIFT_LIMIT:
        raise ValueError("at must be within 24 hours of the current time")

    return EffectiveTimeQuery(
        timestamp=target,
        shift_minutes=resolved_shift,
        at=target.isoformat(),
    )


def f_to_c(temp: float) -> float:
    """Convert Fahrenheit temp to Celsius."""
    return (5.0 / 9.0) * (temp - 32)


def c_to_f(temp: float) -> float:
    """Convert Celsius temp to Fahrenheit."""
    return (9.0 / 5.0) * temp + 32


def fps_to_knots(speed_fps: float) -> float:
    """Convert speed from feet per second (fps) to knots."""
    # 1 knot = 1.68781 feet per second
    return speed_fps / 1.68781


def pivot_year(df: pd.DataFrame) -> pd.DataFrame:
    """Move year dimension to columns."""
    # Access year from DatetimeIndex in a way compatible with pandas 2.x
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex")
    datetime_index = pd.DatetimeIndex(df.index)
    df = df.assign(year=datetime_index.to_series().dt.year)
    df.index = pd.to_datetime(
        # Use 2020-indexing because it's a leap year
        datetime_index.to_series().dt.strftime("2020-%m-%d %H:%M:%S")
    )
    result = df.set_index("year", append=True).unstack("year")
    return cast(pd.DataFrame, result)


def latest_time_value(df: pd.DataFrame | pd.Series) -> datetime.datetime:
    """Extract the timestamp of the most recent data point from a DataFrame or Series.

    Args:
        df: DataFrame or Series with DatetimeIndex

    Returns:
        Timezone-naive datetime object of the last index value

    Raises:
        ValueError: If the index contains timezone information
        TypeError: If the index is not a DatetimeIndex
    """
    # Check if the index is a DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Index must be a DatetimeIndex")

    # Get the last timestamp directly from the index
    # Use cast to tell the type checker to treat it as a datetime
    ts = df.index[-1]  # pandas.Timestamp
    dt = cast(datetime.datetime, ts)  # tell Pyright "treat this as datetime"

    # Assert that the datetime is already naive
    if dt.tzinfo is not None:
        raise ValueError("Index contains timezone info; expected naive datetime")
    return dt


def summarize_dataframe(df: pd.DataFrame | None) -> api_types.DataFrameSummary:
    """Generates a summary object for a given pandas DataFrame.

    Args:
        df: The pandas DataFrame to summarize. Can be None.

    Returns:
        A DataFrameSummary object containing statistics about the DataFrame.
    """
    if df is None or df.empty:
        return api_types.DataFrameSummary(
            length=0,
            index_frequency=None,
            width=0,
            column_names=[],
            index_oldest=None,
            index_newest=None,
            missing_values={},
            memory_usage_bytes=0,
        )

    length = len(df)
    width = len(df.columns)
    column_names = df.columns.tolist()

    # Infer index frequency
    index_frequency: str | None = None
    if isinstance(df.index, pd.DatetimeIndex) and not df.index.empty:
        # Opt into pandas' offset return type; read the string form from it.
        with pd.option_context("future.infer_freq_returns_offset", True):
            inferred = pd.infer_freq(df.index)
        index_frequency = inferred.freqstr if inferred is not None else None

    # Calculate missing values (convert Series result to dict)
    missing_values = df.isnull().sum().astype(int).to_dict()

    # Get index min/max, checking if index is DatetimeIndex
    index_oldest: datetime.datetime | None = None
    index_newest: datetime.datetime | None = None
    if isinstance(df.index, pd.DatetimeIndex) and not df.index.empty:
        # Get min and max timestamps from the index
        min_ts = df.index.min()
        max_ts = df.index.max()

        # Use cast to tell the type checker to treat pandas Timestamps as datetime objects
        # Handle NaT (Not a Time) values by checking if they're valid
        # pd.NaT is treated as False in boolean context
        index_oldest = cast(datetime.datetime, min_ts) if min_ts is not pd.NaT else None
        index_newest = cast(datetime.datetime, max_ts) if max_ts is not pd.NaT else None

    # Calculate memory usage (deep=True for accurate object dtype size)
    memory_usage_bytes = int(df.memory_usage(deep=True).sum())

    return api_types.DataFrameSummary(
        length=length,
        index_frequency=index_frequency,
        width=width,
        column_names=column_names,
        index_oldest=index_oldest,
        index_newest=index_newest,
        missing_values=missing_values,
        memory_usage_bytes=memory_usage_bytes,
    )


# Magnitude bins for current chart selection
MAGNITUDE_BINS = [0, 10, 30, 45, 55, 70, 90, 100]


def bin_magnitude(magnitude_pct: float) -> int:
    """Convert a magnitude percentage to a binned value.

    Maps a magnitude percentage (0.0-1.0) to one of the predefined bin values
    in MAGNITUDE_BINS to determine which current chart to display.

    Args:
        magnitude_pct: Magnitude as a percentage (0.0-1.0)

    Returns:
        The bin value (integer from MAGNITUDE_BINS)

    Raises:
        ValueError: If magnitude_pct is outside the valid range
    """
    if magnitude_pct < 0 or magnitude_pct > 1.0:
        raise ValueError(f"magnitude_pct must be between 0.0 and 1.0: {magnitude_pct}")
    i = np.digitize([magnitude_pct * 100], MAGNITUDE_BINS, right=True)[0]
    return int(MAGNITUDE_BINS[i])


def get_current_chart_filename(
    ef: str, magnitude_bin: int, location_code: str = "nyc"
) -> str:
    """Generate a filename for a current chart.

    Args:
        ef: Current direction (CurrentDirection.FLOODING.value or CurrentDirection.EBBING.value)
        magnitude_bin: Binned magnitude value (from bin_magnitude)
        location_code: The 3-letter location code (e.g., 'nyc')

    Returns:
        Path to the PNG file for the specified current conditions
    """
    # Make sure the path starts with /static/ to be properly accessible from any route
    plot_filename = (
        f"/static/plots/{location_code}/current_chart_{ef}_{magnitude_bin}.png"
    )
    return plot_filename
