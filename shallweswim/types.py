"""Internal Type definitions for shallweswim.

This module contains type definitions used for internal data processing and storage.
API-related types are defined in api_types.py.
"""

# Standard library imports
import datetime
import enum
from dataclasses import dataclass
from typing import assert_never

#############################################################
# INTERNAL TYPES - Used for internal data processing         #
#############################################################


class CurrentDirection(enum.Enum):
    FLOODING = "flooding"
    EBBING = "ebbing"


class CurrentPhase(enum.Enum):
    """Compact current phase for API consumers and displays."""

    FLOOD = "flood"
    EBB = "ebb"
    SLACK_BEFORE_FLOOD = "slack_before_flood"
    SLACK_BEFORE_EBB = "slack_before_ebb"
    SLACK = "slack"


class CurrentStrength(enum.Enum):
    """Cycle-relative current strength for displays."""

    LIGHT = "light"
    MODERATE = "moderate"
    STRONG = "strong"


class CurrentTrend(enum.Enum):
    """Whether the current is building or easing."""

    BUILDING = "building"
    EASING = "easing"
    STEADY = "steady"


class TideCategory(enum.Enum):
    LOW = "low"
    HIGH = "high"


class TideTrend(enum.Enum):
    """Whether the tide height is rising or falling."""

    RISING = "rising"
    FALLING = "falling"
    STEADY = "steady"


class CurrentSystemType(enum.Enum):
    """Type of current system (reversing tidal or unidirectional river)."""

    TIDAL = "tidal"
    RIVER = "river"


class DataSourceType(enum.Enum):
    """Indicates whether data is based on a prediction or an observation."""

    PREDICTION = "prediction"
    OBSERVATION = "observation"


class FreshnessState(enum.Enum):
    """How current an observation is, as served to every client.

    See "Freshness of what is served" in DATA_PIPELINE.md: the thresholds are
    `OBSERVATION_FRESH_FOR` and `OBSERVATION_STALE_FOR` in `core/feeds.py`.
    """

    FRESH = "fresh"
    STALE = "stale"
    OLD = "old"


class WebcamProvider(enum.Enum):
    """Supported frontend webcam provider/rendering types."""

    YOUTUBE_LIVE = "youtube_live"
    IFRAME = "iframe"
    EARTHCAM_EMBED = "earthcam_embed"
    EXTERNAL_LINK = "external_link"


class GoodServiceDirection(enum.Enum):
    """GoodService transit direction keys used by route status payloads."""

    NORTH = "north"
    SOUTH = "south"


# Derive list for Pandera compatibility
TIDE_TYPE_CATEGORIES = [member.value for member in TideCategory]


@dataclass
class Freshness:
    """How current one observation is, decided once by the server.

    The age is measured from the observation's own timestamp, not from the
    fetch, so a source that keeps answering with the same last reading ages
    like one that stopped answering.
    """

    state: FreshnessState
    age_seconds: int  # Age of the observation at the time it was served


@dataclass
class TemperatureReading:
    """Structured information about a water temperature reading."""

    timestamp: (
        datetime.datetime
    )  # Time of the reading (timezone-naive, in location's local timezone)
    temperature: float  # Water temperature in degrees Fahrenheit
    freshness: Freshness  # How current the reading is


@dataclass
class TideEntry:
    """Information about a single tide event (internal representation)."""

    time: (
        datetime.datetime
    )  # Time of the tide (timezone-aware, in location's local timezone)
    type: TideCategory  # TideCategory.LOW or TideCategory.HIGH
    prediction: float  # Height of the tide in feet
    # Additional fields from the NOAA API can be added as needed


@dataclass
class TideState:
    """Point-in-time estimated tide state."""

    timestamp: datetime.datetime
    estimated_height: float
    trend: TideTrend
    units: str = "ft"
    height_pct: float | None = None


@dataclass
class TideInfo:
    """Structured information about past and upcoming tide events."""

    past: list[TideEntry]  # The most recent tide
    next: list[TideEntry]  # The next two upcoming tides


@dataclass
class CurrentRangePoint:
    """A contextual point in a current-speed range."""

    timestamp: datetime.datetime
    magnitude: float
    units: str = "kt"
    phase: CurrentPhase | None = None


@dataclass
class CurrentRange:
    """Contextual slack-to-peak range for a current prediction."""

    slack: CurrentRangePoint
    peak: CurrentRangePoint


def direction_for_phase(phase: CurrentPhase) -> CurrentDirection | None:
    """Return the tidal direction a predicted current phase implies.

    This is the one place a prediction's direction is decided, so direction
    and phase cannot disagree: a flood or the slack before one is flooding, an
    ebb or the slack before one is ebbing, and a slack whose next direction is
    unknown has no direction.
    """
    match phase:
        case CurrentPhase.FLOOD | CurrentPhase.SLACK_BEFORE_FLOOD:
            return CurrentDirection.FLOODING
        case CurrentPhase.EBB | CurrentPhase.SLACK_BEFORE_EBB:
            return CurrentDirection.EBBING
        case CurrentPhase.SLACK:
            return None
        case _:
            assert_never(phase)


@dataclass(frozen=True)
class PredictedCurrent:
    """A tidal current predicted from the station's prediction curve.

    Direction is not stored: it is derived from `phase` by
    `direction_for_phase`, so the two can never contradict each other.
    """

    # Naive location-local datetime the prediction is for.
    timestamp: datetime.datetime

    # Absolute speed of the current in knots
    magnitude: float

    # Compact phase for displays (e.g., flood, ebb, slack_before_flood)
    phase: CurrentPhase

    # Cycle-relative strength and trend; None for slack phases
    strength: CurrentStrength | None

    trend: CurrentTrend | None

    # Speed relative to the peak of the current flood or ebb segment (0.0-1.0)
    magnitude_pct: float

    # Display-ready phrase such as "strong ebb and building"
    state_description: str

    # Slack-to-peak context; None for slack phases or incomplete segment context
    range: CurrentRange | None

    @property
    def direction(self) -> CurrentDirection | None:
        """Tidal direction implied by `phase`."""
        return direction_for_phase(self.phase)


@dataclass(frozen=True)
class ObservedCurrent:
    """The latest observed current reading from a station.

    Observations carry no direction, phase, or cycle context: the reading is
    a speed plus how current it is, as served for unidirectional (river)
    sources.
    """

    # Naive location-local datetime the observation was recorded.
    timestamp: datetime.datetime

    # Speed of the current in knots
    magnitude: float

    # How current the observation is
    freshness: Freshness


# A current condition is either a prediction or an observation; readers
# dispatch with an exhaustive match ending in assert_never.
type CurrentInfo = PredictedCurrent | ObservedCurrent


@dataclass
class LegacyChartInfo:
    """Structured information about a tide chart (internal)."""

    hours_since_last_tide: float
    last_tide_type: TideCategory
    chart_filename: str
    map_title: str
