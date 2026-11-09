"""API Type definitions for shallweswim.

This module contains type definitions used for API request/response handling
via Pydantic models. Internal types are defined in types.py.
"""

# Standard library imports
import datetime
from typing import Annotated, Literal

# Third-party imports
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

# Local imports
from shallweswim.types import (
    CurrentDirection,
    CurrentPhase,
    CurrentStrength,
    CurrentTrend,
    DataSourceType,
    FreshnessState,
    GoodServiceDirection,
    TideCategory,
    TideTrend,
    WebcamProvider,
)

#############################################################
# API TYPES - Used for external API request/response models  #
#############################################################

TemperatureUnit = Literal["F", "C"]
WaterMovementDetailPlotType = Literal["current_tide", "tide"]


def _reject_aware(value: datetime.datetime) -> datetime.datetime:
    if value.tzinfo is not None:
        raise ValueError(
            "must be a naive datetime: a location-local wall time carries no offset"
        )
    return value


NaiveDatetime = Annotated[datetime.datetime, AfterValidator(_reject_aware)]
"""A timezone-naive wall time (location-local, or naive UTC where documented).

Every datetime on a response carries this type except the generation's
`published_at` and `loaded_at`, which are UTC instants.
"""


class LocationInfo(BaseModel):
    """Location information for API responses."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., description="Location code (e.g., 'nyc')")
    name: str = Field(..., description="Display name of the location")
    swim_location: str = Field(..., description="Specific swimming location")


class DataFrameSummary(BaseModel):
    """Provides summary statistics for a time-series DataFrame."""

    model_config = ConfigDict(extra="forbid")

    length: int = Field(..., description="Number of rows in the DataFrame.")
    width: int = Field(..., description="Number of columns in the DataFrame.")
    column_names: list[str] = Field(..., description="List of column names.")
    index_oldest: NaiveDatetime | None = Field(
        None,
        description="Oldest timestamp in the DataFrame index (timezone-naive). None if empty/non-datetime index.",
    )
    index_newest: NaiveDatetime | None = Field(
        None,
        description="Newest timestamp in the DataFrame index (timezone-naive). None if empty/non-datetime index.",
    )
    missing_values: dict[str, int] = Field(
        ...,
        description="Dictionary mapping column names to the count of missing values.",
    )
    index_frequency: str | None = Field(
        None,
        description="Inferred frequency of the DataFrame index (e.g., 'H', 'D', 'T'). None if irregular.",
    )
    memory_usage_bytes: int = Field(
        ...,
        description="Total memory usage of the DataFrame in bytes (including index, deep=True).",
    )


class HistoricalTempStatus(BaseModel):
    """Year-level diagnostics for the historical temperature feed.

    Served history comes from the archive alone, so these report what the
    archive held on the last refresh and what that refresh's top-up capture
    fetched from the provider.
    """

    model_config = ConfigDict(extra="forbid")

    required_years: list[int] = Field(
        ...,
        description="Configured years the served historical frame covers.",
    )
    available_years: list[int] = Field(
        ..., description="Required years the archive held on the last refresh."
    )
    cached_years: list[int] = Field(
        ..., description="Years the currently served frame was built from."
    )
    missing_years: list[int] = Field(
        ...,
        description="Required years the archive lacked, which serve as gaps.",
    )
    fetched_years: list[int] = Field(
        ...,
        description="Years the last refresh's top-up capture fetched and archived.",
    )
    failed_years: dict[int, str] = Field(
        ...,
        description="Year-to-error map from the last refresh's top-up capture.",
    )


class Freshness(BaseModel):
    """How current one served observation is, decided by the server.

    Observations degrade with age, so every observation the API returns says
    how current it is and every client shows the same thing. The value and the
    observation timestamp are served unchanged in all three states: an old
    reading is still the last known reading.
    """

    model_config = ConfigDict(extra="forbid")

    state: FreshnessState = Field(
        ...,
        description=(
            "How current the observation is (Enum: FreshnessState): fresh until "
            "it is 2 hours old, stale until 24 hours, then old."
        ),
    )
    age_seconds: int = Field(
        ...,
        description=(
            "Age of the observation in seconds, measured from the observation's "
            "own timestamp rather than from the fetch."
        ),
    )


class TemperatureInfo(BaseModel):
    """Water temperature information for API responses."""

    model_config = ConfigDict(extra="forbid")

    timestamp: NaiveDatetime = Field(
        ...,
        description="Timestamp of the reading in the location's local timezone",
    )
    water_temp_f: float = Field(
        ..., description="Water temperature in degrees Fahrenheit"
    )
    water_temp_c: float = Field(..., description="Water temperature in degrees Celsius")
    station_name: str | None = Field(
        None, description="Human-readable name of the temperature station"
    )
    freshness: Freshness = Field(
        ..., description="How current this observed reading is"
    )


class TideEntry(BaseModel):
    """Individual tide information for API responses."""

    model_config = ConfigDict(extra="forbid")

    time: NaiveDatetime = Field(
        ...,
        description="Timestamp of the tide event in the location's local timezone",
    )
    type: TideCategory = Field(..., description="Type of tide (Enum: TideCategory)")
    prediction: float = Field(..., description="Height of tide in feet")


class TideState(BaseModel):
    """Point-in-time estimated tide state for API responses."""

    model_config = ConfigDict(extra="forbid")

    timestamp: NaiveDatetime = Field(
        ...,
        description="Timestamp of the tide-state estimate in the location's local timezone",
    )
    estimated_height: float = Field(
        ...,
        description=(
            "Estimated tide height in feet, derived from the available tide "
            "prediction curve"
        ),
    )
    units: str = Field("ft", description="Tide height units")
    trend: TideTrend = Field(..., description="Estimated tide trend at the timestamp")
    height_pct: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "Estimated normalized tide height from 0.0 to 1.0 between the "
            "surrounding low/high tide range; null when unavailable"
        ),
    )


class TideInfo(BaseModel):
    """Collection of tide information for API responses."""

    model_config = ConfigDict(extra="forbid")

    past: list[TideEntry] = Field(..., description="Recently occurred tides")
    next: list[TideEntry] = Field(..., description="Upcoming tides")
    state: TideState | None = Field(
        None,
        description=(
            "Point-in-time estimated tide state, null when the derived tide "
            "curve is unavailable"
        ),
    )


class CurrentRangePoint(BaseModel):
    """A contextual point in a current-speed range."""

    model_config = ConfigDict(extra="forbid")

    timestamp: NaiveDatetime = Field(
        ...,
        description="Timestamp of this current range point in the location's local timezone",
    )
    magnitude: float = Field(..., description="Current speed at this point in knots")
    units: str = Field("kt", description="Current speed units")
    phase: CurrentPhase | None = Field(
        None,
        description="Current phase for this point when applicable; null for slack.",
    )


class CurrentRange(BaseModel):
    """Contextual slack-to-peak current range for API responses."""

    model_config = ConfigDict(extra="forbid")

    slack: CurrentRangePoint = Field(
        ...,
        description="Relevant slack boundary for the current segment and trend.",
    )
    peak: CurrentRangePoint = Field(
        ...,
        description="Peak current point for the current continuous flood or ebb segment.",
    )


class CurrentInfo(BaseModel):
    """Current prediction/observation information for API responses."""

    model_config = ConfigDict(extra="forbid")

    timestamp: NaiveDatetime = Field(
        ...,
        description="Timestamp of the prediction or observation in the location's local timezone",
    )
    direction: CurrentDirection | None = Field(
        None,
        description="Direction of current (Enum: CurrentDirection, null if non-tidal)",
    )
    phase: CurrentPhase | None = Field(
        None,
        description=(
            "Compact current phase for displays. Tidal prediction values are "
            "flood, ebb, slack_before_flood, slack_before_ebb, or slack. Slack "
            "phases are assigned when absolute current magnitude is below 0.2 knots; "
            "slack_before_* indicates the next non-slack direction predicted by the curve."
        ),
    )
    strength: CurrentStrength | None = Field(
        None,
        description=(
            "Cycle-relative current strength for non-slack tidal predictions "
            "(light, moderate, or strong). Null for slack or non-tidal currents."
        ),
    )
    trend: CurrentTrend | None = Field(
        None,
        description=(
            "Current trend for non-slack tidal predictions "
            "(building, easing, or steady). Null for slack or non-tidal currents."
        ),
    )
    magnitude: float = Field(..., description="Current strength in knots")
    magnitude_pct: float | None = Field(
        None,
        description=(
            "Relative current strength (0.0-1.0, null if non-tidal), normalized "
            "against the peak within the current continuous flood or ebb segment "
            "in the available prediction curve."
        ),
    )
    state_description: str | None = Field(
        None,
        description=(
            "Display-ready current state phrase, such as 'strong ebb and building' "
            "or 'slack before flood' (null if non-tidal)."
        ),
    )
    range: CurrentRange | None = Field(
        None,
        description=(
            "Contextual slack-to-peak range for prediction-backed current displays; "
            "null for observations, non-tidal currents, slack-only data, or "
            "incomplete segment context."
        ),
    )
    source_type: DataSourceType = Field(
        ...,
        description="Indicates if data is prediction or observation (Enum: DataSourceType)",
    )
    freshness: Freshness | None = Field(
        None,
        description=(
            "How current this reading is, for observed currents. Null for "
            "predictions, which are present or absent rather than fresh, stale, "
            "or old."
        ),
    )


class LegacyChartInfo(BaseModel):
    """Information about legacy tide charts for API responses."""

    model_config = ConfigDict(extra="forbid")

    hours_since_last_tide: float = Field(
        ..., description="Hours since the last tide event"
    )
    last_tide_type: TideCategory = Field(
        ..., description="Type of last tide (Enum: TideCategory)"
    )
    chart_filename: str = Field(..., description="Filename of the legacy chart")
    map_title: str = Field(..., description="Title for the legacy map")


class NavigationInfo(BaseModel):
    """Time navigation metadata for current prediction responses."""

    model_config = ConfigDict(extra="forbid")

    shift: int = Field(..., description="Resolved minute shift from current time")
    next_hour: int = Field(
        ...,
        description=(
            "Minute shift for the next-hour control. Legacy Jinja navigation "
            "compatibility; removal candidate once the React planner owns time controls."
        ),
        deprecated=True,
    )
    prev_hour: int = Field(
        ...,
        description=(
            "Minute shift for the previous-hour control. Legacy Jinja navigation "
            "compatibility; removal candidate once the React planner owns time controls."
        ),
        deprecated=True,
    )
    current_api_url: str = Field(
        ...,
        description=(
            "Base currents API URL. Legacy hypermedia convenience; removal "
            "candidate because the React app can derive this from the location code."
        ),
        deprecated=True,
    )
    plot_url: str = Field(..., description="Matching tide/current plot URL")
    at: NaiveDatetime | None = Field(
        default=None,
        description="Location-local planner timestamp when the request used at",
    )


class FeedStatus(BaseModel):
    """Represents the status of a single data feed."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Class name of the Feed")
    location: str = Field(..., description="Location code associated with the feed")
    fetch_timestamp: NaiveDatetime | None = Field(
        None, description="Timestamp of the last successful data fetch (naive UTC)"
    )
    next_fetch_after: NaiveDatetime | None = Field(
        None,
        description=(
            "Timestamp of the next scheduled refresh or retry attempt (naive UTC)"
        ),
    )
    age_seconds: float | None = Field(
        None, description="Data age in seconds at the time of status check"
    )
    seconds_until_next_fetch: float | None = Field(
        None, description="Seconds until the next scheduled refresh or retry attempt"
    )
    consecutive_failures: int = Field(
        ...,
        description=(
            "Consecutive failed fetch attempts since the last successful update; "
            "resets to zero on success"
        ),
    )
    is_expired: bool = Field(
        ...,
        description=(
            "Whether the feed is due for a scheduled refresh or retry attempt"
        ),
    )
    expiration_seconds: float | None = Field(
        None, description="Configured expiration time in seconds for the feed"
    )
    is_healthy: bool = Field(
        ..., description="Whether the data is recent enough to be considered healthy"
    )
    data_summary: DataFrameSummary | None = Field(
        None, description="Summary statistics of the feed's DataFrame, if available"
    )
    error: str | None = Field(
        None, description="Last error message encountered by the feed, if any"
    )
    historical_temp_status: HistoricalTempStatus | None = Field(
        None,
        description=(
            "Year-level diagnostics for HistoricalTempsFeed. Null for other feeds."
        ),
    )


class LocationStatus(BaseModel):
    """Represents the status of all feeds for a specific location."""

    feeds: dict[str, FeedStatus] = Field(
        ..., description="Dictionary mapping feed names to their FeedStatus objects."
    )
    generation_id: str | None = Field(
        None,
        description=(
            "Identifier of the published generation this instance serves. "
            "Null while no generation is loaded."
        ),
    )
    published_at: datetime.datetime | None = Field(
        None, description="When the served generation was published (UTC)."
    )
    loaded_at: datetime.datetime | None = Field(
        None, description="When this instance loaded the served generation (UTC)."
    )


class LocationSummary(BaseModel):
    """Summary information for a swimming location."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., description="3-letter location code")
    name: str = Field(..., description="City or region name")
    swim_location: str = Field(..., description="Specific swimming spot name")
    latitude: float = Field(..., description="Latitude in decimal degrees")
    longitude: float = Field(..., description="Longitude in decimal degrees")
    has_data: bool = Field(..., description="Whether the location can serve data")


class AppFeatureFlags(BaseModel):
    """Presentation feature flags for a location in the React app."""

    model_config = ConfigDict(extra="forbid")

    temperature: bool = Field(..., description="Whether to show temperature UI")
    tides: bool = Field(..., description="Whether to show tide UI")
    currents: bool = Field(..., description="Whether to show current UI")
    water_movement_planning: bool = Field(
        ..., description="Whether to show water movement planner controls"
    )
    water_movement_detail: bool = Field(
        ..., description="Whether to show water movement detail controls"
    )
    water_movement_detail_plot_type: WaterMovementDetailPlotType | None = Field(
        None,
        description=(
            "Detail plot endpoint type to use when water movement detail is enabled"
        ),
    )
    webcam: bool = Field(..., description="Whether to show webcam UI")
    transit: bool = Field(..., description="Whether to show transit UI")
    windy: bool = Field(..., description="Whether to show Windy forecast UI")


class AppSourceCitations(BaseModel):
    """Trusted HTML source citations for a location."""

    model_config = ConfigDict(extra="forbid")

    temperature: str | None = Field(
        None,
        description="Trusted HTML citation when live and historical temperature data share a source",
    )
    live_temperature: str | None = Field(
        None, description="Trusted HTML citation for live temperature data"
    )
    historical_temperature: str | None = Field(
        None, description="Trusted HTML citation for historical temperature data"
    )
    location_info: str | None = Field(
        None, description="Trusted HTML citation for local swimming location info"
    )
    tides: str | None = Field(None, description="Trusted HTML citation for tide data")
    currents: str | None = Field(
        None, description="Trusted HTML citation for current data"
    )


class AppTemperaturePlotConfig(BaseModel):
    """Temperature plot capabilities for frontend rendering."""

    model_config = ConfigDict(extra="forbid")

    live: bool = Field(..., description="Whether the live temperature plot is enabled")
    historic: bool = Field(
        ..., description="Whether historical temperature plots are enabled"
    )


class AppLocationMetadata(BaseModel):
    """Presentation metadata for a swimming location."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., description="3-letter location code")
    name: str = Field(..., description="City or region name")
    nav_label: str = Field(..., description="Short label for location navigation")
    swim_location: str = Field(..., description="Specific swimming spot name")
    swim_location_link: str = Field(..., description="URL for the swimming spot")
    description: str = Field(..., description="Description of the swimming location")
    latitude: float = Field(..., description="Latitude in decimal degrees")
    longitude: float = Field(..., description="Longitude in decimal degrees")
    timezone: str = Field(..., description="IANA timezone name")
    default_temperature_unit: TemperatureUnit = Field(
        ..., description="Default temperature unit for this location's display"
    )
    temperature_note: str | None = Field(
        None,
        description="Optional short note about local temperature source context.",
    )
    temperature_source_at_swim_location: bool = Field(
        ...,
        description=(
            "Whether the temperature source should be treated as measuring the "
            "swim location directly for presentation caveats."
        ),
    )
    water_movement_note: str | None = Field(
        None,
        description=(
            "Optional short note about local tide or current prediction context."
        ),
    )
    features: AppFeatureFlags = Field(..., description="Enabled presentation features")
    temperature_plots: AppTemperaturePlotConfig = Field(
        ..., description="Enabled temperature plot capabilities"
    )
    citations: AppSourceCitations = Field(
        ..., description="Trusted HTML citations for configured data sources"
    )


class AppPresentationLink(BaseModel):
    """Presentation link metadata for the frontend."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., description="User-facing link label")
    url: str = Field(..., description="Link URL")
    description: str | None = Field(
        None, description="Optional presentation text associated with the link"
    )


class TransitRouteConfig(BaseModel):
    """Transit route metadata for frontend status cards."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., description="User-facing route label")
    goodservice_route_id: str = Field(..., description="GoodService route ID")
    goodservice_direction: GoodServiceDirection = Field(
        ..., description="GoodService direction key to show for this route"
    )
    icon_url: str | None = Field(None, description="Optional route icon URL")


class AppWebcamConfig(BaseModel):
    """Provider-aware webcam configuration for frontend rendering."""

    model_config = ConfigDict(extra="forbid")

    provider: WebcamProvider = Field(..., description="Webcam provider/rendering type")
    label: str = Field(..., description="User-facing webcam label")
    embed_url: str | None = Field(
        None, description="Embeddable iframe or provider URL when available"
    )
    script_url: str | None = Field(
        None, description="Provider script URL for legacy script-based embeds"
    )
    watch_url: str | None = Field(
        None, description="External watch page URL when available"
    )
    channel_id: str | None = Field(
        None, description="YouTube channel ID for YouTube live webcams"
    )
    note: str | None = Field(None, description="Short location-specific webcam note")
    source: AppPresentationLink | None = Field(
        None, description="Primary webcam source or citation link"
    )
    alternative: AppPresentationLink | None = Field(
        None, description="Alternative webcam link"
    )


class AppWindyConfig(BaseModel):
    """Windy iframe configuration exposed to the frontend."""

    model_config = ConfigDict(extra="forbid")

    overlay: Literal["waves", "wind"] = Field(..., description="Windy overlay token")
    product: Literal["ecmwfWaves", "ecmwf"] = Field(
        ..., description="Windy product token"
    )
    level: Literal["surface"] = Field(..., description="Windy level token")
    zoom: int = Field(..., description="Initial Windy map zoom level")
    metric_wind: Literal["default", "kt", "mph", "m/s", "km/h", "bft"] = Field(
        ..., description="Windy wind unit token"
    )
    metric_temp: Literal["default", "°F", "°C"] = Field(
        ..., description="Windy temperature unit token"
    )


class AppExternalIntegrations(BaseModel):
    """External presentation integrations used by the React app."""

    model_config = ConfigDict(extra="forbid")

    webcam: AppWebcamConfig | None = Field(
        None, description="Provider-aware webcam configuration"
    )
    transit_routes: list[TransitRouteConfig] = Field(
        default_factory=list, description="Transit routes to show for a location"
    )
    transit_source: AppPresentationLink | None = Field(
        None, description="Transit source or citation link"
    )
    resources: list[AppPresentationLink] = Field(
        default_factory=list,
        description="Ordered resources supplementing the primary location guide",
    )
    windy: AppWindyConfig | None = Field(
        None, description="Windy forecast iframe configuration"
    )


class AppBootstrapLocation(BaseModel):
    """Complete frontend bootstrap data for one location."""

    model_config = ConfigDict(extra="forbid")

    metadata: AppLocationMetadata
    integrations: AppExternalIntegrations


class AppBootstrapResponse(BaseModel):
    """Frontend bootstrap payload for app presentation configuration."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(..., description="Full application name")
    short_name: str = Field(..., description="Short application name")
    default_location_code: str = Field(..., description="Default location code")
    location_order: list[str] = Field(..., description="Ordered location codes")
    source_code_link: AppPresentationLink = Field(
        ..., description="Project source code link"
    )
    locations: dict[str, AppBootstrapLocation] = Field(
        ..., description="Per-location frontend bootstrap metadata"
    )


#############################################################
# API RESPONSE MODELS - Complete response objects            #
#############################################################


class CurrentsResponse(BaseModel):
    """Complete response for currents API endpoint."""

    model_config = ConfigDict(extra="forbid")

    location: LocationInfo
    timestamp: NaiveDatetime = Field(
        ...,
        description="Timestamp of the prediction in the location's local timezone",
    )
    current: CurrentInfo | None = Field(
        None,
        description=(
            "Current prediction at the requested time, null when that time lies "
            "outside the window the served prediction frame holds"
        ),
    )
    legacy_chart: LegacyChartInfo | None = Field(
        default=None,
        description="Legacy chart info (only for locations with chart assets)",
    )
    current_chart_filename: str | None = Field(
        default=None,
        description="Filename of the current chart image (only for locations with chart assets)",
    )
    navigation: NavigationInfo = Field(
        ..., description="Navigation parameters for time shifting"
    )


class LocationConditions(BaseModel):
    """Complete response for location conditions endpoint.

    Fields are conditionally included based on the location's configuration:
    - temperature: Only included if the location has a temperature source with live_enabled=True
    - tides: Only included if the location has a tide source
    - current: Only included if the location has a current source

    A prediction-backed condition is additionally null when the requested time
    lies outside the window the served prediction frame holds. Observations
    carry a `freshness` instead: they are always served, however old.
    """

    model_config = ConfigDict(extra="forbid")

    location: LocationInfo
    temperature: TemperatureInfo | None = Field(
        None, description="Water temperature information (if available)"
    )
    tides: TideInfo | None = Field(
        None,
        description=(
            "Tide information, null when the location has no tide source or the "
            "requested time lies outside the window the served predictions hold"
        ),
    )
    current: CurrentInfo | None = Field(
        None,
        description=(
            "Current information, null when the location has no current source "
            "or a requested prediction time lies outside the window the served "
            "predictions hold"
        ),
    )
