"""Application configuration.

This module defines the configuration for all supported swimming locations,
including geographic coordinates, NOAA CO-OPS station IDs, and descriptive information.

The configuration system is built around the LocationConfig class, which stores all
relevant information about swimming locations. The most important elements include:

1. Location identification: 3-letter code, name, and description
2. Geographic coordinates: latitude and longitude for weather services
3. NOAA CO-OPS Data Sources: Station IDs for fetching tides, temperature, and currents data
4. Timezone: For correct time-based display of conditions

The configuration uses specialized Pydantic models (TempFeedConfig/CoopsTempFeedConfig, CoopsTideFeedConfig, CoopsCurrentsFeedConfig)
to define data sources for each type of measurement, providing more flexibility and abstraction.

Configurations for all supported locations are stored internally and can be
accessed via the Get() function using the location's 3-letter code.
"""

# Standard library imports
import abc
import datetime
from types import MappingProxyType
from typing import Annotated, Literal, TypedDict

# Third-party imports
import pytz
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

# Local imports
from shallweswim import types, util

EXTERNAL_LINK_HTML_ATTRS = 'target="_blank" rel="noopener noreferrer"'


class SourceCitation(BaseModel, frozen=True):
    """Rendered source citation with a stable identity for de-duplication."""

    model_config = ConfigDict(extra="forbid")

    key: Annotated[
        str,
        Field(
            description="Stable source identity used to de-duplicate equivalent citations"
        ),
    ]
    html: Annotated[str, Field(description="Rendered HTML citation snippet")]


class SourceCitationRow(BaseModel, frozen=True):
    """Presentation-ready source citation row."""

    model_config = ConfigDict(extra="forbid")

    label: Annotated[str, Field(description="User-facing citation label")]
    html: Annotated[str, Field(description="Rendered HTML citation snippet")]


class HistoricTempPlotPolicyConfig(BaseModel, frozen=True):
    """Optional source-specific historical temperature plot overrides."""

    model_config = ConfigDict(extra="forbid")

    max_gap: Annotated[
        datetime.timedelta | None,
        Field(description="Maximum missing-data gap to interpolate in plots."),
    ] = None
    smoothing_window_rows: Annotated[
        int | None,
        Field(ge=1, description="Rolling mean window size, in plot rows."),
    ] = None
    smoothing_min_periods: Annotated[
        int | None,
        Field(ge=1, description="Minimum non-null points required for smoothing."),
    ] = None
    artifact_window: Annotated[
        datetime.timedelta | None,
        Field(description="Window for raw spike artifact detection."),
    ] = None
    max_spike_residual_f: Annotated[
        float | None,
        Field(gt=0, description="Maximum raw spike residual before suppression."),
    ] = None
    max_cross_year_residual_f: Annotated[
        float | None,
        Field(gt=0, description="Maximum cross-year residual before suppression."),
    ] = None
    volatility_window: Annotated[
        datetime.timedelta | None,
        Field(description="Window for smoothed volatility artifact detection."),
    ] = None
    max_smoothed_range_f: Annotated[
        float | None,
        Field(gt=0, description="Maximum smoothed range before suppression."),
    ] = None
    min_segment: Annotated[
        datetime.timedelta | None,
        Field(description="Minimum visible plot segment duration."),
    ] = None


def temperature_source_citation_rows(
    live_citation: SourceCitation | None,
    historic_citation: SourceCitation | None,
) -> list[SourceCitationRow]:
    """Build de-duplicated temperature citation rows."""
    if live_citation and historic_citation:
        if live_citation.key == historic_citation.key:
            return [SourceCitationRow(label="Temperature", html=live_citation.html)]
        return [
            SourceCitationRow(
                label="Live temperature",
                html=f"Live temperature: {live_citation.html}",
            ),
            SourceCitationRow(
                label="Historical temperature",
                html=f"Historical temperature: {historic_citation.html}",
            ),
        ]

    if live_citation:
        return [
            SourceCitationRow(
                label="Live temperature",
                html=f"Live temperature: {live_citation.html}",
            )
        ]
    if historic_citation:
        return [
            SourceCitationRow(
                label="Historical temperature",
                html=f"Historical temperature: {historic_citation.html}",
            )
        ]
    return []


class BaseFeedConfig(BaseModel, abc.ABC, frozen=True):
    """Base configuration for any data source (temperature, tide, current)."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[
        str | None,
        Field(
            description="Human-readable name of the data source (e.g., station name, site name)"
        ),
    ] = None

    display_note: Annotated[
        str | None,
        Field(
            description=(
                "Optional short note shown near condition values that use this source."
            ),
        ),
    ] = None

    outliers: Annotated[
        list[str],
        Field(
            description="List of timestamps (YYYY-MM-DD HH:MM:SS format) with potentially erroneous data to flag or remove"
        ),
    ] = []

    @property
    @abc.abstractmethod
    def citation(self) -> str:
        """Return an HTML snippet with source citation information."""
        pass

    @property
    @abc.abstractmethod
    def citation_key(self) -> str:
        """Return a stable source identity for citation de-duplication.

        Unlike :attr:`citation`, this must be a stable, non-HTML key (e.g.
        ``"coops:temperature:8518750"``) so that equivalent sources de-duplicate
        correctly regardless of how the rendered citation text changes.
        """
        pass

    @property
    def source_citation(self) -> SourceCitation:
        """Return the rendered citation and stable identity together."""
        return SourceCitation(key=self.citation_key, html=self.citation)


class TempFeedConfig(BaseFeedConfig, abc.ABC, frozen=True):
    """Base configuration for temperature data source.

    Abstract base class for all temperature data sources.
    """

    model_config = ConfigDict(extra="forbid")

    live_enabled: Annotated[
        bool,
        Field(
            description="Whether to enable live temperature data fetching for this source"
        ),
    ] = True

    historic_enabled: Annotated[
        bool,
        Field(
            description="Whether to enable historical temperature data fetching for this source"
        ),
    ] = True

    start_year: Annotated[
        int | None,
        Field(description="Starting year for historical temperature data."),
    ] = None

    end_year: Annotated[
        int | None,
        Field(
            description="Ending year for historical temperature data. If not provided, defaults to current year."
        ),
    ] = None

    historic_plot_policy: Annotated[
        HistoricTempPlotPolicyConfig,
        Field(description="Optional historical temperature plot tuning overrides."),
    ] = Field(default_factory=HistoricTempPlotPolicyConfig)

    @property
    @abc.abstractmethod
    def citation(self) -> str:
        """Return an HTML snippet with source citation information.

        This property should be implemented by all subclasses to provide
        appropriate citation information for the data source. The returned
        string should be a valid HTML snippet that can be included in a webpage.

        Returns:
            HTML string with citation information
        """
        pass


class _SharedTempSources(TypedDict):
    live_temp_source: TempFeedConfig
    historic_temp_source: TempFeedConfig


def _shared_temp_sources(source: TempFeedConfig) -> _SharedTempSources:
    """Use one immutable temperature source for live and historical feeds."""
    return {
        "live_temp_source": source,
        "historic_temp_source": source,
    }


class CoopsTempFeedConfig(TempFeedConfig, frozen=True):
    """NOAA CO-OPS specific temperature data source configuration.

    Defines the NOAA CO-OPS station for fetching water/air temperature data.
    """

    model_config = ConfigDict(extra="forbid")

    station: Annotated[
        int,
        Field(
            ge=1000000,
            le=9999999,
            description="NOAA temperature station ID (7 digits) for fetching water/air temperature (e.g., 8518750 for NYC Battery)",
        ),
    ]

    @property
    def citation(self) -> str:
        """Return an HTML snippet with NOAA CO-OPS citation information.

        Returns:
            HTML string with citation information for NOAA CO-OPS data
        """
        station_url = (
            f"https://tidesandcurrents.noaa.gov/stationhome.html?id={self.station}"
        )
        return f'Water temperature data provided by <a href="{station_url}" {EXTERNAL_LINK_HTML_ATTRS}>NOAA CO-OPS Station {self.station}</a> ({self.name or "Unknown"})'

    @property
    def citation_key(self) -> str:
        """Return a stable NOAA CO-OPS temperature station identity."""
        return f"coops:temperature:{self.station}"


class TideFeedConfig(BaseFeedConfig, abc.ABC, frozen=True):
    """Base configuration for tide prediction data sources."""

    model_config = ConfigDict(extra="forbid")

    @property
    @abc.abstractmethod
    def source_type(self) -> types.DataSourceType:
        """Return the type of tide source."""
        pass


class CoopsTideFeedConfig(TideFeedConfig, frozen=True):
    """Configuration for NOAA CO-OPS tide predictions.

    Defines the NOAA CO-OPS station for fetching tide predictions.
    """

    model_config = ConfigDict(extra="forbid")

    station: Annotated[
        int,
        Field(
            ge=1000000,
            le=9999999,
            description="NOAA tide station ID (7 digits) for fetching tide predictions (e.g., 8517741 for Coney Island)",
        ),
    ]

    @property
    def source_type(self) -> types.DataSourceType:
        """NOAA CO-OPS tide feeds provide predictions."""
        return types.DataSourceType.PREDICTION

    @property
    def citation(self) -> str:
        """Return an HTML snippet with NOAA CO-OPS tide citation information.

        Returns:
            HTML string with citation information for NOAA CO-OPS tide data
        """
        station_url = (
            f"https://tidesandcurrents.noaa.gov/stationhome.html?id={self.station}"
        )
        return f'Tide data provided by <a href="{station_url}" {EXTERNAL_LINK_HTML_ATTRS}>NOAA CO-OPS Station {self.station}</a> ({self.name or "Unknown"})'

    @property
    def citation_key(self) -> str:
        """Return a stable NOAA CO-OPS tide station identity."""
        return f"coops:tide:{self.station}"


class MarineInstituteTideFeedConfig(TideFeedConfig, frozen=True):
    """Configuration for Marine Institute Ireland tide predictions."""

    model_config = ConfigDict(extra="forbid")

    station_id: Annotated[
        str,
        Field(
            min_length=1,
            description="Marine Institute tide prediction station ID.",
        ),
    ]
    height_offset_m: Annotated[
        float,
        Field(
            description=(
                "Offset added to source metre heights before conversion to feet."
            ),
        ),
    ] = 0.0

    @property
    def source_type(self) -> types.DataSourceType:
        """Marine Institute tide feeds provide predictions."""
        return types.DataSourceType.PREDICTION

    @property
    def citation(self) -> str:
        """Return an HTML snippet with Marine Institute tide citation information."""
        station_url = (
            "https://erddap.marine.ie/erddap/tabledap/IMI_TidePrediction_HighLow.html"
        )
        return (
            f'Tide predictions provided by <a href="{station_url}" '
            f"{EXTERNAL_LINK_HTML_ATTRS}>Marine Institute Ireland</a>"
            f" ({self.name or self.station_id})"
        )

    @property
    def citation_key(self) -> str:
        """Return a stable Marine Institute tide station identity."""
        return f"marine-institute:tide:{self.station_id}"


class LocalHarmonicTideFeedConfig(TideFeedConfig, frozen=True):
    """Configuration for local harmonic tide predictions.

    Local harmonic tide models are derived offline from observed gauge history
    and stored as compact JSON model files. Runtime feeds generate short-window
    predictions locally instead of calling an external tide service.
    """

    model_config = ConfigDict(extra="forbid")

    model_path: Annotated[
        str,
        Field(
            min_length=1,
            description="Package-relative or absolute path to a harmonic tide model JSON file.",
        ),
    ]
    source_url: Annotated[
        str,
        Field(description="Canonical source URL for attribution."),
    ]
    attribution: Annotated[
        str,
        Field(description="Human-readable attribution text."),
    ]

    @property
    def source_type(self) -> types.DataSourceType:
        """Local harmonic tide feeds provide predictions."""
        return types.DataSourceType.PREDICTION

    @property
    def citation(self) -> str:
        """Return an HTML snippet with local harmonic tide model attribution."""
        return (
            f'Tide timing model derived from <a href="{self.source_url}" '
            f"{EXTERNAL_LINK_HTML_ATTRS}>{self.attribution}</a>"
        )

    @property
    def citation_key(self) -> str:
        """Return a stable local harmonic tide model identity."""
        return f"local-harmonic:tide:{self.model_path}"


class CurrentsFeedConfig(BaseFeedConfig, abc.ABC, frozen=True):
    """Base configuration for currents data sources.

    Abstract base class for all currents data sources.
    """

    model_config = ConfigDict(extra="forbid")

    system_type: Annotated[
        types.CurrentSystemType,
        Field(
            description="Type of current system (tidal with reversals or unidirectional river)"
        ),
    ] = types.CurrentSystemType.TIDAL

    has_static_charts: Annotated[
        bool,
        Field(
            description="Whether this location has pre-generated static chart assets for the /currents endpoint"
        ),
    ] = False

    @property
    @abc.abstractmethod
    def source_type(self) -> types.DataSourceType:
        """Return the type of data source (prediction or observation).

        Returns:
            DataSourceType indicating whether this is a prediction or observation source
        """
        pass


class CoopsCurrentsFeedConfig(CurrentsFeedConfig, frozen=True):
    """Configuration for currents data source.

    Defines the NOAA CO-OPS stations for fetching current predictions.
    """

    model_config = ConfigDict(extra="forbid")

    stations: Annotated[
        list[Annotated[str, Field(min_length=1)]],
        Field(
            description="Current stations for water current speed and direction (strings like 'ACT3876', unlike temp/tide stations)"
        ),
    ]

    @property
    def source_type(self) -> types.DataSourceType:
        """Return the type of data source (prediction or observation).

        Returns:
            DataSourceType.PREDICTION as NOAA CO-OPS provides predictions
        """
        return types.DataSourceType.PREDICTION

    @property
    def citation(self) -> str:
        """Return an HTML snippet with NOAA CO-OPS currents citation information.

        Returns:
            HTML string with citation information for NOAA CO-OPS currents data
        """
        if len(self.stations) == 1:
            station_id = self.stations[0]
            station_url = f"https://prod.tidesandcurrents.noaa.gov/noaacurrents/predictions.html?id={station_id}_1"
            return f'Current data provided by <a href="{station_url}" {EXTERNAL_LINK_HTML_ATTRS}>NOAA CO-OPS Station {station_id}</a>'
        else:
            station_links = []
            for station_id in self.stations:
                station_url = f"https://prod.tidesandcurrents.noaa.gov/noaacurrents/predictions.html?id={station_id}_1"
                station_links.append(
                    f'<a href="{station_url}" {EXTERNAL_LINK_HTML_ATTRS}>{station_id}</a>'
                )

            return f"Current data provided by NOAA CO-OPS Stations: {', '.join(station_links)}"

    @property
    def citation_key(self) -> str:
        """Return a stable NOAA CO-OPS current station identity."""
        return f"coops:currents:{','.join(sorted(self.stations))}"


class NwisCurrentFeedConfig(CurrentsFeedConfig, frozen=True):
    """USGS NWIS specific currents data source configuration.

    Defines the USGS National Water Information System (NWIS) site for fetching
    current data (velocity, direction) from rivers, lakes, etc.
    """

    model_config = ConfigDict(extra="forbid")

    @property
    def source_type(self) -> types.DataSourceType:
        """Return the type of data source (prediction or observation).

        Returns:
            DataSourceType.OBSERVATION as USGS NWIS provides real-time observations
        """
        return types.DataSourceType.OBSERVATION

    site_no: Annotated[
        str,
        Field(
            pattern=r"^\d+$",  # Ensure site_no contains only digits
            description="USGS NWIS site identifier (e.g., '01646500' for Potomac River at DC)",
        ),
    ]

    parameter_cd: Annotated[
        Literal["00055", "72255"],
        Field(
            description="USGS parameter code the NWIS client maps to a current column: mean velocity in ft/s (00055 or 72255)",
        ),
    ]

    @property
    def citation(self) -> str:
        """Return an HTML snippet with USGS NWIS citation information.

        Returns:
            HTML string with citation information for USGS NWIS data
        """
        site_url = f"https://waterdata.usgs.gov/monitoring-location/{self.site_no}/"
        source_name = self.name or f"USGS Site {self.site_no}"
        return f'Currents data provided by <a href="{site_url}" {EXTERNAL_LINK_HTML_ATTRS}>{source_name}</a> via USGS NWIS.'

    @property
    def citation_key(self) -> str:
        """Return a stable USGS NWIS current site identity."""
        return f"nwis:currents:{self.site_no}:{self.parameter_cd}"


class NdbcTempFeedConfig(TempFeedConfig, frozen=True):
    """NDBC specific temperature data source configuration.

    Defines the NDBC buoy or station for fetching sea temperature and
    water temperature data from buoys and coastal stations.
    """

    model_config = ConfigDict(extra="forbid")

    station: Annotated[
        str,
        Field(
            min_length=4,
            max_length=5,
            description="NDBC station ID, either 5 digits (e.g., '41001' for offshore buoys) or 4 characters (e.g., 'brhc3' for C-MAN stations)",
        ),
    ]

    @property
    def citation(self) -> str:
        """Return an HTML snippet with NDBC citation information.

        Returns:
            HTML string with citation information for NDBC data
        """
        station_url = (
            f"https://www.ndbc.noaa.gov/station_page.php?station={self.station}"
        )
        return f'Water temperature data provided by <a href="{station_url}" {EXTERNAL_LINK_HTML_ATTRS}>NDBC Station {self.station}</a> ({self.name or "Unknown"})'

    @property
    def citation_key(self) -> str:
        """Return a stable NDBC station identity."""
        return f"ndbc:temperature:{self.station.lower()}"


class NwisTempFeedConfig(TempFeedConfig, frozen=True):
    """USGS NWIS specific temperature data source configuration.

    Defines the USGS National Water Information System (NWIS) site for fetching
    water temperature data from rivers, lakes, and other water bodies.
    """

    model_config = ConfigDict(extra="forbid")

    site_no: Annotated[
        str,
        Field(
            min_length=8,
            max_length=15,
            description="USGS site number (e.g., '01646500' for Potomac River at Little Falls near Washington, DC)",
        ),
    ]

    parameter_cd: Annotated[
        Literal["00010", "00011"],
        Field(
            description="USGS parameter code for water temperature: '00010' is reported in Celsius and converted by the client, '00011' is already Fahrenheit.",
        ),
    ] = "00010"

    @property
    def citation(self) -> str:
        """Return an HTML snippet with USGS NWIS citation information.

        Returns:
            HTML string with citation information for USGS NWIS data
        """
        site_url = f"https://waterdata.usgs.gov/monitoring-location/{self.site_no}/"
        return f'Water temperature data provided by <a href="{site_url}" {EXTERNAL_LINK_HTML_ATTRS}>USGS NWIS Site {self.site_no}</a> ({self.name or "Unknown"})'

    @property
    def citation_key(self) -> str:
        """Return a stable USGS NWIS temperature site identity."""
        return f"nwis:temperature:{self.site_no}:{self.parameter_cd}"


class CspfTempFeedConfig(TempFeedConfig, frozen=True):
    """CSPF Sandettie historical temperature source configuration."""

    model_config = ConfigDict(extra="forbid")

    historic_plot_policy: Annotated[
        HistoricTempPlotPolicyConfig,
        Field(description="Sparse-source historical temperature plot overrides."),
    ] = Field(
        default_factory=lambda: HistoricTempPlotPolicyConfig(
            smoothing_min_periods=3,
            min_segment=datetime.timedelta(hours=6),
        )
    )

    station_slug: Annotated[
        str,
        Field(
            description="CSPF Sandettie data slug used in page URLs.",
        ),
    ] = "sandettie-data"

    @property
    def citation(self) -> str:
        """Return an HTML snippet with CSPF/Met Office citation information."""
        source_url = f"https://cspf.co.uk/{self.station_slug}"
        return (
            f'<a href="{source_url}" {EXTERNAL_LINK_HTML_ATTRS}>CSPF Sandettie '
            "data</a> from the Met Office."
        )

    @property
    def citation_key(self) -> str:
        """Return a stable CSPF Sandettie source identity."""
        return f"cspf:temperature:{self.station_slug}"


class IrishLightsTempFeedConfig(TempFeedConfig, frozen=True):
    """Irish Lights MetOcean temperature source configuration."""

    model_config = ConfigDict(extra="forbid")

    mmsi: Annotated[
        str,
        Field(
            pattern=r"^\d+$",
            description="Irish Lights buoy MMSI identifier.",
        ),
    ]
    source_url: Annotated[
        str,
        Field(description="Human-facing Irish Lights MetOcean source URL."),
    ] = "https://www.irishlights.ie/technology-data-services/metocean-charts.aspx"
    distance_description: Annotated[
        str | None,
        Field(description="Short note describing source distance from swim location."),
    ] = None
    min_valid_temp_c: Annotated[
        float,
        Field(description="Minimum plausible water temperature in Celsius."),
    ] = 0.0
    max_valid_temp_c: Annotated[
        float,
        Field(description="Maximum plausible water temperature in Celsius."),
    ] = 25.0

    @property
    def citation(self) -> str:
        """Return an HTML snippet with Irish Lights citation information."""
        source_name = self.name or f"Irish Lights buoy {self.mmsi}"
        distance_note = (
            f", {self.distance_description}" if self.distance_description else ""
        )
        return (
            f'Water temperature data provided by <a href="{self.source_url}" '
            f"{EXTERNAL_LINK_HTML_ATTRS}>{source_name}</a>{distance_note}."
        )

    @property
    def citation_key(self) -> str:
        """Return a stable Irish Lights buoy identity."""
        return f"irish-lights:temperature:{self.mmsi}"


class PresentationLinkConfig(BaseModel, frozen=True):
    """Stable presentation link configured for the frontend app."""

    model_config = ConfigDict(extra="forbid")

    label: Annotated[str, Field(description="User-facing link label")]
    url: Annotated[str, Field(description="Link URL")]
    description: Annotated[
        str | None,
        Field(description="Optional presentation text associated with the link"),
    ] = None


class WebcamConfig(BaseModel, frozen=True):
    """Webcam presentation; the label also heads the React webcam section."""

    model_config = ConfigDict(extra="forbid")

    provider: Annotated[
        types.WebcamProvider,
        Field(description="Webcam provider/rendering type"),
    ]
    label: Annotated[str, Field(description="User-facing webcam label")] = "Webcam"
    embed_url: Annotated[
        str | None,
        Field(description="Embeddable iframe or provider URL when available"),
    ] = None
    script_url: Annotated[
        str | None,
        Field(description="Provider script URL for legacy script-based embeds"),
    ] = None
    watch_url: Annotated[
        str | None,
        Field(description="External watch page URL when available"),
    ] = None
    channel_id: Annotated[
        str | None,
        Field(description="YouTube channel ID for YouTube live webcams"),
    ] = None
    note: Annotated[
        str | None,
        Field(description="Short location-specific webcam note"),
    ] = None
    source: Annotated[
        PresentationLinkConfig | None,
        Field(description="Primary webcam source or citation link"),
    ] = None
    alternative: Annotated[
        PresentationLinkConfig | None,
        Field(description="Alternative webcam link"),
    ] = None

    @model_validator(mode="after")
    def validate_provider_fields(self) -> WebcamConfig:
        """Ensure each webcam provider has the fields needed to render it."""
        if self.provider == types.WebcamProvider.YOUTUBE_LIVE and not (
            self.channel_id and self.embed_url and self.watch_url
        ):
            raise ValueError(
                "youtube_live webcams require channel_id, embed_url, and watch_url"
            )
        if self.provider == types.WebcamProvider.IFRAME and not self.embed_url:
            raise ValueError("iframe webcams require embed_url")
        if self.provider == types.WebcamProvider.EARTHCAM_EMBED:
            if not self.embed_url:
                raise ValueError("earthcam_embed webcams require embed_url")
            if self.script_url:
                raise ValueError("earthcam_embed webcams must not use script_url")
        if self.provider == types.WebcamProvider.EXTERNAL_LINK and not self.watch_url:
            raise ValueError("external_link webcams require watch_url")
        return self


class TransitRoutePresentationConfig(BaseModel, frozen=True):
    """Transit route configured for frontend status cards."""

    model_config = ConfigDict(extra="forbid")

    label: Annotated[str, Field(description="User-facing route label")]
    goodservice_route_id: Annotated[str, Field(description="GoodService route ID")]
    goodservice_direction: Annotated[
        types.GoodServiceDirection,
        Field(description="GoodService direction key to show for this route"),
    ]
    icon_url: Annotated[
        str | None,
        Field(description="Optional route icon URL"),
    ] = None


class TransitPresentationConfig(BaseModel, frozen=True):
    """Transit provider configuration for a swimming location."""

    model_config = ConfigDict(extra="forbid")

    routes: Annotated[
        list[TransitRoutePresentationConfig],
        Field(description="Transit routes to show for a location"),
    ]
    source: Annotated[
        PresentationLinkConfig | None,
        Field(description="Transit source or citation link"),
    ] = None


class WindyForecastConfig(BaseModel, frozen=True):
    """Windy iframe configuration for a swimming location."""

    model_config = ConfigDict(extra="forbid")

    enabled: Annotated[
        bool,
        Field(description="Whether to show the Windy forecast integration"),
    ] = True
    overlay: Annotated[
        Literal["waves", "wind"],
        Field(description="Windy overlay token, such as waves or wind"),
    ] = "waves"
    product: Annotated[
        Literal["ecmwfWaves", "ecmwf"],
        Field(description="Windy product token, such as ecmwfWaves or ecmwf"),
    ] = "ecmwfWaves"
    level: Annotated[
        Literal["surface"],
        Field(description="Windy level token"),
    ] = "surface"
    zoom: Annotated[
        int,
        Field(ge=1, le=18, description="Initial Windy map zoom level"),
    ] = 11
    metric_wind: Annotated[
        Literal["default", "kt", "mph", "m/s", "km/h", "bft"],
        Field(description="Windy wind unit token"),
    ] = "default"
    metric_temp: Annotated[
        Literal["default", "°F", "°C"],
        Field(description="Windy temperature unit token"),
    ] = "°F"


class LocationPresentationConfig(BaseModel, frozen=True):
    """Presentation integrations for a swimming location."""

    model_config = ConfigDict(extra="forbid")

    temperature_source_at_swim_location: Annotated[
        bool,
        Field(
            description=(
                "Whether the temperature source should be treated as measuring "
                "the swim location directly for presentation caveats."
            ),
        ),
    ] = False
    webcam: Annotated[
        WebcamConfig | None,
        Field(description="Optional webcam integration"),
    ] = None
    transit: Annotated[
        TransitPresentationConfig | None,
        Field(description="Optional transit integration"),
    ] = None
    resources: Annotated[
        list[PresentationLinkConfig],
        Field(description="Ordered resources supplementing the primary location guide"),
    ] = Field(default_factory=list)
    windy: Annotated[
        WindyForecastConfig,
        Field(description="Windy forecast integration settings"),
    ] = Field(default_factory=WindyForecastConfig)


class LocationConfig(BaseModel, frozen=True):
    """Configuration for a swimming location.

    This model defines all the information needed to display conditions for
    a specific open water swimming location. LocationConfig objects are immutable
    (frozen=True) to prevent accidental modification after creation.

    Each location is identified by a unique 3-letter code and includes
    geographic coordinates, descriptive information, and references to
    NOAA data stations that provide tide, temperature, and current information.

    The NOAA CO-OPS station IDs are used by the CO-OPS client to fetch real-time and
    historical data about water temperature, tides, and currents. Not all locations
    have all types of data available.

    Typical usage:
        # Get a location config by its 3-letter code
        nyc_config = config.Get("nyc")

        # Access properties
        lat, lon = nyc_config.coordinates
        temp_station = nyc_config.temp_station  # For NOAA API calls
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    code: Annotated[
        str,
        Field(
            min_length=3,
            max_length=3,
            pattern=r"^[a-z]{3}$",
            description="3-letter lowercase location code that uniquely identifies this location",
        ),
    ]
    name: Annotated[
        str,
        Field(description="City or region name (e.g., 'New York', 'San Francisco')"),
    ]
    nav_label: Annotated[
        str | None,
        Field(
            description=(
                "Short disambiguated label for cards and navigation (e.g., 'Dover, UK')"
            ),
        ),
    ] = None

    swim_location: Annotated[
        str,
        Field(
            description="Specific swimming spot name (e.g., 'Grimaldo's Chair', 'La Jolla Cove')"
        ),
    ]
    swim_location_link: Annotated[
        str, Field(description="URL with information about the swim location")
    ]
    location_info_source: Annotated[
        str | None,
        Field(description="Short source label for the local swimming location link"),
    ] = None

    description: Annotated[
        str,
        Field(description="Detailed description of the swimming conditions/location"),
    ]
    latitude: Annotated[
        float,
        Field(ge=-90, le=90, description="Latitude in decimal degrees (-90 to 90)"),
    ]
    longitude: Annotated[
        float,
        Field(
            ge=-180, le=180, description="Longitude in decimal degrees (-180 to 180)"
        ),
    ]
    timezone: Annotated[
        pytz.BaseTzInfo,
        Field(
            description="pytz zone for correctly displaying time-based data such as tide charts (e.g., pytz.timezone('US/Eastern'))"
        ),
    ]
    default_temperature_unit: Annotated[
        Literal["F", "C"],
        Field(description="Default temperature display unit for this location"),
    ]

    # Data source configurations. Live and historical temperature sources are
    # explicit because some locations use separate acquisition paths for the
    # same physical measurement site.
    live_temp_source: Annotated[
        TempFeedConfig | None,
        Field(description="Configuration for live temperature data source"),
    ] = None

    historic_temp_source: Annotated[
        TempFeedConfig | None,
        Field(description="Configuration for historical temperature data source"),
    ] = None

    tide_source: Annotated[
        TideFeedConfig | None,
        Field(description="Configuration for tide data source"),
    ] = None

    currents_source: Annotated[
        CurrentsFeedConfig | None,
        Field(description="Configuration for currents data source"),
    ] = None

    presentation: Annotated[
        LocationPresentationConfig,
        Field(
            default_factory=LocationPresentationConfig,
            description="Optional frontend presentation integrations",
        ),
    ]

    enabled: Annotated[
        bool,
        Field(
            description="Whether this location is enabled and available in the application"
        ),
    ] = True

    test_required: Annotated[
        bool,
        Field(
            description="If True, integration tests for this location must not be skipped on data unavailability"
        ),
    ] = False

    @field_validator("timezone", mode="before")
    @classmethod
    def validate_timezone_is_pytz(
        cls, value: object, info: ValidationInfo
    ) -> pytz.BaseTzInfo:
        """Require a named pytz zone: the one definition every consumer relies on.

        Local-time resolution localizes through it (`util.resolve_local_time`,
        `util.local_to_utc`), and the snapshot builder publishes its `zone`
        name, so neither re-checks or falls back.
        """
        if not isinstance(value, pytz.BaseTzInfo) or not isinstance(value.zone, str):
            raise ValueError(
                f"Location {info.data.get('code')} timezone must be a pytz "
                f"zone (pytz.timezone(...)), not {value!r}"
            )
        return value

    @model_validator(mode="after")
    def validate_static_charts_sources(self) -> LocationConfig:
        """Require the sources the static chart pages are built from."""
        if self.currents_source is None or not self.currents_source.has_static_charts:
            return self
        if self.tide_source is None:
            raise ValueError(
                f"Location {self.code} has_static_charts requires a tide_source"
            )
        if self.currents_source.source_type != types.DataSourceType.PREDICTION:
            raise ValueError(
                f"Location {self.code} has_static_charts requires a "
                "prediction-kind currents_source"
            )
        return self

    @model_validator(mode="after")
    def validate_temperature_display_notes(self) -> LocationConfig:
        """Keep temperature display notes scoped to the live source."""
        live_note = (
            self.live_temp_source.display_note if self.live_temp_source else None
        )
        historic_note = (
            self.historic_temp_source.display_note
            if self.historic_temp_source
            else None
        )
        if historic_note and historic_note != live_note:
            raise ValueError(
                "historic_temp_source.display_note must match "
                "live_temp_source.display_note or be omitted"
            )
        return self

    @property
    def temperature_note(self) -> str | None:
        """Return display context for the live temperature source."""
        return self.live_temp_source.display_note if self.live_temp_source else None

    @property
    def water_movement_note(self) -> str | None:
        """Return display context for the water-movement source shown in details."""
        if self.currents_source and (
            self.currents_source.source_type == types.DataSourceType.PREDICTION
        ):
            return self.currents_source.display_note
        if self.tide_source:
            return self.tide_source.display_note
        return None

    @property
    def coordinates(self) -> tuple[float, float]:
        """Return the location's coordinates as a (latitude, longitude) tuple.

        This is convenient for passing to mapping APIs or weather services that
        require coordinates as a tuple.

        Returns:
            A tuple of (latitude, longitude) as floats
        """
        return (self.latitude, self.longitude)

    @property
    def display_name(self) -> str:
        """Return a formatted display name for the location.

        Creates a user-friendly display name that combines the city/region name
        with the specific swimming location.

        Returns:
            A string in the format "City (Swim Location)"
        """
        return f"{self.name} ({self.swim_location})"

    def local_now(self) -> datetime.datetime:
        """Return the current time in the location's timezone as a naive datetime.

        This method converts the current UTC time to the location's timezone and
        strips the timezone information to provide a naive datetime that represents
        the current local time at this location.

        Returns:
            A naive datetime object representing the current local time
        """
        # Get current UTC time without timezone info
        now_utc = util.utc_now()

        # Add UTC timezone info, convert to location timezone, then strip tzinfo
        now_utc_with_tz = now_utc.replace(tzinfo=datetime.UTC)
        local_now = now_utc_with_tz.astimezone(self.timezone)

        # Return naive datetime in local time
        return local_now.replace(tzinfo=None)

    @property
    def temperature_source_citations(self) -> list[SourceCitationRow]:
        """Return de-duplicated temperature source citations for presentation."""
        live_citation = (
            self.live_temp_source.source_citation if self.live_temp_source else None
        )
        historic_citation = (
            self.historic_temp_source.source_citation
            if self.historic_temp_source
            else None
        )
        return temperature_source_citation_rows(live_citation, historic_citation)


_CONFIG_LIST = [
    LocationConfig(
        code="nyc",
        name="New York",
        nav_label="New York, NY",
        swim_location="Grimaldo's Chair, Brighton Beach",
        swim_location_link="https://cibbows.org/about/essentials/",
        location_info_source="CIBBOWS, essentials",
        latitude=40.573,
        longitude=-73.954,
        timezone=pytz.timezone("US/Eastern"),
        default_temperature_unit="F",
        test_required=True,
        **_shared_temp_sources(
            CoopsTempFeedConfig(
                station=8518750,
                name="The Battery, NY",
                display_note=(
                    "The Battery is at the southern tip of Manhattan, not "
                    "Brighton Beach."
                ),
                # Earliest year the provider holds, from the 2026-09-15 backfill.
                start_year=1997,
            )
        ),
        tide_source=CoopsTideFeedConfig(
            station=8517741,
            name="Coney Island, NY",
        ),
        currents_source=CoopsCurrentsFeedConfig(
            stations=[
                "ACT3876",  # Coney Island Channel
                "NYH1905",  # Rockaway Inslet
            ],
            has_static_charts=True,  # NYC has static chart assets
            display_note=(
                "Current predictions combine nearby channel stations rather than "
                "a sensor at the swim spot."
            ),
        ),
        presentation=LocationPresentationConfig(
            resources=[
                PresentationLinkConfig(
                    label="NYC Health beach information",
                    url=(
                        "https://www.nyc.gov/site/doh/health/health-topics/"
                        "beach-homepage.page"
                    ),
                    description="Water quality samples and official beach status.",
                ),
            ],
            webcam=WebcamConfig(
                provider=types.WebcamProvider.YOUTUBE_LIVE,
                channel_id="UChh9yX1PSFFreQFmnnIPGuQ",
                embed_url=(
                    "https://www.youtube.com/embed/live_stream"
                    "?channel=UChh9yX1PSFFreQFmnnIPGuQ"
                    "&enablejsapi=1&controls=0&playsinline=1"
                    "&iv_load_policy=3&rel=0"
                ),
                watch_url=(
                    "https://www.youtube.com/channel/UChh9yX1PSFFreQFmnnIPGuQ/live"
                ),
                note=(
                    "Looking southwest from Brighton 4th Street; "
                    "Grimaldo's Chair is near the far left of the view."
                ),
                source=PresentationLinkConfig(
                    label="Webcam",
                    url=(
                        "https://www.youtube.com/channel/UChh9yX1PSFFreQFmnnIPGuQ/live"
                    ),
                    description="thanks to David K and Karol L",
                ),
                alternative=PresentationLinkConfig(
                    label="Earth Cam Coney Island",
                    url="https://www.earthcam.com/usa/newyork/coneyisland/?cam=coneyisland",
                    description="Great view, including the amusement park.",
                ),
            ),
            transit=TransitPresentationConfig(
                routes=[
                    TransitRoutePresentationConfig(
                        label=route_id,
                        goodservice_route_id=route_id,
                        goodservice_direction=types.GoodServiceDirection.SOUTH,
                        icon_url=f"/static/{route_id}-train.svg",
                    )
                    for route_id in ("B", "Q")
                ],
                source=PresentationLinkConfig(
                    label="goodservice.io",
                    url="https://goodservice.io",
                    description="MTA train status provided by:",
                ),
            ),
        ),
        description=(
            "A mid-beach swimming spot at NYC's Brighton Beach, near Coney "
            "Island, used by local swimmers year-round."
        ),
    ),
    LocationConfig(
        code="san",
        name="San Diego",
        nav_label="San Diego, CA",
        swim_location="La Jolla Cove",
        swim_location_link="https://www.lajollacoveswimclub.com/page-1518748",
        location_info_source="La Jolla Cove Swim Club, Cove Tips",
        latitude=32.850,
        longitude=-117.272,
        timezone=pytz.timezone("US/Pacific"),
        default_temperature_unit="F",
        **_shared_temp_sources(
            CoopsTempFeedConfig(
                station=9410230,
                name="La Jolla, CA",
                # Earliest year the provider holds, from the 2026-09-15 backfill.
                start_year=1993,
            )
        ),
        tide_source=CoopsTideFeedConfig(
            station=9410230,
            name="La Jolla, CA",
            display_note=(
                "Tide predictions use the La Jolla station; conditions inside "
                "the Cove can still vary with swell and wind."
            ),
        ),
        presentation=LocationPresentationConfig(
            temperature_source_at_swim_location=True,
        ),
        description=(
            "A protected cove in La Jolla with clear-water coastal swimming "
            "and easy shore access."
        ),
    ),
    LocationConfig(
        code="pbi",
        name="Palm Beach",
        nav_label="Palm Beach, FL",
        swim_location="Northern Palm Beach County beaches",
        swim_location_link=(
            "https://www.visitflorida.com/travel-ideas/articles/beach-guide-juno-beach/"
        ),
        location_info_source="VISIT FLORIDA, Juno Beach guide",
        latitude=26.8836,
        longitude=-80.0553,
        timezone=pytz.timezone("US/Eastern"),
        default_temperature_unit="F",
        **_shared_temp_sources(
            CoopsTempFeedConfig(
                station=8722670,
                name="Lake Worth Pier, Atlantic Ocean",
                display_note=(
                    "Temperature is measured at Lake Worth Pier, about 19 miles "
                    "south of Loggerhead Park; actual temperature may vary at your "
                    "entry point along the coast."
                ),
                # Earliest year the provider holds, from the 2026-09-15 backfill.
                start_year=2010,
            )
        ),
        tide_source=CoopsTideFeedConfig(
            station=8722670,
            name="Lake Worth Pier, Atlantic Ocean",
            display_note=(
                "Tide predictions use Lake Worth Pier; currents at Loggerhead Park "
                "and along this coast are often driven more by the Gulf Stream than "
                "tides."
            ),
        ),
        presentation=LocationPresentationConfig(
            webcam=WebcamConfig(
                provider=types.WebcamProvider.IFRAME,
                label="Recent beach views",
                embed_url=(
                    "https://video-monitoring.com/beachcams/lakeworthinlet/"
                    "mobile.htm?station=North%20Shore"
                ),
                watch_url="https://video-monitoring.com/beachcams/lakeworthinlet/",
                note=(
                    "Beach north of Lake Worth Inlet, south of Loggerhead Park. "
                    "Periodic still images may be delayed; check the capture time "
                    "in the viewer."
                ),
                source=PresentationLinkConfig(
                    label="Lake Worth Inlet beach camera and clips",
                    url="https://video-monitoring.com/beachcams/lakeworthinlet/",
                    description=(
                        "Camera: Palm Beach County ERM. Viewer: Erdman Video Systems."
                    ),
                ),
            ),
            resources=[
                PresentationLinkConfig(
                    label="Beach flag guide",
                    url=(
                        "https://discover.pbc.gov/parks/Aquatics/About-Our-Beaches.aspx"
                    ),
                    description=(
                        "Purple means dangerous marine life, including man-of-war, "
                        "and can accompany other flags. Double red means the water "
                        "is closed to the public."
                    ),
                ),
                PresentationLinkConfig(
                    label="Palm Beach County beach conditions",
                    url=(
                        "https://discover.pbc.gov/parks/Locations/Beach-Conditions.aspx"
                    ),
                    description=(
                        "Daily district reports and advisories. Check the report "
                        "date and on-site flags for current conditions."
                    ),
                ),
                PresentationLinkConfig(
                    label="Juno Beach Open Water Swim Group",
                    url="https://www.facebook.com/groups/1658895994581240/",
                    description=(
                        "Swim meetups around Jupiter and Juno Beach. "
                        "Private Facebook group; membership required to view posts."
                    ),
                ),
            ],
        ),
        description=(
            "Atlantic open-water swimming along the northern Palm Beach County "
            "coast, with Loggerhead Park as a reference access point."
        ),
    ),
    LocationConfig(
        code="chi",
        name="Chicago",
        nav_label="Chicago, IL",
        swim_location="Ohio Street Beach",
        swim_location_link="https://www.chicagoparkdistrict.com/parks-facilities/ohio-street-beach",
        location_info_source="Chicago Park District, Ohio Street Beach",
        latitude=41.894,
        longitude=-87.613,
        timezone=pytz.timezone("US/Central"),
        default_temperature_unit="F",
        **_shared_temp_sources(
            NdbcTempFeedConfig(
                station="45198",
                name="Chicago Buoy",
                # A seasonal buoy, in the lake roughly May to late October or
                # early November (2021-2025 records). Its last 2026 report was
                # 2026-10-19, so it is out for the winter. Disabled 2026-10-21;
                # see TODO.md to re-enable.
                live_enabled=False,
                # Currently the only data is available for this range.
                start_year=2021,
            )
        ),
        # live_temp_source=NdbcTempFeedConfig(
        #    station="45198",
        #    name="Ohio Street Beach",
        #    live_enabled=False,
        # ),
        # live_temp_source=NdbcTempFeedConfig(
        #     station="45007",
        #     name="South Michigan",
        # ),
        # XXX Tides?
        presentation=LocationPresentationConfig(
            webcam=WebcamConfig(
                provider=types.WebcamProvider.IFRAME,
                label="Live webcam",
                embed_url=(
                    "https://api.wetmet.net/widgets/stream/frame.php?"
                    "uid=99b98373cd0500d39b0c1671b2774f9e"
                ),
                note="Ohio Street Beach view from Willis Tower.",
                source=PresentationLinkConfig(
                    label="Chicago webcam",
                    url=(
                        "https://api.wetmet.net/widgets/stream/frame.php?"
                        "uid=99b98373cd0500d39b0c1671b2774f9e"
                    ),
                    description="Live webcam for Ohio Street Beach conditions.",
                ),
            ),
        ),
        description=(
            "A Lake Michigan swim area near downtown Chicago, popular for "
            "shoreline training along the lakefront."
        ),
    ),
    LocationConfig(
        # TODO more SF stuff can be added. see here: https://dolphinclub.org/weather/
        code="sfo",
        name="San Francisco",
        nav_label="San Francisco, CA",
        swim_location="Aquatic Park",
        swim_location_link="https://serc.com/swimming/swimming-in-aquatic-park/",
        location_info_source="South End Rowing Club, Swimming in Aquatic Park",
        latitude=37.808,
        longitude=-122.426,
        timezone=pytz.timezone("US/Pacific"),
        default_temperature_unit="F",
        # The San Francisco, CA - Station ID: 9414290 water temperature sensor
        # remains disabled. Originally flagged 2025-01-17; NOAA re-reviewed and
        # re-flagged it on 2025-12-10 22:23:00 ("Suspect Data - Data failed to
        # meet QC standards - under review"). Tide predictions and water level
        # observations at 9414290 are live, but its water temperature sensor
        # (E1) is status=0/no data. NDBC 46237 below remains the live temp
        # source for SFO.
        # live_temp_source=CoopsTempFeedConfig(
        #     station=9414290,
        #     name="San Francisco, CA",
        #     live_enabled=False,
        # ),
        # Alternative buoy that's further away. Note that this could be as much
        # as 5 degrees off the Bay location!
        **_shared_temp_sources(
            NdbcTempFeedConfig(
                station="46237",
                name="San Francisco Bar Buoy",
                display_note=(
                    "San Francisco Bar Buoy is outside the Golden Gate; "
                    "Aquatic Park is sheltered inside the bay."
                ),
                # Earliest year the provider holds, from the 2026-09-15 backfill.
                start_year=2007,
            )
        ),
        tide_source=CoopsTideFeedConfig(
            station=9414305,
            name="North Point Pier",
            display_note=(
                "North Point Pier is inside San Francisco Bay near Aquatic Park; "
                "wind and harbor traffic can still change swimmer-facing conditions."
            ),
        ),
        presentation=LocationPresentationConfig(
            resources=[
                PresentationLinkConfig(
                    label="SFPUC Beaches and Bay water quality",
                    url="https://webapps.sfpuc.org/sapps/beachesandbay.html",
                    description=(
                        "Official San Francisco beach water quality postings and "
                        "sample results."
                    ),
                ),
                PresentationLinkConfig(
                    label="SwimSF",
                    url="https://swimsf.com/",
                    description=(
                        "Local San Francisco Bay dashboard with Aquatic Park buoy "
                        "readings, bay currents, and weather."
                    ),
                ),
            ],
            webcam=WebcamConfig(
                provider=types.WebcamProvider.YOUTUBE_LIVE,
                channel_id="UCnlzUImPPun6OpOEaT7X2aw",
                embed_url=(
                    "https://www.youtube.com/embed/live_stream"
                    "?channel=UCnlzUImPPun6OpOEaT7X2aw"
                    "&enablejsapi=1&controls=0&playsinline=1"
                    "&iv_load_policy=3&rel=0"
                ),
                watch_url=(
                    "https://www.youtube.com/channel/UCnlzUImPPun6OpOEaT7X2aw/live"
                ),
                note=(
                    "Rooftop view overlooking Aquatic Park from the "
                    "South End Rowing Club."
                ),
                source=PresentationLinkConfig(
                    label="South End Rowing Club Rooftop Cam",
                    url=(
                        "https://www.youtube.com/channel/UCnlzUImPPun6OpOEaT7X2aw/live"
                    ),
                    description=(
                        "Live view of Aquatic Park from the South End Rowing Club."
                    ),
                ),
            ),
        ),
        description=(
            "A sheltered San Francisco Bay swim area beside the historic "
            "Aquatic Park piers."
        ),
    ),
    LocationConfig(
        code="sdf",
        name="Louisville",
        nav_label="Louisville, KY",
        swim_location="Community Boathouse",
        swim_location_link="https://www.kylmsc.org/rats",
        location_info_source="Kentucky LMSC, River Rats",
        latitude=38.264,
        longitude=-85.732,
        timezone=pytz.timezone("US/Eastern"),
        default_temperature_unit="F",
        # USGS confirmed that this diagnostic sensor's temperature data was
        # exposed publicly by mistake and will remain internal-only.
        live_temp_source=None,
        currents_source=NwisCurrentFeedConfig(
            site_no="03292494",
            parameter_cd="72255",  # --612188643",
            name="Ohio River at Water Tower",
            system_type=types.CurrentSystemType.RIVER,
        ),
        presentation=LocationPresentationConfig(
            webcam=WebcamConfig(
                provider=types.WebcamProvider.EARTHCAM_EMBED,
                label="Live webcam",
                # EarthCam whitelists allowed referrers, so this embed is not
                # expected to render fully on localhost. Production
                # shallweswim.today is allowed.
                embed_url=(
                    "https://share.earthcam.net/public/"
                    "tJ90CoLmq7TzrY396Yd88L72nO7sqpJKZjMlV9XLMlE/"
                    "louisville,_ky/river_cam"
                ),
                watch_url="https://www.earthcam.com/usa/kentucky/louisville/?cam=ohioriver",
                note="View overlooking Toehead Island swim channel",
                source=PresentationLinkConfig(
                    label="EarthCam Ohio River",
                    url="https://www.earthcam.com/usa/kentucky/louisville/?cam=ohioriver",
                    description="View overlooking Toehead Island swim channel.",
                ),
            ),
            windy=WindyForecastConfig(overlay="wind", product="ecmwf"),
        ),
        description=(
            "An Ohio River swim channel near Louisville's Community Boathouse "
            "and Towhead Island."
        ),
    ),
    LocationConfig(
        code="aus",
        name="Austin",
        nav_label="Austin, TX",
        swim_location="Barton Springs",
        swim_location_link="https://www.austintexas.gov/department/barton-springs-pool",
        location_info_source="Austin Parks and Recreation, Barton Springs Pool",
        latitude=30.2639,
        longitude=-97.77,
        timezone=pytz.timezone("US/Central"),
        default_temperature_unit="F",
        **_shared_temp_sources(
            NwisTempFeedConfig(
                site_no="08155500",
                parameter_cd="00010",
                name="Barton Springs",
                # Earliest year the provider holds, from the 2026-09-15 backfill.
                start_year=2007,
            )
        ),
        presentation=LocationPresentationConfig(
            windy=WindyForecastConfig(overlay="wind", product="ecmwf"),
        ),
        description=(
            "A spring-fed pool in Zilker Park with steady cool water and "
            "year-round lap swimming."
        ),
    ),
    LocationConfig(
        code="bos",
        name="Boston",
        nav_label="Boston, MA",
        swim_location="L Street Beach",
        swim_location_link="https://www.openwaterpedia.com/wiki/L_Street_Bathhouse",
        location_info_source="Openwaterpedia, L Street Bathhouse",
        latitude=42.329,
        longitude=-71.036,
        timezone=pytz.timezone("US/Eastern"),
        default_temperature_unit="F",
        **_shared_temp_sources(
            NdbcTempFeedConfig(
                station="44013",
                name="Boston Approach Lighted Buoy (16 NM East)",
                display_note=(
                    "Boston Approach Lighted Buoy is about 16 nautical miles offshore."
                ),
                # Earliest year the provider holds, from the 2026-09-15 backfill.
                start_year=1984,
            )
        ),
        tide_source=CoopsTideFeedConfig(
            station=8443970,
            name="Boston, MA",
            display_note=(
                "Boston tide predictions use the harbor station, not a sensor "
                "at L Street Beach."
            ),
        ),
        description=(
            "A South Boston beach and bathhouse area used by local open water swimmers."
        ),
    ),
    LocationConfig(
        code="sea",
        name="Seattle",
        nav_label="Seattle, WA",
        swim_location="Alki Beach",
        swim_location_link="https://www.seattle.gov/parks/rentals-and-permits/indoor-event-rentals/alki-beach-bathhouse",
        location_info_source="Seattle Parks and Recreation, Alki Beach Bathhouse",
        latitude=47.580,
        longitude=-122.410,
        timezone=pytz.timezone("US/Pacific"),
        default_temperature_unit="F",
        **_shared_temp_sources(
            CoopsTempFeedConfig(
                station=9446484,
                name="Station TCNW1 - Tacoma, WA",
                display_note=(
                    "Temperature uses Tacoma station data, not an Alki Beach sensor."
                ),
                # Earliest year the provider holds, from the 2026-09-15 backfill.
                start_year=1996,
            )
        ),
        tide_source=CoopsTideFeedConfig(
            station=9447130,
            name="Seattle, WA",
            display_note=(
                "Seattle tide predictions use the Elliott Bay station, not a "
                "sensor at Alki Beach."
            ),
        ),
        description=(
            "A Puget Sound beach in West Seattle with mountain views and "
            "cold-water swimming."
        ),
    ),
    LocationConfig(
        code="dov",
        name="Dover",
        nav_label="Dover, UK",
        swim_location="Swimmer’s Beach",  # noqa: RUF001 - official display punctuation
        swim_location_link="https://www.doverchanneltraining.com/swim-zone",
        location_info_source="Dover Channel Training, swim zone",
        latitude=51.12275,
        longitude=1.316194,
        timezone=pytz.timezone("Europe/London"),
        default_temperature_unit="C",
        live_temp_source=NdbcTempFeedConfig(
            station="62304",
            name="Sandettie Lightship",
            display_note=(
                "Sandettie Lightship is offshore in the Channel, not inside "
                "Dover Harbour."
            ),
        ),
        historic_temp_source=CspfTempFeedConfig(
            name="Sandettie Lightship",
            # Earliest year the provider holds, from the 2026-09-15 backfill.
            start_year=2004,
        ),
        # Dover tide model is fitted from Environment Agency measure E71624
        # (tidal level in meters). EA links this measure to E71639 mAOD; same-time
        # readings differ by 3.67 m, matching NTSLF's Dover Chart Datum versus
        # Ordnance Datum offset. Treat E71624 as already chart-datum-style and
        # do not apply an additional runtime vertical offset.
        tide_source=LocalHarmonicTideFeedConfig(
            name="Dover tide timing model",
            model_path="data/tides/dov_harmonics.json",
            source_url="https://environment.data.gov.uk/flood-monitoring/id/stations/E71624.html",
            attribution="Environment Agency Dover tide gauge",
            display_note=(
                "Tide timing is generated from a local harmonic model fitted "
                "to Environment Agency Dover gauge observations."
            ),
        ),
        presentation=LocationPresentationConfig(
            windy=WindyForecastConfig(metric_temp="°C"),
        ),
        description=(
            "A swimmer mecca on Dover Harbour and training spot for those "
            "aspiring to swim the English Channel."
        ),
    ),
    LocationConfig(
        code="cor",
        name="Cork",
        nav_label="Cork, Ireland",
        swim_location="Sandycove",
        swim_location_link="https://sandycoveswimmers.com/about/",
        location_info_source="Sandycove Swimmers, about Sandycove Island",
        latitude=51.676848,
        longitude=-8.523565,
        timezone=pytz.timezone("Europe/Dublin"),
        default_temperature_unit="C",
        **_shared_temp_sources(
            IrishLightsTempFeedConfig(
                mmsi="992501100",
                name="Irish Lights Cork Buoy",
                distance_description="about 19 km east of Sandycove",
                start_year=2024,
                display_note=(
                    "The Cork Buoy is about 19 km east of Sandycove; temperature "
                    "can vary a lot around Sandycove Island."
                ),
            )
        ),
        tide_source=MarineInstituteTideFeedConfig(
            station_id="Kinsale",
            # Marine Institute high/low summaries are relative to OD Malin.
            # Kinsale dense LAT heights are 2.01 m above same-time OD Malin
            # summary heights, so apply that offset for swimmer-facing charts.
            height_offset_m=2.01,
            name="Kinsale",
            display_note=(
                "Tide predictions use Marine Institute Kinsale high/low guidance, "
                "not a gauge at Sandycove Island."
            ),
        ),
        presentation=LocationPresentationConfig(
            windy=WindyForecastConfig(metric_temp="°C"),
        ),
        description=(
            "A cold-water marathon swimming spot near Kinsale where swimmers "
            "enter at Sandycove and often swim around Sandycove Island."
        ),
    ),
    LocationConfig(
        enabled=False,
        code="tst",
        name="Test",
        swim_location="TBD",
        swim_location_link="TBD",
        latitude=25.9,
        longitude=-89.7,
        timezone=pytz.timezone("US/Central"),
        default_temperature_unit="F",
        # https://www.ndbc.noaa.gov/station_page.php?station=42001
        **_shared_temp_sources(
            NdbcTempFeedConfig(
                station="42001",  # 44025",
                name="180 nm South of Southwest Pass, LA",
            )
        ),
        description="Test location. MID GULF",
    ),
]

# Build lookup dictionaries - use lowercase keys for case-insensitive lookup
# Only include enabled locations in the CONFIGS dictionary
# Use MappingProxyType to create an immutable view of the dictionary
CONFIGS = MappingProxyType({c.code.lower(): c for c in _CONFIG_LIST if c.enabled})
DEFAULT_LOCATION_CODE = "nyc"


def get(code: str) -> LocationConfig | None:
    """Get location config by 3-letter code.

    The lookup is case-insensitive, so "NYC", "nyc", and "Nyc" all retrieve
    the same configuration. This function is the primary way to access
    location configurations throughout the application.

    Args:
        code: 3-letter location code (e.g., "nyc", "sfo", "san")

    Returns:
        LocationConfig if found, None otherwise
    """
    return CONFIGS.get(code.lower())


def get_all_configs() -> list[LocationConfig]:
    """Get all location configurations, including disabled ones.

    This function is primarily intended for testing purposes.

    Returns:
        List of all LocationConfig objects
    """
    return _CONFIG_LIST.copy()
