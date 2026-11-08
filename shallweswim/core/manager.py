"""Data fetching and management for ShallWeSwim application.

This module builds each location's feeds and runs its serving cycle: update
the feeds, refresh the frames derived from them, and tend the plot jobs. The
derived frames are `DerivedFrameCache` values (`core/derived.py`) keyed on the
version of the feed frame they were computed from; each plotted feed has one
`PlotJob` (`core/plot_jobs.py`) recording the frame version it draws.
"""

# Standard library imports
import asyncio
import datetime
import logging
from collections.abc import Callable
from concurrent.futures import Executor
from typing import Any, assert_never

# Third-party imports
import pandas as pd

from shallweswim import api_types, events

# Local imports
from shallweswim import config as config_lib
from shallweswim.clients.base import BaseApiClient
from shallweswim.core import derived, feeds, plot_jobs, queries, updater
from shallweswim.types import (
    DataSourceType,
    LegacyChartInfo,
    ObservedCurrent,
    PredictedCurrent,
    TemperatureReading,
    TideInfo,
    TideState,
)
from shallweswim.util import utc_now


# Lazy import wrappers for plot functions to avoid loading matplotlib/seaborn in main process
def _generate_live_temp_plot(*args, **kwargs):  # type: ignore[no-untyped-def]
    """Wrapper that lazily imports plot module for subprocess execution."""
    from shallweswim import plot

    return plot.generate_live_temp_plot(*args, **kwargs)


def _generate_historic_temp_plots(*args, **kwargs):  # type: ignore[no-untyped-def]
    """Wrapper that lazily imports plot module for subprocess execution."""
    from shallweswim import plot

    return plot.generate_historic_temp_plots(*args, **kwargs)


# Constants
# Default year to start historical temperature data collection
DEFAULT_HISTORIC_TEMPS_START_YEAR = 2011

# Hard timeout for plot generation in the configured executor (seconds).
# If a worker hasn't finished after this long, we assume it's hung and its job
# becomes Failed, so the next cycle can retry. The underlying task may keep
# running (a process pool future cannot be cancelled), and the pool's shutdown
# waits for it.
PLOT_HARD_TIMEOUT = 300.0

# Fewest rows worth plotting; a feed with fewer is not submitted.
LIVE_PLOT_MIN_ROWS = 2
HISTORIC_PLOT_MIN_ROWS = 10

# Data expiration periods
EXPIRATION_PERIODS: dict[feeds.FeedName, datetime.timedelta] = {
    # Tidal predictions already cover a wide past/present window
    feeds.FEED_TIDES: datetime.timedelta(hours=24),
    # Current predictions already cover a wide past/present window. An
    # observed currents feed is a live reading and takes the live temperature
    # interval instead; see build_feeds.
    feeds.FEED_CURRENTS: datetime.timedelta(hours=24),
    # Live temperature readings occur every 6 minutes, and are
    # generally already 5 minutes old when a new reading first appears
    feeds.FEED_LIVE_TEMPS: datetime.timedelta(minutes=10),
    # Hourly fetch historic temps + generate charts
    feeds.FEED_HISTORIC_TEMPS: datetime.timedelta(hours=3),
}


def build_feeds(
    config: config_lib.LocationConfig,
    clients: dict[str, BaseApiClient],
    *,
    historic_start_year: int | None = None,
) -> dict[feeds.FeedName, feeds.Feed | None]:
    """Build every feed for one location from its configuration.

    The web manager and the capture job both construct feeds here so each host
    process creates identical feeds from the same configuration.

    Args:
        config: Location configuration object.
        clients: Provider API clients keyed by provider name.
        historic_start_year: Earliest historical temperature year to fetch. When
            given, it raises the configured (or default) start year; the
            historical feed is omitted when no configured year remains in range.

    Returns:
        Feeds keyed by feed name, with None for unconfigured or disabled sources.

    Raises:
        TypeError: If an unsupported source configuration type is provided.
    """
    tides_feed: feeds.Feed | None = None
    if config.tide_source:
        try:
            tides_feed = feeds.create_tide_feed(
                location_config=config,
                tide_config=config.tide_source,
                expiration_interval=EXPIRATION_PERIODS[feeds.FEED_TIDES],
            )
        except TypeError as e:
            # Re-raise with more context about what we were trying to do
            raise TypeError(f"Error configuring tide feed: {e}") from e

    currents_feed: feeds.Feed | None = None
    if config.currents_source:
        # A prediction covers days ahead and refreshes daily; an observed
        # current is a reading like a live temperature, stale within minutes,
        # so it refreshes on the live interval.
        currents_interval = (
            EXPIRATION_PERIODS[feeds.FEED_LIVE_TEMPS]
            if config.currents_source.source_type == DataSourceType.OBSERVATION
            else EXPIRATION_PERIODS[feeds.FEED_CURRENTS]
        )
        try:
            currents_feed = feeds.create_current_feed(
                location_config=config,
                current_config=config.currents_source,
                expiration_interval=currents_interval,
                clients=clients,
            )
        except TypeError as e:
            # Re-raise with more context about what we were trying to do
            raise TypeError(f"Error configuring currents feed: {e}") from e

    live_temps_feed: feeds.Feed | None = None
    live_temp_source = config.live_temp_source
    if live_temp_source:
        if not live_temp_source.live_enabled:
            logging.info(
                f"[{config.code}] Live temperature data disabled for {config.code}"
            )
        else:
            # Use the factory function to create the appropriate feed
            try:
                live_temps_feed = feeds.create_temp_feed(
                    location_config=config,
                    temp_config=live_temp_source,
                    clients=clients,  # Pass the clients dictionary explicitly
                    # Start 24 hours ago to get a full day of data
                    start=utc_now() - datetime.timedelta(hours=24),
                    # End at current time
                    end=utc_now(),
                    # Use 6-minute interval for live temps
                    interval="6-min",
                    # Set expiration interval to match our existing settings
                    expiration_interval=EXPIRATION_PERIODS[feeds.FEED_LIVE_TEMPS],
                )
            except TypeError as e:
                # Re-raise with more context about what we were trying to do
                raise TypeError(f"Error configuring live temperature feed: {e}") from e

    historic_temps_feed: feeds.Feed | None = None
    historic_temp_source = config.historic_temp_source
    if historic_temp_source:
        # Check if historical temperature data is enabled for this source
        if not historic_temp_source.historic_enabled:
            logging.info(
                f"[{config.code}] Historical temperature data disabled for {config.code}"
            )
        else:
            # Get the start year from config or use default
            start_year = DEFAULT_HISTORIC_TEMPS_START_YEAR
            if historic_temp_source.start_year:
                start_year = historic_temp_source.start_year

            # Get the end year from config or use current year
            end_year = utc_now().year
            if historic_temp_source.end_year:
                end_year = historic_temp_source.end_year

            # A caller-supplied floor narrows the range; a source that already
            # stopped reporting can end up with no years left to fetch.
            if historic_start_year is not None:
                start_year = max(start_year, historic_start_year)

            if start_year > end_year:
                logging.info(
                    f"[{config.code}] No historical temperature years in range "
                    f"{start_year}-{end_year}; skipping historical temperature feed"
                )
            else:
                try:
                    # Use HistoricalTempsFeed which internally uses our factory function
                    historic_temps_feed = feeds.HistoricalTempsFeed(
                        location_config=config,
                        feed_config=historic_temp_source,
                        # Use the start year we determined
                        start_year=start_year,
                        # Use the end year we determined
                        end_year=end_year,
                        # Set expiration interval to match our existing settings
                        expiration_interval=EXPIRATION_PERIODS[
                            feeds.FEED_HISTORIC_TEMPS
                        ],
                        clients=clients,  # Pass the clients dict
                    )
                except TypeError as e:
                    # Re-raise with more context about what we were trying to do
                    raise TypeError(
                        f"Error configuring historical temperature feed: {e}"
                    ) from e

    return {
        feeds.FEED_TIDES: tides_feed,
        feeds.FEED_CURRENTS: currents_feed,
        feeds.FEED_LIVE_TEMPS: live_temps_feed,
        feeds.FEED_HISTORIC_TEMPS: historic_temps_feed,
    }


class LocationDataManager:
    """LocationDataManager for ShallWeSwim application.

    This class manages all the data feeds for one location. It handles fetching, processing,
    and storing data from various NOAA sources, including tides, currents, and temperature
    readings. It maintains data freshness and provides methods to access processed data,
    which the capture job builds into a published snapshot.

    Two lifecycles besides the feeds' own are explicit state here:

    - The tide curve and current prediction frames are `DerivedFrameCache`s,
      each `Empty`, `Valid` for one feed frame version, or `Unavailable` for
      one. A refresh commits only after its computation returns, so an
      unexpected error never leaves a frame labelled with the wrong version.
    - Each plotted feed has one `PlotJob`: `Pending`, `Ready`, or `Failed`,
      each naming the feed frame version it was submitted for. A plot is stale
      when that version is not the feed's current one. A failed job is not
      resubmitted for the same version until the next `update_once`.
    """

    def __init__(
        self,
        config: config_lib.LocationConfig,
        clients: dict[str, BaseApiClient],
        process_pool: Executor,
        *,
        historic_start_year: int | None = None,
    ):
        """Initialize the Data manager for a specific location.

        Args:
            config: Location configuration object.
            clients: Dictionary of initialized API client instances.
            process_pool: Executor for offloading plot generation. Production uses
                a ProcessPoolExecutor for CPU-bound work; tests may use another
                executor implementation.
            historic_start_year: Earliest historical temperature year to fetch,
                passed to `build_feeds`. When given, it raises the configured
                start year; the default fetches the whole configured range.
        """
        self.config = config
        self.clients = clients
        self.process_pool = process_pool

        # Dictionary mapping dataset names to their corresponding feeds
        # This is the single source of truth for all feed instances and data
        self._feeds: dict[feeds.FeedName, feeds.Feed | None] = build_feeds(
            config, clients, historic_start_year=historic_start_year
        )

        # Derived frames, each recomputed when its raw feed's frame changes so
        # request handlers only need a point-in-time lookup. The tide curve is
        # optional: too few high/low events leave it Unavailable.
        self._tide_predictions: derived.DerivedFrameCache[pd.DataFrame] = (
            derived.DerivedFrameCache()
        )
        self._current_predictions: derived.DerivedFrameCache[pd.DataFrame] = (
            derived.DerivedFrameCache()
        )

        # One plot job per plotted feed; a feed absent here was never
        # submitted. See plot_jobs for the states.
        self._plot_jobs: dict[feeds.FeedName, plot_jobs.PlotJob] = {}

        # Serving cycles started, counted by update_once. A failed plot job is
        # not resubmitted for the same frame within the cycle it failed in.
        self._cycle = 0

    @property
    def has_data(self) -> bool:
        """Check if any configured feed has data (fresh or stale).

        This is the lenient `LocationServing` check - returns True if the
        location can serve any data at all, even if some feeds are expired.

        Returns:
            True if at least one feed has data, False if no data available
        """
        return any(feed is not None and feed.has_data for feed in self._feeds.values())

    def has_feed_data(self, feed_name: feeds.FeedName) -> bool:
        """Check if a specific feed has data available.

        Use this to check before calling query functions that require data.
        This prevents DataUnavailableError for expected conditions (no data yet).

        Args:
            feed_name: Name of the feed to check (use constants from feeds module)

        Returns:
            True if the feed exists and has data, False otherwise
        """
        feed = self._feeds.get(feed_name)
        return feed is not None and feed.has_data

    def has_feed(self, feed_name: feeds.FeedName | str) -> bool:
        """Check if a feed name is known for this manager.

        Args:
            feed_name: Name of the feed to check.

        Returns:
            True if the feed name is part of this manager's feed set, even if
            the feed is not configured for this location.
        """
        try:
            normalized_feed_name = feeds.FeedName(feed_name)
        except ValueError:
            return False
        return normalized_feed_name in self._feeds

    def get_feed_values(self, feed_name: feeds.FeedName | str) -> pd.DataFrame:
        """Get feed data by name.

        Args:
            feed_name: Name of the feed to retrieve.

        Returns:
            Feed data as a DataFrame.

        Raises:
            KeyError: If the feed name is unknown.
            DataUnavailableError: If the feed is known but has no data.
        """
        try:
            normalized_feed_name = feeds.FeedName(feed_name)
        except ValueError as e:
            raise KeyError(feed_name) from e

        if normalized_feed_name not in self._feeds:
            raise KeyError(feed_name)

        feed = self._feeds[normalized_feed_name]
        if feed is None or not feed.has_data:
            raise queries.DataUnavailableError(
                f"Feed '{normalized_feed_name}' data not available"
            )

        return feed.values

    @property
    def status(self) -> api_types.LocationStatus:
        """Get a Pydantic model with the status of all configured feeds.

        Returns:
            A LocationStatus object containing a dictionary mapping feed names
            to their FeedStatus objects.
        """
        status_dict: dict[str, api_types.FeedStatus] = {}

        # Add status for each configured feed
        for name, feed in self._feeds.items():
            if feed is not None:
                status_dict[name] = feed.status

        return api_types.LocationStatus(feeds=status_dict)

    def log(
        self,
        message: str,
        level: int = logging.INFO,
        *,
        extra: dict[str, object] | None = None,
    ) -> None:
        """Log a message with standardized formatting including location code.

        Args:
            message: The message to log
            level: The logging level (default: INFO)
            extra: Approved structured fields to attach to the log record
        """
        log_message = f"[{self.config.code}] {message}"
        logging.log(level, log_message, extra=extra)

    def _plot_version(
        self, feed_name: feeds.FeedName, min_rows: int
    ) -> derived.FrameVersion | None:
        """Return the frame version a feed's plot would be drawn from.

        Args:
            feed_name: The plotted feed.
            min_rows: Fewest rows worth plotting.

        Returns:
            The feed's current frame version, or None when it has no frame or
            too few rows to plot. Too few rows is not a job state: nothing is
            submitted until a later frame has enough.
        """
        feed = self._feeds.get(feed_name)
        version = derived.frame_version(feed)
        if feed is None or version is None:
            return None
        rows = len(feed.values)
        if rows < min_rows:
            self.log(
                f"Not plotting {feed_name}: {rows} rows, fewer than {min_rows}.",
                logging.DEBUG,
            )
            return None
        return version

    def _needs_plot(self, feed_name: feeds.FeedName, min_rows: int) -> bool:
        """Whether a feed's plots need a new worker this cycle.

        True when the feed has a plottable frame and its job is absent, Ready
        for an older frame (stale), or Failed for an older frame or in an
        earlier cycle. Existing plots continue to be served meanwhile.

        Args:
            feed_name: The plotted feed.
            min_rows: Fewest rows worth plotting.

        Returns:
            True if a worker should be submitted.
        """
        version = self._plot_version(feed_name, min_rows)
        if version is None:
            return False
        return plot_jobs.should_submit(
            self._plot_jobs.get(feed_name), version, self._cycle
        )

    def _generate_plots(self, loop: asyncio.AbstractEventLoop) -> None:
        """Submit and collect plot generation tasks (non-blocking).

        Plot generation is decoupled from feed expiration: a feed is plotted
        when it has no plots or its plots were drawn from an older frame.
        Existing plots continue to be served while stale.

        This method never awaits executor results. It checks for completed
        futures from earlier cycles and submits new work if needed. Running
        executor futures may not be cancellable, so nothing awaits them with
        asyncio.wait_for/gather; wait_for_plots() polls with asyncio.wait.
        """
        self._collect_completed_plots()
        self._submit_plot_tasks(loop)

    def _collect_completed_plots(self) -> None:
        """Harvest results from completed plot futures.

        For each Pending job:
        - Done with a valid result: Ready for the version it was submitted for
        - Done with an exception or a malformed result: Failed
        - Still running past PLOT_HARD_TIMEOUT: Failed (abandoned). The worker
          may keep running, since a process pool future cannot be cancelled;
          its result is discarded, and the pool's shutdown waits for it.
        - Still running within timeout: left Pending (blocks resubmission)
        """
        now = utc_now()
        hard_timeout = datetime.timedelta(seconds=PLOT_HARD_TIMEOUT)

        for feed_name, job in self._pending_plot_jobs().items():
            event_fields: dict[str, object] = {
                "component": events.COMPONENT_PLOT,
                "operation": events.OPERATION_PLOT_GENERATION,
                "location": self.config.code,
                "feed": feed_name.value,
                # Submit-to-harvest availability latency intentionally includes
                # delayed collection and CPU starvation, not only render time.
                "duration_ms": max(
                    0, round((now - job.submitted_at).total_seconds() * 1000)
                ),
            }
            if job.future.done():
                # Validation sits inside the try, so a malformed result fails
                # this job rather than aborting the harvest of the others.
                try:
                    plots = plot_jobs.validate_result(feed_name, job.future.result())
                except Exception as e:
                    self._plot_jobs[feed_name] = plot_jobs.failed(job, now, self._cycle)
                    self.log(
                        f"Plot generation failed for {feed_name}: {e}",
                        level=logging.ERROR,
                        extra={**event_fields, "outcome": events.OUTCOME_FAILED},
                    )
                    continue
                self._plot_jobs[feed_name] = plot_jobs.succeeded(job, plots)
                self.log(
                    f"Plot generation succeeded for {feed_name}.",
                    extra={**event_fields, "outcome": events.OUTCOME_SUCCESS},
                )
            elif plot_jobs.is_abandoned(job, now, hard_timeout):
                self._plot_jobs[feed_name] = plot_jobs.failed(job, now, self._cycle)
                self.log(
                    f"Plot worker for {feed_name} stuck for "
                    f">{PLOT_HARD_TIMEOUT}s, abandoning",
                    level=logging.ERROR,
                    extra={**event_fields, "outcome": events.OUTCOME_FAILED},
                )

    def _pending_plot_jobs(self) -> dict[feeds.FeedName, plot_jobs.Pending]:
        """The jobs still waiting on a worker."""
        return {
            feed_name: job
            for feed_name, job in self._plot_jobs.items()
            if isinstance(job, plot_jobs.Pending)
        }

    def _submit_plot_tasks(self, loop: asyncio.AbstractEventLoop) -> None:
        """Submit new plot generation tasks to the executor if needed.

        Each job records the frame version it was given, so a feed refreshed
        while its plot was pending is plotted again once that plot lands.
        Returns immediately — results are collected by _collect_completed_plots(),
        which wait_for_plots() and the next update_once() both call.
        """
        live_temp_source = self.config.live_temp_source
        historic_temp_source = self.config.historic_temp_source
        now = utc_now()

        if self._needs_plot(feeds.FEED_LIVE_TEMPS, LIVE_PLOT_MIN_ROWS):
            self._submit_plot(
                loop,
                feeds.FEED_LIVE_TEMPS,
                now,
                _generate_live_temp_plot,
                self.config.code,
                live_temp_source.name if live_temp_source else None,
            )

        if self._needs_plot(feeds.FEED_HISTORIC_TEMPS, HISTORIC_PLOT_MIN_ROWS):
            self._submit_plot(
                loop,
                feeds.FEED_HISTORIC_TEMPS,
                now,
                _generate_historic_temp_plots,
                self.config.code,
                historic_temp_source.name if historic_temp_source else None,
                historic_temp_source.historic_plot_policy
                if historic_temp_source
                else None,
            )

    def _submit_plot(
        self,
        loop: asyncio.AbstractEventLoop,
        feed_name: feeds.FeedName,
        now: datetime.datetime,
        worker: Callable[..., Any],
        *args: object,
    ) -> None:
        """Submit one feed's plot worker for its current frame and record it.

        Args:
            loop: The running event loop.
            feed_name: The plotted feed; its frame is the worker's first argument.
            now: Naive UTC submission instant.
            worker: The module-level plot function to run in the pool.
            *args: The worker's arguments after the frame.
        """
        feed = self._feeds[feed_name]
        version = derived.frame_version(feed)
        assert feed is not None and version is not None
        self.log(f"Submitting {feed_name} plot generation.", logging.DEBUG)
        future = loop.run_in_executor(self.process_pool, worker, feed.values, *args)
        self._plot_jobs[feed_name] = plot_jobs.submitted(
            self._plot_jobs.get(feed_name), future, now, version
        )

    def _precompute_current_predictions(self) -> None:
        """Precompute derived tidal-current columns when raw current data changes.

        Raises:
            Exception: An unexpected failure deriving the frame, after which the
                cache keeps its previous state and the next call recomputes.
        """
        currents_source = self.config.currents_source
        if (
            currents_source is None
            or currents_source.source_type != DataSourceType.PREDICTION
        ):
            return

        feed = self._feeds.get(feeds.FEED_CURRENTS)
        version = derived.frame_version(feed)
        if feed is None or version is None:
            return
        values = feed.values
        if self._current_predictions.refresh(
            version, lambda: queries.prepare_current_prediction_frame(values)
        ):
            self._log_derived("current", self._current_predictions.state)

    def _precompute_tide_predictions(self) -> None:
        """Precompute a tide-height curve when raw high/low tide data changes.

        Raises:
            Exception: An unexpected failure deriving the frame, after which the
                cache keeps its previous state and the next call recomputes.
        """
        if self.config.tide_source is None:
            return

        feed = self._feeds.get(feeds.FEED_TIDES)
        version = derived.frame_version(feed)
        if feed is None or version is None:
            return
        values = feed.values
        if self._tide_predictions.refresh(
            version, lambda: queries.prepare_tide_prediction_frame(values)
        ):
            self._log_derived("tide", self._tide_predictions.state)

    def _log_derived(
        self, kind: str, state: derived.DerivedState[pd.DataFrame]
    ) -> None:
        """Log the outcome of a derived frame's recomputation."""
        match state:
            case derived.Valid():
                self.log(f"Precomputed {kind} prediction frame.", level=logging.DEBUG)
            case derived.Unavailable(reason=reason):
                self.log(
                    f"{kind.capitalize()} prediction frame unavailable: {reason}",
                    level=logging.WARNING,
                )
            case derived.Empty():
                pass
            case _:
                assert_never(state)

    async def update_once(self) -> None:
        """Run one serving cycle: update every feed, derive frames, tend plots.

        Each feed's update is a no-op unless the feed is expired, so a fresh
        manager fetches everything and a running one only what is due. Plot
        generation is decoupled and non-blocking; see _generate_plots(). The
        publishing job runs it once and then awaits wait_for_plots().

        Raises:
            Exception: A feed's unexpected update failure, after the feed has
                logged it and scheduled its retry; feeds later in the cycle
                are then left for the next cycle, which skips the failed one.
        """
        loop = asyncio.get_running_loop()
        self._cycle += 1
        # Update each feed in declaration order, so a new feed name cannot be
        # left out of the cycle (feed.update() is a no-op if not expired).
        for feed_name in feeds.FeedName:
            await updater.update_dataset(self._feeds, self.clients, feed_name)

        self._precompute_tide_predictions()
        self._precompute_current_predictions()
        self._generate_plots(loop)

    async def wait_for_plots(self, timeout: float) -> None:
        """Harvest plot results until none are pending or `timeout` elapses.

        The publishing job calls it after update_once() so every submitted
        plot is stored before the job reads them. Waiting uses asyncio.wait, which
        leaves a still-running executor future untouched on timeout.

        Args:
            timeout: Maximum seconds to wait for the pending plots.
        """
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            self._collect_completed_plots()
            pending_jobs = self._pending_plot_jobs()
            if not pending_jobs:
                return
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                pending = sorted(name.value for name in pending_jobs)
                self.log(
                    f"Plots for {pending} still pending after {timeout}s",
                    level=logging.WARNING,
                )
                return
            await asyncio.wait(
                [job.future for job in pending_jobs.values()],
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )

    def get_current_temperature(self) -> TemperatureReading:
        """Get the most recent water temperature reading.

        Returns:
            A TemperatureReading object with timestamp and temperature

        Raises:
            DataUnavailableError: If no temperature data is available.
        """
        return queries.get_current_temperature(self._feeds, self.config)

    def get_tide_info_at_time(
        self, t: datetime.datetime | None = None
    ) -> TideInfo | None:
        """Get the previous tide and upcoming tides relative to a target time.

        Returns:
            A TideInfo object with past and next tide entries, or None when the
            requested time lies outside the served frame's window.

        Raises:
            DataUnavailableError: If tide data feed is missing.
        """
        return queries.get_tide_info_at_time(self._feeds, self.config, t)

    def predict_tide_at_time(
        self, t: datetime.datetime | None = None
    ) -> TideState | None:
        """Estimate tide state for a specific time when a derived tide frame exists.

        Args:
            t: Time to estimate tide state for, defaults to current local time.

        Returns:
            Estimated tide state, or None if tide data/state is unavailable.

        Raises:
            ValueError: If the requested time has timezone info or the derived frame
                violates its expected contract.
        """
        if self.config.tide_source is None:
            return None

        feed = self._feeds.get(feeds.FEED_TIDES)
        if feed is None or not feed.has_data:
            return None

        self._precompute_tide_predictions()
        state = self._tide_predictions.state
        match state:
            case derived.Valid(value=frame):
                return queries.predict_tide_from_precomputed_frame(
                    frame, self.config, t
                )
            case derived.Empty() | derived.Unavailable():
                return None
            case _:
                assert_never(state)

    def get_chart_info(
        self, t: datetime.datetime | None = None
    ) -> LegacyChartInfo | None:
        """Generate chart information based on tide data for the specified time.

        Args:
            t: The time to generate chart info for, defaults to current time

        Returns:
            A LegacyChartInfo object with chart filename and metadata, or None
            when the requested time lies outside the served tide frame's window.

        Raises:
            DataUnavailableError: If tide data is not available.
        """
        return queries.get_chart_info(self._feeds, self.config, t)

    def get_current_flow_info(self) -> ObservedCurrent:
        """Get the latest observed current information.

        Returns:
            An ObservedCurrent with the most recent current observation

        Raises:
            DataUnavailableError: If current data is not available.
        """
        return queries.get_current_flow_info(self._feeds, self.config)

    def get_plot(self, plot_type: feeds.PlotName) -> bytes | None:
        """Get a generated plot by type.

        Args:
            plot_type: The plot to retrieve (e.g., PlotName.LIVE_TEMPS)

        Returns:
            The plot as SVG bytes, or None if not yet generated. A plot drawn
            from an older frame is served until its replacement lands.
        """
        ready = plot_jobs.served(
            self._plot_jobs.get(plot_jobs.PLOT_SOURCE_FEEDS[plot_type])
        )
        return None if ready is None else ready.plots.get(plot_type)

    def get_plot_version(
        self, plot_type: feeds.PlotName
    ) -> derived.FrameVersion | None:
        """Get the frame version a served plot was drawn from.

        Args:
            plot_type: The plot to look up.

        Returns:
            The version of the source feed's frame the served plot was drawn
            from, which may be older than the feed's current frame, or None
            if the plot is not yet generated.
        """
        ready = plot_jobs.served(
            self._plot_jobs.get(plot_jobs.PLOT_SOURCE_FEEDS[plot_type])
        )
        return None if ready is None else ready.for_version

    def predict_flow_at_time(
        self, t: datetime.datetime | None = None
    ) -> PredictedCurrent | None:
        """Predict tidal current conditions for a specific time.

        Args:
            t: Time to predict current for, defaults to current time

        Returns:
            A PredictedCurrent, or None when the requested time lies outside
            the served frame's window.

        Raises:
            DataUnavailableError: If current data is not available.
            ValueError: If the requested time has timezone info.
        """
        if (
            self.config.currents_source is not None
            and self.config.currents_source.source_type == DataSourceType.PREDICTION
        ):
            self._precompute_current_predictions()
            state = self._current_predictions.state
            match state:
                case derived.Valid(value=frame):
                    return queries.predict_flow_from_precomputed_frame(
                        frame, self.config, t
                    )
                case derived.Unavailable(reason=reason):
                    # The cache already learned this frame yields no
                    # prediction; rederiving it per request would only
                    # rediscover that.
                    raise queries.DataUnavailableError(reason)
                case derived.Empty():
                    # No frame to derive from, so the query below raises the
                    # feed's missing-data error before deriving anything.
                    pass
                case _:
                    assert_never(state)

        return queries.predict_flow_at_time(self._feeds, self.config, t)
