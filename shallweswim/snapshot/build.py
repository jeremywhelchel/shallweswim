"""Build a location's in-memory snapshot from its data manager."""

import datetime

from shallweswim.core import feed_state, feeds, plot_jobs
from shallweswim.core.manager import LocationDataManager
from shallweswim.snapshot.model import (
    FailingFeedMetadata,
    FeedFailure,
    FeedHold,
    FeedMetadata,
    FeedSnapshot,
    FetchedFeedMetadata,
    LocationSnapshot,
    PlotSnapshot,
)

# The feed each plot is drawn from, as the manager's plot jobs define it.
PLOT_SOURCE_FEEDS = plot_jobs.PLOT_SOURCE_FEEDS


def _as_utc(timestamp: datetime.datetime) -> datetime.datetime:
    """Make a feed's naive UTC scheduling timestamp explicit for the manifest."""
    return timestamp.replace(tzinfo=datetime.UTC)


def build_location_snapshot(
    manager: LocationDataManager, *, now: datetime.datetime
) -> LocationSnapshot:
    """Capture the serving state a manager currently holds.

    Every feed configured for the location is reported exactly once, by its
    `feed_state.run_result`: one the run did not attempt, whether held (not
    due, including restored failing and not due) or unreached (due but never
    reached by the cycle), as a hold recording which; one that holds a frame
    with its served frame and metadata, a fetched entry when fetched and a
    failing one when failing with a frame fetched earlier in this process;
    and one whose attempt this run failed with no frame as a failure carrying
    its own failure count, error, and retry time, so manifest assembly can
    carry the last published entry forward in either case. Feeds that are not
    configured for the location are absent. Every generated plot is published
    with the fetch timestamp of the feed frame it was actually drawn from,
    which is older than the published frame when the feed refreshed after the
    plot was submitted.

    Args:
        manager: The location's data manager.
        now: Naive UTC instant the cycle began, after schedule restoration,
            which `feed_state.run_result` judges a restored feed's due time
            against; the run summary classifies with the same instant.

    Returns:
        The location's feeds, failures, and plots ready for serialization.

    Raises:
        ValueError: If the location timezone has no IANA name, or a plot exists
            for a feed that has no data.
    """
    timezone = getattr(manager.config.timezone, "zone", None)
    if not isinstance(timezone, str):
        raise ValueError(f"Location {manager.config.code} timezone has no zone name")

    status = manager.status
    snapshot_feeds: dict[feeds.FeedName, FeedSnapshot] = {}
    snapshot_failures: dict[feeds.FeedName, FeedFailure] = {}
    snapshot_holds: dict[feeds.FeedName, FeedHold] = {}
    for feed_name in feeds.FeedName:
        # The manager exposes no accessor for the feed objects themselves, and
        # a feed's citation key and status are what a failure record holds.
        feed = manager._feeds.get(feed_name)
        if feed is None:
            continue
        feed_status = status.feeds[feed_name]
        state = feed.state
        match feed_state.run_result(state, now):
            case (
                feed_state.FeedRunResult.HELD | feed_state.FeedRunResult.UNREACHED
            ) as result:
                snapshot_holds[feed_name] = FeedHold(
                    source_identity=feed.feed_config.citation_key, result=result
                )
                continue
            case feed_state.FeedRunResult.FETCHED | feed_state.FeedRunResult.FAILED:
                pass
        if isinstance(state, feed_state.Failing) and state.last_good is None:
            snapshot_failures[feed_name] = FeedFailure(
                source_identity=feed.feed_config.citation_key,
                consecutive_failures=state.failures,
                last_error=state.error,
                next_fetch_after=_as_utc(state.due_at),
            )
            continue
        assert feed_status.fetch_timestamp is not None
        frame = manager.get_feed_values(feed_name)
        # The feed's own citation key names what capture archives for it, and
        # identifies the source a carried-forward entry must still match.
        source_identity = feed.feed_config.citation_key
        fetch_timestamp = _as_utc(feed_status.fetch_timestamp)
        next_fetch_after = (
            None
            if feed_status.next_fetch_after is None
            else _as_utc(feed_status.next_fetch_after)
        )
        metadata: FeedMetadata
        if isinstance(state, feed_state.Failing):
            # Failing with the frame this process fetched before the failure.
            metadata = FailingFeedMetadata(
                source_identity=source_identity,
                fetch_timestamp=fetch_timestamp,
                next_fetch_after=next_fetch_after,
                expiration_seconds=feed_status.expiration_seconds,
                record_count=len(frame),
                consecutive_failures=state.failures,
                last_error=state.error,
                timezone=timezone,
                historical=feed_status.historical_temp_status,
            )
        else:
            metadata = FetchedFeedMetadata(
                source_identity=source_identity,
                fetch_timestamp=fetch_timestamp,
                next_fetch_after=next_fetch_after,
                expiration_seconds=feed_status.expiration_seconds,
                record_count=len(frame),
                timezone=timezone,
                historical=feed_status.historical_temp_status,
            )
        snapshot_feeds[feed_name] = FeedSnapshot(frame=frame, metadata=metadata)

    snapshot_plots: dict[feeds.PlotName, PlotSnapshot] = {}
    for plot_name, source_feed in PLOT_SOURCE_FEEDS.items():
        data = manager.get_plot(plot_name)
        version = manager.get_plot_version(plot_name)
        if data is None or version is None:
            continue
        if source_feed not in snapshot_feeds:
            raise ValueError(
                f"Location {manager.config.code} has plot {plot_name} "
                f"but no {source_feed} data"
            )
        snapshot_plots[plot_name] = PlotSnapshot(
            data=data,
            feed=source_feed,
            # The plot job records the frame it drew, so a plot that predates
            # the feed's latest refresh says so rather than claiming that frame.
            feed_fetch_timestamp=_as_utc(version.fetch_timestamp),
        )

    return LocationSnapshot(
        feeds=snapshot_feeds,
        plots=snapshot_plots,
        failures=snapshot_failures,
        holds=snapshot_holds,
    )
