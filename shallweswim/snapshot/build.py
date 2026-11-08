"""Build a location's in-memory snapshot from its data manager."""

import datetime
from typing import assert_never

from shallweswim.core import feed_state, feeds, plot_jobs
from shallweswim.core.manager import LocationDataManager
from shallweswim.snapshot.model import (
    FeedFailure,
    FeedHold,
    FeedMetadata,
    FeedSnapshot,
    LocationSnapshot,
    PlotSnapshot,
)

# The feed each plot is drawn from, as the manager's plot jobs define it.
PLOT_SOURCE_FEEDS = plot_jobs.PLOT_SOURCE_FEEDS


def _as_utc(timestamp: datetime.datetime) -> datetime.datetime:
    """Make a feed's naive UTC scheduling timestamp explicit for the manifest."""
    return timestamp.replace(tzinfo=datetime.UTC)


def is_held(feed: feeds.Feed) -> bool:
    """Whether the run left this feed on the generation it was restored from.

    A feed the run did not attempt is held: one restored as not yet due
    (`Held`), and one the cycle never reached (`Unfetched`). Either way the run
    learned nothing about it, so the base entry is carried unchanged. The run
    summary counts a held feed as published, because the generation it was
    restored from keeps serving its frame.

    Args:
        feed: A configured feed after the run's serving cycle.

    Returns:
        True if the run did not attempt the feed.
    """
    match feed.state:
        case feed_state.Unfetched() | feed_state.Held():
            return True
        case feed_state.Fetched() | feed_state.Failing():
            return False
        case _:
            assert_never(feed.state)


def build_location_snapshot(manager: LocationDataManager) -> LocationSnapshot:
    """Capture the serving state a manager currently holds.

    Every feed configured for the location is reported exactly once, by its
    state after the cycle: one that holds a frame (fetched, or failing with a
    frame fetched earlier in this process) with its served frame and status
    metadata; one the run did not attempt, whether not due or never reached, as
    a hold; and one failing with no frame as a failure carrying its own failure
    count, error, and retry time, so manifest assembly can carry the last
    published entry forward in either case. Feeds that are not configured for
    the location are absent. Every generated plot is published with the fetch
    timestamp of the feed frame it was actually drawn from, which is older than
    the published frame when the feed refreshed after the plot was submitted.

    Args:
        manager: The location's data manager.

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
        match feed.state:
            case feed_state.Unfetched() | feed_state.Held():
                snapshot_holds[feed_name] = FeedHold(
                    source_identity=feed.feed_config.citation_key
                )
                continue
            case feed_state.Failing(last_good=None) as failing:
                snapshot_failures[feed_name] = FeedFailure(
                    source_identity=feed.feed_config.citation_key,
                    consecutive_failures=failing.failures,
                    last_error=failing.error,
                    next_fetch_after=_as_utc(failing.due_at),
                )
                continue
            case feed_state.Fetched() | feed_state.Failing():
                pass
            case _:
                assert_never(feed.state)
        assert feed_status.fetch_timestamp is not None
        frame = manager.get_feed_values(feed_name)
        snapshot_feeds[feed_name] = FeedSnapshot(
            frame=frame,
            metadata=FeedMetadata(
                # The feed's own citation key names what capture archives for
                # it, and identifies the source a carried-forward entry must
                # still match.
                source_identity=feed.feed_config.citation_key,
                fetch_timestamp=_as_utc(feed_status.fetch_timestamp),
                next_fetch_after=(
                    None
                    if feed_status.next_fetch_after is None
                    else _as_utc(feed_status.next_fetch_after)
                ),
                expiration_seconds=feed_status.expiration_seconds,
                record_count=len(frame),
                consecutive_failures=feed_status.consecutive_failures,
                last_error=feed_status.error,
                timezone=timezone,
                historical=feed_status.historical_temp_status,
            ),
        )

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
