"""Deterministic served frames and snapshots for the snapshot tests.

Frames have the shape the feeds publish: a naive station-local `time` index
and the columns each Pandera model requires.
"""

import datetime
import json
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Literal
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from shallweswim.clients.coops import CoopsApi
from shallweswim.core import derived, feeds, plot_jobs
from shallweswim.core.feed_state import FeedRunResult
from shallweswim.core.feeds import FeedName, PlotName
from shallweswim.core.manager import LocationDataManager
from shallweswim.snapshot.model import (
    FeedFailure,
    FeedHold,
    FeedSnapshot,
    FetchedFeedMetadata,
    LocationSnapshot,
    PlotSnapshot,
    Snapshot,
)
from shallweswim.types import TIDE_TYPE_CATEGORIES
from tests.conftest import TEST_CONFIG_FULL
from tests.helpers import seed_feed

FETCHED_AT = datetime.datetime(2026, 6, 1, 12, 0, 5, tzinfo=datetime.UTC)
# The same instant as the naive UTC clock the feeds keep.
FETCHED = FETCHED_AT.replace(tzinfo=None)
RETRY_AT = datetime.datetime(2026, 9, 13, 16, 10, 0, tzinfo=datetime.UTC)
# When a fixture failure happened: after FETCHED_AT, before RETRY_AT.
FAILED_AT = datetime.datetime(2026, 9, 13, 16, 0, 0, tzinfo=datetime.UTC)


def _naive_index(times: list[datetime.datetime]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(times, name="time")


def live_temps_frame(offset: float = 0.0) -> pd.DataFrame:
    """A day of six-minute readings; `offset` shifts every value."""
    start = datetime.datetime(2026, 6, 1)
    times = [start + datetime.timedelta(minutes=6 * i) for i in range(240)]
    values = [68.0 + offset + math.sin(i / 20) for i in range(240)]
    return pd.DataFrame({"water_temp": values}, index=_naive_index(times))


def historic_temps_frame() -> pd.DataFrame:
    """Ten days resampled hourly, as the historical feed publishes, with gaps."""
    start = datetime.datetime(2026, 1, 1)
    times = [start + datetime.timedelta(hours=i) for i in range(240) if i % 7 != 3]
    values = [50.0 + (i % 24) / 4 for i in range(len(times))]
    frame = pd.DataFrame({"water_temp": values}, index=_naive_index(times))
    frame.loc[frame.index[10:14], "water_temp"] = np.nan
    return frame.resample("h").mean()


def tides_frame() -> pd.DataFrame:
    start = datetime.datetime(2026, 6, 1, 3, 12)
    times = [start + datetime.timedelta(hours=6 * i, minutes=13 * i) for i in range(4)]
    return pd.DataFrame(
        {
            "prediction": [-0.5, 1.2, -0.3, 1.4],
            "type": pd.Categorical(
                ["low", "high", "low", "high"], categories=TIDE_TYPE_CATEGORIES
            ),
        },
        index=_naive_index(times),
    )


def currents_frame() -> pd.DataFrame:
    start = datetime.datetime(2026, 6, 1)
    times = [start + datetime.timedelta(minutes=i) for i in range(360)]
    values = [1.5 * math.sin(i * math.pi / 360) for i in range(360)]
    return pd.DataFrame({"velocity": values}, index=_naive_index(times))


FRAMES = {
    FeedName.LIVE_TEMPS: live_temps_frame,
    FeedName.HISTORIC_TEMPS: historic_temps_frame,
    FeedName.TIDES: tides_frame,
    FeedName.CURRENTS: currents_frame,
}


def fresh_manager() -> LocationDataManager:
    """A manager for the full test location whose feeds have never updated."""
    return LocationDataManager(
        TEST_CONFIG_FULL,
        clients={"coops": MagicMock(spec=CoopsApi)},
        process_pool=MagicMock(spec=ProcessPoolExecutor),
    )


def seeded_manager() -> LocationDataManager:
    """A manager for the full test location whose real feeds hold FRAMES.

    Every feed looks as if it had just updated at FETCHED, the historical feed
    has a two-year cache, and every plot is present.
    """
    manager = fresh_manager()
    for feed_name, build in FRAMES.items():
        feed = manager._feeds[feed_name]
        assert feed is not None
        seed_feed(feed, build(), FETCHED)
    historic = manager._feeds[feeds.FeedName.HISTORIC_TEMPS]
    assert isinstance(historic, feeds.HistoricalTempsFeed)
    # The archive held both years this refresh, and the top-up captured this one.
    historic.restore_hydration(
        feeds.HydrationResult(
            required_years=(2025, 2026),
            fetched_years=(2026,),
            available_years=(2025, 2026),
            failed_years={},
            frames={2025: historic.values, 2026: historic.values},
        )
    )
    seed_plots(
        manager,
        {
            feeds.PlotName.LIVE_TEMPS: b"<svg>live</svg>",
            feeds.PlotName.HISTORIC_TEMPS_2MO: b"<svg>2mo</svg>",
            feeds.PlotName.HISTORIC_TEMPS_12MO: b"<svg>12mo</svg>",
        },
    )
    return manager


def seed_plots(manager: LocationDataManager, plots: dict[PlotName, bytes]) -> None:
    """Make `plots` the manager's Ready plots, drawn from each feed's frame."""
    by_feed: dict[FeedName, dict[PlotName, bytes]] = {}
    for plot_name, data in plots.items():
        by_feed.setdefault(plot_jobs.PLOT_SOURCE_FEEDS[plot_name], {})[plot_name] = data
    manager._plot_jobs = {}
    for feed_name, feed_plots in by_feed.items():
        version = derived.frame_version(manager._feeds[feed_name])
        assert version is not None
        manager._plot_jobs[feed_name] = plot_jobs.Ready(
            plots=feed_plots, for_version=version
        )


def feed_failure(
    feed_name: FeedName,
    *,
    source_identity: str | None = None,
    consecutive_failures: int = 1,
    last_error: str = "station 8518750 returned no data",
    next_fetch_after: datetime.datetime | None = RETRY_AT,
    failed_at: datetime.datetime = FAILED_AT,
) -> FeedFailure:
    """What one run learned about a configured feed that produced no data."""
    return FeedFailure(
        source_identity=source_identity or f"coops:{feed_name}:8518750",
        consecutive_failures=consecutive_failures,
        last_error=last_error,
        next_fetch_after=next_fetch_after,
        failed_at=failed_at,
    )


def feed_hold(
    feed_name: FeedName,
    *,
    source_identity: str | None = None,
    result: Literal[FeedRunResult.HELD, FeedRunResult.UNREACHED] = FeedRunResult.HELD,
) -> FeedHold:
    """A configured feed the run did not fetch: not due, or never reached."""
    return FeedHold(
        source_identity=source_identity or f"coops:{feed_name}:8518750",
        result=result,
    )


def feed_metadata(
    feed_name: FeedName,
    frame: pd.DataFrame,
    *,
    fetch_timestamp: datetime.datetime = FETCHED_AT,
) -> FetchedFeedMetadata:
    return FetchedFeedMetadata(
        source_identity=f"coops:{feed_name}:8518750",
        fetch_timestamp=fetch_timestamp,
        next_fetch_after=fetch_timestamp + datetime.timedelta(minutes=10),
        expiration_seconds=600.0,
        record_count=len(frame),
        timezone="US/Eastern",
        historical=None,
    )


def sample_snapshot(
    *,
    live_offset: float = 0.0,
    live_fetch_timestamp: datetime.datetime = FETCHED_AT,
    failures: dict[FeedName, FeedFailure] | None = None,
    holds: dict[FeedName, FeedHold] | None = None,
) -> Snapshot:
    """One location with every feed and plot; ten distinct objects in all.

    A feed named in `failures` or `holds` is reported as the builder reports
    one that produced no data: no frame and no plot drawn from it, plus the
    record saying whether the run learned a failure or never fetched it.
    """
    frames = {name: build() for name, build in FRAMES.items()}
    frames[FeedName.LIVE_TEMPS] = live_temps_frame(live_offset)
    feeds = {
        name: FeedSnapshot(
            frame=frame,
            metadata=feed_metadata(
                name,
                frame,
                fetch_timestamp=(
                    live_fetch_timestamp if name is FeedName.LIVE_TEMPS else FETCHED_AT
                ),
            ),
        )
        for name, frame in frames.items()
    }
    plots = {
        PlotName.LIVE_TEMPS: PlotSnapshot(
            data=b"<svg>live</svg>",
            feed=FeedName.LIVE_TEMPS,
            feed_fetch_timestamp=live_fetch_timestamp,
        ),
        PlotName.HISTORIC_TEMPS_2MO: PlotSnapshot(
            data=b"<svg>2mo</svg>",
            feed=FeedName.HISTORIC_TEMPS,
            feed_fetch_timestamp=FETCHED_AT,
        ),
        PlotName.HISTORIC_TEMPS_12MO: PlotSnapshot(
            data=b"<svg>12mo</svg>",
            feed=FeedName.HISTORIC_TEMPS,
            feed_fetch_timestamp=FETCHED_AT,
        ),
    }
    failed = failures or {}
    held = holds or {}
    unpublished = {*failed, *held}
    return Snapshot(
        locations={
            "nyc": LocationSnapshot(
                feeds={
                    name: feed
                    for name, feed in feeds.items()
                    if name not in unpublished
                },
                plots={
                    name: plot
                    for name, plot in plots.items()
                    if plot.feed not in unpublished
                },
                failures=dict(failed),
                holds=dict(held),
            )
        }
    )


SAMPLE_OBJECT_COUNT = len(FRAMES) + 3


def schema_v1_manifest(
    generation_id: str,
    published_at: datetime.datetime,
    object_keys: list[str],
) -> bytes:
    """A manifest as schema version 1 wrote it, one feed entry per object key.

    Its feed entries carry no `state` and always carry the failure fields, so
    the current model rejects it; readers must treat it as superseded.
    """
    feeds_json = {
        name.value: {
            "key": key,
            "size_bytes": 1,
            "source_identity": f"coops:{name.value}:8518750",
            "fetch_timestamp": published_at.isoformat(),
            "next_fetch_after": None,
            "expiration_seconds": 600.0,
            "record_count": 1,
            "consecutive_failures": 0,
            "last_error": None,
            "timezone": "US/Eastern",
            "historical": None,
        }
        for name, key in zip(FeedName, object_keys, strict=False)
    }
    return json.dumps(
        {
            "schema_version": 1,
            "generation_id": generation_id,
            "published_at": published_at.isoformat(),
            "previous_generation_id": None,
            "locations": {"nyc": {"feeds": feeds_json, "plots": {}}},
        }
    ).encode()
