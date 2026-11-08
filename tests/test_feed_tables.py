"""Every table keyed by feed or plot name covers every name.

A feed or plot name added to the enums must appear in each table that
dispatches on it, or the cycle, the schedule, the snapshot loader, or the plot
harvest meets a KeyError in production. The update cycle iterates `FeedName`
itself, so it needs no table here.
"""

from unittest.mock import MagicMock

import pytest

from shallweswim import config as config_lib
from shallweswim.clients import create_api_clients
from shallweswim.core import plot_jobs
from shallweswim.core.feeds import FeedName, PlotName
from shallweswim.core.manager import EXPIRATION_PERIODS, build_feeds
from shallweswim.snapshot.serialize import FEED_DATA_MODELS


@pytest.mark.parametrize(
    ("table", "names"),
    [
        pytest.param(EXPIRATION_PERIODS, set(FeedName), id="expiration_periods"),
        pytest.param(FEED_DATA_MODELS, set(FeedName), id="feed_data_models"),
        pytest.param(
            plot_jobs.PLOT_SOURCE_FEEDS, set(PlotName), id="plot_source_feeds"
        ),
    ],
)
def test_table_covers_every_name(table: dict[object, object], names: set) -> None:
    assert set(table) == names


@pytest.mark.parametrize("code", sorted(config_lib.CONFIGS))
def test_configured_feeds_validate_with_the_model_their_snapshot_loads_with(
    code: str,
) -> None:
    """A published frame is validated on load by FEED_DATA_MODELS, not the feed."""
    clients = create_api_clients(MagicMock())
    built = build_feeds(config_lib.CONFIGS[code], clients)

    for feed_name, feed in built.items():
        if feed is not None:
            assert feed.data_model is FEED_DATA_MODELS[feed_name], feed_name
