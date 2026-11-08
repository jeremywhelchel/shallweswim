"""A feed's plot job as one explicit state, and its pure transitions.

The manager keeps one job per plotted feed, in exactly one of three states:

- `Pending`: a worker was submitted at `submitted_at` to draw the frame at
  `for_version`, and has not been harvested.
- `Ready`: the plots drawn from the frame at `for_version`.
- `Failed`: the worker for `for_version` raised, returned a malformed result,
  or was abandoned after `PLOT_HARD_TIMEOUT`, in serving cycle `cycle`.

A feed with no job has never been submitted. `Pending` and `Failed` keep the
last `Ready` job, whose plots are served until a new one replaces them. A plot
is stale when its job's `for_version` differs from the feed's current frame
version; staleness is derived, never stored. Transitions take the clock and
the cycle as parameters. See ARCHITECTURE.md section 5, "Plot Generation".
"""

import asyncio
import dataclasses
import datetime
from collections.abc import Mapping
from typing import Any, assert_never

from shallweswim.core.derived import FrameVersion
from shallweswim.core.feeds import FeedName, PlotName

# The plots each feed's worker draws, keyed by the name its result uses.
# A live worker returns the SVG bytes alone, under the key None.
PLOT_RESULT_KEYS: dict[FeedName, dict[str | None, PlotName]] = {
    FeedName.LIVE_TEMPS: {None: PlotName.LIVE_TEMPS},
    FeedName.HISTORIC_TEMPS: {
        "2mo": PlotName.HISTORIC_TEMPS_2MO,
        "12mo": PlotName.HISTORIC_TEMPS_12MO,
    },
}

# The feed each plot is drawn from.
PLOT_SOURCE_FEEDS: dict[PlotName, FeedName] = {
    plot_name: feed_name
    for feed_name, keys in PLOT_RESULT_KEYS.items()
    for plot_name in keys.values()
}


@dataclasses.dataclass(frozen=True)
class Ready:
    """The plots drawn from the frame at `for_version`.

    Attributes:
        plots: SVG bytes for every plot the feed's worker draws.
        for_version: The frame the plots were drawn from.
    """

    plots: Mapping[PlotName, bytes]
    for_version: FrameVersion


@dataclasses.dataclass(frozen=True, eq=False)
class Pending:
    """A submitted worker not yet harvested.

    Attributes:
        future: The executor future; it cannot be cancelled.
        submitted_at: Naive UTC instant of submission.
        for_version: The frame the worker was given.
        last_ready: The plots served meanwhile, if any.
    """

    future: asyncio.Future[Any]
    submitted_at: datetime.datetime
    for_version: FrameVersion
    last_ready: Ready | None


@dataclasses.dataclass(frozen=True)
class Failed:
    """The worker for `for_version` produced no plots.

    Attributes:
        at: Naive UTC instant the failure was harvested.
        for_version: The frame the worker was given.
        cycle: The manager's serving cycle the failure was harvested in.
        last_ready: The plots still served, if any.
    """

    at: datetime.datetime
    for_version: FrameVersion
    cycle: int
    last_ready: Ready | None


type PlotJob = Pending | Ready | Failed


class MalformedPlotResult(ValueError):
    """A worker returned something other than its feed's plots."""


def validate_result(feed_name: FeedName, result: object) -> dict[PlotName, bytes]:
    """Return a worker's result as plot bytes by plot name.

    Args:
        feed_name: The feed the worker drew.
        result: What the worker returned.

    Returns:
        SVG bytes for every plot the feed draws.

    Raises:
        MalformedPlotResult: If the result is not the feed's plot bytes.
    """
    keys = PLOT_RESULT_KEYS[feed_name]
    if None in keys:
        if not isinstance(result, bytes):
            raise MalformedPlotResult(
                f"{feed_name} plot result is {type(result).__name__}, not bytes"
            )
        return {keys[None]: result}
    if not isinstance(result, Mapping):
        raise MalformedPlotResult(
            f"{feed_name} plot result is {type(result).__name__}, not a mapping"
        )
    plots: dict[PlotName, bytes] = {}
    for key, plot_name in keys.items():
        value = result.get(key)
        if not isinstance(value, bytes):
            raise MalformedPlotResult(f"{feed_name} plot result has no bytes at {key}")
        plots[plot_name] = value
    return plots


def served(job: PlotJob | None) -> Ready | None:
    """Return the plots a job serves now, if any."""
    match job:
        case None:
            return None
        case Ready():
            return job
        case Pending(last_ready=last_ready) | Failed(last_ready=last_ready):
            return last_ready
        case _:
            assert_never(job)


def should_submit(job: PlotJob | None, version: FrameVersion, cycle: int) -> bool:
    """Whether a feed whose frame is at `version` needs a new worker.

    A failed job is not retried for the same frame within the cycle it failed
    in, so a failure costs at most one submission per serving cycle; a new
    frame, or the next cycle, may submit again.

    Args:
        job: The feed's current job, or None if it has none.
        version: The feed's current frame version.
        cycle: The manager's current serving cycle.

    Returns:
        True if a worker should be submitted for `version`.
    """
    match job:
        case None:
            return True
        case Pending():
            return False
        case Ready(for_version=for_version):
            return for_version != version
        case Failed(for_version=for_version, cycle=failed_cycle):
            return for_version != version or failed_cycle != cycle
        case _:
            assert_never(job)


def submitted(
    job: PlotJob | None,
    future: asyncio.Future[Any],
    now: datetime.datetime,
    version: FrameVersion,
) -> Pending:
    """Return the job after submitting a worker for `version`."""
    return Pending(
        future=future,
        submitted_at=now,
        for_version=version,
        last_ready=served(job),
    )


def succeeded(job: Pending, plots: Mapping[PlotName, bytes]) -> Ready:
    """Return the job after its worker's validated result is harvested."""
    return Ready(plots=dict(plots), for_version=job.for_version)


def failed(job: Pending, now: datetime.datetime, cycle: int) -> Failed:
    """Return the job after its worker failed or was abandoned."""
    return Failed(
        at=now, for_version=job.for_version, cycle=cycle, last_ready=job.last_ready
    )


def is_abandoned(
    job: Pending, now: datetime.datetime, hard_timeout: datetime.timedelta
) -> bool:
    """Whether a still-running worker has run past the hard timeout."""
    return not job.future.done() and now - job.submitted_at > hard_timeout
