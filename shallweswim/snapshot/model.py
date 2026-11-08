"""Snapshot manifest and in-memory serving-state models.

The manifest models are the durable JSON contract: every field is validated
strictly and unknown fields are rejected, so a manifest written by one version
of the publisher cannot be silently misread by another. The in-memory models
hold the same metadata next to the frames and plot bytes they describe, before
serialization on publish and after deserialization on load.

A feed entry carries its own `state` discriminator, `fetched` or `failing`,
and only a failing entry has the failure fields, so restoring a feed's state
from it is a match on the variant. `SCHEMA_VERSION` names this contract; a
manifest an older version wrote is a `SupersededManifest` (see
`store.SnapshotStore.read_manifest`).
"""

import dataclasses
import datetime
import re
from typing import Annotated, Literal

import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from shallweswim.api_types import HistoricalTempStatus
from shallweswim.core.feed_state import FeedRunResult
from shallweswim.core.feeds import FeedName, PlotName

SCHEMA_VERSION = 2

# A run id becomes a manifest key segment, so it is limited to characters that
# every object store accepts verbatim.
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def generation_id(published_at: datetime.datetime, run_id: str) -> str:
    """Return the sortable, unique generation id `<published_at>-<run_id>`.

    Args:
        published_at: Timezone-aware publication instant; rendered in UTC to
            whole seconds, so overlapping publishers starting within the same
            second rely on distinct run ids to stay distinct.
        run_id: The publishing job's run identifier.

    Raises:
        ValueError: If `published_at` is naive or `run_id` is empty or contains
            characters that are not portable inside an object key.
    """
    if published_at.tzinfo is None:
        raise ValueError("published_at must be timezone-aware")
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"Invalid run_id: {run_id!r}")
    stamp = published_at.astimezone(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{run_id}"


class _ManifestModel(BaseModel):
    """Shared strictness for every manifest component."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class _FeedMetadataFields(_ManifestModel):
    """The per-feed serving state every entry carries, whatever its state."""

    source_identity: str = Field(..., description="The feed's citation_key")
    fetch_timestamp: AwareDatetime = Field(
        ..., description="When the served frame was fetched"
    )
    next_fetch_after: AwareDatetime | None = Field(
        ..., description="Next scheduled refresh or retry, if the feed refreshes"
    )
    expiration_seconds: float | None = Field(
        ..., description="Configured refresh cadence in seconds, if any"
    )
    record_count: int = Field(..., ge=0, description="Rows in the served frame")
    timezone: str = Field(
        ..., description="IANA zone name of the naive station-local time index"
    )
    historical: HistoricalTempStatus | None = Field(
        ...,
        description=(
            "Year diagnostics for the historical temperature feed: the years "
            "the archive held and the year its top-up capture fetched"
        ),
    )


class FetchedFeedMetadata(_FeedMetadataFields):
    """A feed whose last attempt succeeded: it carries no failure fields."""

    state: Literal["fetched"] = "fetched"


class FailingFeedMetadata(_FeedMetadataFields):
    """A feed whose last attempts failed; the served frame is its last good one."""

    state: Literal["failing"] = "failing"
    consecutive_failures: int = Field(
        ..., ge=1, description="Failed fetch attempts since the last success"
    )
    last_error: str = Field(
        ..., description="Sanitized message of the last failed attempt"
    )


# Per-feed serving state that lives in the manifest rather than an object,
# discriminated by `state`.
type FeedMetadata = FetchedFeedMetadata | FailingFeedMetadata


class _StoredObjectFields(_ManifestModel):
    """The content-addressed object a feed entry serves its frame from."""

    key: str = Field(..., description="Content-addressed Parquet object key")
    size_bytes: int = Field(..., ge=0, description="Object size in bytes")


class FetchedFeedObject(FetchedFeedMetadata, _StoredObjectFields):
    """One served feed frame of a fetched feed: its object plus metadata."""


class FailingFeedObject(FailingFeedMetadata, _StoredObjectFields):
    """One served feed frame of a failing feed: its object plus metadata."""


# One served feed frame, discriminated by `state`: a failing entry carries the
# failure fields and a fetched entry cannot.
type FeedObject = FetchedFeedObject | FailingFeedObject


class PlotObject(_ManifestModel):
    """One plot SVG and the feed state it was drawn from."""

    key: str = Field(..., description="Content-addressed SVG object key")
    size_bytes: int = Field(..., ge=0, description="Object size in bytes")
    feed: FeedName = Field(..., description="The feed the plot was drawn from")
    feed_fetch_timestamp: AwareDatetime = Field(
        ..., description="That feed's fetch timestamp when the plot was drawn"
    )


class LocationManifest(_ManifestModel):
    """Every published feed and plot of one location."""

    feeds: dict[
        FeedName,
        Annotated[FetchedFeedObject | FailingFeedObject, Field(discriminator="state")],
    ]
    plots: dict[PlotName, PlotObject]


class Manifest(_ManifestModel):
    """One immutable snapshot generation."""

    schema_version: int = Field(..., ge=1)
    generation_id: str
    published_at: AwareDatetime
    previous_generation_id: str | None
    locations: dict[str, LocationManifest]


class CurrentPointer(_ManifestModel):
    """The contents of `published/current.json`."""

    manifest_key: str
    generation_id: str


class ManifestHeader(BaseModel):
    """The fields every schema version of a manifest carries.

    It ignores everything else, so it parses a manifest of any version and a
    reader can learn the version before committing to the full model.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: int = Field(..., ge=1)
    generation_id: str
    published_at: AwareDatetime


@dataclasses.dataclass(frozen=True)
class SupersededManifest:
    """A manifest an older schema version wrote, which this code does not read.

    The upgrade to a new schema version is a cutover: such a manifest is
    superseded, never migrated. The job publishes as if no generation existed,
    the web serves nothing from it, and the sweep collects it by its age.
    """

    header: ManifestHeader


@dataclasses.dataclass(frozen=True)
class FeedSnapshot:
    """A served frame and the manifest metadata describing it.

    It satisfies `core.serving.FeedData`, so the query functions read a loaded
    snapshot feed exactly as they read a fetched feed.
    """

    frame: pd.DataFrame
    metadata: FeedMetadata

    @property
    def has_data(self) -> bool:
        """Always True: a snapshot feed exists only when its frame does."""
        return True

    @property
    def values(self) -> pd.DataFrame:
        """The served frame."""
        return self.frame


@dataclasses.dataclass(frozen=True)
class PlotSnapshot:
    """A plot SVG and the feed state it was drawn from."""

    data: bytes
    feed: FeedName
    feed_fetch_timestamp: datetime.datetime


@dataclasses.dataclass(frozen=True)
class FeedFailure:
    """A configured feed whose attempt this run failed, leaving it no frame.

    It records the feed's failure state: its failure count, restored from the
    base generation and advanced by this run's failure, its last error, and
    its next retry, and when the failure happened (`failed_at`, timezone-aware
    UTC), which assembly compares with the base entry's fetch timestamp. A
    restored failing feed the run did not attempt is a `FeedHold`, not a
    failure. Manifest assembly resolves everything else against the
    base generation, requiring the base entry's `source_identity` to match
    before carrying it forward.
    """

    source_identity: str
    consecutive_failures: int
    last_error: str
    next_fetch_after: datetime.datetime | None
    failed_at: datetime.datetime


@dataclasses.dataclass(frozen=True)
class FeedHold:
    """A configured feed the run did not attempt.

    `result` says why, as `feed_state.run_result` classified it. `HELD`: the
    run restored the feed's scheduled fetch or retry time from the current
    generation and found it after the next run starts, which includes a feed
    restored as failing whose next ladder retry is not due. `UNREACHED`: the
    feed was due but the serving cycle never reached it. Either way the run
    never attempted a fetch, so it learned nothing about the feed: manifest
    assembly copies the base entry unchanged, failure fields included, and
    the feed's plots follow it. Only the freshness event tells the two apart:
    a held feed is current by its own schedule unless its carried entry is
    failing, and an unreached one is carried.
    """

    source_identity: str
    result: Literal[FeedRunResult.HELD, FeedRunResult.UNREACHED]


@dataclasses.dataclass(frozen=True)
class LocationSnapshot:
    """One location's serving state, keyed the way the manager keys it.

    Every configured feed appears exactly once: in `feeds` when it holds data,
    in `holds` when the run did not attempt it (held or unreached), and in
    `failures` when this
    run's attempt failed and it has no frame.
    """

    feeds: dict[FeedName, FeedSnapshot]
    plots: dict[PlotName, PlotSnapshot]
    failures: dict[FeedName, FeedFailure] = dataclasses.field(default_factory=dict)
    holds: dict[FeedName, FeedHold] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """The serving state of every location to publish as one generation."""

    locations: dict[str, LocationSnapshot]
