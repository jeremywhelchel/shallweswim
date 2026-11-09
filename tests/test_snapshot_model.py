"""Manifest model contract: strict JSON round trips and generation ids."""

import datetime
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from shallweswim.api_types import HistoricalTempStatus
from shallweswim.core import plot_jobs
from shallweswim.core.feeds import FeedName, PlotName
from shallweswim.snapshot.model import (
    SCHEMA_VERSION,
    CurrentPointer,
    FailingFeedObject,
    FetchedFeedObject,
    LocationManifest,
    Manifest,
    PlotObject,
    generation_id,
)

PUBLISHED_AT = datetime.datetime(2026, 9, 13, 14, 5, 9, tzinfo=datetime.UTC)


def _manifest() -> Manifest:
    fetched = datetime.datetime(2026, 9, 13, 14, 0, 1, 250000, tzinfo=datetime.UTC)
    return Manifest(
        schema_version=SCHEMA_VERSION,
        generation_id="20260913T140509Z-run-1",
        published_at=PUBLISHED_AT,
        previous_generation_id="20260913T130509Z-run-0",
        locations={
            "nyc": LocationManifest(
                feeds={
                    FeedName.HISTORIC_TEMPS: FailingFeedObject(
                        key="published/objects/sha256-ab.parquet",
                        size_bytes=1234,
                        source_identity="coops:temperature:8518750",
                        fetch_timestamp=fetched,
                        next_fetch_after=None,
                        expiration_seconds=None,
                        record_count=87600,
                        consecutive_failures=1,
                        last_error="Station unavailable",
                        timezone="US/Eastern",
                        historical=HistoricalTempStatus(
                            required_years=[2024, 2025, 2026],
                            available_years=[2024, 2025],
                            cached_years=[2024, 2025],
                            missing_years=[2026],
                            fetched_years=[2025],
                            failed_years={2026: "timeout"},
                        ),
                    )
                },
                plots={
                    PlotName.HISTORIC_TEMPS_2MO: PlotObject(
                        key="published/objects/sha256-cd.svg",
                        size_bytes=99,
                        feed=FeedName.HISTORIC_TEMPS,
                        feed_fetch_timestamp=fetched,
                    )
                },
            )
        },
    )


def test_manifest_json_round_trip_is_exact() -> None:
    manifest = _manifest()
    restored = Manifest.model_validate_json(manifest.model_dump_json())

    assert restored == manifest
    feed = restored.locations["nyc"].feeds[FeedName.HISTORIC_TEMPS]
    assert feed.fetch_timestamp.tzinfo is not None
    assert feed.historical is not None
    assert feed.historical.failed_years == {2026: "timeout"}


def _fetched_entry() -> FetchedFeedObject:
    return FetchedFeedObject(
        key="published/objects/sha256-ef.parquet",
        size_bytes=10,
        source_identity="coops:tides:8518750",
        fetch_timestamp=PUBLISHED_AT,
        next_fetch_after=None,
        expiration_seconds=86400.0,
        record_count=4,
        timezone="US/Eastern",
        historical=None,
    )


def test_feed_entries_round_trip_as_their_own_state() -> None:
    manifest = _manifest()
    feeds = dict(manifest.locations["nyc"].feeds)
    feeds[FeedName.TIDES] = _fetched_entry()
    manifest = manifest.model_copy(
        update={
            "locations": {
                "nyc": manifest.locations["nyc"].model_copy(update={"feeds": feeds})
            }
        }
    )
    payload = json.loads(manifest.model_dump_json())
    stored = payload["locations"]["nyc"]["feeds"]

    assert stored["tides"]["state"] == "fetched"
    assert "consecutive_failures" not in stored["tides"]
    assert "last_error" not in stored["tides"]
    assert stored["historic_temps"]["state"] == "failing"
    restored = Manifest.model_validate_json(json.dumps(payload))
    assert restored == manifest
    assert isinstance(
        restored.locations["nyc"].feeds[FeedName.TIDES], FetchedFeedObject
    )
    failing = restored.locations["nyc"].feeds[FeedName.HISTORIC_TEMPS]
    assert isinstance(failing, FailingFeedObject)
    assert failing.consecutive_failures == 1
    assert failing.last_error == "Station unavailable"


@pytest.mark.parametrize(
    ("update", "match"),
    [
        # A fetched entry cannot carry failure fields.
        ({"state": "fetched"}, "consecutive_failures"),
        # A failing entry needs both, with at least one failure.
        ({"last_error": None}, "last_error"),
        ({"consecutive_failures": 0}, "consecutive_failures"),
        # No state, as an older schema version wrote it, or an unknown one.
        ({"state": None}, "state"),
        ({"state": "held"}, "state"),
    ],
)
def test_feed_entry_state_is_enforced(update: dict[str, object], match: str) -> None:
    payload = json.loads(_manifest().model_dump_json())
    entry = payload["locations"]["nyc"]["feeds"]["historic_temps"]
    for field, value in update.items():
        if field == "state" and value is None:
            del entry["state"]
        else:
            entry[field] = value

    with pytest.raises(ValidationError, match=match):
        Manifest.model_validate_json(json.dumps(payload))


def test_fetched_entry_rejects_failure_fields() -> None:
    with pytest.raises(ValidationError, match="consecutive_failures"):
        FetchedFeedObject.model_validate(
            {**_fetched_entry().model_dump(), "consecutive_failures": 1}
        )


def test_current_pointer_json_round_trip() -> None:
    pointer = CurrentPointer(
        manifest_key="published/manifests/20260913T140509Z-run-1.json",
        generation_id="20260913T140509Z-run-1",
    )
    assert CurrentPointer.model_validate_json(pointer.model_dump_json()) == pointer


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("locations", "nyc"),
        ("locations", "nyc", "feeds", "historic_temps"),
        ("locations", "nyc", "plots", "historic_temps_2mo"),
    ],
)
def test_manifest_rejects_unknown_fields(path: tuple[str, ...]) -> None:
    payload = json.loads(_manifest().model_dump_json())
    target = payload
    for segment in path:
        target = target[segment]
    target["unexpected"] = 1

    with pytest.raises(ValidationError, match="unexpected"):
        Manifest.model_validate_json(json.dumps(payload))


def test_pointer_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        CurrentPointer.model_validate_json(
            '{"manifest_key": "k", "generation_id": "g", "extra": true}'
        )


def test_manifest_rejects_naive_timestamps_and_unknown_feeds() -> None:
    payload = json.loads(_manifest().model_dump_json())
    payload["published_at"] = "2026-09-13T14:05:09"
    with pytest.raises(ValidationError, match="published_at"):
        Manifest.model_validate_json(json.dumps(payload))

    payload = json.loads(_manifest().model_dump_json())
    feeds = payload["locations"]["nyc"]["feeds"]
    feeds["wind"] = feeds.pop("historic_temps")
    with pytest.raises(ValidationError, match="wind"):
        Manifest.model_validate_json(json.dumps(payload))


def test_generation_id_combines_utc_second_and_run_id() -> None:
    assert generation_id(PUBLISHED_AT, "run-a1b2") == "20260913T140509Z-run-a1b2"
    eastern = PUBLISHED_AT.astimezone(datetime.timezone(datetime.timedelta(hours=-4)))
    assert generation_id(eastern, "run-a1b2") == "20260913T140509Z-run-a1b2"


@pytest.mark.parametrize("run_id", ["", "run/1", "run 1"])
def test_generation_id_rejects_nonportable_run_ids(run_id: str) -> None:
    with pytest.raises(ValueError, match="run_id"):
        generation_id(PUBLISHED_AT, run_id)


def test_generation_id_rejects_naive_publication_time() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        generation_id(PUBLISHED_AT.replace(tzinfo=None), "run-1")


# The manifest's wire shape each schema version was released with, one golden
# file per version. The model reuses API types and keys on the feed and plot
# enums, so a field added to one of those changes the stored JSON with no edit
# here; the store refuses a newer version and parses an older one as
# superseded, so a shape change without a version bump is read wrongly by one
# side of a deploy.
GOLDEN_DIR = Path(__file__).parent / "data"


def _golden_path(version: int) -> Path:
    return GOLDEN_DIR / f"manifest_v{version}.json"


def _wire_shape_manifest() -> Manifest:
    """A manifest exercising every union branch with every optional field set.

    Each feed name and plot name appears, both feed entry states appear, and
    a fetched and a failing entry each carry historical diagnostics.
    """
    fetched = datetime.datetime(2026, 9, 13, 14, 0, 1, 250000, tzinfo=datetime.UTC)
    next_fetch = datetime.datetime(2026, 9, 13, 14, 10, 0, tzinfo=datetime.UTC)
    historical = HistoricalTempStatus(
        required_years=[2024, 2025, 2026],
        available_years=[2024, 2025],
        cached_years=[2024, 2025],
        missing_years=[2026],
        fetched_years=[2025],
        failed_years={2026: "timeout"},
    )

    def fetched_entry(name: str, **fields: object) -> FetchedFeedObject:
        return FetchedFeedObject.model_validate(
            {
                "key": f"published/objects/sha256-{name}.parquet",
                "size_bytes": 1234,
                "source_identity": f"coops:{name}:8518750",
                "fetch_timestamp": fetched,
                "next_fetch_after": next_fetch,
                "expiration_seconds": 600.0,
                "record_count": 240,
                "timezone": "US/Eastern",
                "historical": None,
                **fields,
            }
        )

    def failing_entry(name: str, **fields: object) -> FailingFeedObject:
        return FailingFeedObject.model_validate(
            {
                "key": f"published/objects/sha256-{name}.parquet",
                "size_bytes": 4321,
                "source_identity": f"coops:{name}:8518750",
                "fetch_timestamp": fetched,
                "next_fetch_after": next_fetch,
                "expiration_seconds": 10800.0,
                "record_count": 87600,
                "timezone": "US/Eastern",
                "historical": None,
                "consecutive_failures": 2,
                "last_error": "Station unavailable",
                **fields,
            }
        )

    plots = {
        plot_name: PlotObject(
            key=f"published/objects/sha256-{plot_name.value}.svg",
            size_bytes=99,
            feed=plot_jobs.PLOT_SOURCE_FEEDS[plot_name],
            feed_fetch_timestamp=fetched,
        )
        for plot_name in PlotName
    }
    return Manifest(
        schema_version=SCHEMA_VERSION,
        generation_id="20260913T140509Z-run-1",
        published_at=PUBLISHED_AT,
        previous_generation_id="20260913T130509Z-run-0",
        locations={
            "nyc": LocationManifest(
                feeds={
                    FeedName.TIDES: fetched_entry("tides"),
                    FeedName.CURRENTS: failing_entry("currents"),
                    FeedName.LIVE_TEMPS: fetched_entry("live"),
                    FeedName.HISTORIC_TEMPS: failing_entry(
                        "historic", historical=historical
                    ),
                },
                plots=plots,
            ),
            "sdf": LocationManifest(
                feeds={
                    FeedName.HISTORIC_TEMPS: fetched_entry(
                        "historic-sdf", historical=historical
                    ),
                },
                plots={},
            ),
        },
    )


def test_every_feed_and_plot_name_is_in_the_wire_shape_manifest() -> None:
    nyc = _wire_shape_manifest().locations["nyc"]
    assert set(nyc.feeds) == set(FeedName)
    assert set(nyc.plots) == set(PlotName)


def test_manifest_wire_shape_matches_the_golden_for_its_version() -> None:
    path = _golden_path(SCHEMA_VERSION)
    message = (
        f"the manifest wire shape changed ({path.name}); a wire change ships "
        "as a reader build that accepts both versions, then a writer build "
        "that bumps SCHEMA_VERSION and records the golden for the new "
        "version; never update the golden under the same version "
        '(DATA_PIPELINE.md, "Changing the manifest schema")'
    )
    assert path.exists(), message
    golden_text = path.read_text()
    fixture = _wire_shape_manifest()

    assert json.loads(fixture.model_dump_json()) == json.loads(golden_text), message
    assert Manifest.model_validate_json(golden_text) == fixture, message
