"""Reachability-aware collection of superseded snapshot generations.

Objects are content-addressed, so a generation published minutes ago may still
reference an object written days ago: age alone can never decide what is
deletable. One sweep therefore marks and sweeps. It reads the current pointer,
keeps that generation whatever its age, keeps every generation published inside
`RETAINED_GENERATION_AGE`, deletes the manifests of the rest, and then deletes
only the objects no retained manifest references and that were created more
than `OBJECT_SAFETY_AGE` ago. The safety window is what protects a publisher
that has written a generation's objects but has not promoted it yet.

The safety window does not protect reuse. Writing an object is create-only, so
a publisher whose frame is already stored references the existing object and
leaves its creation time old. A publisher in another process (an overlapping
job run, or the local entry point and the job on one store) can therefore
reference an old object that no manifest in the sweep's first listing names.
The sweep lists manifests a second time, after listing objects and before
deleting any, and retains every object a manifest new to that listing
references. A publisher writes its manifest before it promotes, so a
generation whose manifest exists by the second listing keeps its objects. What
remains is a manifest written after the second listing that reuses an object
the sweep is about to delete: the window is the sweep's own deletion loop,
seconds, and the publisher's reuse check must also have landed before the
deletion.

A manifest it cannot parse is retained and, because its object references are
then unknown, so is every object. A manifest is never parsable on a later
sweep either, so the block lasts until someone removes it: the sweep returns
outcome `blocked` and logs its event at ERROR naming the manifest. A manifest
a newer schema version wrote is unparsable here too: its references are
unknown, and it may be the generation a newer build serves.

A manifest an older schema version wrote (`SupersededManifest`) does not
block. Schema upgrades are cutovers: this build neither reads nor serves such
a generation, so the sweep reads only its header, retains and deletes it by
the same age rule as any generation (and keeps it while the current pointer
names it), and lets it protect none of its objects. Those objects stay
protected by `OBJECT_SAFETY_AGE` and by every parsable retained manifest that
references them, which includes a generation of this version that reuses one,
so only objects that nothing but superseded generations references become
collectable.

That holds only once this version has promoted a generation. While the
current pointer still names a superseded manifest, the previous build's web
servers may be serving it and must be able to cold-start from it, and routing
traffic back to that build must still work, so the sweep deletes expired
manifests by age as usual but deletes no object at all. It returns outcome
`deferred` and logs its event at WARNING naming the manifest. This is the
state after a new schema version's first run fails to publish; the next run
that promotes ends it.

The sweep deletes nothing it did not list in the same run, so a manifest or an
object written while it works is out of reach until the next one. It runs
inside the publishing cycle, after publication, and isolates its own failures:
`collect_generations` logs one event per run and returns rather than raising,
because the run's outcome belongs to the capture cycle.
"""

import dataclasses
import datetime
import logging
import time

from shallweswim import events
from shallweswim.snapshot.model import Manifest, SupersededManifest
from shallweswim.snapshot.store import CURRENT_KEY, SnapshotStore

# The rollback window, and the window a slow instance could still be loading a
# generation from. Every generation published inside it is kept.
RETAINED_GENERATION_AGE = datetime.timedelta(hours=24)

# An unreferenced object younger than this may belong to a generation whose
# publisher has not promoted it yet. Publication takes under two minutes.
OBJECT_SAFETY_AGE = datetime.timedelta(hours=1)


@dataclasses.dataclass(frozen=True)
class GcResult:
    """What one sweep examined and deleted.

    `outcome` is `success`, `blocked` (an unparsable manifest kept every
    object), `deferred` (the current pointer names a superseded manifest, so
    no object was examined or deleted), or `failed`. `manifests_examined` and
    `objects_examined` are the sizes of the first manifest listing and the
    object listing; `reason` explains a failed, blocked, or deferred outcome.
    """

    outcome: str
    manifests_examined: int
    manifests_deleted: int
    objects_examined: int
    objects_deleted: int
    duration_ms: int
    reason: str | None = None


def _event_fields(result: GcResult) -> dict[str, object]:
    return {
        "component": events.COMPONENT_SNAPSHOT,
        "operation": events.OPERATION_GC,
        "outcome": result.outcome,
        "duration_ms": result.duration_ms,
        "record_count": result.objects_deleted,
    }


def _duration_ms(started_at: float) -> int:
    return max(0, round((time.monotonic() - started_at) * 1000))


def _referenced_keys(manifest: Manifest) -> set[str]:
    """Return every object key one generation's manifest names."""
    keys: set[str] = set()
    for location in manifest.locations.values():
        keys.update(entry.key for entry in location.feeds.values())
        keys.update(entry.key for entry in location.plots.values())
    return keys


async def _read_or_flag(
    store: SnapshotStore, key: str, unparsable: list[str]
) -> Manifest | SupersededManifest | None:
    """Read one listed manifest, recording its key if it will not parse.

    Returns None for an unparsable manifest and for one deleted since the
    listing. An unparsable manifest is retained: the sweep cannot tell whether
    it is the rollback target, and deleting it would lose the only record of
    what its objects are. A manifest an older schema version wrote is returned
    as superseded, not flagged.
    """
    try:
        return await store.read_manifest(key)
    except Exception as error:
        logging.warning(f"[snapshot] Retaining unparsable manifest {key}: {error}")
        unparsable.append(key)
        return None


async def collect_generations(
    store: SnapshotStore, *, now: datetime.datetime
) -> GcResult:
    """Delete superseded manifests and the objects nothing retained references.

    Args:
        store: The snapshot store the publishing cycle just published into.
        now: The timezone-aware instant both windows are measured against.

    Returns:
        The sweep's outcome and counts. An unparsable manifest returns a
        `blocked` result after logging it at ERROR. A current pointer naming
        a superseded manifest returns a `deferred` result, after deleting
        expired manifests but no object, and logs it at WARNING. A store
        failure or a broken invariant returns a `failed` result after logging
        it at ERROR; the sweep never raises, because its caller's outcome is
        the capture cycle's.
    """
    started_at = time.monotonic()
    manifests_examined = 0
    manifests_deleted = 0
    objects_examined = 0
    objects_deleted = 0
    try:
        current = await store.read_current()
        current_manifest_key = None if current is None else current[0].manifest_key

        referenced: set[str] = set()
        current_superseded_key: str | None = None
        expired_keys: list[str] = []
        unparsable: list[str] = []
        listed_manifests = await store.list_manifests()
        manifests_examined = len(listed_manifests)
        for listed in listed_manifests:
            if listed.key == CURRENT_KEY:
                # Not reachable through the manifests prefix, and never
                # deletable whatever a future layout change makes reachable.
                continue
            manifest = await _read_or_flag(store, listed.key, unparsable)
            if manifest is None:
                continue
            published_at = (
                manifest.header.published_at
                if isinstance(manifest, SupersededManifest)
                else manifest.published_at
            )
            if listed.key == current_manifest_key and isinstance(
                manifest, SupersededManifest
            ):
                current_superseded_key = listed.key
            if (
                listed.key == current_manifest_key
                or now - published_at <= RETAINED_GENERATION_AGE
            ):
                # A superseded manifest's references are not this code's to
                # read, so retaining one protects none of its objects.
                if isinstance(manifest, Manifest):
                    referenced |= _referenced_keys(manifest)
                continue
            expired_keys.append(listed.key)

        for key in expired_keys:
            await store.delete(key)
            manifests_deleted += 1

        # The previous build may still be serving the generation the pointer
        # names, and its references are unknown here, so no object is swept
        # until this version has promoted one. An unparsable manifest reports
        # as blocked instead.
        if current_superseded_key is not None and not unparsable:
            result = GcResult(
                "deferred",
                manifests_examined,
                manifests_deleted,
                objects_examined,
                objects_deleted,
                _duration_ms(started_at),
                reason=f"current generation is superseded: {current_superseded_key}",
            )
            logging.warning(
                f"[snapshot] Collection deleted {manifests_deleted} of "
                f"{manifests_examined} manifests and deferred object deletion: "
                f"the current pointer names {current_superseded_key}, which an "
                f"older schema version wrote and a previous build may still "
                f"serve, so its objects stay until this version promotes a "
                f"generation",
                extra=_event_fields(result),
            )
            return result

        listed_objects = await store.list_objects()
        objects_examined = len(listed_objects)

        # A concurrent publisher may have referenced an old object since the
        # first listing; reuse leaves its creation time old, so only its
        # manifest can save it.
        first_keys = {listed.key for listed in listed_manifests}
        for listed in await store.list_manifests():
            if listed.key == CURRENT_KEY or listed.key in first_keys:
                continue
            manifest = await _read_or_flag(store, listed.key, unparsable)
            if isinstance(manifest, Manifest):
                referenced |= _referenced_keys(manifest)

        # A retained manifest whose references are unknown makes every object
        # potentially reachable, so none is swept.
        if not unparsable:
            for listed in listed_objects:
                if listed.key in referenced:
                    continue
                if listed.created_at >= now - OBJECT_SAFETY_AGE:
                    continue
                await store.delete(listed.key)
                objects_deleted += 1

        counts = (
            f"deleted {manifests_deleted} of {manifests_examined} manifests "
            f"and {objects_deleted} of {objects_examined} examined objects"
        )
        if unparsable:
            names = ", ".join(unparsable)
            result = GcResult(
                "blocked",
                manifests_examined,
                manifests_deleted,
                objects_examined,
                objects_deleted,
                _duration_ms(started_at),
                reason=f"unparsable manifests: {names}",
            )
            logging.error(
                f"[snapshot] Collection {counts}; object deletion is blocked "
                f"until these unparsable manifests are removed: {names}",
                extra=_event_fields(result),
            )
            return result

        result = GcResult(
            "success",
            manifests_examined,
            manifests_deleted,
            objects_examined,
            objects_deleted,
            _duration_ms(started_at),
        )
        logging.info(f"[snapshot] Collection {counts}", extra=_event_fields(result))
        return result
    except Exception as error:
        result = GcResult(
            "failed",
            manifests_examined,
            manifests_deleted,
            objects_examined,
            objects_deleted,
            _duration_ms(started_at),
            reason=str(error),
        )
        logging.error(
            f"[snapshot] Collection failed after deleting {manifests_deleted} of "
            f"{manifests_examined} manifests and {objects_deleted} of "
            f"{objects_examined} examined objects: {error}",
            extra=_event_fields(result),
        )
        return result
