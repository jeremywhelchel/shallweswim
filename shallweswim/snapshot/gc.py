"""Reachability-aware collection of superseded snapshot generations.

Objects are content-addressed, so a generation published minutes ago may still
reference an object written days ago: age alone can never decide what is
deletable. One sweep therefore marks and sweeps. It reads the current pointer,
keeps that generation whatever its age, keeps every generation published inside
`RETAINED_GENERATION_AGE`, deletes the manifests of the rest, and then deletes
only the objects no retained manifest references and that were last written or
touched more than `OBJECT_SAFETY_AGE` ago. Each object deletion is
conditional on the token the object listing reported.

A publisher in another process (an overlapping job run, or the local entry
point and the job on one store) can reference an object while the sweep
works, and no manifest the sweep listed names it yet. Every such object is
protected:

- An object the publisher writes is new, so it is inside the safety age.
- An object the publisher reuses, because its content is already stored,
  is touched before the publisher writes its manifest
  (`SnapshotStore.write_object`). If the touch landed before the sweep
  listed objects, the listing reports an update time inside the safety age
  and the object is skipped. If it landed after, the token the listing
  reported no longer matches and the store refuses the delete; the sweep
  counts the object as skipped. An object the sweep deleted before the
  touch is absent to it, so the publisher creates it again.
- An object the publisher carries from its base generation is referenced by
  that generation's manifest, which was current when the publisher read it
  and still is when its conditional promotion succeeds, and whose own
  objects were written, touched, or carried by these same rules. A publisher
  whose promotion fails leaves a manifest that nothing loads; it is retained
  by its `published_at` like any manifest, so it protects its carried objects
  by the ordinary retention rule.

From the publisher's manifest on, the object is referenced and every later
sweep keeps it. This relies on three preconditions:

- The sweep's `now` is no later than the start of its object listing, so a
  touch the listing already reflects is inside the safety age measured from
  `now`.
- A publisher writes its manifest within `OBJECT_SAFETY_AGE` of its first
  touch. The job's 1200-second task timeout bounds this for the job. The
  local entry point and a manual `python -m shallweswim.update` have no
  timeout, so they must not pause for an hour between touching and writing
  the manifest.
- Every publisher's clock agrees with the store's to well under an hour,
  since the safety age compares the store's update times with the sweep's
  `now`.

A refused delete is not always a publisher. Any metadata change made to an
object outside this code also changes its token. That only makes the sweep
more conservative: the object is refused, and a later sweep collects it.
`objects_skipped` counts refusals of either kind.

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
object written while it works is out of reach until the next one. It never
lists or deletes anything under `archive/`. It runs inside the publishing
cycle, after publication, and isolates its own failures: `collect_generations`
logs one event per run and returns rather than raising, because the run's
outcome belongs to the capture cycle.
"""

import dataclasses
import datetime
import logging
import time
from typing import assert_never

from shallweswim import events
from shallweswim.archive.store import DeleteOutcome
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
    `objects_examined` are the sizes of the manifest listing and the object
    listing. `objects_skipped` counts the deletion candidates the store
    refused because they changed after the listing (a publisher's touch, or
    any metadata change made outside this code); a candidate already gone is
    in neither count. `reason` explains a failed, blocked, or deferred outcome.
    """

    outcome: str
    manifests_examined: int
    manifests_deleted: int
    objects_examined: int
    objects_deleted: int
    objects_skipped: int
    duration_ms: int
    reason: str | None = None


def _event_fields(result: GcResult) -> dict[str, object]:
    return {
        "component": events.COMPONENT_SNAPSHOT,
        "operation": events.OPERATION_GC,
        "outcome": result.outcome,
        "duration_ms": result.duration_ms,
        "record_count": result.objects_deleted,
        "skipped_count": result.objects_skipped,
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
            It must be no later than the start of the object listing: an
            object a publisher touched just before the listing is protected
            only because its update time is inside the safety age of `now`.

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
    objects_skipped = 0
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
            await store.delete_manifest(key)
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
                objects_skipped,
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

        # A retained manifest whose references are unknown makes every object
        # potentially reachable, so none is swept.
        if not unparsable:
            for listed in listed_objects:
                if listed.key in referenced:
                    continue
                if listed.updated_at >= now - OBJECT_SAFETY_AGE:
                    continue
                # A publisher that touched it since the listing is reusing it.
                match await store.delete_object(listed):
                    case DeleteOutcome.DELETED:
                        objects_deleted += 1
                    case DeleteOutcome.REFUSED:
                        objects_skipped += 1
                    case DeleteOutcome.ABSENT:
                        pass
                    case unreachable:
                        assert_never(unreachable)

        counts = (
            f"deleted {manifests_deleted} of {manifests_examined} manifests "
            f"and {objects_deleted} of {objects_examined} examined objects"
        )
        if not unparsable:
            counts += (
                f", keeping {objects_skipped} the store refused as changed "
                f"since the listing"
            )
        if unparsable:
            names = ", ".join(unparsable)
            result = GcResult(
                "blocked",
                manifests_examined,
                manifests_deleted,
                objects_examined,
                objects_deleted,
                objects_skipped,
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
            objects_skipped,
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
            objects_skipped,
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
