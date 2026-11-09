"""Live GCS conformance test for the object store protocol's touch and
conditional delete, run against a scratch bucket only.

The unit tests exercise `GcsObjectStore` through mocks. This module runs the
same sequence against the real service, so a metadata patch is proven to
advance the metageneration and update time without changing content, and a
delete conditioned on the pre-touch token is proven to be refused.

It is opt-in: pass `--run-gcs` and name the scratch bucket in
`SHALLWESWIM_GCS_CONFORMANCE_BUCKET`. Credentials come from the ambient
environment (`GOOGLE_APPLICATION_CREDENTIALS`). The sequence itself is also
run against the in-memory store without the option, which proves the
assertions locally.
"""

import os
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from shallweswim.archive.store import (
    DeleteOutcome,
    FilesystemObjectStore,
    GcsObjectStore,
    MemoryObjectStore,
    ObjectStore,
)

BUCKET_ENV_VAR = "SHALLWESWIM_GCS_CONFORMANCE_BUCKET"
CONTENT = b"conformance content"


def _metageneration(token: str) -> int:
    """Return the metageneration of a `generation:metageneration` token."""
    generation, metageneration = token.split(":")
    assert generation.isdigit()
    return int(metageneration)


def _gcs_token_advanced(before: str, after: str) -> None:
    assert _metageneration(after) > _metageneration(before)
    # A metadata patch does not rewrite the content, so the generation holds.
    assert before.split(":")[0] == after.split(":")[0]


async def run_touch_and_conditional_delete_sequence(
    store: ObjectStore,
    key: str,
    assert_token_advanced: Callable[[str, str], None] | None = None,
) -> None:
    """Exercise create, touch, and conditional delete on one key.

    The key must be absent. The sequence leaves it deleted on success; a
    caller cleans up after a failure part-way.
    """
    prefix = key.rsplit("/", 1)[0]

    await store.compare_and_swap(key, expected_version=None, data=CONTENT)
    [created] = await store.list(prefix)
    assert created.key == key
    stored = await store.read(key)
    assert stored is not None
    assert stored.data == CONTENT

    assert await store.touch(key) is True
    touched_read = await store.read(key)
    assert touched_read is not None
    assert touched_read.data == CONTENT
    [touched] = await store.list(prefix)
    assert touched.token != created.token
    # Strictly later: GCS timestamps have at least millisecond precision and the
    # create and the metadata patch are separate network round trips.
    assert touched.updated_at > created.updated_at
    if assert_token_advanced is not None:
        assert_token_advanced(created.token, touched.token)

    assert await store.delete_if_unchanged(key, created.token) is (
        DeleteOutcome.REFUSED
    )
    assert await store.read(key) is not None

    assert await store.delete_if_unchanged(key, touched.token) is (
        DeleteOutcome.DELETED
    )
    assert await store.read(key) is None

    assert await store.delete_if_unchanged(key, touched.token) is (DeleteOutcome.ABSENT)
    assert await store.touch(key) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["memory", "filesystem"])
async def test_sequence_against_local_stores(kind: str, tmp_path: Path) -> None:
    """The sequence holds for the local stores, so its logic is proven locally."""
    store: ObjectStore = (
        MemoryObjectStore() if kind == "memory" else FilesystemObjectStore(tmp_path)
    )
    key = f"conformance/{uuid.uuid4()}/object"
    await run_touch_and_conditional_delete_sequence(store, key)


@pytest.fixture
def gcs_bucket_name() -> str:
    bucket = os.environ.get(BUCKET_ENV_VAR)
    if not bucket:
        pytest.fail(
            f"--run-gcs needs {BUCKET_ENV_VAR} set to the scratch bucket name "
            "(for example shallweswim-scratch)"
        )
    if "scratch" not in bucket:
        pytest.fail(
            f"{BUCKET_ENV_VAR}={bucket!r} does not look like a scratch bucket; "
            "the test refuses to write to a bucket whose name lacks 'scratch'"
        )
    return bucket


@pytest.mark.gcs
@pytest.mark.asyncio
async def test_gcs_touch_and_conditional_delete(gcs_bucket_name: str) -> None:
    store = GcsObjectStore(gcs_bucket_name)
    key = f"conformance/{uuid.uuid4()}/object"
    try:
        await run_touch_and_conditional_delete_sequence(store, key, _gcs_token_advanced)
    finally:
        # Exactly the key this test named; already absent after a clean run.
        await store.delete(key)
