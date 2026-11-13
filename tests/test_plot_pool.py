"""Tests for the plot process pool's start method, sizing, and kill path."""

import os
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

from shallweswim import plot_pool


def _cpu_max(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "cpu.max"
    path.write_text(content)
    return path


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("200000 100000\n", 2),
        ("150000 100000\n", 2),  # a fractional quota rounds up
        ("50000 100000\n", 1),  # never below one
        ("max 100000\n", None),  # unlimited
        ("garbage\n", None),
        ("0 100000\n", None),
    ],
)
def test_cgroup_cpu_limit(tmp_path: Path, content: str, expected: int | None) -> None:
    assert plot_pool.cgroup_cpu_limit(_cpu_max(tmp_path, content)) == expected


def test_cgroup_cpu_limit_without_the_file(tmp_path: Path) -> None:
    assert plot_pool.cgroup_cpu_limit(tmp_path / "absent") is None


def test_worker_count_is_capped_by_the_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(plot_pool.WORKERS_ENV_VAR, raising=False)
    monkeypatch.setattr(plot_pool.os, "process_cpu_count", lambda: 32)
    assert plot_pool.worker_count(_cpu_max(tmp_path, "200000 100000\n")) == 2
    assert plot_pool.worker_count(_cpu_max(tmp_path, "max 100000\n")) == 32
    # A quota above the CPUs the process may run on does not raise the count.
    monkeypatch.setattr(plot_pool.os, "process_cpu_count", lambda: 1)
    assert plot_pool.worker_count(_cpu_max(tmp_path, "400000 100000\n")) == 1


def test_the_configured_worker_count_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plot_pool.os, "process_cpu_count", lambda: 32)
    monkeypatch.setenv(plot_pool.WORKERS_ENV_VAR, "2")
    assert plot_pool.worker_count(_cpu_max(tmp_path, "max 100000\n")) == 2
    # The setting is the deployment's statement of its limit, so it is used
    # even where a quota says otherwise.
    assert plot_pool.worker_count(_cpu_max(tmp_path, "800000 100000\n")) == 2


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5"])
def test_an_invalid_configured_worker_count_fails(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(plot_pool.WORKERS_ENV_VAR, value)
    with pytest.raises(ValueError, match=plot_pool.WORKERS_ENV_VAR):
        plot_pool.worker_count()


def test_workers_are_forked_from_the_forkserver_not_this_process() -> None:
    pool = plot_pool.create()
    try:
        assert pool.submit(os.getppid).result(timeout=60) != os.getpid()
    finally:
        pool.kill_workers()


def test_kill_workers_ends_a_hung_worker() -> None:
    """A task that never returns fails at kill_workers instead of holding on."""
    pool = plot_pool.create()
    try:
        # Wait until a worker exists, so the next task is running, not queued.
        pool.submit(os.getpid).result(timeout=60)
        hung = pool.submit(time.sleep, 3600)
        time.sleep(0.5)
    finally:
        pool.kill_workers()

    with pytest.raises(BrokenProcessPool):
        hung.result(timeout=10)
