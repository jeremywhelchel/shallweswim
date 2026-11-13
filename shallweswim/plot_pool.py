"""The process pool that renders plots.

Every process that draws plots (the capture job, the web server, and the
snapshot comparison script) creates its pool here, so all of them start
workers the same way and size the pool the same way.

Workers start by forkserver, never by fork. The parent is multi-threaded (the
event loop's executor, storage clients, logging), and a child forked from it
inherits every lock exactly as some other thread held it at that instant; a
worker that needs such a lock blocks forever. The forkserver is a
single-threaded process started once per pool's context, and workers are
forked from it instead. It preloads the plotting module, so each worker starts
with Matplotlib already imported rather than importing it again.

The pool is sized to the CPUs the process may use, which in a container is
the CPU quota, not the host's processor count: `os.cpu_count()` reports the
host's, and a worker per host CPU on a two-CPU job only adds contention.
"""

import logging
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Imported once in the forkserver, so every worker inherits it.
PRELOAD_MODULES = ["shallweswim.plot"]

# cgroup v2's CPU bandwidth limit: "<quota> <period>" in microseconds, or
# "max <period>" when the group is unlimited.
CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def cgroup_cpu_limit(cpu_max: Path = CGROUP_CPU_MAX) -> int | None:
    """Return the CPU quota from cgroup v2, rounded up, or None if unlimited.

    Args:
        cpu_max: The cgroup's `cpu.max` file.

    Returns:
        The quota in whole CPUs, at least one, or None when the file is
        absent, unreadable, unlimited, or not in the expected form.
    """
    try:
        fields = cpu_max.read_text().split()
    except OSError:
        return None
    if len(fields) != 2 or fields[0] == "max":
        return None
    try:
        quota, period = int(fields[0]), int(fields[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, math.ceil(quota / period))


def worker_count(cpu_max: Path = CGROUP_CPU_MAX) -> int:
    """Return how many workers the pool gets.

    The CPUs this process may run on, capped by the cgroup CPU quota when one
    is set.

    Args:
        cpu_max: The cgroup's `cpu.max` file.

    Returns:
        The worker count, at least one.
    """
    available = os.process_cpu_count() or 1
    limit = cgroup_cpu_limit(cpu_max)
    return available if limit is None else min(available, limit)


def create() -> ProcessPoolExecutor:
    """Create a plot pool whose workers start by forkserver.

    Returns:
        The pool. The caller owns its lifetime.
    """
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(PRELOAD_MODULES)
    workers = worker_count()
    logging.info(f"Plot pool: {workers} forkserver workers")
    return ProcessPoolExecutor(max_workers=workers, mp_context=context)
